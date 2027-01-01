"""Tests for virtax_arena.variance, against the in-memory fake cluster of test_engine."""
from __future__ import annotations

import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import virtax

from test_engine import FakeClient, FakeDisk, FakeMachine, assert_no_leaks
from virtax_arena import variance
from virtax_arena.engine import (
    ArenaError,
    BATCH_ITER_SENTINEL,
    BENCH_ENV,
    DRIVER_SCRIPT_PATH,
    LABEL_NAMESPACE,
    LABEL_ROLE,
    build_batched_bench_cmd,
)
from virtax_arena.models import ArenaConfig, CanaryResult, VarianceComparison
from virtax_arena.stats import compute_timing_stats
from virtax_arena.variance import (
    CANARY_CV_LIMIT_PCT,
    WORKLOAD_FILE,
    WORKLOAD_NAME,
    format_canary_markdown,
    format_variance_markdown,
    run_aa_canary,
    run_variance_benchmark,
)

SMALL_SCALE = 3000


@pytest.fixture(autouse=True)
def small_workload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps the real host runs to a few milliseconds each."""
    monkeypatch.setattr(variance, "WORKLOAD_SCALE", SMALL_SCALE)


def _unwrap_batched_cmd(argv: list[str]) -> tuple[list[str], int] | None:
    if len(argv) < 4 or argv[:2] != ["sh", "-c"]:
        return None
    match = re.search(r'while \[ "\$_vx_iter" -lt (\d+) \]', argv[2])
    if match is None or BATCH_ITER_SENTINEL not in argv[2]:
        return None
    return list(argv[4:]), int(match.group(1))


def guest(samples: list[float], *, cmdline: str = "", clocksource: str = "") -> Any:
    """A guest that answers kernel probes and BENCH_MS workload commands."""
    state = {"index": 0}

    def next_sample() -> str:
        value = samples[state["index"] % len(samples)]
        state["index"] += 1
        return f"DIGEST=0badcafe\nBENCH_MS={value}\n"

    def handler(machine: FakeMachine, argv: list[str]) -> Any:
        if argv[:2] == ["sh", "-c"] and "---CLOCKSOURCE---" in argv[2]:
            return 0, f"{cmdline}\n---CLOCKSOURCE---\n{clocksource}\n", ""
        if argv[:3] == ["python3", "-m", "compileall"]:
            return 0, "", ""
        batched = _unwrap_batched_cmd(argv)
        if batched is not None:
            _inner, count = batched
            return 0, "".join(
                f"{next_sample()}{BATCH_ITER_SENTINEL}\n" for _ in range(count)
            ), ""
        return 0, next_sample(), ""

    return handler


def fixed_host(monkeypatch: pytest.MonkeyPatch, samples: list[float]) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []

    def fake(iterations: int, warmups: int, timeout_sec: float) -> list[float]:
        calls.append((iterations, warmups))
        return list(samples[:iterations])

    monkeypatch.setattr(variance, "_run_host", fake)
    return calls


class TestWorkload:
    def run_workload(self, tmp_path: Path, scale: int) -> list[str]:
        script = tmp_path / WORKLOAD_FILE
        script.write_text(variance.WORKLOAD_SOURCE, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(script), str(scale)], capture_output=True, text=True, check=True
        )
        return done.stdout.splitlines()

    def test_is_deterministic_and_reports_bench_ms(self, tmp_path: Path) -> None:
        first = self.run_workload(tmp_path, 5000)
        second = self.run_workload(tmp_path, 5000)
        assert first[0].startswith("DIGEST=") and first[0] == second[0]
        assert first[1].startswith("BENCH_MS=") and float(first[1].split("=")[1]) > 0

    def test_digest_depends_on_the_scale(self, tmp_path: Path) -> None:
        assert self.run_workload(tmp_path, 4000)[0] != self.run_workload(tmp_path, 5000)[0]

    def test_uses_only_the_standard_library(self) -> None:
        imports = [line.split()[1] for line in variance.WORKLOAD_SOURCE.splitlines() if line.startswith("import ")]
        assert sorted(imports) == ["sys", "time", "zlib"]

    def test_host_runner_really_runs_and_discards_warmups(self) -> None:
        samples = variance._run_host(iterations=3, warmups=1, timeout_sec=60)
        assert len(samples) == 3
        assert all(0 < sample < 5000 for sample in samples)

    def test_host_runner_reports_a_failing_workload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(variance, "WORKLOAD_SOURCE", "import sys\nsys.exit('workload broke')\n")
        with pytest.raises(RuntimeError, match="exited with code 1.*workload broke"):
            variance._run_host(iterations=1, warmups=0, timeout_sec=60)

    def test_host_runner_requires_bench_ms(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(variance, "WORKLOAD_SOURCE", "print('no timing here')\n")
        with pytest.raises(RuntimeError, match="did not report BENCH_MS"):
            variance._run_host(iterations=1, warmups=0, timeout_sec=60)


class TestRunVarianceBenchmark:
    def test_measures_both_sides_and_cleans_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        host_calls = fixed_host(monkeypatch, [100.0, 102.0, 98.0, 101.0, 99.0])
        # One warmup (999) is discarded on the golden warm run, one warmup (999) in the guest, then five measured runs.
        client = FakeClient(guest([999.0, 999.0, 110.0, 112.0, 108.0, 111.0, 109.0],
                                  cmdline="console=ttyS0 quiet", clocksource="tsc"))
        config = ArenaConfig(warmup_runs=1, cpus=2, memory_mib=1024, use_point_cache=False)

        result = run_variance_benchmark(client, config, iterations=5, fork_trials=3)  # type: ignore[arg-type]

        assert isinstance(result, VarianceComparison)
        assert host_calls == [(5, 1)]
        assert result.workload_name == WORKLOAD_NAME
        assert result.iterations == 5
        assert result.cluster_api == "fake-cluster"
        assert result.guest_cmdline == "console=ttyS0 quiet"
        assert result.guest_clocksource == "tsc"
        assert result.exec_overhead_ms >= 0.0
        datetime.datetime.fromisoformat(result.created_at)

        assert result.bare_metal_stats.samples_ms == [100.0, 102.0, 98.0, 101.0, 99.0]
        assert result.virtax_vm_stats.samples_ms == [110.0, 112.0, 108.0, 111.0, 109.0]
        assert result.bare_metal_stats.median_ms == 100.0
        assert result.virtax_vm_stats.median_ms == 110.0
        assert result.overhead_pct == pytest.approx(10.0)
        assert result.cv_delta_pct == pytest.approx(
            result.virtax_vm_stats.cv_pct - result.bare_metal_stats.cv_pct
        )

        assert len(result.cold_boot_ms) == 1 and result.cold_boot_ms[0] >= 0
        assert len(result.cow_fork_ms) == 3 and all(ms >= 0 for ms in result.cow_fork_ms)
        assert (result.fork_speedup_vs_cold or 0) >= 0

        # One cold OCI boot with the configured shape, then three forks of the point.
        creates = client.calls_named("machine.create")
        assert len(creates) == 4
        _, cold_kwargs = creates[0]
        assert cold_kwargs["command"] == ["sleep"] and cold_kwargs["args"] == ["3600"]
        assert cold_kwargs["cpus"] == 2 and cold_kwargs["memory"] == 1024 * 1024 * 1024
        for _, fork_kwargs in creates[1:]:
            assert set(fork_kwargs) == {"name", "labels", "wait"}
            assert fork_kwargs["labels"][LABEL_ROLE] == "fork"
            assert fork_kwargs["labels"][LABEL_NAMESPACE] == "virtax-perf-arena"
        assert len(client.calls_named("image.point")) == 3
        assert len(client.calls_named("machine.capture")) == 1

        # The workload and baked driver were seeded into the golden machine; workload ran only in the first fork.
        seeded = [args for args, _ in client.calls_named("fs.write")]
        assert (f"/workspace/{WORKLOAD_FILE}", variance.WORKLOAD_SOURCE.encode()) in [
            (args[1], args[2]) for args in seeded
        ]
        assert any(args[1] == DRIVER_SCRIPT_PATH for args in seeded)
        first_fork = client.removed_machines[1][0]
        assert client.execs(first_fork) == [
            variance._PROBE_CMD,
            build_batched_bench_cmd(["python3", WORKLOAD_FILE, str(SMALL_SCALE)], 6),
        ]
        bench_call_kwargs = [
            kwargs for args, kwargs in client.calls_named("inside.exec")
            if args[0] == first_fork and args[1] != variance._PROBE_CMD
        ][0]
        assert bench_call_kwargs["env"] == BENCH_ENV

        assert_no_leaks(client, ignore_base_disks=True)
        assert len(client.removed_machines) == 4
        assert all(disks == "all" for _, disks in client.removed_machines)
        assert len(client.removed_points) == 1

    def test_unbatched_guest_runs_individual_execs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [100.0, 102.0])
        client = FakeClient(guest([999.0, 999.0, 110.0, 112.0]))
        config = ArenaConfig(warmup_runs=1, batch_bench=False, use_point_cache=False)
        result = run_variance_benchmark(client, config, iterations=2, fork_trials=1)  # type: ignore[arg-type]
        first_fork = client.removed_machines[1][0]
        assert client.execs(first_fork) == [
            variance._PROBE_CMD,
            ["python3", WORKLOAD_FILE, str(SMALL_SCALE)],
            ["python3", WORKLOAD_FILE, str(SMALL_SCALE)],
            ["python3", WORKLOAD_FILE, str(SMALL_SCALE)],
        ]
        assert result.virtax_vm_stats.samples_ms == [110.0, 112.0]
        assert_no_leaks(client, ignore_base_disks=True)

    def test_end_to_end_with_the_real_host_workload(self) -> None:
        client = FakeClient(guest([999.0, 5.0, 5.5, 4.5]))
        result = run_variance_benchmark(
            client, ArenaConfig(warmup_runs=0, use_point_cache=False), iterations=3, fork_trials=1  # type: ignore[arg-type]
        )
        assert len(result.bare_metal_stats.samples_ms) == 3
        assert all(sample > 0 for sample in result.bare_metal_stats.samples_ms)
        assert result.virtax_vm_stats.samples_ms == [5.0, 5.5, 4.5]
        expected = (5.0 / result.bare_metal_stats.median_ms - 1) * 100
        assert result.overhead_pct == pytest.approx(expected)
        assert_no_leaks(client, ignore_base_disks=True)

    def test_default_config_and_arguments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        host_calls = fixed_host(monkeypatch, [10.0] * 7)
        client = FakeClient(guest([10.0]))
        result = run_variance_benchmark(client)  # type: ignore[arg-type]
        assert host_calls == [(7, 1)]
        assert result.iterations == 7
        assert len(result.cow_fork_ms) == 3
        assert len(result.virtax_vm_stats.samples_ms) == 7
        assert result.overhead_pct == pytest.approx(0.0)
        assert result.cv_delta_pct == pytest.approx(0.0)
        # Default config preserves the cached Point and base disk.
        assert client.machines == {}
        assert len(client.points) == 1
        assert len(client.disks) == 1

    def test_fork_speedup_is_cold_boot_over_median_fork(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        # The golden boot takes 800 ms; forks take 100, 300 and 200 ms.
        ticks = iter([0.0, 800.0])
        fork_ticks = iter([0.0, 100.0, 0.0, 300.0, 0.0, 200.0])
        real_engine_now = variance.PatchArena.prepare_golden

        def prepare(self: Any, seed: Any, setup_cmd: Any = None, **kwargs: Any) -> Any:
            golden_id, point_id, _, capture_ms = real_engine_now(self, seed, setup_cmd, **kwargs)
            return golden_id, point_id, next(ticks) + next(ticks), capture_ms

        monkeypatch.setattr(variance.PatchArena, "prepare_golden", prepare)
        monkeypatch.setattr(variance, "_now_ms", lambda: next(fork_ticks))

        result = run_variance_benchmark(client, iterations=3, fork_trials=3)  # type: ignore[arg-type]

        assert result.cold_boot_ms == [800.0]
        assert result.cow_fork_ms == [100.0, 300.0, 200.0]
        assert result.fork_speedup_vs_cold == pytest.approx(4.0)

    def test_point_cache_hit_omits_cold_boot_and_speedup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        config = ArenaConfig(warmup_runs=0, use_point_cache=True)

        first = run_variance_benchmark(client, config, iterations=3, fork_trials=1)  # type: ignore[arg-type]
        second = run_variance_benchmark(client, config, iterations=3, fork_trials=1)  # type: ignore[arg-type]

        assert len(first.cold_boot_ms) == 1
        assert first.fork_speedup_vs_cold is not None
        assert second.cold_boot_ms == []
        assert second.fork_speedup_vs_cold is None
        text = format_variance_markdown(second)
        assert "| Cold OCI boot | 0 | 0.0 | n/a |" in text
        assert "n/a (point cache hit)" in text
        assert "0.00x" not in text

    def test_negative_overhead_when_the_guest_is_faster(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [200.0] * 3)
        client = FakeClient(guest([150.0]))
        result = run_variance_benchmark(client, ArenaConfig(warmup_runs=0), iterations=3, fork_trials=1)  # type: ignore[arg-type]
        assert result.overhead_pct == pytest.approx(-25.0)

    @pytest.mark.parametrize(("iterations", "fork_trials"), [(0, 3), (-1, 3), (5, 0), (5, -2)])
    def test_rejects_bad_counts_before_touching_anything(
        self, monkeypatch: pytest.MonkeyPatch, iterations: int, fork_trials: int
    ) -> None:
        host_calls = fixed_host(monkeypatch, [1.0])
        client = FakeClient()
        with pytest.raises(ValueError):
            run_variance_benchmark(client, iterations=iterations, fork_trials=fork_trials)  # type: ignore[arg-type]
        assert client.calls == [] and host_calls == []

    def test_guest_workload_failure_cleans_everything_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(lambda machine, argv: (137, "", "Killed"))
        with pytest.raises(RuntimeError, match="guest workload exited with code 137.*Killed"):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=2)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)
        assert len(client.removed_points) == 1

    def test_guest_without_bench_ms_is_an_error_and_cleans_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(lambda machine, argv: (0, "DIGEST=1\n", ""))
        with pytest.raises(RuntimeError, match="did not report BENCH_MS"):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=1)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)

    @pytest.mark.parametrize("failing_call", ["image.oci", "machine.capture", "image.point", "inside.exec"])
    def test_cluster_failure_at_any_step_leaks_nothing(
        self, monkeypatch: pytest.MonkeyPatch, failing_call: str
    ) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        client.fail[failing_call] = ConnectionError(f"{failing_call} broke")
        with pytest.raises(ConnectionError, match="broke"):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=2)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)

    def test_failure_in_a_later_fork_removes_earlier_and_current_machines(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        forks = {"n": 0}

        def second_fork_fails(point_id: str) -> BaseException | None:
            forks["n"] += 1
            return RuntimeError("pool full") if forks["n"] == 2 else None

        client.fail["image.point"] = second_fork_fails
        with pytest.raises(RuntimeError, match="pool full"):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=3)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)
        assert len(client.removed_machines) == 2  # golden and the first fork

    def test_fork_create_failure_removes_unlabeled_point_disk_copy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        real_point = client.image.point

        def point_with_copy(point_id: str) -> virtax.FromPoint:
            real_point(point_id)
            client.disks["disk-fork-copy"] = FakeDisk(id="disk-fork-copy", labels={})
            return virtax.FromPoint(point=point_id, disk="disk-fork-copy")

        client.image.point = point_with_copy
        client.fail["machine.create"] = lambda start, **kw: (
            RuntimeError("fork refused") if isinstance(start, virtax.FromPoint) else None
        )
        with pytest.raises(RuntimeError, match="fork refused"):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=1)  # type: ignore[arg-type]
        assert "disk-fork-copy" in client.removed_disks
        assert_no_leaks(client, ignore_base_disks=True)

    @pytest.mark.parametrize("outcome", ["called_off", "overtaken"])
    def test_fork_called_off_and_overtaken_clean_up_and_raise(
        self, monkeypatch: pytest.MonkeyPatch, outcome: str
    ) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        real_create = client.machine.create

        def flaky_create(start: Any, **kw: Any) -> Any:
            if not isinstance(start, virtax.FromOci):
                client.disks["disk-fork-bad"] = FakeDisk(id="disk-fork-bad", labels={})
                machine = FakeMachine(id="m-fork-bad", name=kw.get("name"), labels=dict(kw.get("labels") or {}), disk="disk-fork-bad")
                client.machines[machine.id] = machine
                if outcome == "called_off":
                    return virtax.CalledOff(machine=machine, doing="boot", why="quota")  # type: ignore[arg-type]
                return virtax.Overtaken(machine=machine)  # type: ignore[arg-type]
            return real_create(start, **kw)

        client.machine.create = flaky_create
        pattern = "boot.*quota" if outcome == "called_off" else "overtaken"
        with pytest.raises(ArenaError, match=pattern):
            run_variance_benchmark(client, ArenaConfig(use_point_cache=False), iterations=3, fork_trials=1)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)

    def test_host_failure_happens_before_any_machine_is_made(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(iterations: int, warmups: int, timeout_sec: float) -> list[float]:
            raise RuntimeError("host workload exited with code 1")

        monkeypatch.setattr(variance, "_run_host", broken)
        client = FakeClient()
        with pytest.raises(RuntimeError):
            run_variance_benchmark(client)  # type: ignore[arg-type]
        assert client.calls == []

    def test_keep_golden_is_not_honoured_for_a_temporary_benchmark(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0] * 3)
        client = FakeClient(guest([10.0]))
        run_variance_benchmark(client, ArenaConfig(keep_golden=True, use_point_cache=False), iterations=3, fork_trials=1)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)

    def test_result_is_json_serialisable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0, 11.0, 12.0])
        client = FakeClient(guest([999.0, 12.0, 13.0, 14.0], cmdline="quiet", clocksource="tsc"))
        result = run_variance_benchmark(
            client, ArenaConfig(warmup_runs=0, use_point_cache=False), iterations=3, fork_trials=2  # type: ignore[arg-type]
        )
        decoded = json.loads(json.dumps(result.to_dict()))
        assert decoded["virtax_vm_stats"]["median_ms"] == 13.0
        assert decoded["guest_cmdline"] == "quiet"
        assert decoded["guest_clocksource"] == "tsc"
        assert "exec_overhead_ms" in decoded
        assert len(decoded["cow_fork_ms"]) == 2


def comparison(**overrides: Any) -> VarianceComparison:
    values: dict[str, Any] = {
        "created_at": "2025-01-02T03:04:05+00:00",
        "cluster_api": "192.0.2.55",
        "workload_name": WORKLOAD_NAME,
        "iterations": 5,
        "cold_boot_ms": [1200.0],
        "cow_fork_ms": [150.0, 250.0, 200.0],
        "bare_metal_stats": compute_timing_stats([100, 102, 98, 101, 99]),
        "virtax_vm_stats": compute_timing_stats([110, 112, 108, 111, 109]),
        "overhead_pct": 10.0,
        "cv_delta_pct": -0.1437,
        "fork_speedup_vs_cold": 6.0,
    }
    values.update(overrides)
    return VarianceComparison(**values)


class TestFormatVarianceMarkdown:
    def test_reports_every_measurement(self) -> None:
        text = format_variance_markdown(comparison())
        assert text.startswith("# Virtax microVM vs bare-metal variance\n")
        assert text.endswith("\n")
        assert "- Created: 2025-01-02T03:04:05+00:00" in text
        assert "- Cluster API: 192.0.2.55" in text
        assert f"`{WORKLOAD_NAME}`, 5 measured runs per side" in text
        assert "| Bare metal | 5 | 100.00 | 100.00 | 1.58 | 98.00 | 102.00 | 101.80 | 2.00 | 1.58 |" in text
        assert "| Virtax microVM (CoW fork) | 5 | 110.00 | 110.00 | 1.58 | 108.00 | 112.00 | 111.80 | 2.00 | 1.44 |" in text
        assert "**+10.00%** (slower than bare metal)" in text
        assert "**-0.14 points** (steadier in the microVM)" in text
        assert "| Cold OCI boot | 1 | 1200.0 | 1200.0 |" in text
        assert "| Warm CoW Point fork | 3 | 200.0 | 150.0, 250.0, 200.0 |" in text
        assert "**6.00x** as fast as a cold boot" in text

    def test_tables_are_well_formed(self) -> None:
        lines = format_variance_markdown(comparison()).splitlines()
        tables = [line for line in lines if line.startswith("|")]
        timing, latency = tables[:4], tables[4:]
        assert len({line.count("|") for line in timing}) == 1
        assert len({line.count("|") for line in latency}) == 1
        assert len(latency) == 4

    def test_wording_follows_the_sign_of_the_deltas(self) -> None:
        text = format_variance_markdown(comparison(overhead_pct=-3.5, cv_delta_pct=2.25))
        assert "**-3.50%** (faster than bare metal)" in text
        assert "**+2.25 points** (noisier in the microVM)" in text

    def test_missing_api_and_empty_latency_series(self) -> None:
        text = format_variance_markdown(
            comparison(cluster_api="", cold_boot_ms=[], cow_fork_ms=[], fork_speedup_vs_cold=None)
        )
        assert "- Cluster API: n/a" in text
        assert "| Cold OCI boot | 0 | 0.0 | n/a |" in text
        assert "| Warm CoW Point fork | 0 | 0.0 | n/a |" in text
        assert "n/a (point cache hit)" in text

    def test_reports_kernel_metadata_and_exec_overhead(self) -> None:
        text = format_variance_markdown(
            comparison(guest_cmdline="console=ttyS0 quiet", guest_clocksource="tsc", exec_overhead_ms=42.5)
        )
        assert "- Guest clocksource: `tsc`" in text
        assert "- Guest cmdline: `console=ttyS0 quiet`" in text
        assert "- Guest bench exec overhead: 42.5 ms" in text

    def test_formats_a_real_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fixed_host(monkeypatch, [10.0, 11.0, 12.0])
        client = FakeClient(guest([12.0, 13.0, 14.0]))
        result = run_variance_benchmark(client, ArenaConfig(warmup_runs=0), iterations=3, fork_trials=2)  # type: ignore[arg-type]
        text = format_variance_markdown(result)
        assert "| Bare metal | 3 | 11.00 |" in text
        assert "| Virtax microVM (CoW fork) | 3 | 13.00 |" in text
        assert "- Cluster API: fake-cluster" in text


class TestRunAACanary:
    def test_interleaves_ab_samples_and_reports_clean_window(self) -> None:
        sequence: list[tuple[str, dict[str, str] | None]] = []

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            if argv[:3] == ["python3", "-m", "compileall"]:
                return 0, "", ""
            if argv[0] == "python3":
                cand = machine.labels.get("arena_candidate", "")
                sequence.append((cand, None))
                return 0, "DIGEST=0badcafe\nBENCH_MS=100.0\n", ""
            return 0, "", ""

        client = FakeClient(handler)
        orig_exec = client.inside.exec

        def recording_exec(machine_id: str, cmd: Any, **kwargs: Any) -> Any:
            if list(cmd)[0] == "python3" and list(cmd)[:3] != ["python3", "-m", "compileall"]:
                assert kwargs.get("env") == BENCH_ENV
            return orig_exec(machine_id, cmd, **kwargs)

        client.inside.exec = recording_exec
        config = ArenaConfig(warmup_runs=1, use_point_cache=False, noise_floor_pct=1.5)
        result = run_aa_canary(client, config, iterations=4)  # type: ignore[arg-type]

        assert isinstance(result, CanaryResult)
        assert result.noisy is False
        assert result.warnings == []
        assert result.delta_pct == pytest.approx(0.0)
        assert result.cv_a == 0.0 and result.cv_b == 0.0
        assert result.recommended_noise_floor_pct == 0.0
        assert result.stats_a.samples_ms == [100.0] * 4
        assert result.stats_b.samples_ms == [100.0] * 4
        # 1 warmup pair + 4 measured alternating A/B, B/A pairs (ignoring golden warm-up).
        canary_seq = [cand for cand, _ in sequence if cand]
        assert canary_seq == ["canary-a", "canary-b"] + ["canary-a", "canary-b", "canary-b", "canary-a"] * 2
        assert_no_leaks(client, ignore_base_disks=True)

        md = format_canary_markdown(result)
        assert "# Virtax A/A noise canary (CLEAN)" in md
        assert "| Baseline A | 4 |" in md and "| Baseline B | 4 |" in md
        assert "## Warnings" not in md

    def test_marks_window_noisy_on_delta_or_high_cv(self) -> None:
        samples = {
            "canary-a": [100.0, 100.0, 100.0, 100.0],
            "canary-b": [104.0, 104.0, 104.0, 104.0],
        }
        cursors = {"canary-a": 0, "canary-b": 0}

        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            cand = machine.labels.get("arena_candidate", "")
            if cand in samples:
                idx = cursors[cand]
                cursors[cand] += 1
                return 0, f"BENCH_MS={samples[cand][idx % len(samples[cand])]}\n", ""
            return 0, "BENCH_MS=100.0\n", ""

        client = FakeClient(handler)
        delta_noisy = run_aa_canary(
            client, ArenaConfig(warmup_runs=0, use_point_cache=True), iterations=4, noise_floor_pct=1.5  # type: ignore[arg-type]
        )
        assert delta_noisy.noisy is True
        assert delta_noisy.delta_pct == pytest.approx(4.0)
        assert any("median delta" in w for w in delta_noisy.warnings)
        assert "NOISY" in format_canary_markdown(delta_noisy)

        # Second run hits cached Point, and high CV triggers noisy even when median delta is 0%.
        samples["canary-a"] = [90.0, 100.0, 110.0, 100.0]
        samples["canary-b"] = [90.0, 100.0, 110.0, 100.0]
        cursors["canary-a"] = 0
        cursors["canary-b"] = 0
        cv_noisy = run_aa_canary(
            client, ArenaConfig(warmup_runs=0, use_point_cache=True), iterations=4, noise_floor_pct=10.0  # type: ignore[arg-type]
        )
        assert cv_noisy.point_cache_hit is True
        assert cv_noisy.delta_pct == pytest.approx(0.0)
        assert max(cv_noisy.cv_a, cv_noisy.cv_b) > CANARY_CV_LIMIT_PCT
        assert cv_noisy.noisy is True
        assert cv_noisy.recommended_noise_floor_pct > 0.0
        assert any("max CV" in w for w in cv_noisy.warnings)

    def test_host_runner_sets_bench_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}
        real_run = subprocess.run

        def spy_run(cmd: Any, **kwargs: Any) -> Any:
            captured["env"] = kwargs.get("env")
            return real_run(cmd, **kwargs)

        monkeypatch.setattr(variance.subprocess, "run", spy_run)
        variance._run_host(iterations=1, warmups=0, timeout_sec=60)
        assert captured["env"] is not None
        assert BENCH_ENV.items() <= captured["env"].items()

    def test_variance_and_canary_use_premade_disks_without_leaks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from test_engine import PremakeFakeClient

        fixed_host(monkeypatch, [10.0, 10.0, 10.0])
        client = PremakeFakeClient(guest([10.0]))
        config = ArenaConfig(warmup_runs=0, use_point_cache=False, premake_disks=True)
        result = run_variance_benchmark(client, config, iterations=3, fork_trials=2)  # type: ignore[arg-type]
        assert result.iterations == 3
        assert client.calls_named("image.point") == []
        assert_no_leaks(client, ignore_base_disks=True)

        canary_client = PremakeFakeClient(guest([10.0]))
        canary_res = run_aa_canary(canary_client, config, iterations=2)  # type: ignore[arg-type]
        assert canary_res.noisy is False
        assert canary_client.calls_named("image.point") == []
        assert_no_leaks(canary_client, ignore_base_disks=True)

    def test_canary_rejects_invalid_args_and_cleans_up_on_failure(self) -> None:
        client = FakeClient(lambda machine, argv: (1, "", "boom"))
        with pytest.raises(ValueError):
            run_aa_canary(client, iterations=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            run_aa_canary(client, iterations=2, noise_floor_pct=-1.0)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="boom"):
            run_aa_canary(client, ArenaConfig(warmup_runs=0, use_point_cache=False), iterations=2)  # type: ignore[arg-type]
        assert_no_leaks(client, ignore_base_disks=True)

    def test_zero_baseline_median_with_positive_b_reports_inf_noisy(self) -> None:
        def handler(machine: FakeMachine, argv: list[str]) -> Any:
            cand = machine.labels.get("arena_candidate", "")
            if cand == "canary-a":
                return 0, "BENCH_MS=0.0\n", ""
            if cand == "canary-b":
                return 0, "BENCH_MS=10.0\n", ""
            return 0, "BENCH_MS=0.0\n", ""

        client = FakeClient(handler)
        result = run_aa_canary(
            client, ArenaConfig(warmup_runs=0, use_point_cache=False), iterations=2, noise_floor_pct=1.5  # type: ignore[arg-type]
        )
        assert math.isinf(result.delta_pct)
        assert result.noisy is True
        assert_no_leaks(client, ignore_base_disks=True)
