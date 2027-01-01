"""Tests for virtax_arena.virtax_bench (micro-probe, fork scaling, and Markdown)."""
from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from test_engine import FakeClient, FakeMachine, PremakeFakeClient, assert_no_leaks
from virtax_arena import virtax_bench
from virtax_arena.engine import ArenaError, PatchArena
from virtax_arena.models import ArenaConfig
from virtax_arena.virtax_bench import (
    GUEST_TIMING_PROBE_PY,
    PROBE_FILE,
    VirtaxBenchReport,
    format_virtax_bench_markdown,
    parse_probe_output,
    run_host_probe,
    run_virtax_benchmark,
)


def _sample_probe(
    *,
    clocksource: str = "tsc",
    jitter_median: float = 50.0,
    syscall_ns: float = 100.0,
    cow_ms: float = 4.0,
    vpmu: bool = True,
) -> dict[str, Any]:
    return {
        "clocksource": clocksource,
        "monotonic_checks": {
            "calls": 50000,
            "backward_jumps": 0,
            "min_nonzero_delta_ns": 20,
            "avg_call_ns": 40.0,
        },
        "timer_jitter_us": {
            "samples": 80,
            "median_us": jitter_median,
            "p95_us": jitter_median * 1.6,
            "max_us": jitter_median * 2.1,
            "iqr_us": jitter_median * 0.25,
        },
        "syscall_getpid_ns": {
            "calls": 50000,
            "ns_per_call": syscall_ns,
        },
        "cow_page_touch_mbs": {
            "size_mib": 16,
            "reps": 3,
            "median_ms": cow_ms,
            "mb_per_sec": 16.0 / (cow_ms / 1000.0) if cow_ms > 0 else 0.0,
        },
        "cpu_flags": {
            "hypervisor": clocksource != "tsc",
            "constant_tsc": True,
            "nonstop_tsc": True,
            "tsc_reliable": False,
            "svm": False,
            "vmx": True,
        },
        "vpmu_available": vpmu,
    }


def _guest_probe_handler(payload: dict[str, Any]):
    line = json.dumps(payload, separators=(",", ":"))

    def handler(machine: FakeMachine, argv: list[str]) -> Any:
        if argv[:3] == ["python3", "-m", "compileall"]:
            return 0, "", ""
        if argv == ["python3", PROBE_FILE]:
            return 0, f"{line}\n", ""
        return 0, "", ""

    return handler


def test_real_host_probe_schema_and_single_json_line() -> None:
    payload = run_host_probe(timeout_sec=30.0)
    assert isinstance(payload["clocksource"], str) and payload["clocksource"]
    mono = payload["monotonic_checks"]
    assert mono["calls"] == 50000
    assert isinstance(mono["backward_jumps"], int) and mono["backward_jumps"] == 0
    assert isinstance(mono["min_nonzero_delta_ns"], int) and mono["min_nonzero_delta_ns"] >= 0
    assert isinstance(mono["avg_call_ns"], float) and mono["avg_call_ns"] >= 0.0

    jitter = payload["timer_jitter_us"]
    assert jitter["samples"] == 80
    for key in ("median_us", "p95_us", "max_us", "iqr_us"):
        assert isinstance(jitter[key], float)

    syscall = payload["syscall_getpid_ns"]
    assert syscall["calls"] == 50000
    assert isinstance(syscall["ns_per_call"], float) and syscall["ns_per_call"] >= 0.0

    cow = payload["cow_page_touch_mbs"]
    assert cow["size_mib"] == 16 and cow["reps"] == 3
    assert isinstance(cow["median_ms"], float) and cow["median_ms"] >= 0.0
    assert isinstance(cow["mb_per_sec"], float) and cow["mb_per_sec"] >= 0.0

    flags = payload["cpu_flags"]
    for name in ("hypervisor", "constant_tsc", "nonstop_tsc", "tsc_reliable", "svm", "vmx"):
        assert isinstance(flags[name], bool)
    assert isinstance(payload["vpmu_available"], bool)

    # Probe source must remain pure stdlib and print JSON.
    assert "import json" in GUEST_TIMING_PROBE_PY
    assert "virtax" not in GUEST_TIMING_PROBE_PY


def test_parse_probe_output_handles_noise_and_errors() -> None:
    sample = _sample_probe()
    text = f"warning line\n{json.dumps(sample)}\n"
    assert parse_probe_output(text) == sample
    with pytest.raises(RuntimeError, match="valid JSON"):
        parse_probe_output("no json here\n")
    with pytest.raises(RuntimeError, match="valid JSON"):
        parse_probe_output('{"not_probe": 1}\n')


def test_run_virtax_benchmark_scaling_ratios_cache_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _sample_probe(clocksource="tsc", jitter_median=40.0, syscall_ns=100.0, cow_ms=4.0, vpmu=True)
    guest = _sample_probe(clocksource="kvm-clock", jitter_median=60.0, syscall_ns=150.0, cow_ms=5.0, vpmu=False)
    monkeypatch.setattr(virtax_bench, "run_host_probe", lambda timeout_sec=60.0: host)

    client = PremakeFakeClient(_guest_probe_handler(guest))
    cfg = ArenaConfig(use_point_cache=True, premake_disks=True, cpus=1, memory_mib=256)
    first = run_virtax_benchmark(client, config=cfg, scales=(1, 2, 4))  # type: ignore[arg-type]

    assert isinstance(first, VirtaxBenchReport)
    assert first.point_cache_hit is False
    assert first.host == host
    assert first.guest == guest
    assert first.overhead_ratios["timer_jitter_ratio"] == pytest.approx(1.5)
    assert first.overhead_ratios["syscall_ratio"] == pytest.approx(1.5)
    assert first.overhead_ratios["cow_touch_ratio"] == pytest.approx(1.25)
    assert [p.concurrency for p in first.fork_scaling] == [1, 2, 4]
    for point in first.fork_scaling:
        assert point.disks_premaked == point.concurrency
        assert len(point.fork_samples_ms) == point.concurrency
        assert point.p50_ms >= 0.0
        assert point.p95_ms >= point.p50_ms
        assert point.max_ms >= point.p95_ms
        assert point.wall_ms >= 0.0
        assert point.forks_per_sec >= 0.0
    assert client.calls_named("image.point") == []
    assert client.machines == {}
    assert [
        d.id for d in client.disks.values()
        if d.labels.get("arena_role") != "base-disk" and not d.frozen
    ] == []
    assert list(client.points.keys()) == [first.point_id]

    # Second run reuses the cached warm Point.
    second = run_virtax_benchmark(client, config=cfg, scales=(1, 2))  # type: ignore[arg-type]
    assert second.point_cache_hit is True
    assert second.point_id == first.point_id
    assert client.machines == {}
    assert [
        d.id for d in client.disks.values()
        if d.labels.get("arena_role") != "base-disk" and not d.frozen
    ] == []
    assert list(client.points.keys()) == [first.point_id]

    md = format_virtax_bench_markdown(first)
    assert "# Virtax Virtualization Timing & Determinism Benchmark" in md
    assert "| Timer jitter median (µs) | 40.0 | 60.0 | 1.50x |" in md
    assert "| `os.getpid()` syscall (ns/call) | 100.0 | 150.0 | 1.50x |" in md
    assert "| CoW page touch 16 MiB (ms / MB/s) | 4.00 / 4000 | 5.00 / 3200 | 1.25x |" in md
    assert "## Concurrent CoW Fork Scaling" in md
    assert "| 4 | 4 |" in md


def test_run_virtax_benchmark_cleans_up_on_guest_probe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _sample_probe()
    monkeypatch.setattr(virtax_bench, "run_host_probe", lambda timeout_sec=60.0: host)

    def fail_probe(machine: FakeMachine, argv: list[str]) -> Any:
        if argv == ["python3", PROBE_FILE]:
            return 1, "", "probe exploded"
        return 0, "", ""

    client = FakeClient(fail_probe)
    with pytest.raises(RuntimeError, match="probe exploded"):
        run_virtax_benchmark(
            client,  # type: ignore[arg-type]
            config=ArenaConfig(use_point_cache=False, premake_disks=True),
            scales=(1, 2),
        )
    assert_no_leaks(client, ignore_base_disks=True)


def test_measure_fork_scale_cleans_up_on_partial_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    client = PremakeFakeClient(_guest_probe_handler(_sample_probe()))
    arena = PatchArena(client, ArenaConfig(use_point_cache=False, premake_disks=True))  # type: ignore[arg-type]
    _gid, point_id, _boot_ms, _cap_ms = arena.prepare_golden({PROBE_FILE: GUEST_TIMING_PROBE_PY})

    real_create = arena._create
    calls = 0
    lock = threading.Lock()

    def flaky_create(c: Any, start: Any, name: str, **kwargs: Any) -> Any:
        nonlocal calls
        with lock:
            calls += 1
            idx = calls
        if idx == 2:
            raise ArenaError("fork failed")
        return real_create(c, start, name, **kwargs)

    monkeypatch.setattr(arena, "_create", flaky_create)
    with pytest.raises(ArenaError, match="fork failed"):
        virtax_bench._measure_fork_scale(arena, point_id, 3, premake_disks=True, timeout_sec=60.0)
    arena._teardown()
    assert_no_leaks(client, arena, ignore_base_disks=True)


@pytest.mark.parametrize("bad_scales", [(), (0,), (1, -2)])
def test_run_virtax_benchmark_rejects_invalid_scales(bad_scales: tuple[int, ...]) -> None:
    client = FakeClient(_guest_probe_handler(_sample_probe()))
    with pytest.raises(ValueError, match="scales"):
        run_virtax_benchmark(client, scales=bad_scales)  # type: ignore[arg-type]
