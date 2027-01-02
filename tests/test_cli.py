"""Tests for the command line interface."""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import virtax

from virtax_arena import cli
from virtax_arena.models import (
    ArenaConfig,
    ArenaReport,
    CanaryResult,
    CandidateResult,
    ClusterSnapshot,
    TimingStats,
    VarianceComparison,
)

STATS = TimingStats([10.0], 10.0, 10.0, 0.0, 10.0, 10.0, 10.0, 0.5, 1.5)


@pytest.fixture
def client(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(virtax, "Client", lambda: fake)
    return fake


@pytest.fixture
def engine(monkeypatch):
    state = NS(
        config=None,
        client_factory=None,
        defer_teardown=None,
        seed_files=None,
        patches=None,
        setup_cmd=None,
        cleanup={"machines": 2, "points": 1},
    )

    class PatchArena:
        def __init__(self, client, config=None, on_event=None, *, client_factory=None, defer_teardown=True):
            state.config = config
            state.client_factory = client_factory
            state.defer_teardown = defer_teardown
            self.on_event = on_event

        def run(self, seed_files, patches, setup_cmd=None):
            state.seed_files = seed_files
            state.patches = patches
            state.setup_cmd = setup_cmd
            self.on_event({"event": "candidate_forked", "ts": 1.0, "arena_id": "a1", "candidate": "fast"})
            base_stats = TimingStats([20.0], 20.0, 20.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.5)
            fast_stats = TimingStats([10.0], 10.0, 10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.5)
            results = [
                CandidateResult("baseline", "m0", "pass", 5.0, 1.0, 2.0, 0, base_stats, 1.0, "baseline",
                                stdout_tail="RESULT_CHECKSUM=deadbeef\n"),
                CandidateResult("fast", "m1", "pass", 5.0, 1.0, 2.0, 0, fast_stats, 2.0, "win",
                                stdout_tail="RESULT_CHECKSUM=deadbeef\n"),
                CandidateResult("bad", "m2", "test_failed", 5.0, 1.0, 2.0, 1, None, None, "failed"),
            ]
            return ArenaReport("a1", "now", "10.1.2.3", "b1", "img", "p1", 900.0, 50.0, 4000.0,
                               state.config, results)

        def cleanup(self):
            return state.cleanup

    module = ModuleType("virtax_arena.engine")
    module.PatchArena = PatchArena
    module.load_demo_suite = lambda: ({"app.py": "x = 1\n"}, [])
    monkeypatch.setitem(sys.modules, "virtax_arena.engine", module)
    return state


@pytest.fixture
def snapshot(monkeypatch):
    snap = ClusterSnapshot(
        timestamp=1.0, api="10.1.2.3", build="b1", workers=1, machines_total=2,
        machines_running=1, cpus_total=8, memory_total_bytes=16 * 1024**3,
        memory_used_bytes=4 * 1024**3, pool_total_bytes=100, pool_used_bytes=40,
        points_count=1, disks_count=3,
        nodes=[{"name": "c1", "role": "control", "at": "10.1.2.3", "leader": True,
                "cpus": None, "memory_total": None}],
        machines=[{"id": "m1", "name": "", "phase": "running", "cpus": 1,
                   "memory_bytes": 512 * 1024**2, "worker": "w1"}],
        points=[{"id": "p1", "name": "golden", "of": "m1", "pinned": True}],
    )
    monkeypatch.setattr(cli.ClusterTelemetry, "poll_once", lambda self: snap)
    return snap


def test_status_text(snapshot, capsys):
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "4.0 GiB / 16.0 GiB" in out and "1 running / 2 total" in out
    assert "c1 *" in out and "512.0 MiB" in out and "golden" in out


def test_status_json(snapshot, capsys):
    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == snapshot.to_dict()


def test_errors_are_one_line_and_nonzero(monkeypatch, capsys):
    def fail(self):
        raise ConnectionError("no route")

    monkeypatch.setattr(cli.ClusterTelemetry, "poll_once", fail)
    assert cli.main(["status"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "virtax-arena: ConnectionError: no route\n"


def test_demo_passes_options_prints_and_saves(client, engine, tmp_path, capsys):
    out = tmp_path / "nested" / "arena.json"
    code = cli.main(["demo", "--cpus", "2", "--memory", "1024", "--runs", "9",
                     "--concurrency", "3", "--out", str(out)])
    assert code == 0
    assert engine.config == ArenaConfig(cpus=2, memory_mib=1024, bench_runs=9, max_concurrency=3)
    assert engine.client_factory is virtax.Client
    captured = capsys.readouterr()
    assert "WIN" in captured.out and "2.00x" in captured.out and "FAILED" in captured.out
    assert "[candidate_forked] candidate=fast\n" in captured.err
    saved = json.loads(out.read_text())
    assert [r["name"] for r in saved["results"]] == ["baseline", "fast", "bad"]
    assert engine.defer_teardown is True
    client.close.assert_called_once()


def test_variance_passes_options_prints_and_saves(client, monkeypatch, tmp_path, capsys):
    result = VarianceComparison("now", "10.1.2.3", "sort", 4, [900.0], [90.0], STATS, STATS,
                                0.0, 0.0, 10.0)
    run = MagicMock(return_value=result)
    module = ModuleType("virtax_arena.variance")
    module.run_variance_benchmark = run
    module.format_variance_markdown = lambda r: f"| {r.workload_name} |"
    monkeypatch.setitem(sys.modules, "virtax_arena.variance", module)
    out = tmp_path / "variance.json"
    assert cli.main(["variance", "--iterations", "4", "--fork-trials", "2", "--out", str(out)]) == 0
    run.assert_called_once_with(client, config=ArenaConfig(), iterations=4, fork_trials=2)
    assert "| sort |" in capsys.readouterr().out
    assert json.loads(out.read_text()) == result.to_dict()
    client.close.assert_called_once()


def test_cleanup_uses_namespace(client, engine, capsys):
    assert cli.main(["cleanup", "--namespace", "other"]) == 0
    assert engine.config.label_namespace == "other"
    assert "machines: 2, points: 1" in capsys.readouterr().out
    client.close.assert_called_once()


def test_demo_and_cleanup_v02_flags(client, engine, monkeypatch, tmp_path):
    cleanup_calls = []

    class RecordingArena:
        def __init__(self, client, config=None, on_event=None, *, client_factory=None, defer_teardown=True):
            engine.config = config
            engine.defer_teardown = defer_teardown
            self.on_event = on_event

        def run(self, seed_files, patches, setup_cmd=None):
            return ArenaReport("a2", "now", "10.1.2.3", "b1", engine.config.image, "p1",
                               0.0, 0.0, 1000.0, engine.config, [], point_cache_hit=True)

        def cleanup(self, purge_cache=False):
            cleanup_calls.append(purge_cache)
            return {"machines_removed": 0, "points_removed": 1, "disks_removed": 1}

    module = ModuleType("virtax_arena.engine")
    module.PatchArena = RecordingArena
    module.load_demo_suite = lambda: ({}, [])
    monkeypatch.setitem(sys.modules, "virtax_arena.engine", module)

    out = tmp_path / "demo.json"
    assert cli.main([
        "demo", "--image", "python:3.12-slim", "--bench-slots", "3",
        "--noise-floor", "3.5", "--no-point-cache", "--no-batch-bench", "--out", str(out),
    ]) == 0
    assert engine.config == ArenaConfig(
        image="python:3.12-slim", bench_slots=3, noise_floor_pct=3.5,
        use_point_cache=False, batch_bench=False,
    )
    assert cli.main(["cleanup", "--purge-cache"]) == 0
    assert cleanup_calls == [True]


def test_variance_v02_flags(client, monkeypatch, tmp_path):
    result = VarianceComparison("now", "10.1.2.3", "sort", 4, [900.0], [90.0], STATS, STATS,
                                0.0, 0.0, 10.0)
    run = MagicMock(return_value=result)
    module = ModuleType("virtax_arena.variance")
    module.run_variance_benchmark = run
    module.format_variance_markdown = lambda r: "ok"
    monkeypatch.setitem(sys.modules, "virtax_arena.variance", module)
    out = tmp_path / "v.json"
    assert cli.main([
        "variance", "--image", "python:3.12-slim", "--no-point-cache", "--no-batch-bench",
        "--iterations", "5", "--out", str(out),
    ]) == 0
    run.assert_called_once_with(
        client,
        config=ArenaConfig(image="python:3.12-slim", use_point_cache=False, batch_bench=False),
        iterations=5,
        fork_trials=3,
    )


def test_format_report_shows_cache_note():
    hit = ArenaReport("a1", "now", "10.1.2.3", "b1", "img", "p1", 0.0, 0.0, 15000.0,
                      ArenaConfig(), [], point_cache_hit=True)
    reused = ArenaReport("a2", "now", "10.1.2.3", "b1", "img", "p1", 2000.0, 4000.0, 25000.0,
                         ArenaConfig(), [], oci_disk_reused=True)
    assert "point cache hit" in cli.format_report(hit)
    assert "base disk reused" in cli.format_report(reused)


def test_serve_wires_app_and_uvicorn(monkeypatch, tmp_path):
    import uvicorn

    from virtax_arena import server

    create_app, run = MagicMock(), MagicMock()
    monkeypatch.setattr(server, "create_app", create_app)
    monkeypatch.setattr(uvicorn, "run", run)
    assert cli.main(["serve", "--host", "127.0.0.1", "--port", "9000",
                     "--results-dir", str(tmp_path), "--poll-sec", "0.5"]) == 0
    create_app.assert_called_once_with(results_dir=tmp_path, poll_interval_sec=0.5, host="127.0.0.1")
    assert run.call_args.args == (create_app.return_value,)
    assert run.call_args.kwargs["host"] == "127.0.0.1" and run.call_args.kwargs["port"] == 9000


def test_format_report_formats_inf_speedup_cleanly():
    report = ArenaReport(
        "a1",
        "now",
        "10.1.2.3",
        "b1",
        "img",
        "p1",
        900.0,
        50.0,
        4000.0,
        ArenaConfig(),
        [CandidateResult("instant", "m1", "pass", 5.0, 1.0, 2.0, 0, STATS, float("inf"), "win")],
    )
    rendered = cli.format_report(report)
    assert "infx" not in rendered
    assert "  inf" in rendered


def test_documented_defaults():
    parse = cli.build_parser().parse_args
    demo = parse(["demo"])
    assert (demo.cpus, demo.memory, demo.runs, demo.concurrency) == (1, 512, 5, 2)
    assert (demo.bench_slots, demo.noise_floor, demo.no_point_cache, demo.no_batch_bench) == (1, 1.5, False, False)
    assert demo.image == ArenaConfig().image
    assert str(demo.out) == "results/latest_arena.json"
    variance = parse(["variance"])
    assert (variance.iterations, variance.fork_trials) == (7, 3)
    assert (variance.image, variance.no_point_cache, variance.no_batch_bench) == (ArenaConfig().image, False, False)
    assert str(variance.out) == "results/latest_variance.json"
    serve = parse(["serve"])
    assert (serve.host, serve.port, serve.poll_sec) == ("127.0.0.1", 8740, 2.0)
    assert str(serve.results_dir) == "results"
    cleanup = parse(["cleanup"])
    assert cleanup.namespace == "virtax-perf-arena"
    assert cleanup.purge_cache is False
    canary = parse(["canary"])
    assert (canary.cpus, canary.memory, canary.iterations, canary.warmups, canary.noise_floor) == (1, 512, 15, 1, 1.5)
    assert (canary.no_point_cache, canary.no_premake_disks) == (False, False)
    assert str(canary.out) == "results/latest_canary.json"
    assert canary.md_out is None


def test_v03_flags_on_demo_variance_and_canary(client, engine, monkeypatch, tmp_path, capsys):
    demo_out = tmp_path / "demo.json"
    assert cli.main([
        "demo", "--memory-mib", "256", "--no-single-exec", "--no-premake-disks", "--interleave",
        "--out", str(demo_out),
    ]) == 0
    assert engine.config == ArenaConfig(
        memory_mib=256, single_exec=False, premake_disks=False, interleave_ab=True,
    )

    var_res = VarianceComparison("now", "10.1.2.3", "sort", 3, [900.0], [90.0], STATS, STATS, 0.0, 0.0, 10.0)
    run_var = MagicMock(return_value=var_res)
    can_res = CanaryResult(
        "now", "10.1.2.3", "cpu-mem-mix-v1", 5, 100.0, 105.0, STATS, STATS,
        0.0, 1.0, 1.0, 2.22, False, 1.5, 12.0, True, [],
    )
    run_can = MagicMock(return_value=can_res)
    module = ModuleType("virtax_arena.variance")
    module.run_variance_benchmark = run_var
    module.format_variance_markdown = lambda r: "var-md"
    module.run_aa_canary = run_can
    module.format_canary_markdown = lambda r: f"# Canary noisy={r.noisy}\n"
    monkeypatch.setitem(sys.modules, "virtax_arena.variance", module)

    var_out = tmp_path / "var.json"
    assert cli.main([
        "variance", "--memory-mib", "256", "--no-single-exec", "--no-premake-disks", "--out", str(var_out),
    ]) == 0
    run_var.assert_called_once_with(
        client,
        config=ArenaConfig(memory_mib=256, single_exec=False, premake_disks=False),
        iterations=7,
        fork_trials=3,
    )

    can_out = tmp_path / "canary.json"
    assert cli.main([
        "canary", "--memory-mib", "256", "--iterations", "5", "--warmups", "0",
        "--noise-floor", "2.0", "--no-point-cache", "--no-premake-disks", "--out", str(can_out),
    ]) == 0
    run_can.assert_called_once_with(
        client,
        config=ArenaConfig(
            memory_mib=256, warmup_runs=0, use_point_cache=False, premake_disks=False, noise_floor_pct=2.0,
        ),
        iterations=5,
        noise_floor_pct=2.0,
    )
    assert "# Canary noisy=False" in capsys.readouterr().out
    assert json.loads(can_out.read_text()) == can_res.to_dict()
    assert can_out.with_suffix(".md").read_text() == "# Canary noisy=False\n"


@pytest.mark.parametrize("argv", [[], ["demo", "--runs", "0"], ["demo", "--bench-slots", "0"],
                                  ["demo", "--noise-floor", "-0.1"], ["canary", "--iterations", "0"],
                                  ["canary", "--warmups", "-1"], ["gate", "--runs", "0"],
                                  ["gate", "--canary-samples", "-1"], ["serve", "--poll-sec", "0"]])
def test_bad_usage_exits_2(argv):
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2


def test_demo_no_defer_teardown_flag(client, engine, tmp_path):
    assert cli.main(["demo", "--no-defer-teardown", "--out", str(tmp_path / "arena.json")]) == 0
    assert engine.defer_teardown is False


def test_gate_demo_with_canary_and_markdown(client, engine, monkeypatch, tmp_path, capsys):
    can_res = CanaryResult(
        "now", "10.1.2.3", "cpu-mem-mix-v1", 3, 100.0, 105.0, STATS, STATS,
        0.2, 0.8, 0.9, 1.8, False, 2.0, 10.0, True, [],
    )
    run_can = MagicMock(return_value=can_res)
    var_mod = ModuleType("virtax_arena.variance")
    var_mod.run_aa_canary = run_can
    monkeypatch.setitem(sys.modules, "virtax_arena.variance", var_mod)

    out = tmp_path / "gate_run.json"
    md = tmp_path / "gate_run.md"
    code = cli.main([
        "gate", "--demo", "--runs", "4", "--canary-samples", "3",
        "--noise-floor-pct", "2.0", "--interleave", "--no-point-cache",
        "--no-defer-teardown", "--out", str(out), "--md", str(md),
    ])
    assert code == 0
    assert engine.defer_teardown is False
    assert engine.config.bench_runs == 4
    assert engine.config.noise_floor_pct == 2.0
    assert engine.config.interleave_ab is True
    assert engine.config.use_point_cache is False
    run_can.assert_called_once_with(client, config=engine.config, iterations=3, noise_floor_pct=2.0)

    stdout = capsys.readouterr().out
    assert "A/A Canary  CLEAN" in stdout
    assert "PASS_PROMOTE" in stdout
    assert "REJECT_TEST_FAIL" in stdout
    saved = json.loads(out.read_text())
    assert [d["verdict"] for d in saved["decisions"]] == ["PASS_PROMOTE", "REJECT_TEST_FAIL"]
    assert not (tmp_path / "latest_gate.json").exists()
    assert json.loads((tmp_path / "latest_canary.json").read_text()) == can_res.to_dict()
    assert "## Benchmark gate" in md.read_text() and "PASS_PROMOTE" in md.read_text()


def test_gate_patch_dir_bridge_discovers_patches_and_skips_junk(client, engine, tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "config").write_text("ignore me")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01")
    (repo / "app.py").write_text("x = 1\n")

    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "01_fast.patch").write_text("--- a/app.py\n+++ b/app.py\n")
    (patch_dir / "01_fast.diff").write_text("--- a/app.py\n+++ b/app.py\n")
    (patch_dir / "notes.txt").write_text("ignored")

    out = tmp_path / "latest_gate.json"
    code = cli.main([
        "gate", "--patch-dir", str(patch_dir), "--repo", str(repo),
        "--test-cmd", "python3 -m unittest", "--bench-cmd", "python3 bench.py",
        "--setup-cmd", "true", "--image", "python:3.12-slim", "--out", str(out),
    ])
    assert code == 0
    assert list(engine.seed_files.keys()) == ["app.py"]
    assert engine.setup_cmd == ["true"]
    assert engine.config.image == "python:3.12-slim"
    assert [p.name for p in engine.patches] == ["baseline", "01_fast", "01_fast_patch"]
    assert engine.patches[1].test_cmd == ["python3", "-m", "unittest"]
    assert engine.patches[1].bench_cmd == ["python3", "bench.py"]


def test_gate_spec_toml_and_overrides(client, engine, tmp_path):
    repo = tmp_path / "src_repo"
    repo.mkdir()
    (repo / "lib.py").write_text("def f(): return 1\n")
    (tmp_path / "opt.patch").write_text("--- a/lib.py\n+++ b/lib.py\n")
    spec_path = tmp_path / "arena.toml"
    spec_path.write_text(
        'repo = "src_repo"\n'
        'test_cmd = ["python3", "-m", "unittest"]\n'
        'bench_cmd = "python3 bench.py"\n'
        '\n'
        '[arena]\n'
        'image = "python:3.12-slim"\n'
        'bench_runs = 6\n'
        'noise_floor_pct = 2.5\n'
        '\n'
        '[[candidates]]\n'
        'name = "baseline"\n'
        '\n'
        '[[candidates]]\n'
        'name = "opt"\n'
        'patch_file = "opt.patch"\n',
        encoding="utf-8",
    )
    out = tmp_path / "gate.json"
    code = cli.main(["gate", "--spec", str(spec_path), "--runs", "3", "--out", str(out)])
    assert code == 0
    assert engine.config.image == "python:3.12-slim"
    assert engine.config.bench_runs == 3
    assert engine.config.noise_floor_pct == 2.5
    assert list(engine.seed_files.keys()) == ["lib.py"]
    assert [p.name for p in engine.patches] == ["baseline", "opt"]
    assert engine.patches[1].patch_diff == "--- a/lib.py\n+++ b/lib.py\n"


@pytest.mark.parametrize("argv", [
    ["gate"],
    ["gate", "--demo", "--patch-dir", "/tmp"],
    ["gate", "--patch-dir", "/tmp"],
])
def test_gate_invalid_mode_returns_nonzero(client, engine, argv, capsys):
    assert cli.main(argv) == 1
    assert "virtax-arena: ValueError:" in capsys.readouterr().err


def test_gate_writes_latest_gate_only_inside_results_dir(client, engine, tmp_path):
    results_dir = tmp_path / "results"
    out = results_dir / "custom_gate.json"
    code = cli.main(["gate", "--demo", "--out", str(out)])
    assert code == 0
    assert (results_dir / "latest_gate.json").exists()
    assert json.loads((results_dir / "latest_gate.json").read_text()) == json.loads(out.read_text())


def test_gate_fails_loudly_when_baseline_failed(client, engine, monkeypatch, tmp_path, capsys):
    def failing_run(self, seed, patches, setup_cmd=None):
        return ArenaReport(
            "a1", "now", "api", "b1", "img", "p1", 10.0, 20.0, 30.0, engine.config,
            [
                CandidateResult("baseline", "m1", "test_failed", 1.0, 1.0, 1.0, 1, None, error="boom", verdict="failed"),
                CandidateResult("fast", "m2", "pass", 1.0, 1.0, 1.0, 0, STATS, verdict="win"),
            ],
        )

    monkeypatch.setattr(sys.modules["virtax_arena.engine"].PatchArena, "run", failing_run)
    out = tmp_path / "gate.json"
    assert cli.main(["gate", "--demo", "--out", str(out)]) == 1
    assert "baseline candidate failed" in capsys.readouterr().err
    assert not out.exists()


def test_gate_fails_loudly_when_all_candidates_failed(client, engine, monkeypatch, tmp_path, capsys):
    def failing_run(self, seed, patches, setup_cmd=None):
        return ArenaReport(
            "a1", "now", "api", "b1", "img", "p1", 10.0, 20.0, 30.0, engine.config,
            [
                CandidateResult("cand_a", "m1", "test_failed", 1.0, 1.0, 1.0, 1, None, error="bad", verdict="failed"),
            ],
        )

    monkeypatch.setattr(sys.modules["virtax_arena.engine"].PatchArena, "run", failing_run)
    out = tmp_path / "gate.json"
    assert cli.main(["gate", "--demo", "--out", str(out)]) == 1
    assert "no passing candidate" in capsys.readouterr().err
    assert not out.exists()


def test_bench_virtax_cli_flags_and_outputs(client, monkeypatch, tmp_path, capsys):
    from virtax_arena.virtax_bench import ForkScalePoint, VirtaxBenchReport

    report = VirtaxBenchReport(
        created_at="2026-12-25T00:00:00+00:00",
        cluster_api="192.0.2.55",
        image="python:3.12-slim",
        cpus=2,
        memory_mib=256,
        point_id="p1",
        point_cache_hit=True,
        cold_boot_ms=0.0,
        point_capture_ms=0.0,
        guest_fork_ms=120.0,
        host={"clocksource": "tsc", "monotonic_checks": {}, "timer_jitter_us": {}, "syscall_getpid_ns": {}, "cow_page_touch_mbs": {}, "cpu_flags": {}, "vpmu_available": True},
        guest={"clocksource": "tsc", "monotonic_checks": {}, "timer_jitter_us": {}, "syscall_getpid_ns": {}, "cow_page_touch_mbs": {}, "cpu_flags": {}, "vpmu_available": False},
        overhead_ratios={"timer_jitter_ratio": 1.1, "syscall_ratio": 1.2, "cow_touch_ratio": 1.05},
        fork_scaling=[ForkScalePoint(1, 50.0, 1, [100.0], 100.0, 100.0, 100.0, 100.0, 10.0)],
        total_wall_ms=500.0,
    )
    run_bench = MagicMock(return_value=report)
    bench_mod = ModuleType("virtax_arena.virtax_bench")
    bench_mod.run_virtax_benchmark = run_bench
    bench_mod.format_virtax_bench_markdown = lambda r: "# Virtax Bench\n"
    monkeypatch.setitem(sys.modules, "virtax_arena.virtax_bench", bench_mod)

    out = tmp_path / "bench.json"
    md = tmp_path / "bench.md"
    code = cli.main([
        "bench-virtax", "--scales", "1,2,4", "--cpus", "2", "--memory-mib", "256",
        "--image", "python:3.12-slim", "--no-point-cache", "--out", str(out), "--md", str(md),
    ])
    assert code == 0
    _, kwargs = run_bench.call_args
    assert kwargs["scales"] == (1, 2, 4)
    assert kwargs["config"].cpus == 2
    assert kwargs["config"].memory_mib == 256
    assert kwargs["config"].image == "python:3.12-slim"
    assert kwargs["config"].use_point_cache is False
    assert json.loads(out.read_text()) == report.to_dict()
    assert md.read_text() == "# Virtax Bench\n"
    assert "# Virtax Bench" in capsys.readouterr().out


@pytest.mark.parametrize("bad_scales", ["", "0", "1,0", "1,two", "1,"])
def test_bench_virtax_rejects_bad_scales(bad_scales):
    with pytest.raises(SystemExit) as info:
        cli.main(["bench-virtax", "--scales", bad_scales])
    assert info.value.code == 2


def test_version_flag_matches_the_project(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--version"])
    assert stopped.value.code == 0
    pyproject = Path(cli.__file__).parents[2] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert capsys.readouterr().out.strip() == f"virtax-arena {project['version']}"


def test_usage_errors_do_not_load_the_sdk():
    code = (
        "import sys\n"
        "from virtax_arena import cli\n"
        "assert cli.main(['gate', '--spec', '/nonexistent.toml']) == 1\n"
        "assert 'virtax' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_package_exports_resolve():
    import virtax_arena

    assert all(getattr(virtax_arena, name) is not None for name in virtax_arena.__all__)
    with pytest.raises(AttributeError):
        virtax_arena.no_such_name


def test_repo_files_leave_out_ignored_files_and_links(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "outside.txt").write_text("secret")
    for name, text in {
        "app.py": "a",
        "new.py": "n",
        "build.log": "tmp",
        ".env": "KEY=1",
        "ca.pem": "PRIVATE",
        ".gitignore": "build.log\n.env\n",
    }.items():
        (repo / name).write_text(text)
    (repo / "link.txt").symlink_to(tmp_path / "outside.txt")
    # Even outside a git checkout, sensitive files (.env, *.pem) and symlinks stay out.
    assert set(cli._collect_repo_files(repo)) == {"app.py", "new.py", "build.log", ".gitignore"}

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
    assert set(cli._collect_repo_files(repo)) == {"app.py", "new.py", ".gitignore"}
