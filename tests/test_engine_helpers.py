from __future__ import annotations

import os
import re
import subprocess
import time
from types import SimpleNamespace
from typing import Any

from test_engine import FakeClient, FakeDisk, FakePoint, golden, make_arena, spec
from virtax_arena import engine
from virtax_arena.engine import (
    APPLY_MARKER_FAIL,
    APPLY_MARKER_OK,
    BATCH_ITER_SENTINEL,
    BENCH_MARKER_FAIL,
    DRIVER_SCRIPT_PATH,
    LABEL_MANAGED,
    LABEL_MANAGED_VAL,
    LABEL_NAMESPACE,
    LABEL_POINT_KEY,
    LABEL_ROLE,
    ROLE_BASE_DISK,
    ROLE_DISK,
    STAGE_MS_MARKER,
    TEST_MARKER_FAIL,
    TEST_MARKER_OK,
    build_batched_bench_cmd,
    build_single_exec_cmd,
    compute_point_key,
    parse_batched_bench_ms,
    parse_driver_output,
)
from virtax_arena.models import ArenaConfig


def batched_parts(argv: list[str]) -> tuple[list[str], int] | None:
    if len(argv) < 5 or argv[:2] != ["sh", "-c"] or argv[3] != "_":
        return None
    match = re.search(r'while \[ "\$_vx_iter" -lt (\d+) \]', argv[2])
    if match is None or BATCH_ITER_SENTINEL not in argv[2]:
        return None
    return argv[4:], int(match.group(1))


def test_batched_cmd_uses_private_iteration_variable_and_sentinel() -> None:
    cmd = build_batched_bench_cmd(["run-bench"], 3)
    loop = cmd[2]
    assert loop.startswith('_vx_iter=0; while [ "$_vx_iter" -lt 3 ]')
    assert '"$i"' not in loop
    assert BATCH_ITER_SENTINEL in loop
    assert "printf" in loop


def test_batched_cmd_runs_past_guest_i_environment_variable() -> None:
    inner = "test \"$i\" = guest-value && printf 'BENCH_MS=1\\n'"
    cmd = build_batched_bench_cmd(["sh", "-c", inner], 2)
    done = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "i": "guest-value"},
    )
    assert done.returncode == 0
    assert parse_batched_bench_ms(done.stdout, 2) == [1.0, 1.0]


def test_parse_batched_bench_ms_takes_last_valid_value_per_iteration() -> None:
    stdout = (
        f"BENCH_MS=5.0\nBENCH_MS=1.0\n{BATCH_ITER_SENTINEL}\n"
        f"noise\nBENCH_MS=2.0\nBENCH_MS=3.0\n{BATCH_ITER_SENTINEL}\n"
    )
    assert parse_batched_bench_ms(stdout, 2) == [1.0, 3.0]
    assert parse_batched_bench_ms(stdout, 1) == [1.0]
    assert parse_batched_bench_ms(stdout, 5) == [1.0, 3.0]


def test_parse_batched_bench_ms_ignores_missing_markers_and_caps_runs() -> None:
    stdout = (
        f"BENCH_MS=4.0\n{BATCH_ITER_SENTINEL}\n"
        f"no marker\n{BATCH_ITER_SENTINEL}\n"
        f"BENCH_MS=8.0\n{BATCH_ITER_SENTINEL}\n"
    )
    assert parse_batched_bench_ms(stdout, 3) == [4.0, 8.0]
    assert parse_batched_bench_ms(f"BENCH_MS=9.0\n{BATCH_ITER_SENTINEL}\n", 0) == []


def test_point_key_includes_warm_bench_cmd() -> None:
    base = compute_point_key(
        image="img",
        seed_files={"a.py": "1"},
        cluster_build="build-1",
    )
    empty = compute_point_key(
        image="img",
        seed_files={"a.py": "1"},
        cluster_build="build-1",
        warm_bench_cmd=[],
    )
    warm_a = compute_point_key(
        image="img",
        seed_files={"a.py": "1"},
        cluster_build="build-1",
        warm_bench_cmd=["warm-a"],
    )
    warm_b = compute_point_key(
        image="img",
        seed_files={"a.py": "1"},
        cluster_build="build-1",
        warm_bench_cmd=["warm-b"],
    )
    assert empty == base
    assert warm_a != base
    assert warm_a != warm_b


def test_prepare_golden_uses_warm_bench_cmd_in_cached_point_key() -> None:
    client = FakeClient()
    arena = make_arena(client, use_point_cache=True)
    _, point_id, _, _ = arena.prepare_golden(
        {"a.py": "1"},
        warm_bench_cmd=["warm-a"],
        cluster_build="build-1",
    )
    expected = compute_point_key(
        image=ArenaConfig().image,
        seed_files={"a.py": "1"},
        setup_cmd=None,
        cpus=1,
        memory_mib=512,
        warmup_recipe_version=engine.WARMUP_RECIPE_VERSION,
        cluster_build="build-1",
        warm_bench_cmd=["warm-a"],
    )
    assert client.points[point_id].labels[LABEL_POINT_KEY] == expected


def test_oci_disk_copy_is_labelled_and_reclaimed_by_cleanup() -> None:
    client = FakeClient()
    arena = make_arena(client)
    golden(client, arena)
    args, kwargs = client.calls_named("disk.copy")[0]
    assert args
    labels = kwargs["labels"]
    assert labels[LABEL_ROLE] == ROLE_DISK
    assert labels[LABEL_MANAGED] == LABEL_MANAGED_VAL
    assert labels[LABEL_NAMESPACE] == "virtax-perf-arena"

    ns = {LABEL_NAMESPACE: "virtax-perf-arena"}
    bases = set(client.disks)
    assert bases and all(client.disks[disk_id].labels[LABEL_ROLE] == ROLE_BASE_DISK for disk_id in bases)
    client.disks["d-orphan"] = FakeDisk(
        "d-orphan",
        labels={**ns, LABEL_ROLE: ROLE_DISK, LABEL_MANAGED: LABEL_MANAGED_VAL},
    )
    result = arena.cleanup()
    assert result == {"machines_removed": 0, "points_removed": 0}
    assert set(client.disks) == bases


def test_oci_disk_copy_falls_back_when_labels_are_not_accepted() -> None:
    client = FakeClient()
    real_copy = client.disk.copy
    seen: list[tuple[str, bool]] = []

    def copy_without_labels(disk: Any, *, wait: bool) -> Any:
        seen.append((str(disk), wait))
        return real_copy(disk, wait=wait)

    client.disk.copy = copy_without_labels
    arena = make_arena(client)
    golden(client, arena)
    assert seen and seen[0][1] is True
    assert client.machines == {}


def test_batched_partial_markers_use_only_valid_samples_without_wall_repetition() -> None:
    def handler(machine: Any, argv: list[str]) -> Any:
        if batched_parts(argv) is not None:
            return (
                0,
                f"BENCH_MS=10.0\n{BATCH_ITER_SENTINEL}\n"
                f"noise\nBENCH_MS=12.0\n{BATCH_ITER_SENTINEL}\n",
                "",
            )
        return 0

    client = FakeClient(handler)
    arena = make_arena(client, warmup_runs=0, bench_runs=3, batch_bench=True, single_exec=False)
    result = arena.evaluate_candidate(golden(client, arena), spec("partial"))
    assert result.status == "pass"
    assert result.bench_stats is not None
    assert result.bench_stats.samples_ms == [10.0, 12.0]
    assert result.exec_overhead_ms == 0.0


def test_batched_empty_markers_fall_back_to_one_wall_sample() -> None:
    def handler(machine: Any, argv: list[str]) -> Any:
        if batched_parts(argv) is not None:
            time.sleep(0.03)
            return 0, f"noise\n{BATCH_ITER_SENTINEL}\n", ""
        return 0

    client = FakeClient(handler)
    arena = make_arena(client, warmup_runs=1, bench_runs=2, batch_bench=True, single_exec=False)
    result = arena.evaluate_candidate(golden(client, arena), spec("empty"))
    assert result.status == "pass"
    assert result.bench_stats is not None
    assert len(result.bench_stats.samples_ms) == 1
    assert result.bench_stats.samples_ms[0] > 0.0
    assert result.exec_overhead_ms == 0.0


def test_cleanup_removes_failed_cached_points_but_preserves_healthy_cache() -> None:
    client = FakeClient()
    ns = {LABEL_NAMESPACE: "virtax-perf-arena", LABEL_POINT_KEY: "abcd"}
    client.points["pt-cached"] = FakePoint("pt-cached", "m0", "cached", dict(ns), {}, set())
    client.points["pt-failed"] = FakePoint(
        "pt-failed",
        "m0",
        "failed",
        dict(ns),
        {},
        set(),
        failed="capture failed",
    )
    arena = make_arena(client, use_point_cache=True)
    result = arena.cleanup()
    assert result["points_removed"] == 1
    assert set(client.points) == {"pt-cached"}


def test_cluster_build_normalizes_none_and_whitespace_to_unknown() -> None:
    client = FakeClient()
    arena = make_arena(client)
    for raw in (None, "", "   "):
        client.cluster.version = lambda raw=raw: SimpleNamespace(build=raw)
        assert arena._cluster_build() == "unknown"
    client.cluster.version = lambda: SimpleNamespace(build="  build-9  ")
    assert arena._cluster_build() == "build-9"


def test_prepare_golden_treats_blank_cluster_build_as_unknown() -> None:
    client = FakeClient()
    arena = make_arena(client, use_point_cache=True)
    _, point_id, _, _ = arena.prepare_golden({"a.py": "1"}, cluster_build="   ")
    labels = client.points[point_id].labels
    assert LABEL_POINT_KEY not in labels
    assert labels[LABEL_NAMESPACE] == "virtax-perf-arena"
    assert labels[LABEL_ROLE] == "point"


def test_build_single_exec_cmd_quotes_arguments_safely() -> None:
    cmd = build_single_exec_cmd(
        patch_file=".arena_patch.diff",
        setup_cmd=["sh", "-c", "echo hi world"],
        test_cmd=["python3", "-m", "unittest"],
        bench_cmd=["python3", "bench.py", "a b"],
        total_bench_runs=4,
    )
    assert cmd[:4] == ["sh", DRIVER_SCRIPT_PATH, ".arena_patch.diff", "4"]
    assert "'echo hi world'" in cmd[4]
    assert cmd[5] == "python3 -m unittest"
    assert cmd[6] == "python3 bench.py 'a b'"

    no_bench = build_single_exec_cmd(test_cmd=["pytest"], bench_cmd=[], total_bench_runs=5)
    assert no_bench == ["sh", DRIVER_SCRIPT_PATH, "", "0", "", "pytest", ""]


def test_parse_driver_output_splits_sections_and_ignores_test_bench_ms() -> None:
    stdout = (
        f"patched app.py\n{APPLY_MARKER_OK}\n"
        f"BENCH_MS=999.0\n{TEST_MARKER_OK} 0\n"
        f"RESULT_CHECKSUM=deadbeef\nBENCH_MS=12.5\n{BATCH_ITER_SENTINEL}\n"
        f"BENCH_MS=11.0\n{BATCH_ITER_SENTINEL}\n"
        f"{STAGE_MS_MARKER} apply=15 test=42 bench=24\n"
    )
    parsed = parse_driver_output(stdout)
    assert parsed.has_markers is True
    assert parsed.apply_ok is True
    assert parsed.test_seen is True and parsed.test_ok is True and parsed.test_exit_code == 0
    assert parsed.has_stage_ms is True
    assert (parsed.stage_apply_ms, parsed.stage_test_ms, parsed.stage_bench_ms) == (15.0, 42.0, 24.0)
    assert parsed.apply_output == "patched app.py"
    assert parsed.test_output == "BENCH_MS=999.0"
    assert parse_batched_bench_ms(parsed.bench_output, 2) == [12.5, 11.0]
    assert "RESULT_CHECKSUM=deadbeef" in parsed.bench_output


def test_parse_driver_output_failures() -> None:
    apply_fail = parse_driver_output(
        f"Hunk #1 FAILED\n{APPLY_MARKER_FAIL} setup:2\n{STAGE_MS_MARKER} apply=8 test=0 bench=0\n"
    )
    assert apply_fail.apply_ok is False and apply_fail.apply_fail_reason == "setup:2"
    assert apply_fail.apply_output == "Hunk #1 FAILED" and apply_fail.stage_apply_ms == 8.0

    test_fail = parse_driver_output(
        f"\n{APPLY_MARKER_OK}\nAssertionError\n{TEST_MARKER_FAIL} 3\n{STAGE_MS_MARKER} apply=1 test=19 bench=0\n"
    )
    assert test_fail.apply_ok is True and test_fail.test_seen is True and test_fail.test_ok is False
    assert test_fail.test_exit_code == 3 and test_fail.test_output == "AssertionError"

    bench_fail = parse_driver_output(
        f"\n{APPLY_MARKER_OK}\n\n{TEST_MARKER_OK} 0\npartial\n{BENCH_MARKER_FAIL} 2 9\n"
        f"{STAGE_MS_MARKER} apply=1 test=2 bench=5\n"
    )
    assert bench_fail.bench_fail_iter == 2 and bench_fail.bench_fail_code == 9
    assert bench_fail.bench_output == "partial"

    plain = parse_driver_output("no markers here")
    assert plain.has_markers is False and plain.bench_output == "no markers here"
