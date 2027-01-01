"""Bare-metal vs Virtax microVM variance benchmark, and cold-boot vs CoW-fork latency."""
from __future__ import annotations

import datetime as _dt
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import virtax

from .engine import BENCH_ENV, PatchArena, build_batched_bench_cmd, parse_batched_bench_ms, parse_bench_ms
from .models import ArenaConfig, CanaryResult, TimingStats, VarianceComparison
from .stats import compute_timing_stats, recommended_noise_floor_pct

def _now_ms() -> float:
    return time.perf_counter() * 1000.0


CANARY_CV_LIMIT_PCT = 2.5

__all__ = [
    "CANARY_CV_LIMIT_PCT",
    "WORKLOAD_NAME",
    "WORKLOAD_SOURCE",
    "format_canary_markdown",
    "format_variance_markdown",
    "run_aa_canary",
    "run_variance_benchmark",
]

WORKLOAD_NAME = "cpu-mem-mix-v1"
WORKLOAD_FILE = "variance_workload.py"
WORKLOAD_SCALE = 120_000
"""Elements the workload sorts and hashes; the same number is used on both sides."""

# Deterministic CPU + memory workload, standard library only so that it runs
# unchanged on the host and in a stock Python image. It times itself, so the
# cost of starting the interpreter and of the exec round trip is not measured.
WORKLOAD_SOURCE = '''\
"""Deterministic CPU + memory workload: integer mixing, sorting, hashing and a sieve."""
import sys
import time
import zlib


def workload(scale):
    # CPU: a 64-bit generator filling a list (allocation heavy).
    state = 0x9E3779B97F4A7C15
    values = [0] * scale
    for index in range(scale):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        values[index] = state >> 24

    # Memory: sort a copy, then build and probe a hash table.
    ordered = sorted(values)
    table = {}
    for index, value in enumerate(values):
        table[value & 0xFFFFF] = index
    hits = 0
    for value in ordered[::3]:
        if (value >> 3) & 0xFFFFF in table:
            hits += 1

    # CPU: sieve of Eratosthenes over a bytearray.
    limit = scale * 4
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b"\\x00\\x00"
    factor = 2
    while factor * factor <= limit:
        if sieve[factor]:
            sieve[factor * factor::factor] = bytes(len(range(factor * factor, limit + 1, factor)))
        factor += 1
    primes = sum(sieve)

    # Memory: checksum a large contiguous buffer.
    blob = b"".join(value.to_bytes(8, "little") for value in ordered[: scale // 2])
    return zlib.crc32(blob) ^ hits ^ primes ^ len(table)


def main(argv):
    scale = int(argv[1]) if len(argv) > 1 else 120000
    started = time.perf_counter()
    digest = workload(scale)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print("DIGEST=%08x" % digest)
    print("BENCH_MS=%.3f" % elapsed_ms)


if __name__ == "__main__":
    main(sys.argv)
'''


def _host_sample(script: Path, timeout_sec: float) -> float:
    """One run of the workload on this host, in a fresh interpreter, in milliseconds."""
    done = subprocess.run(
        [sys.executable, str(script), str(WORKLOAD_SCALE)],
        capture_output=True,
        text=True,
        env={**os.environ, **BENCH_ENV},
        timeout=timeout_sec,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"host workload exited with code {done.returncode}: {done.stderr.strip()[-500:]}")
    sample = parse_bench_ms(done.stdout)
    if sample is None:
        raise RuntimeError("host workload did not report BENCH_MS")
    return sample


def _run_host(iterations: int, warmups: int, timeout_sec: float) -> list[float]:
    """Warmups, then ``iterations`` measured runs of the workload directly on the host."""
    with tempfile.TemporaryDirectory(prefix="virtax-arena-variance-") as folder:
        script = Path(folder) / WORKLOAD_FILE
        script.write_text(WORKLOAD_SOURCE, encoding="utf-8")
        for _ in range(warmups):
            _host_sample(script, timeout_sec)
        return [_host_sample(script, timeout_sec) for _ in range(iterations)]


_PROBE_SEP = "---CLOCKSOURCE---"
_PROBE_CMD = [
    "sh",
    "-c",
    "cat /proc/cmdline 2>/dev/null || true; printf '\\n---CLOCKSOURCE---\\n'; "
    "cat /sys/devices/system/clocksource/clocksource0/current_clocksource 2>/dev/null || true",
]


def _probe_guest_kernel(arena: PatchArena, client: virtax.Client, machine_id: str) -> tuple[str, str]:
    """Best-effort capture of guest kernel cmdline and active clocksource."""
    try:
        ran = arena._exec(client, machine_id, _PROBE_CMD)
    except Exception:
        return "", ""
    if not ran.ok or _PROBE_SEP not in ran.stdout:
        return "", ""
    cmdline, clocksource = ran.stdout.split(_PROBE_SEP, 1)
    return cmdline.strip(), clocksource.strip()


def _run_guest(
    arena: PatchArena,
    client: virtax.Client,
    machine_id: str,
    iterations: int,
    warmups: int,
    *,
    batch_bench: bool = True,
) -> tuple[list[float], float]:
    """Warmups, then ``iterations`` measured runs inside a machine, plus exec overhead (ms)."""
    command = ["python3", WORKLOAD_FILE, str(WORKLOAD_SCALE)]
    total = warmups + iterations
    if batch_bench:
        batched = build_batched_bench_cmd(command, total)
        ran = arena._exec(client, machine_id, batched, env=BENCH_ENV, timeout_multiplier=float(total))
        if not ran.ok:
            raise RuntimeError(f"guest workload {ran.describe()}: {(ran.stderr or ran.stdout).strip()[-500:]}")
        batch = parse_batched_bench_ms(ran.stdout, total)
        if len(batch) < total:
            raise RuntimeError("guest workload did not report BENCH_MS")
        return batch[warmups:], max(0.0, ran.wall_ms - sum(batch))

    samples: list[float] = []
    overhead_ms = 0.0
    for index in range(total):
        ran = arena._exec(client, machine_id, command, env=BENCH_ENV)
        if not ran.ok:
            raise RuntimeError(f"guest workload {ran.describe()}: {(ran.stderr or ran.stdout).strip()[-500:]}")
        sample = parse_bench_ms(ran.stdout)
        if sample is None:
            raise RuntimeError("guest workload did not report BENCH_MS")
        overhead_ms += max(0.0, ran.wall_ms - sample)
        if index >= warmups:
            samples.append(sample)
    return samples, overhead_ms


def _guest_sample_once(
    arena: PatchArena,
    client: virtax.Client,
    machine_id: str,
    command: list[str],
) -> tuple[float, float]:
    """Run one workload sample inside a machine; returns ``(bench_ms, exec_overhead_ms)``."""
    ran = arena._exec(client, machine_id, command, env=BENCH_ENV)
    if not ran.ok:
        raise RuntimeError(f"guest workload {ran.describe()}: {(ran.stderr or ran.stdout).strip()[-500:]}")
    sample = parse_bench_ms(ran.stdout)
    if sample is None:
        raise RuntimeError("guest workload did not report BENCH_MS")
    return sample, max(0.0, ran.wall_ms - sample)


def _fork_with_optional_disk(
    arena: PatchArena,
    client: virtax.Client,
    point_id: str,
    name_suffix: str,
    premade_disk: str | None,
) -> tuple[Any, float]:
    started = _now_ms()
    fork_spec = virtax.FromPoint(point=point_id, disk=premade_disk) if premade_disk is not None else client.image.point(point_id)
    machine = arena._create(
        client,
        fork_spec,
        arena._name(name_suffix),
        labels=arena._labels("fork", arena_candidate=name_suffix),
    )
    return machine, _now_ms() - started


def run_variance_benchmark(
    client: virtax.Client,
    config: ArenaConfig | None = None,
    iterations: int = 7,
    fork_trials: int = 3,
) -> VarianceComparison:
    """Measures run-to-run variance on bare metal and in a CoW-forked microVM, and fork latency.

    The same self-timing workload runs ``iterations`` times in fresh interpreters
    on this host and ``iterations`` times inside a microVM forked from a Point
    (``config.warmup_runs`` unmeasured runs come first on each side). The cold
    boot of an OCI machine is timed once, and ``fork_trials`` forks of the Point
    are timed from the request until the fork runs. Temporary machines are always
    removed before returning; cached Points follow ``config.use_point_cache``.
    """
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations!r}")
    if fork_trials < 1:
        raise ValueError(f"fork_trials must be at least 1, got {fork_trials!r}")
    # Everything made here is temporary, so a kept golden machine would be a leak.
    cfg = replace(config if config is not None else ArenaConfig(), keep_golden=False)
    warmups = max(int(cfg.warmup_runs), 0)
    arena = PatchArena(client, cfg)
    created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    bare_samples = _run_host(iterations, warmups, cfg.exec_timeout_sec)

    cow_fork_ms: list[float] = []
    guest_samples: list[float] = []
    exec_overhead_ms = 0.0
    guest_cmdline = ""
    guest_clocksource = ""
    point_cache_hit = False
    try:
        _golden_id, point_id, cold_boot_ms, _capture_ms = arena.prepare_golden(
            {WORKLOAD_FILE: WORKLOAD_SOURCE},
            warm_bench_cmd=["python3", WORKLOAD_FILE, str(WORKLOAD_SCALE)],
        )
        point_cache_hit = bool(getattr(arena, "_last_point_cache_hit", False)) or cold_boot_ms <= 0.0
        premade_disks = arena._premake_fork_disks(client, point_id, fork_trials)
        try:
            for trial in range(fork_trials):
                disk = premade_disks.pop(0) if premade_disks else None
                machine, elapsed = _fork_with_optional_disk(arena, client, point_id, f"variance-{trial}", disk)
                cow_fork_ms.append(elapsed)
                machine_id = str(machine.id)
                try:
                    # The workload and kernel probe run in the first fork; the others only time the fork.
                    if trial == 0:
                        guest_cmdline, guest_clocksource = _probe_guest_kernel(arena, client, machine_id)
                        guest_samples, exec_overhead_ms = _run_guest(
                            arena,
                            client,
                            machine_id,
                            iterations,
                            warmups,
                            batch_bench=cfg.batch_bench,
                        )
                finally:
                    arena._destroy_machine(client, machine_id)
        finally:
            for leftover in premade_disks:
                arena._remove_disk(client, leftover)
    finally:
        arena._teardown()

    bare = compute_timing_stats(bare_samples)
    guest = compute_timing_stats(guest_samples)
    fork_median = statistics.median(cow_fork_ms)
    cold_samples = [] if point_cache_hit else [cold_boot_ms]
    fork_speedup = (
        cold_boot_ms / fork_median
        if not point_cache_hit and cold_boot_ms > 0.0 and fork_median > 0.0
        else None
    )
    return VarianceComparison(
        created_at=created_at,
        cluster_api=arena._cluster_api(),
        workload_name=WORKLOAD_NAME,
        iterations=iterations,
        cold_boot_ms=cold_samples,
        cow_fork_ms=cow_fork_ms,
        bare_metal_stats=bare,
        virtax_vm_stats=guest,
        overhead_pct=(guest.median_ms / bare.median_ms - 1.0) * 100.0 if bare.median_ms > 0.0 else 0.0,
        cv_delta_pct=guest.cv_pct - bare.cv_pct,
        fork_speedup_vs_cold=fork_speedup,
        exec_overhead_ms=exec_overhead_ms,
        guest_cmdline=guest_cmdline,
        guest_clocksource=guest_clocksource,
    )


def run_aa_canary(
    client: virtax.Client,
    config: ArenaConfig | None = None,
    iterations: int = 15,
    *,
    noise_floor_pct: float | None = None,
) -> CanaryResult:
    """Run an interleaved A/A noise canary across two identical baseline forks from one Point.

    Both forks are measured strictly inside ``bench_slots=1`` alternating ``A B A B...``.
    Marks ``noisy=True`` when ``abs(delta_pct) > noise_floor_pct`` or ``max(cv_a, cv_b) > 2.5``.
    """
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations!r}")
    base_cfg = config if config is not None else ArenaConfig()
    threshold = float(base_cfg.noise_floor_pct if noise_floor_pct is None else noise_floor_pct)
    if not (math.isfinite(threshold) and threshold >= 0.0):
        raise ValueError(f"noise_floor_pct must be finite and non-negative, got {threshold!r}")
    cfg = replace(base_cfg, keep_golden=False, bench_slots=1, noise_floor_pct=threshold)
    warmups = max(int(cfg.warmup_runs), 0)
    arena = PatchArena(client, cfg)
    created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    command = ["python3", WORKLOAD_FILE, str(WORKLOAD_SCALE)]

    samples_a: list[float] = []
    samples_b: list[float] = []
    exec_overhead_ms = 0.0
    fork_a_ms = 0.0
    fork_b_ms = 0.0
    point_cache_hit = False
    machine_a_id: str | None = None
    machine_b_id: str | None = None
    premade_disks: list[str] = []

    try:
        _golden_id, point_id, cold_boot_ms, _capture_ms = arena.prepare_golden(
            {WORKLOAD_FILE: WORKLOAD_SOURCE},
            warm_bench_cmd=command,
        )
        point_cache_hit = bool(getattr(arena, "_last_point_cache_hit", False)) or cold_boot_ms <= 0.0
        premade_disks = arena._premake_fork_disks(client, point_id, 2)
        disk_a = premade_disks.pop(0) if premade_disks else None
        machine_a, fork_a_ms = _fork_with_optional_disk(arena, client, point_id, "canary-a", disk_a)
        machine_a_id = str(machine_a.id)
        disk_b = premade_disks.pop(0) if premade_disks else None
        machine_b, fork_b_ms = _fork_with_optional_disk(arena, client, point_id, "canary-b", disk_b)
        machine_b_id = str(machine_b.id)

        with arena._bench_semaphore:
            for _ in range(warmups):
                _, oh_a = _guest_sample_once(arena, client, machine_a_id, command)
                _, oh_b = _guest_sample_once(arena, client, machine_b_id, command)
                exec_overhead_ms += oh_a + oh_b
            for round_idx in range(iterations):
                if round_idx % 2 == 0:
                    val_a, oh_a = _guest_sample_once(arena, client, machine_a_id, command)
                    val_b, oh_b = _guest_sample_once(arena, client, machine_b_id, command)
                else:
                    val_b, oh_b = _guest_sample_once(arena, client, machine_b_id, command)
                    val_a, oh_a = _guest_sample_once(arena, client, machine_a_id, command)
                samples_a.append(val_a)
                samples_b.append(val_b)
                exec_overhead_ms += oh_a + oh_b
    finally:
        for leftover in premade_disks:
            arena._remove_disk(client, leftover)
        if machine_a_id is not None:
            arena._destroy_machine(client, machine_a_id)
        if machine_b_id is not None:
            arena._destroy_machine(client, machine_b_id)
        arena._teardown()

    stats_a = compute_timing_stats(samples_a)
    stats_b = compute_timing_stats(samples_b)
    if stats_a.median_ms > 0.0:
        delta_pct = (stats_b.median_ms / stats_a.median_ms - 1.0) * 100.0
    elif stats_b.median_ms > 0.0:
        delta_pct = math.inf
    else:
        delta_pct = 0.0
    cv_a = stats_a.cv_pct
    cv_b = stats_b.cv_pct
    rec_floor = recommended_noise_floor_pct(cv_a, cv_b, iterations)
    warnings: list[str] = []
    if abs(delta_pct) > threshold:
        warnings.append(f"A/A median delta {delta_pct:+.2f}% exceeds noise floor {threshold:.2f}%")
    if max(cv_a, cv_b) > CANARY_CV_LIMIT_PCT:
        warnings.append(f"max CV {max(cv_a, cv_b):.2f}% exceeds {CANARY_CV_LIMIT_PCT:.2f}% limit")
    noisy = bool(warnings)
    return CanaryResult(
        created_at=created_at,
        cluster_api=arena._cluster_api(),
        workload_name=WORKLOAD_NAME,
        iterations=iterations,
        fork_a_ms=fork_a_ms,
        fork_b_ms=fork_b_ms,
        stats_a=stats_a,
        stats_b=stats_b,
        delta_pct=delta_pct,
        cv_a=cv_a,
        cv_b=cv_b,
        recommended_noise_floor_pct=rec_floor,
        noisy=noisy,
        noise_floor_pct=threshold,
        exec_overhead_ms=exec_overhead_ms,
        point_cache_hit=point_cache_hit,
        warnings=warnings,
    )


def _stats_row(label: str, stats: TimingStats) -> str:
    return (
        f"| {label} | {len(stats.samples_ms)} | {stats.median_ms:.2f} | {stats.mean_ms:.2f} | {stats.stdev_ms:.2f} "
        f"| {stats.min_ms:.2f} | {stats.max_ms:.2f} | {stats.p95_ms:.2f} | {stats.iqr_ms:.2f} | {stats.cv_pct:.2f} |"
    )


def _series(values: list[float]) -> str:
    return ", ".join(f"{value:.1f}" for value in values) if values else "n/a"


def format_variance_markdown(result: VarianceComparison) -> str:
    """A Markdown report of a variance comparison."""
    cold_median = statistics.median(result.cold_boot_ms) if result.cold_boot_ms else 0.0
    fork_median = statistics.median(result.cow_fork_ms) if result.cow_fork_ms else 0.0
    direction = "slower" if result.overhead_pct >= 0.0 else "faster"
    steadier = "noisier" if result.cv_delta_pct > 0.0 else "steadier"
    lines = [
        "# Virtax microVM vs bare-metal variance",
        "",
        f"- Created: {result.created_at}",
        f"- Cluster API: {result.cluster_api or 'n/a'}",
        f"- Workload: `{result.workload_name}`, {result.iterations} measured runs per side",
    ]
    if result.guest_clocksource:
        lines.append(f"- Guest clocksource: `{result.guest_clocksource}`")
    if result.guest_cmdline:
        lines.append(f"- Guest cmdline: `{result.guest_cmdline}`")
    if result.exec_overhead_ms > 0.0:
        lines.append(f"- Guest bench exec overhead: {result.exec_overhead_ms:.1f} ms")
    if result.fork_speedup_vs_cold is None:
        speedup_line = "- A CoW fork speedup vs cold boot: n/a (point cache hit)"
    else:
        speedup_line = (
            f"- A CoW fork starts **{result.fork_speedup_vs_cold:.2f}x** as fast as a cold boot"
        )
    lines += [
        "",
        "## Workload timing (ms)",
        "",
        "| Environment | Runs | Median | Mean | Stdev | Min | Max | p95 | IQR | CV % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _stats_row("Bare metal", result.bare_metal_stats),
        _stats_row("Virtax microVM (CoW fork)", result.virtax_vm_stats),
        "",
        f"- Median overhead in the microVM: **{result.overhead_pct:+.2f}%** ({direction} than bare metal)",
        f"- CV delta (microVM - bare metal): **{result.cv_delta_pct:+.2f} points** ({steadier} in the microVM)",
        "",
        "## Start latency (ms)",
        "",
        "| Start | Trials | Median | Samples |",
        "|---|---:|---:|---|",
        f"| Cold OCI boot | {len(result.cold_boot_ms)} | {cold_median:.1f} | {_series(result.cold_boot_ms)} |",
        f"| Warm CoW Point fork | {len(result.cow_fork_ms)} | {fork_median:.1f} | {_series(result.cow_fork_ms)} |",
        "",
        speedup_line,
        "",
        "The host and the microVM may run different Python builds and CPUs: the overhead compares the two",
        "environments as they are, and the CV columns compare how steady each one is with itself.",
        "",
    ]
    return "\n".join(lines)


def format_canary_markdown(result: CanaryResult) -> str:
    """A Markdown summary of an interleaved A/A noise canary."""
    status = "NOISY" if result.noisy else "CLEAN"
    lines = [
        f"# Virtax A/A noise canary ({status})",
        "",
        f"- Created: {result.created_at}",
        f"- Cluster API: {result.cluster_api or 'n/a'}",
        f"- Workload: `{result.workload_name}`, {result.iterations} interleaved A/A pairs",
        f"- Point cache hit: {'yes' if result.point_cache_hit else 'no'}",
        f"- Fork latency: A={result.fork_a_ms:.1f} ms, B={result.fork_b_ms:.1f} ms",
        f"- Exec overhead: {result.exec_overhead_ms:.1f} ms",
        "",
        "| Fork | Runs | Median | Mean | Stdev | Min | Max | p95 | IQR | CV % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _stats_row("Baseline A", result.stats_a),
        _stats_row("Baseline B", result.stats_b),
        "",
        f"- A/A median delta (B vs A): **{result.delta_pct:+.2f}%** (noise floor {result.noise_floor_pct:.2f}%)",
        f"- CV: A={result.cv_a:.2f}%, B={result.cv_b:.2f}% (limit {CANARY_CV_LIMIT_PCT:.2f}%)",
        f"- Recommended noise floor (95% conf, 80% power): **{result.recommended_noise_floor_pct:.2f}%**",
    ]
    if result.warnings:
        lines.append("")
        lines.append("## Warnings")
        lines.append("")
        for warning in result.warnings:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)
