"""Virtax virtualization timing, determinism, and concurrent fork scaling benchmark."""
from __future__ import annotations

import datetime as _dt
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import virtax

from .engine import ArenaError, BENCH_ENV, PatchArena, _ref_id
from .models import ArenaConfig
from .stats import compute_timing_stats

__all__ = [
    "GUEST_TIMING_PROBE_PY",
    "PROBE_FILE",
    "VIRTAX_BENCH_RESULT_FILE",
    "ForkScalePoint",
    "VirtaxBenchReport",
    "format_virtax_bench_markdown",
    "parse_probe_output",
    "run_host_probe",
    "run_virtax_benchmark",
]

PROBE_FILE = "virtax_timing_probe.py"
VIRTAX_BENCH_RESULT_FILE = "latest_virtax_bench.json"

# Self-contained stdlib-only timing & determinism probe run identically on the
# host and inside a forked Virtax microVM. Prints exactly one JSON line.
GUEST_TIMING_PROBE_PY = '''\
"""Stdlib-only virtualization timing and determinism micro-probe."""
import json
import os
import time

CLOCKSOURCE_PATH = "/sys/devices/system/clocksource/clocksource0/current_clocksource"
CPUINFO_PATH = "/proc/cpuinfo"
TARGET_FLAGS = ("hypervisor", "constant_tsc", "nonstop_tsc", "tsc_reliable", "svm", "vmx")


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def read_clocksource():
    try:
        with open(CLOCKSOURCE_PATH, "r", encoding="utf-8") as fh:
            value = fh.read().strip()
        return value or "unknown"
    except OSError:
        return "unknown"


def check_monotonic(calls=50000):
    mono = time.monotonic_ns
    prev = mono()
    start = prev
    backward_jumps = 0
    min_nonzero = 0
    for _ in range(calls):
        cur = mono()
        delta = cur - prev
        if delta < 0:
            backward_jumps += 1
        elif delta > 0 and (min_nonzero == 0 or delta < min_nonzero):
            min_nonzero = delta
        prev = cur
    elapsed = max(0, prev - start)
    return {
        "calls": calls,
        "backward_jumps": backward_jumps,
        "min_nonzero_delta_ns": min_nonzero,
        "avg_call_ns": elapsed / float(calls) if calls > 0 else 0.0,
    }


def check_timer_jitter(samples=80, sleep_sec=0.001):
    target_ns = int(sleep_sec * 1_000_000_000)
    sleep = time.sleep
    perf = time.perf_counter_ns
    jitters = []
    for _ in range(samples):
        t0 = perf()
        sleep(sleep_sec)
        actual_ns = perf() - t0
        jitters.append((actual_ns - target_ns) / 1000.0)
    ordered = sorted(jitters)
    q1 = _percentile(ordered, 25.0)
    q3 = _percentile(ordered, 75.0)
    return {
        "samples": samples,
        "median_us": _percentile(ordered, 50.0),
        "p95_us": _percentile(ordered, 95.0),
        "max_us": float(ordered[-1]) if ordered else 0.0,
        "iqr_us": q3 - q1,
    }


def check_syscall_getpid(calls=50000):
    getpid = os.getpid
    t0 = time.perf_counter_ns()
    for _ in range(calls):
        getpid()
    elapsed = max(0, time.perf_counter_ns() - t0)
    return {
        "calls": calls,
        "ns_per_call": elapsed / float(calls) if calls > 0 else 0.0,
    }


def check_cow_page_touch(size_mib=16, reps=3):
    size_bytes = size_mib * 1024 * 1024
    perf = time.perf_counter_ns
    times_ms = []
    for _ in range(reps):
        t0 = perf()
        buf = bytearray(size_bytes)
        for off in range(0, size_bytes, 4096):
            buf[off] = 1
        elapsed_ms = max(0, perf() - t0) / 1_000_000.0
        times_ms.append(elapsed_ms)
        del buf
    ordered = sorted(times_ms)
    median_ms = _percentile(ordered, 50.0)
    mb_per_sec = (size_mib / (median_ms / 1000.0)) if median_ms > 0.0 else 0.0
    return {
        "size_mib": size_mib,
        "reps": reps,
        "median_ms": median_ms,
        "mb_per_sec": mb_per_sec,
    }


def read_cpu_flags():
    found = set()
    try:
        with open(CPUINFO_PATH, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    _, _, rhs = line.partition(":")
                    found.update(rhs.split())
                    if found:
                        break
    except OSError:
        pass
    flags = {name: (name in found) for name in TARGET_FLAGS}
    vpmu_available = (
        os.path.exists("/sys/devices/cpu/format")
        or os.path.exists("/proc/sys/kernel/perf_event_paranoid")
    )
    return flags, vpmu_available


def main():
    flags, vpmu_available = read_cpu_flags()
    payload = {
        "clocksource": read_clocksource(),
        "monotonic_checks": check_monotonic(),
        "timer_jitter_us": check_timer_jitter(),
        "syscall_getpid_ns": check_syscall_getpid(),
        "cow_page_touch_mbs": check_cow_page_touch(),
        "cpu_flags": flags,
        "vpmu_available": vpmu_available,
    }
    print(json.dumps(payload, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''


@dataclass(slots=True)
class ForkScalePoint:
    """Concurrent CoW fork scaling measurement at concurrency ``n``."""

    concurrency: int
    premake_ms: float
    disks_premaked: int
    fork_samples_ms: list[float]
    p50_ms: float
    p95_ms: float
    max_ms: float
    wall_ms: float
    forks_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VirtaxBenchReport:
    """Complete Virtax virtualization timing, determinism, and fork scaling report."""

    created_at: str
    cluster_api: str
    image: str
    cpus: int
    memory_mib: int
    point_id: str
    point_cache_hit: bool
    cold_boot_ms: float
    point_capture_ms: float
    guest_fork_ms: float
    host: dict[str, Any]
    guest: dict[str, Any]
    overhead_ratios: dict[str, float | None]
    fork_scaling: list[ForkScalePoint]
    total_wall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _ratio(guest_val: Any, host_val: Any) -> float | None:
    if (
        isinstance(guest_val, bool)
        or isinstance(host_val, bool)
        or not isinstance(guest_val, (int, float))
        or not isinstance(host_val, (int, float))
    ):
        return None
    if not (math.isfinite(guest_val) and math.isfinite(host_val)) or host_val <= 0.0:
        return None
    return float(guest_val) / float(host_val)


def parse_probe_output(stdout: str) -> dict[str, Any]:
    """Extract the JSON probe payload from stdout (expects a JSON object line)."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(payload, dict) and "clocksource" in payload:
            return payload
    raise RuntimeError("timing probe output did not contain a valid JSON object line")


def run_host_probe(timeout_sec: float = 60.0) -> dict[str, Any]:
    """Execute ``GUEST_TIMING_PROBE_PY`` on the host in a fresh Python interpreter."""
    with tempfile.TemporaryDirectory(prefix="virtax-bench-") as tmpdir:
        script = Path(tmpdir) / PROBE_FILE
        script.write_text(GUEST_TIMING_PROBE_PY, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_sec)),
            check=False,
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-500:]
        raise RuntimeError(f"host timing probe exited with code {proc.returncode}: {detail}")
    return parse_probe_output(proc.stdout)


def _compute_overhead_ratios(host: dict[str, Any], guest: dict[str, Any]) -> dict[str, float | None]:
    return {
        "timer_jitter_ratio": _ratio(
            guest.get("timer_jitter_us", {}).get("median_us"),
            host.get("timer_jitter_us", {}).get("median_us"),
        ),
        "syscall_ratio": _ratio(
            guest.get("syscall_getpid_ns", {}).get("ns_per_call"),
            host.get("syscall_getpid_ns", {}).get("ns_per_call"),
        ),
        "cow_touch_ratio": _ratio(
            guest.get("cow_page_touch_mbs", {}).get("median_ms"),
            host.get("cow_page_touch_mbs", {}).get("median_ms"),
        ),
    }


def _measure_fork_scale(
    arena: PatchArena,
    point_id: str,
    concurrency: int,
    *,
    premake_disks: bool,
    timeout_sec: float,
) -> ForkScalePoint:
    """Pre-make ``concurrency`` CoW disks, fork ``concurrency`` VMs in parallel, and clean up."""
    owner_client = arena.client
    premade: list[str] = []
    premake_ms = 0.0
    if premake_disks:
        t0 = _now_ms()
        premade = arena._premake_fork_disks(owner_client, point_id, concurrency)
        premake_ms = max(0.0, _now_ms() - t0)
    disks_premaked = len(premade)
    disk_lock = threading.Lock()

    def claim_disk() -> str | None:
        with disk_lock:
            return premade.pop(0) if premade else None

    created: list[tuple[Any, str]] = []
    created_lock = threading.Lock()
    aborted = False

    def fork_one(index: int) -> float:
        with created_lock:
            if aborted:
                raise ArenaError(f"fork scale n={concurrency} aborted")
        worker_client = arena._client()
        disk = claim_disk()
        with created_lock:
            if aborted:
                if disk is not None:
                    arena._remove_disk(owner_client, disk)
                raise ArenaError(f"fork scale n={concurrency} aborted")
        fork_spec: Any = (
            virtax.FromPoint(point=point_id, disk=disk)
            if disk is not None
            else worker_client.image.point(point_id)
        )
        t0 = _now_ms()
        try:
            machine = arena._create(
                worker_client,
                fork_spec,
                arena._name(f"bench-s{concurrency}-{index}"),
                labels=arena._labels("fork", arena_candidate=f"scale-{concurrency}-{index}"),
            )
        except BaseException:
            if disk is not None:
                arena._remove_disk(owner_client, disk)
            raise
        elapsed_ms = max(0.0, _now_ms() - t0)
        machine_id = _ref_id(machine)
        destroy_now = False
        with created_lock:
            if aborted:
                destroy_now = True
            else:
                created.append((worker_client, machine_id))
        if destroy_now:
            arena._destroy_machine(worker_client, machine_id)
            raise ArenaError(f"fork scale n={concurrency} aborted")
        return elapsed_ms

    workers = max(1, min(concurrency, 8))
    scale_timeout = max(60.0, float(timeout_sec))
    deadline = time.monotonic() + scale_timeout
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"arena-scale-{concurrency}")
    timed_out = False
    futures = []
    wall_start = _now_ms()
    try:
        futures = [pool.submit(fork_one, idx) for idx in range(concurrency)]
        fork_samples = [future.result(timeout=max(0.0, deadline - time.monotonic())) for future in futures]
        wall_ms = max(0.0, _now_ms() - wall_start)
    except BaseException as error:
        if isinstance(error, TimeoutError):
            timed_out = True
            for future in futures:
                future.cancel()
        with created_lock:
            aborted = True
        if isinstance(error, TimeoutError):
            raise ArenaError(f"fork scaling at n={concurrency} timed out after {scale_timeout:.1f}s") from error
        raise
    finally:
        with created_lock:
            aborted = True
            to_destroy = list(created)
            created.clear()
        pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
        with disk_lock:
            leftover_disks = list(premade)
            premade.clear()
        for disk_id in leftover_disks:
            arena._remove_disk(owner_client, disk_id)
        for worker_client, machine_id in to_destroy:
            arena._destroy_machine(worker_client, machine_id)

    stats = compute_timing_stats(fork_samples)
    forks_per_sec = (concurrency / (wall_ms / 1000.0)) if wall_ms > 0.0 else 0.0
    return ForkScalePoint(
        concurrency=concurrency,
        premake_ms=premake_ms,
        disks_premaked=disks_premaked,
        fork_samples_ms=fork_samples,
        p50_ms=stats.median_ms,
        p95_ms=stats.p95_ms,
        max_ms=stats.max_ms,
        wall_ms=wall_ms,
        forks_per_sec=forks_per_sec,
    )


def run_virtax_benchmark(
    client: virtax.Client,
    config: ArenaConfig | None = None,
    scales: Sequence[int] = (1, 2),
    *,
    client_factory: Callable[[], virtax.Client] | None = None,
    probe_timeout_sec: float = 60.0,
) -> VirtaxBenchReport:
    """Measure host vs guest timing determinism and concurrent CoW fork scaling."""
    normalized_scales = tuple(int(s) for s in scales)
    if not normalized_scales or any(s < 1 for s in normalized_scales):
        raise ValueError(f"scales must be a non-empty sequence of positive integers, got {scales!r}")

    base_cfg = config if config is not None else ArenaConfig()
    cfg = replace(base_cfg, keep_golden=False)
    arena = PatchArena(client, cfg, client_factory=client_factory)
    created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    total_started = _now_ms()

    host_probe = run_host_probe(timeout_sec=max(probe_timeout_sec, float(cfg.exec_timeout_sec)))

    point_id = ""
    point_cache_hit = False
    cold_boot_ms = 0.0
    point_capture_ms = 0.0
    guest_fork_ms = 0.0
    guest_probe: dict[str, Any] = {}
    fork_scaling: list[ForkScalePoint] = []
    probe_machine_id: str | None = None
    probe_disks: list[str] = []
    unattached_probe_disk: str | None = None

    try:
        _golden_id, point_id, cold_boot_ms, point_capture_ms = arena.prepare_golden(
            {PROBE_FILE: GUEST_TIMING_PROBE_PY},
        )
        point_cache_hit = arena._last_point_cache_hit

        # Run guest timing probe inside a single fresh fork from the golden Point.
        if cfg.premake_disks:
            probe_disks = arena._premake_fork_disks(client, point_id, 1)
        probe_disk = probe_disks.pop(0) if probe_disks else None
        unattached_probe_disk = probe_disk
        fork_spec: Any = (
            virtax.FromPoint(point=point_id, disk=probe_disk)
            if probe_disk is not None
            else client.image.point(point_id)
        )
        t0 = _now_ms()
        machine = arena._create(
            client,
            fork_spec,
            arena._name("bench-probe"),
            labels=arena._labels("fork", arena_candidate="virtax-bench-probe"),
        )
        unattached_probe_disk = None
        guest_fork_ms = max(0.0, _now_ms() - t0)
        probe_machine_id = _ref_id(machine)

        ran = arena._exec(client, probe_machine_id, ["python3", PROBE_FILE], env=BENCH_ENV)
        if not ran.ok:
            detail = (ran.stderr or ran.stdout).strip()[-500:]
            raise RuntimeError(f"guest timing probe {ran.describe()}: {detail}")
        guest_probe = parse_probe_output(ran.stdout)

        # Destroy the probe fork before measuring concurrent fork scaling.
        arena._destroy_machine(client, probe_machine_id)
        probe_machine_id = None

        for scale in normalized_scales:
            point = _measure_fork_scale(
                arena,
                point_id,
                scale,
                premake_disks=cfg.premake_disks,
                timeout_sec=max(probe_timeout_sec, float(cfg.exec_timeout_sec)),
            )
            fork_scaling.append(point)
    finally:
        if unattached_probe_disk is not None:
            arena._remove_disk(client, unattached_probe_disk)
        for leftover in probe_disks:
            arena._remove_disk(client, leftover)
        if probe_machine_id is not None:
            arena._destroy_machine(client, probe_machine_id)
        arena._teardown()

    return VirtaxBenchReport(
        created_at=created_at,
        cluster_api=arena._cluster_api(),
        image=cfg.image,
        cpus=cfg.cpus,
        memory_mib=cfg.memory_mib,
        point_id=point_id,
        point_cache_hit=point_cache_hit,
        cold_boot_ms=cold_boot_ms,
        point_capture_ms=point_capture_ms,
        guest_fork_ms=guest_fork_ms,
        host=host_probe,
        guest=guest_probe,
        overhead_ratios=_compute_overhead_ratios(host_probe, guest_probe),
        fork_scaling=fork_scaling,
        total_wall_ms=max(0.0, _now_ms() - total_started),
    )


def _fmt_opt(value: float | None, digits: int = 2, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}{suffix}"


def _fmt_flags(probe: dict[str, Any]) -> str:
    flags = probe.get("cpu_flags") or {}
    present = [name for name, on in flags.items() if on]
    vpmu = "yes" if probe.get("vpmu_available") else "no"
    return f"{', '.join(present) if present else 'none'} (vPMU: {vpmu})"


def format_virtax_bench_markdown(report: VirtaxBenchReport) -> str:
    """Render a concise Markdown report for host-vs-guest timing and fork scaling."""
    hm = report.host.get("monotonic_checks") or {}
    gm = report.guest.get("monotonic_checks") or {}
    hj = report.host.get("timer_jitter_us") or {}
    gj = report.guest.get("timer_jitter_us") or {}
    hs = report.host.get("syscall_getpid_ns") or {}
    gs = report.guest.get("syscall_getpid_ns") or {}
    hc = report.host.get("cow_page_touch_mbs") or {}
    gc = report.guest.get("cow_page_touch_mbs") or {}
    ratios = report.overhead_ratios or {}

    lines = [
        "# Virtax Virtualization Timing & Determinism Benchmark",
        "",
        f"- Created: {report.created_at}",
        f"- Cluster API: {report.cluster_api or 'n/a'}",
        f"- Image: `{report.image}` ({report.cpus} vCPU, {report.memory_mib} MiB)",
        f"- Point cache hit: {'yes' if report.point_cache_hit else 'no'} (cold boot {report.cold_boot_ms:.1f} ms, capture {report.point_capture_ms:.1f} ms)",
        f"- Probe fork latency: {report.guest_fork_ms:.1f} ms",
        f"- Total wall time: {report.total_wall_ms / 1000.0:.2f} s",
        "",
        "## Host vs Guest Micro-Probe",
        "",
        "| Metric | Host | Guest | Ratio (guest/host) |",
        "|---|---:|---:|---:|",
        f"| Clocksource | {report.host.get('clocksource', 'unknown')} | {report.guest.get('clocksource', 'unknown')} | - |",
        (
            f"| Monotonic backward jumps | {hm.get('backward_jumps', '-')} | "
            f"{gm.get('backward_jumps', '-')} | - |"
        ),
        (
            f"| Monotonic min nonzero / avg ns | {hm.get('min_nonzero_delta_ns', '-')} / "
            f"{_fmt_opt(hm.get('avg_call_ns'), 1)} | {gm.get('min_nonzero_delta_ns', '-')} / "
            f"{_fmt_opt(gm.get('avg_call_ns'), 1)} | - |"
        ),
        (
            f"| Timer jitter median (µs) | {_fmt_opt(hj.get('median_us'), 1)} | "
            f"{_fmt_opt(gj.get('median_us'), 1)} | {_fmt_opt(ratios.get('timer_jitter_ratio'), 2, 'x')} |"
        ),
        (
            f"| Timer jitter p95 / max / IQR (µs) | {_fmt_opt(hj.get('p95_us'), 1)} / "
            f"{_fmt_opt(hj.get('max_us'), 1)} / {_fmt_opt(hj.get('iqr_us'), 1)} | "
            f"{_fmt_opt(gj.get('p95_us'), 1)} / {_fmt_opt(gj.get('max_us'), 1)} / "
            f"{_fmt_opt(gj.get('iqr_us'), 1)} | - |"
        ),
        (
            f"| `os.getpid()` syscall (ns/call) | {_fmt_opt(hs.get('ns_per_call'), 1)} | "
            f"{_fmt_opt(gs.get('ns_per_call'), 1)} | {_fmt_opt(ratios.get('syscall_ratio'), 2, 'x')} |"
        ),
        (
            f"| CoW page touch 16 MiB (ms / MB/s) | {_fmt_opt(hc.get('median_ms'), 2)} / "
            f"{_fmt_opt(hc.get('mb_per_sec'), 0)} | {_fmt_opt(gc.get('median_ms'), 2)} / "
            f"{_fmt_opt(gc.get('mb_per_sec'), 0)} | {_fmt_opt(ratios.get('cow_touch_ratio'), 2, 'x')} |"
        ),
        "",
        f"- Host CPU flags: {_fmt_flags(report.host)}",
        f"- Guest CPU flags: {_fmt_flags(report.guest)}",
        "",
        "## Concurrent CoW Fork Scaling",
        "",
        "| Concurrency (n) | Disks pre-made | Premake ms | Fork p50 ms | Fork p95 ms | Fork max ms | Wall ms | Forks/sec |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in report.fork_scaling:
        lines.append(
            f"| {point.concurrency} | {point.disks_premaked} | {point.premake_ms:.1f} | "
            f"{point.p50_ms:.1f} | {point.p95_ms:.1f} | {point.max_ms:.1f} | "
            f"{point.wall_ms:.1f} | {point.forks_per_sec:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)
