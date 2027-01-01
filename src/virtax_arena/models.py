"""Shared data models for virtax-perf-arena."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ArenaConfig:
    """Configuration for a Virtax CoW Point patch-evaluation arena."""

    image: str = "docker.io/library/python:3.12-alpine"
    cpus: int = 1
    memory_mib: int = 512
    workdir: str = "/workspace"
    max_concurrency: int = 2
    warmup_runs: int = 1
    bench_runs: int = 5
    exec_timeout_sec: float = 120.0
    label_namespace: str = "virtax-perf-arena"
    keep_golden: bool = False
    pin_point: bool = True
    use_point_cache: bool = True
    batch_bench: bool = True
    single_exec: bool = True
    premake_disks: bool = True
    interleave_ab: bool = False
    bench_slots: int = 1
    noise_floor_pct: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PatchSpec:
    """One candidate patch (or baseline) to evaluate in an isolated CoW microVM."""

    name: str
    files: dict[str, str] = field(default_factory=dict)
    patch_diff: str = ""
    setup_cmd: list[str] | None = None
    test_cmd: list[str] | None = None
    bench_cmd: list[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TimingStats:
    """Robust timing summary for a series of benchmark samples (milliseconds)."""

    samples_ms: list[float]
    median_ms: float
    mean_ms: float
    stdev_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    iqr_ms: float
    cv_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CandidateResult:
    """Outcome of evaluating one candidate patch inside a CoW-forked Virtax microVM."""

    name: str
    machine_id: str
    status: str  # "pass" | "test_failed" | "apply_failed" | "bench_failed" | "error"
    fork_ms: float
    apply_ms: float
    test_ms: float
    test_exit_code: int | None
    bench_stats: TimingStats | None
    speedup_vs_baseline: float | None = None
    verdict: str = "pending"  # "baseline" | "win" | "neutral" | "regression" | "failed"
    stdout_tail: str = ""
    stderr_tail: str = ""
    error: str = ""
    exec_overhead_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArenaReport:
    """Complete result of a CoW Point patch-evaluation arena run."""

    arena_id: str
    created_at: str
    cluster_api: str
    cluster_build: str
    image: str
    point_id: str
    golden_boot_ms: float
    point_capture_ms: float
    total_wall_ms: float
    config: ArenaConfig
    results: list[CandidateResult]
    point_cache_hit: bool = False
    oci_disk_reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VarianceComparison:
    """Measured Virtax microVM vs bare-metal variance and fork-latency benchmark."""

    created_at: str
    cluster_api: str
    workload_name: str
    iterations: int
    cold_boot_ms: list[float]
    cow_fork_ms: list[float]
    bare_metal_stats: TimingStats
    virtax_vm_stats: TimingStats
    overhead_pct: float
    cv_delta_pct: float
    fork_speedup_vs_cold: float | None
    exec_overhead_ms: float = 0.0
    guest_cmdline: str = ""
    guest_clocksource: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CanaryResult:
    """Outcome of an A/A baseline-vs-baseline noise canary on two identical forks."""

    created_at: str
    cluster_api: str
    workload_name: str
    iterations: int
    fork_a_ms: float
    fork_b_ms: float
    stats_a: TimingStats
    stats_b: TimingStats
    delta_pct: float
    cv_a: float
    cv_b: float
    recommended_noise_floor_pct: float
    noisy: bool
    noise_floor_pct: float
    exec_overhead_ms: float = 0.0
    point_cache_hit: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClusterSnapshot:
    """Point-in-time host/guest telemetry snapshot of a Virtax cluster."""

    timestamp: float
    api: str
    build: str
    workers: int
    machines_total: int
    machines_running: int
    cpus_total: int
    memory_total_bytes: int
    memory_used_bytes: int
    pool_total_bytes: int
    pool_used_bytes: int
    points_count: int
    disks_count: int
    nodes: list[dict[str, Any]] = field(default_factory=list)
    machines: list[dict[str, Any]] = field(default_factory=list)
    points: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
