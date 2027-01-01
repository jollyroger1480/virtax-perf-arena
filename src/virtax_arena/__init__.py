"""virtax-perf-arena: copy-on-write microVM patch evaluation and variance benchmarks on Virtax."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engine import ArenaError, ExecResult, PatchArena, load_demo_suite
    from .models import (
        ArenaConfig,
        ArenaReport,
        CandidateResult,
        ClusterSnapshot,
        PatchSpec,
        TimingStats,
        VarianceComparison,
    )
    from .stats import (
        compute_timing_stats,
        evaluate_verdict,
        parse_bench_ms,
        parse_bench_ms_all,
        percentile,
        uncertainty_band_pct,
    )
    from .variance import format_variance_markdown, run_variance_benchmark

__version__ = "0.9.3"

__all__ = [
    "ArenaConfig",
    "ArenaError",
    "ArenaReport",
    "CandidateResult",
    "ClusterSnapshot",
    "ExecResult",
    "PatchArena",
    "PatchSpec",
    "TimingStats",
    "VarianceComparison",
    "__version__",
    "compute_timing_stats",
    "evaluate_verdict",
    "format_variance_markdown",
    "load_demo_suite",
    "parse_bench_ms",
    "parse_bench_ms_all",
    "percentile",
    "run_variance_benchmark",
    "uncertainty_band_pct",
]

_EXPORTS = {
    "engine": ("ArenaError", "ExecResult", "PatchArena", "load_demo_suite"),
    "models": (
        "ArenaConfig",
        "ArenaReport",
        "CandidateResult",
        "ClusterSnapshot",
        "PatchSpec",
        "TimingStats",
        "VarianceComparison",
    ),
    "stats": (
        "compute_timing_stats",
        "evaluate_verdict",
        "parse_bench_ms",
        "parse_bench_ms_all",
        "percentile",
        "uncertainty_band_pct",
    ),
    "variance": ("format_variance_markdown", "run_variance_benchmark"),
}
_MODULE_OF = {name: module for module, names in _EXPORTS.items() for name in names}


def __getattr__(name: str) -> Any:
    """Import exported names on first use; the SDK alone takes most of a second to load."""
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
