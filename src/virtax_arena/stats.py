"""Robust timing statistics and noise-aware verdicts for benchmark samples."""
from __future__ import annotations

import math
import re
import statistics
from collections.abc import Sequence

from .models import TimingStats

__all__ = [
    "compute_timing_stats",
    "evaluate_verdict",
    "parse_bench_ms",
    "parse_bench_ms_all",
    "percentile",
    "recommended_noise_floor_pct",
    "uncertainty_band_pct",
]

_BENCH_MS = re.compile(r"^[ \t]*BENCH_MS[ \t]*=[ \t]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)[ \t]*\r?$", re.M)


def parse_bench_ms_all(stdout: str) -> list[float]:
    """Every valid, finite, non-negative ``BENCH_MS=<float>`` value in stdout, in order."""
    values: list[float] = []
    for raw in _BENCH_MS.findall(stdout):
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0.0:
            values.append(value)
    return values


def parse_bench_ms(stdout: str) -> float | None:
    """The last ``BENCH_MS=<float>`` line of a benchmark's output, if it emitted a usable one."""
    matches = _BENCH_MS.findall(stdout)
    if not matches:
        return None
    try:
        value = float(matches[-1])
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def percentile(sorted_samples: Sequence[float], pct: float) -> float:
    """Linearly interpolated percentile of an already-sorted, non-empty sequence.

    ``pct`` is in the closed range 0..100. This is the "inclusive" definition
    (the same one NumPy uses by default): the minimum is the 0th percentile and
    the maximum is the 100th.
    """
    if not sorted_samples:
        raise ValueError("percentile() needs at least one sample")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct must be within 0..100, got {pct!r}")
    if len(sorted_samples) == 1:
        return float(sorted_samples[0])
    rank = (len(sorted_samples) - 1) * (pct / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    low_value = float(sorted_samples[lower])
    if lower == upper:
        return low_value
    return low_value + (float(sorted_samples[upper]) - low_value) * (rank - lower)


def compute_timing_stats(samples_ms: Sequence[float]) -> TimingStats:
    """Summarise benchmark samples (milliseconds) into a :class:`TimingStats`.

    The original sample order is preserved in ``samples_ms``. Standard deviation
    is the sample (n-1) deviation and is ``0.0`` for a single sample.

    Raises ``ValueError`` for an empty series or for samples that are negative,
    NaN or infinite, since none of those can be a real duration.
    """
    samples = [float(value) for value in samples_ms]
    if not samples:
        raise ValueError("compute_timing_stats() needs at least one sample")
    for value in samples:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"timing samples must be finite and non-negative, got {value!r}")

    ordered = sorted(samples)
    mean = statistics.fmean(ordered)
    stdev = statistics.stdev(ordered) if len(ordered) > 1 else 0.0
    return TimingStats(
        samples_ms=samples,
        median_ms=statistics.median(ordered),
        mean_ms=mean,
        stdev_ms=stdev,
        min_ms=ordered[0],
        max_ms=ordered[-1],
        p95_ms=percentile(ordered, 95.0),
        iqr_ms=percentile(ordered, 75.0) - percentile(ordered, 25.0),
        cv_pct=(stdev / mean * 100.0) if mean > 0.0 else 0.0,
    )


def _relative_uncertainty(stats: TimingStats) -> float:
    """Relative (fractional) uncertainty of one series' central estimate.

    Two views of the spread are combined and the wider one wins:

    * half the interquartile range relative to the median, which ignores
      isolated outliers but reflects how far typical runs sit from the centre;
    * the coefficient of variation scaled to a standard error (``cv / sqrt(n)``),
      which keeps a heavy tail from being ignored altogether.
    """
    if stats.median_ms <= 0.0:
        return 0.0
    half_iqr = 0.5 * stats.iqr_ms / stats.median_ms
    count = max(len(stats.samples_ms), 1)
    standard_error = (stats.cv_pct / 100.0) / math.sqrt(count)
    return max(half_iqr, standard_error)


def recommended_noise_floor_pct(cv_a: float, cv_b: float, samples: int) -> float:
    """Minimum reliably detectable median delta (percent) at 95% confidence, 80% power.

    Uses the asymptotic median standard error ``1.2533 * sigma / sqrt(n)`` for two
    independent series combined in quadrature:
    ``(z_alpha/2 + z_beta) * 1.2533 * hypot(cv_a, cv_b) / sqrt(n)``.
    """
    if not (math.isfinite(cv_a) and cv_a >= 0.0 and math.isfinite(cv_b) and cv_b >= 0.0):
        raise ValueError(f"CV values must be finite and non-negative, got {cv_a!r}, {cv_b!r}")
    count = max(int(samples), 1)
    # 1.95996 (two-sided 95% alpha) + 0.84162 (80% power) = 2.80158; sqrt(pi/2) = 1.25331.
    mde = 2.80158 * 1.25331 * math.hypot(cv_a, cv_b) / math.sqrt(count)
    return round(mde, 2)


def uncertainty_band_pct(baseline: TimingStats, candidate: TimingStats) -> float:
    """Combined IQR/CV uncertainty of a baseline-vs-candidate comparison, in percent.

    The two series are independent, so their relative uncertainties add in
    quadrature.
    """
    return math.hypot(_relative_uncertainty(baseline), _relative_uncertainty(candidate)) * 100.0


def evaluate_verdict(
    baseline: TimingStats,
    candidate: TimingStats,
    noise_floor_pct: float = 1.5,
) -> tuple[float, str]:
    """Compare a candidate against a baseline and classify the difference.

    Returns ``(speedup_ratio, verdict)`` with
    ``speedup_ratio = baseline.median_ms / candidate.median_ms``.

    The decision threshold is the larger of ``noise_floor_pct`` and the combined
    uncertainty band of the two series (:func:`uncertainty_band_pct`):

    * ``"win"`` when the candidate is faster by more than the threshold;
    * ``"regression"`` when the candidate is slower by more than the threshold;
    * ``"neutral"`` otherwise.
    """
    if noise_floor_pct < 0.0 or not math.isfinite(noise_floor_pct):
        raise ValueError(f"noise_floor_pct must be finite and non-negative, got {noise_floor_pct!r}")

    base_median = baseline.median_ms
    cand_median = candidate.median_ms
    if cand_median <= 0.0:
        speedup = math.inf if base_median > 0.0 else 1.0
    else:
        speedup = base_median / cand_median

    threshold = max(noise_floor_pct, uncertainty_band_pct(baseline, candidate)) / 100.0
    if speedup > 1.0 + threshold:
        return speedup, "win"
    # Slowdown is measured the same way from the candidate's side, so that a
    # 2x speedup and a 2x slowdown are judged against the same threshold.
    if speedup <= 0.0 or (1.0 / speedup) > 1.0 + threshold:
        return speedup, "regression"
    return speedup, "neutral"
