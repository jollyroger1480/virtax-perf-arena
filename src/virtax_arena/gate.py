"""Benchmark gate: verdicts and resolution math.

P0 and P1 reject a candidate that does not apply, fails its tests or changes the
benchmark's output. A noisy A/A canary defers the timing verdict. P2 compares
the two timing series against their statistical resolution.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from .models import CandidateResult

__all__ = [
    "CanaryCheck",
    "GateDecision",
    "GateVerdict",
    "decision_to_dict",
    "evaluate_gate_decision",
    "extract_result_checksum",
    "format_gate_markdown",
    "recommended_resolution_pct",
]

# Median standard error factor (sqrt(pi/2)) and z_{0.975} + z_{0.80}.
_MEDIAN_SE_FACTOR = 1.2533
_ALPHA_BETA_Z = 2.80
_MIN_RESOLUTION_PCT = 0.3


class GateVerdict(StrEnum):
    """Outcome of the gate."""

    PASS_PROMOTE = "PASS_PROMOTE"
    UNDECIDED_TO_BARE_METAL = "UNDECIDED_TO_BARE_METAL"
    REJECT_APPLY_FAIL = "REJECT_APPLY_FAIL"
    REJECT_TEST_FAIL = "REJECT_TEST_FAIL"
    REJECT_CHECKSUM_MISMATCH = "REJECT_CHECKSUM_MISMATCH"
    REJECT_REGRESSION = "REJECT_REGRESSION"
    NOISY_WINDOW_DEFER = "NOISY_WINDOW_DEFER"


@dataclass(slots=True)
class CanaryCheck:
    """Result of an A/A baseline-vs-baseline canary run."""

    delta_pct: float
    cv_a: float
    cv_b: float
    max_cv: float
    resolution_pct: float
    noisy: bool
    reason: str


@dataclass(slots=True)
class GateDecision:
    """Final gate decision for one candidate."""

    candidate_name: str
    verdict: str
    stage_reached: str
    speedup_pct: float
    resolution_pct: float
    checksum_ok: bool
    canary_noisy: bool
    reason: str
    details: dict[str, Any]


def recommended_resolution_pct(cv_pct: float, samples: int) -> float:
    """Smallest reliable difference between two medians, in percent.

    Uses a two-sided 95% confidence interval and 80% power for independent
    samples, with the median standard error approximated as ``1.2533 * sigma /
    sqrt(n)``::

        1.2533 * 2.80 * sqrt(2) * cv_pct / sqrt(max(1, samples))

    The result is clamped to at least 0.3%, a practical limit for a
    shared host.
    """
    cv = float(cv_pct)
    if not math.isfinite(cv) or cv < 0.0:
        cv = 0.0
    count = max(1, int(samples))
    resolution = _MEDIAN_SE_FACTOR * _ALPHA_BETA_Z * math.sqrt(2.0) * cv / math.sqrt(count)
    return max(_MIN_RESOLUTION_PCT, resolution)


RESULT_CHECKSUM_RE = re.compile(r"RESULT_CHECKSUM[ \t]*=[ \t]*([^\s\r\n]+)")


def _result_checksums(stdout: str) -> list[str]:
    """Distinct non-empty ``RESULT_CHECKSUM`` values in the order they appear."""
    values = (raw.strip("\"'") for raw in RESULT_CHECKSUM_RE.findall(stdout or ""))
    return list(dict.fromkeys(value for value in values if value))


def extract_result_checksum(stdout: str) -> str | None:
    """The ``RESULT_CHECKSUM=<value>`` marker of a benchmark's output, ``None`` when absent or contradictory."""
    values = _result_checksums(stdout)
    return values[0] if len(values) == 1 else None


def _canary_details(canary: CanaryCheck | None) -> dict[str, Any] | None:
    return None if canary is None else asdict(canary)


def evaluate_gate_decision(
    candidate: CandidateResult,
    baseline: CandidateResult,
    *,
    canary: CanaryCheck | None = None,
    noise_floor_pct: float | None = None,
) -> GateDecision:
    """Apply the P0/P1/P2 rules to one candidate.

    Order of precedence:

    1. P0 apply failure -> :attr:`GateVerdict.REJECT_APPLY_FAIL`;
    2. P1 test/error/timeout (or a nonzero test exit code) ->
       :attr:`GateVerdict.REJECT_TEST_FAIL`;
    3. baseline checksum present and different (including missing on the
       candidate), or either side reporting more than one value ->
       :attr:`GateVerdict.REJECT_CHECKSUM_MISMATCH`;
    4. noisy A/A canary -> :attr:`GateVerdict.NOISY_WINDOW_DEFER`;
    5. candidate faster than baseline beyond the effective resolution ->
       :attr:`GateVerdict.PASS_PROMOTE`;
    6. candidate slower beyond it -> :attr:`GateVerdict.REJECT_REGRESSION`;
    7. otherwise -> :attr:`GateVerdict.UNDECIDED_TO_BARE_METAL`.

    ``speedup_pct`` is the relative median-latency reduction
    ``(baseline.median_ms - candidate.median_ms) / baseline.median_ms * 100``:
    positive means faster, negative means slower, and it is directly comparable
    with ``resolution_pct``.
    """
    baseline_checksums = _result_checksums(baseline.stdout_tail)
    candidate_checksums = _result_checksums(candidate.stdout_tail)
    baseline_checksum = " ".join(baseline_checksums) or None
    candidate_checksum = " ".join(candidate_checksums) or None
    # Runs of one series that disagree with each other can prove nothing about the other series.
    checksum_ok = (
        len(baseline_checksums) <= 1
        and len(candidate_checksums) <= 1
        and (not baseline_checksums or candidate_checksums == baseline_checksums)
    )
    canary_noisy = bool(canary is not None and canary.noisy)

    details: dict[str, Any] = {
        "status": candidate.status,
        "error": candidate.error,
        "machine_id": candidate.machine_id,
        "baseline_checksum": baseline_checksum,
        "candidate_checksum": candidate_checksum,
        "canary": _canary_details(canary),
    }

    def hard_reject(verdict: GateVerdict, stage: str, reason: str) -> GateDecision:
        return GateDecision(
            candidate_name=candidate.name,
            verdict=verdict.value,
            stage_reached=stage,
            speedup_pct=0.0,
            resolution_pct=0.0,
            checksum_ok=checksum_ok,
            canary_noisy=canary_noisy,
            reason=reason,
            details=dict(details),
        )

    status = (candidate.status or "").strip().lower()
    if status == "apply_failed":
        return hard_reject(
            GateVerdict.REJECT_APPLY_FAIL,
            "P0",
            f"P0 apply failed: {candidate.error or status}",
        )

    if status != "pass" or candidate.test_exit_code not in (None, 0):
        stage = "P2" if status == "bench_failed" else "P1"
        detail = candidate.error or f"status={status or 'unknown'}"
        return hard_reject(
            GateVerdict.REJECT_TEST_FAIL,
            stage,
            f"candidate failed tests or benchmark: {detail}",
        )

    if not checksum_ok:
        return hard_reject(
            GateVerdict.REJECT_CHECKSUM_MISMATCH,
            "P1",
            "P1 output checksum mismatch: "
            f"baseline={baseline_checksum!r} candidate={candidate_checksum!r}",
        )

    base_stats = baseline.bench_stats
    cand_stats = candidate.bench_stats
    stats_available = base_stats is not None and cand_stats is not None
    speedup_pct = 0.0
    effective_resolution = 0.0
    recommended = 0.0
    floor = 0.0

    if stats_available:
        assert base_stats is not None and cand_stats is not None
        base_median = float(base_stats.median_ms)
        cand_median = float(cand_stats.median_ms)
        if base_median > 0.0:
            speedup_pct = (base_median - cand_median) / base_median * 100.0
        elif cand_median > 0.0:
            speedup_pct = -math.inf
        else:
            speedup_pct = 0.0

        recommended = recommended_resolution_pct(
            max(float(base_stats.cv_pct), float(cand_stats.cv_pct)),
            min(len(base_stats.samples_ms), len(cand_stats.samples_ms)),
        )
        raw_floor = 0.0 if noise_floor_pct is None else float(noise_floor_pct)
        floor = raw_floor if math.isfinite(raw_floor) and raw_floor > 0.0 else 0.0
        effective_resolution = max(floor, recommended)

        if cand_median > 0.0:
            speedup_ratio = base_median / cand_median
        else:
            speedup_ratio = math.inf if base_median > 0.0 else 1.0

        details.update(
            {
                "baseline_median_ms": base_median,
                "candidate_median_ms": cand_median,
                "baseline_cv_pct": float(base_stats.cv_pct),
                "candidate_cv_pct": float(cand_stats.cv_pct),
                "baseline_samples": len(base_stats.samples_ms),
                "candidate_samples": len(cand_stats.samples_ms),
                "speedup_ratio": speedup_ratio,
                "recommended_resolution_pct": recommended,
                "noise_floor_pct": floor,
            }
        )

    def decide(verdict: GateVerdict, reason: str) -> GateDecision:
        return GateDecision(
            candidate_name=candidate.name,
            verdict=verdict.value,
            stage_reached="P2",
            speedup_pct=speedup_pct,
            resolution_pct=effective_resolution,
            checksum_ok=checksum_ok,
            canary_noisy=canary_noisy,
            reason=reason,
            details=dict(details),
        )

    if canary is not None and canary.noisy:
        return decide(
            GateVerdict.NOISY_WINDOW_DEFER,
            f"canary window noisy; defer P2 verdicts: {canary.reason or 'A/A check failed'}",
        )

    if not stats_available:
        return decide(
            GateVerdict.REJECT_TEST_FAIL,
            "candidate or baseline is missing benchmark statistics",
        )

    if speedup_pct > effective_resolution:
        return decide(
            GateVerdict.PASS_PROMOTE,
            f"candidate faster by {speedup_pct:.2f}% > resolution {effective_resolution:.2f}%",
        )
    if speedup_pct < -effective_resolution:
        return decide(
            GateVerdict.REJECT_REGRESSION,
            f"candidate slower by {-speedup_pct:.2f}% > resolution {effective_resolution:.2f}%",
        )
    return decide(
        GateVerdict.UNDECIDED_TO_BARE_METAL,
        f"difference {speedup_pct:+.2f}% is within +/-{effective_resolution:.2f}% resolution; "
        "escalate to bare metal",
    )


def decision_to_dict(decision: GateDecision) -> dict[str, Any]:
    """Serialize a :class:`GateDecision` to plain JSON-friendly types."""
    return {
        "candidate_name": decision.candidate_name,
        "verdict": str(decision.verdict),
        "stage_reached": decision.stage_reached,
        "speedup_pct": decision.speedup_pct,
        "resolution_pct": decision.resolution_pct,
        "checksum_ok": decision.checksum_ok,
        "canary_noisy": decision.canary_noisy,
        "reason": decision.reason,
        "details": dict(decision.details),
    }


def _format_pct(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "+inf%" if value > 0.0 else "-inf%"
    return f"{value:+.2f}%"


def _md_cell(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def format_gate_markdown(
    decisions: Iterable[GateDecision],
    canary: CanaryCheck | None = None,
) -> str:
    """Render gate decisions (and the optional canary) as a Markdown report."""
    rows = list(decisions)
    lines: list[str] = ["## Benchmark gate", ""]

    if canary is not None:
        state = "NOISY (defer P2 verdicts)" if canary.noisy else "clean"
        lines.append(
            f"**A/A canary:** {state} - delta {canary.delta_pct:.2f}%, "
            f"CV A {canary.cv_a:.2f}%, CV B {canary.cv_b:.2f}%, "
            f"max CV {canary.max_cv:.2f}%, resolution {canary.resolution_pct:.2f}%"
        )
        if canary.reason:
            lines.append("")
            lines.append(_md_cell(canary.reason))
        lines.append("")

    if not rows:
        lines.append("No candidates evaluated.")
        return "\n".join(lines) + "\n"

    lines.append("| Candidate | Verdict | Stage | Speedup % | Resolution % | Checksum | Canary | Reason |")
    lines.append("|---|---|---|---:|---:|---|---|---|")
    for decision in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(decision.candidate_name),
                    _md_cell(decision.verdict),
                    _md_cell(decision.stage_reached),
                    _format_pct(decision.speedup_pct),
                    f"{decision.resolution_pct:.2f}%",
                    "ok" if decision.checksum_ok else "MISMATCH",
                    "noisy" if decision.canary_noisy else "ok",
                    _md_cell(decision.reason),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
