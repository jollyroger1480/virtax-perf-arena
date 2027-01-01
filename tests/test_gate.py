"""Tests for virtax_arena.gate."""
from __future__ import annotations

import json
import math

import pytest

from virtax_arena.gate import (
    CanaryCheck,
    GateDecision,
    GateVerdict,
    decision_to_dict,
    evaluate_gate_decision,
    extract_result_checksum,
    format_gate_markdown,
    recommended_resolution_pct,
)
from virtax_arena.models import CandidateResult
from virtax_arena.stats import compute_timing_stats


def flat(value: float, count: int = 15) -> list[float]:
    return [value] * count


def make_result(
    name: str,
    samples: list[float] | None,
    *,
    status: str = "pass",
    checksum: str | None = None,
    error: str = "",
    test_exit_code: int | None = 0,
    stdout_tail: str = "",
    machine_id: str = "m-1",
) -> CandidateResult:
    if stdout_tail:
        stdout = stdout_tail
    elif checksum is not None:
        stdout = f"BENCH_MS=100\nRESULT_CHECKSUM={checksum}\n"
    else:
        stdout = ""
    return CandidateResult(
        name=name,
        machine_id=machine_id,
        status=status,
        fork_ms=10.0,
        apply_ms=5.0,
        test_ms=5.0,
        test_exit_code=test_exit_code,
        bench_stats=compute_timing_stats(samples) if samples is not None else None,
        stdout_tail=stdout,
        error=error,
    )


def make_canary(*, noisy: bool = False, reason: str = "") -> CanaryCheck:
    return CanaryCheck(
        delta_pct=0.2,
        cv_a=0.5,
        cv_b=0.6,
        max_cv=0.6,
        resolution_pct=0.3,
        noisy=noisy,
        reason=reason,
    )


class TestGateVerdict:
    def test_all_verdicts_exist_and_are_strings(self) -> None:
        expected = {
            "PASS_PROMOTE",
            "UNDECIDED_TO_BARE_METAL",
            "REJECT_APPLY_FAIL",
            "REJECT_TEST_FAIL",
            "REJECT_CHECKSUM_MISMATCH",
            "REJECT_REGRESSION",
            "NOISY_WINDOW_DEFER",
        }
        assert {verdict.value for verdict in GateVerdict} == expected
        for verdict in GateVerdict:
            assert verdict == verdict.value

    def test_dataclass_constructors(self) -> None:
        canary = CanaryCheck(0.1, 0.2, 0.3, 0.3, 0.5, False, "ok")
        assert (canary.delta_pct, canary.cv_a, canary.cv_b, canary.max_cv) == (0.1, 0.2, 0.3, 0.3)
        assert (canary.resolution_pct, canary.noisy, canary.reason) == (0.5, False, "ok")


class TestRecommendedResolution:
    @pytest.mark.parametrize(
        ("samples", "table_value"),
        [(5, 3.7), (7, 3.1), (15, 2.1), (30, 1.5), (480, 0.38)],
    )
    def test_matches_plan_table_for_microvm_cv(self, samples: int, table_value: float) -> None:
        value = recommended_resolution_pct(1.66, samples)
        expected = 1.2533 * 2.80 * math.sqrt(2.0) * 1.66 / math.sqrt(samples)
        assert value == pytest.approx(expected)
        assert value == pytest.approx(table_value, abs=0.05)

    @pytest.mark.parametrize(
        ("cv_pct", "samples"),
        [
            (0.0, 5),
            (0.01, 10000),
            (-5.0, 15),
            (float("nan"), 5),
            (float("inf"), 5),
        ],
    )
    def test_clamps_to_minimum_floor(self, cv_pct: float, samples: int) -> None:
        assert recommended_resolution_pct(cv_pct, samples) == 0.3

    def test_sample_count_is_clamped_to_at_least_one(self) -> None:
        assert recommended_resolution_pct(1.66, 0) == recommended_resolution_pct(1.66, 1)
        assert recommended_resolution_pct(1.66, -10) == recommended_resolution_pct(1.66, 1)

    def test_scales_as_inverse_sqrt_of_samples(self) -> None:
        one = recommended_resolution_pct(10.0, 1)
        assert recommended_resolution_pct(10.0, 4) == pytest.approx(one / 2.0)
        assert recommended_resolution_pct(10.0, 9) == pytest.approx(one / 3.0)
        assert recommended_resolution_pct(2.0, 5) > recommended_resolution_pct(1.0, 5)


class TestExtractResultChecksum:
    def test_repeated_marker_and_whitespace_are_tolerated(self) -> None:
        text = "noise\nRESULT_CHECKSUM=deadbeef\nmore\n  RESULT_CHECKSUM = deadbeef  \n"
        assert extract_result_checksum(text) == "deadbeef"

    def test_contradictory_markers_give_no_checksum(self) -> None:
        assert extract_result_checksum("RESULT_CHECKSUM=abc123\nRESULT_CHECKSUM=deadbeef\n") is None

    def test_missing_and_quoted_values(self) -> None:
        assert extract_result_checksum("") is None
        assert extract_result_checksum("nothing here") is None
        assert extract_result_checksum('RESULT_CHECKSUM="abc"') == "abc"


class TestHardRejects:
    def test_checksum_that_changes_between_runs_is_rejected(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="same")
        flaky = make_result("flaky", flat(50), checksum="same")
        flaky.stdout_tail += "\nRESULT_CHECKSUM=other\n"
        for cand, base in ((flaky, baseline), (baseline, flaky)):
            decision = evaluate_gate_decision(cand, base)
            assert decision.verdict == GateVerdict.REJECT_CHECKSUM_MISMATCH
            assert decision.checksum_ok is False

    def test_apply_failed_is_p0_reject(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result(
            "cand",
            flat(50),
            status="apply_failed",
            error="patch rejected",
            test_exit_code=None,
        )
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.candidate_name == "cand"
        assert decision.verdict == GateVerdict.REJECT_APPLY_FAIL
        assert decision.stage_reached == "P0"
        assert decision.speedup_pct == 0.0
        assert decision.resolution_pct == 0.0
        assert "patch rejected" in decision.reason
        assert decision.details["status"] == "apply_failed"
        assert decision.details["error"] == "patch rejected"

    def test_apply_failed_precedes_noisy_canary_and_checksum_mismatch(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="base")
        candidate = make_result(
            "cand", flat(50), status="apply_failed", checksum="other", error="nope"
        )
        noisy = make_canary(noisy=True, reason="CV too high")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.REJECT_APPLY_FAIL
        assert decision.canary_noisy is True
        assert decision.checksum_ok is False

    @pytest.mark.parametrize("status", ["test_failed", "error", "timeout"])
    def test_test_error_and_timeout_are_p1_rejects(self, status: str) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result(
            "cand", flat(50), status=status, error="boom", test_exit_code=1
        )
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert decision.stage_reached == "P1"
        assert "boom" in decision.reason
        assert decision.details["status"] == status

    def test_bench_failed_is_reject_test_fail_at_p2(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result(
            "cand", None, status="bench_failed", error="bench exited 1", test_exit_code=0
        )
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert decision.stage_reached == "P2"
        assert "bench exited 1" in decision.reason

    def test_nonzero_test_exit_code_rejects_even_when_status_is_pass(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(50), status="pass", test_exit_code=2)
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert decision.stage_reached == "P1"
        assert "status=pass" in decision.reason

    def test_test_failed_precedes_noisy_canary(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(50), status="test_failed", error="failed")
        noisy = make_canary(noisy=True, reason="A/A failed")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert decision.canary_noisy is True

    def test_checksum_mismatch_rejects_even_when_candidate_is_faster(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="aaaa")
        candidate = make_result("cand", flat(50), checksum="bbbb")
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_CHECKSUM_MISMATCH
        assert decision.stage_reached == "P1"
        assert decision.checksum_ok is False
        assert decision.details["baseline_checksum"] == "aaaa"
        assert decision.details["candidate_checksum"] == "bbbb"
        assert "aaaa" in decision.reason and "bbbb" in decision.reason

    def test_candidate_missing_checksum_when_baseline_has_one_is_mismatch(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="aaaa")
        candidate = make_result("cand", flat(50))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_CHECKSUM_MISMATCH
        assert decision.checksum_ok is False
        assert decision.details["candidate_checksum"] is None

    def test_baseline_without_checksum_skips_comparison(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(50))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.PASS_PROMOTE
        assert decision.checksum_ok is True

    def test_matching_checksums_pass(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="aaaa")
        candidate = make_result("cand", flat(50), checksum="aaaa")
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.PASS_PROMOTE
        assert decision.checksum_ok is True

    def test_checksum_mismatch_precedes_noisy_canary(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="aaaa")
        candidate = make_result("cand", flat(50), checksum="bbbb")
        noisy = make_canary(noisy=True, reason="A/A failed")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.REJECT_CHECKSUM_MISMATCH
        assert decision.canary_noisy is True


class TestNoisyCanary:
    def test_noisy_canary_defers_even_a_clear_promote(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(50))
        noisy = make_canary(noisy=True, reason="A/A delta 1.8% > 1.5%")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.NOISY_WINDOW_DEFER
        assert decision.stage_reached == "P2"
        assert decision.canary_noisy is True
        assert "A/A delta" in decision.reason
        assert decision.speedup_pct == pytest.approx(50.0)
        assert decision.resolution_pct == pytest.approx(0.3)
        assert decision.details["canary"]["noisy"] is True

    def test_noisy_canary_defers_a_clear_regression(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(200))
        noisy = make_canary(noisy=True, reason="A/A delta too large")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.NOISY_WINDOW_DEFER
        assert decision.canary_noisy is True

    def test_noisy_canary_defers_an_undecided_case(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(100))
        noisy = make_canary(noisy=True, reason="CV too high")
        decision = evaluate_gate_decision(candidate, baseline, canary=noisy)
        assert decision.verdict == GateVerdict.NOISY_WINDOW_DEFER

    def test_clean_canary_does_not_block_promote(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(50))
        clean = make_canary(noisy=False, reason="")
        decision = evaluate_gate_decision(candidate, baseline, canary=clean)
        assert decision.verdict == GateVerdict.PASS_PROMOTE
        assert decision.canary_noisy is False
        assert decision.details["canary"]["noisy"] is False


class TestMeasurementDecisions:
    def test_pass_promote(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="same")
        candidate = make_result("cand", flat(50), checksum="same")
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.PASS_PROMOTE
        assert decision.stage_reached == "P2"
        assert decision.speedup_pct == pytest.approx(50.0)
        assert decision.resolution_pct == pytest.approx(0.3)
        assert decision.checksum_ok is True
        assert decision.canary_noisy is False
        assert "faster" in decision.reason
        assert decision.details["baseline_median_ms"] == 100.0
        assert decision.details["candidate_median_ms"] == 50.0
        assert decision.details["speedup_ratio"] == pytest.approx(2.0)
        assert decision.details["baseline_samples"] == 15
        assert decision.details["candidate_samples"] == 15

    def test_reject_regression(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(200))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.REJECT_REGRESSION
        assert decision.speedup_pct == pytest.approx(-100.0)
        assert "slower" in decision.reason

    def test_identical_series_are_undecided(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(100))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL
        assert decision.speedup_pct == 0.0
        assert decision.resolution_pct == pytest.approx(0.3)
        assert "escalate" in decision.reason

    def test_difference_within_resolution_is_undecided(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(99.9))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.speedup_pct == pytest.approx(0.1)
        assert decision.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL

    def test_just_beyond_default_resolution(self) -> None:
        baseline = make_result("baseline", flat(100))
        promote = evaluate_gate_decision(make_result("fast", flat(99.6)), baseline)
        regress = evaluate_gate_decision(make_result("slow", flat(100.4)), baseline)
        assert promote.verdict == GateVerdict.PASS_PROMOTE
        assert regress.verdict == GateVerdict.REJECT_REGRESSION

    def test_exact_resolution_boundary_is_undecided(self) -> None:
        baseline = make_result("baseline", flat(100))
        floor = 12.5
        at_speedup = evaluate_gate_decision(
            make_result("fast", flat(87.5)), baseline, noise_floor_pct=floor
        )
        at_slowdown = evaluate_gate_decision(
            make_result("slow", flat(112.5)), baseline, noise_floor_pct=floor
        )
        beyond_speedup = evaluate_gate_decision(
            make_result("faster", flat(87.4)), baseline, noise_floor_pct=floor
        )
        beyond_slowdown = evaluate_gate_decision(
            make_result("slower", flat(112.6)), baseline, noise_floor_pct=floor
        )
        assert at_speedup.speedup_pct == pytest.approx(12.5)
        assert at_slowdown.speedup_pct == pytest.approx(-12.5)
        assert at_speedup.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL
        assert at_slowdown.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL
        assert beyond_speedup.verdict == GateVerdict.PASS_PROMOTE
        assert beyond_slowdown.verdict == GateVerdict.REJECT_REGRESSION

    def test_noise_floor_raises_effective_resolution(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(97))
        without_floor = evaluate_gate_decision(candidate, baseline)
        with_floor = evaluate_gate_decision(candidate, baseline, noise_floor_pct=5.0)
        assert without_floor.verdict == GateVerdict.PASS_PROMOTE
        assert without_floor.resolution_pct == pytest.approx(0.3)
        assert with_floor.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL
        assert with_floor.resolution_pct == pytest.approx(5.0)
        assert with_floor.details["noise_floor_pct"] == 5.0

    def test_effective_resolution_uses_max_cv_and_min_sample_count(self) -> None:
        baseline = make_result(
            "baseline", [100.0 + ((index % 3) - 1) * 0.2 for index in range(30)]
        )
        candidate = make_result(
            "cand", [100.0 + ((index % 3) - 1) * 3.0 for index in range(5)]
        )
        assert baseline.bench_stats is not None and candidate.bench_stats is not None
        expected = recommended_resolution_pct(
            max(baseline.bench_stats.cv_pct, candidate.bench_stats.cv_pct), 5
        )
        assert expected > 1.5
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.resolution_pct == pytest.approx(expected)
        assert decision.details["recommended_resolution_pct"] == pytest.approx(expected)
        assert decision.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL

    def test_recommended_resolution_wins_over_smaller_noise_floor(self) -> None:
        baseline = make_result(
            "baseline", [100.0 + ((index % 3) - 1) * 0.2 for index in range(30)]
        )
        candidate = make_result(
            "cand", [100.0 + ((index % 3) - 1) * 3.0 for index in range(5)]
        )
        assert baseline.bench_stats is not None and candidate.bench_stats is not None
        expected = recommended_resolution_pct(
            max(baseline.bench_stats.cv_pct, candidate.bench_stats.cv_pct), 5
        )
        decision = evaluate_gate_decision(candidate, baseline, noise_floor_pct=1.5)
        assert decision.resolution_pct == pytest.approx(expected)
        assert decision.resolution_pct > 1.5
        assert decision.details["noise_floor_pct"] == 1.5

    def test_missing_benchmark_statistics_reject(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate_without_stats = make_result("cand", None)
        decision = evaluate_gate_decision(candidate_without_stats, baseline)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert decision.stage_reached == "P2"
        assert "missing benchmark statistics" in decision.reason
        assert decision.speedup_pct == 0.0
        assert decision.resolution_pct == 0.0

        baseline_without_stats = make_result("baseline", None)
        decision = evaluate_gate_decision(make_result("cand", flat(50)), baseline_without_stats)
        assert decision.verdict == GateVerdict.REJECT_TEST_FAIL
        assert "missing benchmark statistics" in decision.reason

    def test_zero_candidate_median_is_a_clear_promote(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(0.0))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.speedup_pct == pytest.approx(100.0)
        assert decision.verdict == GateVerdict.PASS_PROMOTE

    def test_zero_baseline_median_is_a_regression(self) -> None:
        baseline = make_result("baseline", flat(0.0))
        candidate = make_result("cand", flat(100))
        decision = evaluate_gate_decision(candidate, baseline)
        assert math.isinf(decision.speedup_pct)
        assert decision.speedup_pct < 0
        assert decision.verdict == GateVerdict.REJECT_REGRESSION

    def test_both_zero_medians_are_undecided(self) -> None:
        baseline = make_result("baseline", flat(0.0))
        candidate = make_result("cand", flat(0.0))
        decision = evaluate_gate_decision(candidate, baseline)
        assert decision.speedup_pct == 0.0
        assert decision.verdict == GateVerdict.UNDECIDED_TO_BARE_METAL

    def test_non_finite_or_negative_noise_floor_is_ignored(self) -> None:
        baseline = make_result("baseline", flat(100))
        candidate = make_result("cand", flat(97))
        for bad_floor in (float("nan"), -5.0, float("inf")):
            decision = evaluate_gate_decision(candidate, baseline, noise_floor_pct=bad_floor)
            assert decision.resolution_pct == pytest.approx(0.3)
            assert decision.verdict == GateVerdict.PASS_PROMOTE


class TestDecisionSerialization:
    def test_details_and_serialization(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="abc")
        candidate = make_result("cand", flat(80), checksum="abc")
        canary = make_canary(noisy=False, reason="")
        decision = evaluate_gate_decision(
            candidate, baseline, canary=canary, noise_floor_pct=2.0
        )
        assert decision.verdict == GateVerdict.PASS_PROMOTE
        assert decision.resolution_pct == pytest.approx(2.0)
        assert decision.details["noise_floor_pct"] == 2.0
        assert decision.details["recommended_resolution_pct"] == pytest.approx(0.3)

        payload = decision_to_dict(decision)
        assert set(payload) == {
            "candidate_name",
            "verdict",
            "stage_reached",
            "speedup_pct",
            "resolution_pct",
            "checksum_ok",
            "canary_noisy",
            "reason",
            "details",
        }
        assert payload["candidate_name"] == "cand"
        assert payload["verdict"] == "PASS_PROMOTE"
        assert isinstance(payload["verdict"], str)
        assert payload["stage_reached"] == "P2"
        assert payload["speedup_pct"] == pytest.approx(20.0)
        assert payload["resolution_pct"] == pytest.approx(2.0)
        assert payload["checksum_ok"] is True
        assert payload["canary_noisy"] is False
        assert payload["details"]["baseline_median_ms"] == 100.0
        assert payload["details"]["candidate_median_ms"] == 80.0
        assert payload["details"]["speedup_ratio"] == pytest.approx(1.25)
        assert payload["details"]["baseline_checksum"] == "abc"
        assert payload["details"]["canary"]["noisy"] is False
        assert payload["details"]["canary"]["delta_pct"] == 0.2
        json.dumps(payload)

    def test_decision_to_dict_copies_details(self) -> None:
        decision = GateDecision(
            candidate_name="cand",
            verdict=GateVerdict.UNDECIDED_TO_BARE_METAL.value,
            stage_reached="P2",
            speedup_pct=0.0,
            resolution_pct=0.3,
            checksum_ok=True,
            canary_noisy=False,
            reason="within noise",
            details={"nested": {"a": 1}},
        )
        payload = decision_to_dict(decision)
        payload["details"]["new"] = 1
        assert "new" not in decision.details


class TestFormatGateMarkdown:
    def test_renders_canary_and_table(self) -> None:
        baseline = make_result("baseline", flat(100), checksum="same")
        promote = evaluate_gate_decision(
            make_result("cand-a", flat(50), checksum="same"),
            baseline,
            canary=make_canary(noisy=False),
        )
        reject = evaluate_gate_decision(
            make_result("cand-b", flat(50), checksum="other"),
            baseline,
            canary=make_canary(noisy=False),
        )
        text = format_gate_markdown([promote, reject], make_canary(noisy=False))
        assert text.startswith("## Benchmark gate")
        assert "**A/A canary:** clean - delta 0.20%" in text
        assert "| Candidate | Verdict | Stage | Speedup % | Resolution % | Checksum | Canary | Reason |" in text
        assert "| cand-a | PASS_PROMOTE | P2 | +50.00% | 0.30% | ok | ok |" in text
        assert "| cand-b | REJECT_CHECKSUM_MISMATCH | P1 | +0.00% | 0.00% | MISMATCH | ok |" in text
        assert text.endswith("\n")

    def test_noisy_canary_is_rendered(self) -> None:
        noisy = make_canary(noisy=True, reason="A/A delta 1.8% > 1.5%")
        text = format_gate_markdown([], noisy)
        assert "NOISY (defer P2 verdicts)" in text
        assert "A/A delta 1.8% > 1.5%" in text
        assert "No candidates evaluated." in text
        assert text.endswith("\n")

    def test_empty_decisions_without_canary(self) -> None:
        text = format_gate_markdown([], None)
        assert "No candidates evaluated." in text
        assert "canary" not in text.lower()
        assert text.endswith("\n")

    def test_escapes_pipes_and_newlines_and_formats_non_finite(self) -> None:
        decision = GateDecision(
            candidate_name="a|b",
            verdict=GateVerdict.UNDECIDED_TO_BARE_METAL.value,
            stage_reached="P2",
            speedup_pct=float("nan"),
            resolution_pct=0.3,
            checksum_ok=True,
            canary_noisy=False,
            reason="line1\nline2|x",
            details={},
        )
        text = format_gate_markdown([decision], None)
        assert "a\\|b" in text
        assert "line1 line2\\|x" in text
        assert "n/a" in text

    def test_formats_infinite_speedup(self) -> None:
        decision = GateDecision(
            candidate_name="cand",
            verdict=GateVerdict.REJECT_REGRESSION.value,
            stage_reached="P2",
            speedup_pct=-math.inf,
            resolution_pct=0.3,
            checksum_ok=True,
            canary_noisy=False,
            reason="zero baseline",
            details={},
        )
        text = format_gate_markdown([decision], None)
        assert "-inf%" in text
