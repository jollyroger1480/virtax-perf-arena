"""Tests for virtax_arena.stats."""
from __future__ import annotations

import math

import pytest

from virtax_arena.models import TimingStats
from virtax_arena.stats import (
    compute_timing_stats,
    evaluate_verdict,
    parse_bench_ms,
    parse_bench_ms_all,
    percentile,
    recommended_noise_floor_pct,
    uncertainty_band_pct,
)


def tight(center: float, spread: float = 0.1, count: int = 7) -> TimingStats:
    """A low-noise series around ``center``."""
    offsets = [((index % 3) - 1) * spread for index in range(count)]
    return compute_timing_stats([center + offset for offset in offsets])


class TestPercentile:
    def test_single_sample_is_every_percentile(self) -> None:
        assert percentile([42.0], 0) == 42.0
        assert percentile([42.0], 95) == 42.0
        assert percentile([42.0], 100) == 42.0

    def test_endpoints_are_min_and_max(self) -> None:
        data = [1.0, 2.0, 3.0, 4.0]
        assert percentile(data, 0) == 1.0
        assert percentile(data, 100) == 4.0

    def test_interpolates_between_ranks(self) -> None:
        assert percentile([10.0, 20.0], 50) == pytest.approx(15.0)
        assert percentile([10.0, 11.0, 12.0, 13.0, 14.0], 95) == pytest.approx(13.8)
        assert percentile([1.0, 2.0, 3.0, 4.0], 25) == pytest.approx(1.75)

    def test_exact_rank_needs_no_interpolation(self) -> None:
        assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0

    def test_rejects_empty_and_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            percentile([], 50)
        with pytest.raises(ValueError):
            percentile([1.0], -1)
        with pytest.raises(ValueError):
            percentile([1.0], 100.5)


class TestComputeTimingStats:
    def test_known_values(self) -> None:
        stats = compute_timing_stats([10, 12, 11, 13, 14])
        assert stats.median_ms == 12.0
        assert stats.mean_ms == pytest.approx(12.0)
        assert stats.stdev_ms == pytest.approx(math.sqrt(2.5))
        assert stats.min_ms == 10.0
        assert stats.max_ms == 14.0
        assert stats.p95_ms == pytest.approx(13.8)
        assert stats.iqr_ms == pytest.approx(2.0)
        assert stats.cv_pct == pytest.approx(math.sqrt(2.5) / 12.0 * 100.0)

    def test_preserves_sample_order_and_returns_floats(self) -> None:
        stats = compute_timing_stats([3, 1, 2])
        assert stats.samples_ms == [3.0, 1.0, 2.0]
        assert all(isinstance(value, float) for value in stats.samples_ms)

    def test_does_not_alias_or_mutate_input(self) -> None:
        samples = [5.0, 4.0, 6.0]
        stats = compute_timing_stats(samples)
        samples.append(100.0)
        assert stats.samples_ms == [5.0, 4.0, 6.0]

    def test_single_sample(self) -> None:
        stats = compute_timing_stats([7.5])
        assert stats.median_ms == stats.mean_ms == stats.min_ms == stats.max_ms == stats.p95_ms == 7.5
        assert stats.stdev_ms == 0.0
        assert stats.iqr_ms == 0.0
        assert stats.cv_pct == 0.0

    def test_even_count_median_is_midpoint(self) -> None:
        assert compute_timing_stats([1, 2, 3, 10]).median_ms == 2.5

    def test_identical_samples_have_no_spread(self) -> None:
        stats = compute_timing_stats([4.0] * 6)
        assert stats.stdev_ms == 0.0
        assert stats.iqr_ms == 0.0
        assert stats.cv_pct == 0.0

    def test_all_zero_samples_do_not_divide_by_zero(self) -> None:
        stats = compute_timing_stats([0.0, 0.0, 0.0])
        assert stats.mean_ms == 0.0
        assert stats.cv_pct == 0.0

    def test_median_resists_an_outlier_that_moves_the_mean(self) -> None:
        stats = compute_timing_stats([10, 10, 10, 10, 1000])
        assert stats.median_ms == 10.0
        assert stats.mean_ms == pytest.approx(208.0)
        assert stats.iqr_ms == 0.0
        assert stats.max_ms == 1000.0

    def test_accepts_tuples_and_generators_of_numbers(self) -> None:
        assert compute_timing_stats((1, 2, 3)).median_ms == 2.0
        assert compute_timing_stats(range(1, 6)).median_ms == 3.0

    @pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [float("inf")], [-0.5, 1.0]])
    def test_rejects_unusable_samples(self, bad: list[float]) -> None:
        with pytest.raises(ValueError):
            compute_timing_stats(bad)

    def test_to_dict_round_trips_every_field(self) -> None:
        stats = compute_timing_stats([1, 2, 3])
        assert set(stats.to_dict()) == {
            "samples_ms", "median_ms", "mean_ms", "stdev_ms", "min_ms", "max_ms", "p95_ms", "iqr_ms", "cv_pct",
        }


class TestUncertaintyBand:
    def test_zero_for_noise_free_series(self) -> None:
        flat = compute_timing_stats([10.0] * 5)
        assert uncertainty_band_pct(flat, flat) == 0.0

    def test_grows_with_spread(self) -> None:
        calm = uncertainty_band_pct(tight(100, 0.1), tight(100, 0.1))
        rough = uncertainty_band_pct(tight(100, 5.0), tight(100, 5.0))
        assert 0.0 < calm < rough

    def test_combines_both_sides_in_quadrature(self) -> None:
        noisy = tight(100, 4.0)
        flat = compute_timing_stats([100.0] * 7)
        one_sided = uncertainty_band_pct(noisy, flat)
        assert one_sided == pytest.approx(uncertainty_band_pct(flat, noisy))
        assert uncertainty_band_pct(noisy, noisy) == pytest.approx(one_sided * math.sqrt(2))

    def test_a_lone_outlier_still_widens_the_band(self) -> None:
        # IQR is blind to a single outlier; the standard-error term is not.
        spiky = compute_timing_stats([10, 10, 10, 10, 10, 10, 60])
        assert spiky.iqr_ms == 0.0
        assert uncertainty_band_pct(spiky, compute_timing_stats([10.0] * 7)) > 0.0

    def test_zero_median_contributes_nothing(self) -> None:
        zero = compute_timing_stats([0.0, 0.0])
        assert uncertainty_band_pct(zero, zero) == 0.0


class TestEvaluateVerdict:
    def test_clear_win(self) -> None:
        speedup, verdict = evaluate_verdict(tight(100), tight(50))
        assert speedup == pytest.approx(2.0, rel=1e-3)
        assert verdict == "win"

    def test_clear_regression(self) -> None:
        speedup, verdict = evaluate_verdict(tight(100), tight(200))
        assert speedup == pytest.approx(0.5, rel=1e-3)
        assert verdict == "regression"

    def test_identical_series_are_neutral(self) -> None:
        stats = tight(100)
        assert evaluate_verdict(stats, stats) == (1.0, "neutral")

    def test_speedup_is_ratio_of_medians_not_means(self) -> None:
        baseline = compute_timing_stats([100, 100, 100, 100, 5000])
        candidate = compute_timing_stats([50, 50, 50, 50, 50])
        speedup, _ = evaluate_verdict(baseline, candidate)
        assert speedup == pytest.approx(2.0)

    def test_difference_inside_noise_floor_is_neutral(self) -> None:
        flat_base = compute_timing_stats([100.0] * 5)
        assert evaluate_verdict(flat_base, compute_timing_stats([99.0] * 5))[1] == "neutral"
        assert evaluate_verdict(flat_base, compute_timing_stats([101.0] * 5))[1] == "neutral"

    def test_difference_just_beyond_noise_floor_counts(self) -> None:
        flat_base = compute_timing_stats([100.0] * 5)
        assert evaluate_verdict(flat_base, compute_timing_stats([98.0] * 5))[1] == "win"
        assert evaluate_verdict(flat_base, compute_timing_stats([102.0] * 5))[1] == "regression"

    def test_noise_floor_is_configurable(self) -> None:
        flat_base = compute_timing_stats([100.0] * 5)
        faster = compute_timing_stats([96.0] * 5)
        assert evaluate_verdict(flat_base, faster, noise_floor_pct=1.5)[1] == "win"
        assert evaluate_verdict(flat_base, faster, noise_floor_pct=10.0)[1] == "neutral"
        assert evaluate_verdict(flat_base, faster, noise_floor_pct=0.0)[1] == "win"

    def test_noisy_series_need_a_bigger_gap_than_the_noise_floor(self) -> None:
        baseline = compute_timing_stats([80, 100, 120, 90, 110])
        candidate = compute_timing_stats([75, 95, 115, 85, 105])
        speedup, verdict = evaluate_verdict(baseline, candidate)
        assert speedup == pytest.approx(100 / 95)
        assert (speedup - 1) * 100 > 1.5  # beats the floor alone...
        assert verdict == "neutral"  # ...but not the uncertainty band

    def test_same_gap_is_a_win_once_the_noise_is_gone(self) -> None:
        assert evaluate_verdict(tight(100), tight(95))[1] == "win"

    def test_noisy_slowdown_is_neutral_but_large_one_is_regression(self) -> None:
        baseline = compute_timing_stats([80, 100, 120, 90, 110])
        assert evaluate_verdict(baseline, compute_timing_stats([85, 105, 125, 95, 115]))[1] == "neutral"
        assert evaluate_verdict(baseline, compute_timing_stats([160, 200, 240, 180, 220]))[1] == "regression"

    def test_win_and_regression_are_judged_symmetrically(self) -> None:
        fast, slow = tight(100), tight(130)
        up, up_verdict = evaluate_verdict(slow, fast)
        down, down_verdict = evaluate_verdict(fast, slow)
        assert up == pytest.approx(1 / down)
        assert (up_verdict, down_verdict) == ("win", "regression")

    def test_zero_candidate_median(self) -> None:
        zero = compute_timing_stats([0.0, 0.0, 0.0])
        speedup, verdict = evaluate_verdict(tight(100), zero)
        assert speedup == math.inf
        assert verdict == "win"

    def test_both_medians_zero_is_neutral(self) -> None:
        zero = compute_timing_stats([0.0, 0.0, 0.0])
        assert evaluate_verdict(zero, zero) == (1.0, "neutral")

    def test_zero_baseline_median_is_a_regression(self) -> None:
        zero = compute_timing_stats([0.0, 0.0, 0.0])
        speedup, verdict = evaluate_verdict(zero, tight(100))
        assert speedup == 0.0
        assert verdict == "regression"

    def test_single_sample_series_fall_back_to_the_noise_floor(self) -> None:
        one = compute_timing_stats([100.0])
        assert evaluate_verdict(one, compute_timing_stats([90.0]))[1] == "win"
        assert evaluate_verdict(one, compute_timing_stats([99.5]))[1] == "neutral"

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
    def test_rejects_bad_noise_floor(self, bad: float) -> None:
        with pytest.raises(ValueError):
            evaluate_verdict(tight(100), tight(100), noise_floor_pct=bad)

    def test_returns_plain_tuple_of_float_and_str(self) -> None:
        result = evaluate_verdict(tight(100), tight(80))
        assert isinstance(result, tuple) and len(result) == 2
        assert isinstance(result[0], float) and isinstance(result[1], str)


class TestParseBenchMsAll:
    def test_extracts_all_valid_values_in_order(self) -> None:
        text = "warming\nBENCH_MS=12.5\nnoise\n  BENCH_MS = 7  \nBENCH_MS=1.5e2\nBENCH_MS=.5\r\nBENCH_MS=0\n"
        assert parse_bench_ms_all(text) == [12.5, 7.0, 150.0, 0.5, 0.0]

    def test_skips_unusable_values(self) -> None:
        text = "BENCH_MS=10\nBENCH_MS=bad\nBENCH_MS=-4\nBENCH_MS=1e999\nXBENCH_MS=5\nBENCH_MS=20.25\n"
        assert parse_bench_ms_all(text) == [10.0, 20.25]
        assert parse_bench_ms(text) == 20.25

    def test_parse_bench_ms_preserves_last_match_strictness(self) -> None:
        assert parse_bench_ms("BENCH_MS=10\nBENCH_MS=1e999\n") is None
        assert parse_bench_ms_all("BENCH_MS=10\nBENCH_MS=1e999\n") == [10.0]

    def test_empty_output(self) -> None:
        assert parse_bench_ms_all("") == []
        assert parse_bench_ms_all("no marker") == []


class TestRecommendedNoiseFloor:
    @pytest.mark.parametrize(
        ("samples", "expected"),
        [(5, 3.69), (7, 3.12), (15, 2.13), (30, 1.50), (480, 0.38)],
    )
    def test_matches_power_table_at_cv_166(self, samples: int, expected: float) -> None:
        assert recommended_noise_floor_pct(1.66, 1.66, samples) == pytest.approx(expected, abs=0.01)

    def test_zero_cv_returns_zero(self) -> None:
        assert recommended_noise_floor_pct(0.0, 0.0, 15) == 0.0

    @pytest.mark.parametrize(("cv_a", "cv_b"), [(-1.0, 1.0), (1.0, float("nan")), (float("inf"), 1.0)])
    def test_rejects_invalid_cv(self, cv_a: float, cv_b: float) -> None:
        with pytest.raises(ValueError):
            recommended_noise_floor_pct(cv_a, cv_b, 5)
