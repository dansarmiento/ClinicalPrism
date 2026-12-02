"""Family 4 tests: Gilbert (1987) Mann-Kendall + Theil-Sen CI & Rolling MAD Z-score anomalies."""

from __future__ import annotations

import math

import pytest

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import StatGuardrail, StatTestFamily

HASH = "d" * 64


def test_mann_kendall_and_theil_sen_exact_monotonic_and_tied_gold() -> None:
    """Exact tie-corrected Mann-Kendall S, Var(S), Z, p, and Theil-Sen slope + Gilbert CI."""
    # Linear increasing series with one exact tie pair (values at t=4,5 both equal 18.0)
    # T = 12 periods (2024-01..2024-12)
    vals = (10.0, 12.0, 14.0, 16.0, 18.0, 18.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0)
    months = tuple(f"2024-{m:02d}" for m in range(1, 13))
    # Pass intentionally in DESC order to verify chronological sorting
    rows = tuple(reversed(list(zip(months, vals, strict=True))))

    results = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000_person_months"),
            rows=rows,
        )
    )
    assert len(results) == 2
    mk, mad = results
    assert mk.test_family == StatTestFamily.MANN_KENDALL
    assert mad.test_family == StatTestFamily.MAD_ANOMALY

    # Hand calculation: C(12, 2) = 66 pairs, 1 tied pair (18, 18) -> S = 65
    # Var(S) = (12*11*29 - 2*1*9) / 18 = (3828 - 18) / 18 = 211.6666667
    # Z = (65 - 1) / sqrt(211.6666667) = 4.3990025
    exp_var_s = (12 * 11 * 29 - 2 * 1 * 9) / 18.0
    exp_z = 64.0 / math.sqrt(exp_var_s)
    assert mk.test_statistic == pytest.approx(exp_z, rel=1e-6)
    assert mk.raw_p_value is not None and mk.raw_p_value < 1e-4
    assert mk.effect_size is not None and mk.ci_95 is not None
    assert mk.effect_size.metric_name == "sens_slope_per_period"
    assert mk.effect_size.value == pytest.approx(2.0, abs=1e-6)
    assert mk.ci_95.lower <= mk.effect_size.value <= mk.ci_95.upper

    # Chronological ASC ordering verified in plotting_arrays
    obs = next(s for s in mk.plotting_arrays if s.series_name == "observed_rate")
    assert obs.x_values == months
    assert mad.raw_p_value is None


def test_rolling_mad_anomaly_spike_detection_and_zero_mad_fallback() -> None:
    """Injected rate spike is flagged by MAD Z-score; flat constant series never divides by zero."""
    months = tuple(f"2023-{m:02d}" for m in range(1, 13))
    # Stable baseline ~10.0 with a single massive spike at month 9 (index 8)
    rates = (10.1, 9.9, 10.2, 9.8, 10.0, 10.1, 9.9, 10.0, 42.0, 10.1, 9.9, 10.0)
    _, mad = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=tuple(zip(months, rates, strict=True)),
        )
    )
    assert mad.raw_p_value is None
    assert mad.effect_size is not None
    assert mad.effect_size.metric_name == "anomaly_count"
    assert mad.effect_size.value == pytest.approx(1.0)
    flag_series = next(s for s in mad.plotting_arrays if s.series_name == "anomaly_flag")
    assert flag_series.y_values[8] == 1.0
    assert sum(v for v in flag_series.y_values if v is not None) == 1.0

    # All-tied constant series (MAD=0, Var(S)=0) -> finite Z=0, MK p-value omitted cleanly
    const_rows = tuple((m, 15.0) for m in months)
    mk_c, mad_c = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=const_rows,
        )
    )
    assert mk_c.raw_p_value is None
    assert "all-tied" in mk_c.parametric_assumption_rationale.lower()
    assert mad_c.effect_size is not None and mad_c.effect_size.value == 0.0
    z_c = next(s for s in mad_c.plotting_arrays if s.series_name == "robust_z_score")
    assert all(v is None or v == 0.0 for v in z_c.y_values)


def test_time_series_small_cell_and_empty_inputs() -> None:
    """Short series (T < 10) enforces SMALL_CELL_BLOCKED on both C7s; empty input never crashes."""
    short_rows = tuple((f"2024-{m:02d}", float(m * 2)) for m in range(1, 8))
    mk_s, mad_s = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=short_rows,
        )
    )
    assert StatGuardrail.SMALL_CELL_BLOCKED in mk_s.guardrails
    assert StatGuardrail.SMALL_CELL_BLOCKED in mad_s.guardrails
    assert mk_s.raw_p_value is None and mk_s.ci_95 is None
    assert mad_s.raw_p_value is None and mad_s.effect_size is None

    mk_e, mad_e = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=(),
        )
    )
    assert mk_e.group_summaries[0].group_label == "empty_cohort"
    assert StatGuardrail.SMALL_CELL_BLOCKED in mk_e.guardrails
    assert StatGuardrail.SMALL_CELL_BLOCKED in mad_e.guardrails


def test_high02_rolling_mad_strictly_prior_and_rounding_jitter_stable() -> None:
    """HIGH-02: Strictly prior history + global scale floor prevent rounding-jitter Z explosions."""
    months = tuple(f"2022-{m:02d}" for m in range(1, 13))
    # Flat segment followed by tiny 0.002 rounding jitter and gentle smooth drift
    rates = (
        71.400,
        71.400,
        71.400,
        71.400,
        71.400,
        71.400,
        71.402,
        71.415,
        71.430,
        71.445,
        71.460,
        71.475,
    )
    _, mad = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000_person_months"),
            rows=tuple(zip(months, rates, strict=True)),
        )
    )
    z_series = next(s for s in mad.plotting_arrays if s.series_name == "robust_z_score")
    # Strictly prior min_periods=3 -> indices 0, 1, 2 have z=None
    assert z_series.y_values[:3] == (None, None, None)
    # Index 6 (71.402 after six 71.400s) has tiny Z due to global scale floor, NOT an anomaly!
    assert z_series.y_values[6] is not None and abs(z_series.y_values[6]) < 0.5
    assert mad.effect_size is not None and mad.effect_size.value == 0.0

    # Genuine shock on an otherwise flat plateau IS detected cleanly without self-masking
    shock_rates = list(rates)
    shock_rates[9] = 82.0
    _, mad_shock = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000_person_months"),
            rows=tuple(zip(months, shock_rates, strict=True)),
        )
    )
    flags = next(s for s in mad_shock.plotting_arrays if s.series_name == "anomaly_flag")
    assert flags.y_values[9] == 1.0
    assert mad_shock.effect_size is not None and mad_shock.effect_size.value >= 1.0


def test_high_a_flat_plateau_resolution_floor_prevents_scale_cancellation() -> None:
    """HIGH-A: Un-ramped flat plateau + 0.001 jitter stays non-anomalous; 5x spike still flags."""
    # 1. T=6 un-ramped flat plateau + 0.001 rounding jitter
    t6_rows = tuple(
        (f"2023-{m:02d}", v) for m, v in enumerate((70.0, 70.0, 70.0, 70.0, 70.0, 70.001), start=1)
    )
    _, mad_t6 = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=t6_rows,
        )
    )
    z_t6 = next(s for s in mad_t6.plotting_arrays if s.series_name == "robust_z_score")
    f_t6 = next(s for s in mad_t6.plotting_arrays if s.series_name == "anomaly_flag")
    assert z_t6.y_values[-1] is not None and abs(z_t6.y_values[-1]) < 3.0
    assert all(f == 0.0 for f in f_t6.y_values)

    # 2. T=12 un-ramped flat plateau + 0.001 rounding jitter
    t12_vals = (70.0,) * 11 + (70.001,)
    t12_rows = tuple((f"2023-{m:02d}", v) for m, v in enumerate(t12_vals, start=1))
    _, mad_t12 = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=t12_rows,
        )
    )
    z_t12 = next(s for s in mad_t12.plotting_arrays if s.series_name == "robust_z_score")
    f_t12 = next(s for s in mad_t12.plotting_arrays if s.series_name == "anomaly_flag")
    assert z_t12.y_values[-1] is not None and abs(z_t12.y_values[-1]) < 3.0
    assert all(f == 0.0 for f in f_t12.y_values)
    assert mad_t12.effect_size is not None and mad_t12.effect_size.value == 0.0

    # 3. 5x spike after flat plateau STILL flags cleanly
    spike_vals = (70.0,) * 8 + (350.0,) + (70.0,) * 3
    spike_rows = tuple((f"2023-{m:02d}", v) for m, v in enumerate(spike_vals, start=1))
    _, mad_spike = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=spike_rows,
        )
    )
    z_sp = next(s for s in mad_spike.plotting_arrays if s.series_name == "robust_z_score")
    f_sp = next(s for s in mad_spike.plotting_arrays if s.series_name == "anomaly_flag")
    assert z_sp.y_values[8] is not None and abs(z_sp.y_values[8]) > 3.0
    assert f_sp.y_values[8] == 1.0

    # 4. All-constant series stays finite with zero anomalies
    const_rows = tuple((f"2023-{m:02d}", 5.0) for m in range(1, 13))
    _, mad_const = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=const_rows,
        )
    )
    z_c = next(s for s in mad_const.plotting_arrays if s.series_name == "robust_z_score")
    assert all(v == 0.0 for v in z_c.y_values[3:])
    assert mad_const.effect_size is not None and mad_const.effect_size.value == 0.0
