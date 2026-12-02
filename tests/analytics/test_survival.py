"""Family 3 tests: Freireich/Gehan (1963) KM + Log-Rank gold fixture, Peto HR, and edge cases."""

from __future__ import annotations

import math

import pytest

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import StatGuardrail, StatTestFamily

HASH = "c" * 64

# Classic Freireich / Gehan (1963) 6-MP vs Placebo acute leukemia remission dataset (21 vs 21)
_SIX_MP_TIMES = (6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35)
_SIX_MP_EVENTS = (1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0)
_PLACEBO_TIMES = (1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23)
_PLACEBO_EVENTS = (1,) * 21


def test_freireich_gehan_1963_km_and_log_rank_gold_fixture() -> None:
    """Freireich/Gehan (1963) dataset matches published KM medians, log-log CIs, chi2, and HR."""
    rows = tuple(
        [("6-MP", t, e) for t, e in zip(_SIX_MP_TIMES, _SIX_MP_EVENTS, strict=True)]
        + [("Placebo", t, e) for t, e in zip(_PLACEBO_TIMES, _PLACEBO_EVENTS, strict=True)]
    )
    results = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=rows,
        )
    )
    assert len(results) == 1
    res = results[0]

    assert res.test_family == StatTestFamily.KAPLAN_MEIER_LOG_RANK
    # n=21 per arm -> LOW_POWER + OBSERVATIONAL_NON_CAUSAL
    assert res.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL, StatGuardrail.LOW_POWER)

    by_arm = {g.group_label: g for g in res.group_summaries}
    assert by_arm["6-MP"].n == 21
    assert by_arm["Placebo"].n == 21
    # Exact published KM medians: 6-MP = 23.0, Placebo = 8.0
    assert by_arm["6-MP"].median == pytest.approx(23.0)
    assert by_arm["Placebo"].median == pytest.approx(8.0)

    # Exact published Mantel-Haenszel Log-Rank chi2 = 16.7929, p = 4.169e-5
    assert res.test_statistic == pytest.approx(16.7929, abs=1e-3)
    assert res.raw_p_value == pytest.approx(4.169e-5, rel=1e-2)

    # Mantel-Haenszel log-rank HR (6-MP vs Placebo) < 1.0, finite 95% CI
    assert res.effect_size is not None and res.ci_95 is not None
    assert res.effect_size.metric_name == "hazard_ratio"
    assert 0.15 < res.effect_size.value < 0.40
    assert 0.0 < res.ci_95.lower < res.effect_size.value < res.ci_95.upper < 1.0

    # Verify KM plotting series contract (step curves, at-risk, median survival)
    series_map = {s.series_name: s for s in res.plotting_arrays}
    assert {
        "km_survival:6-MP",
        "km_at_risk:6-MP",
        "km_survival:Placebo",
        "km_at_risk:Placebo",
        "km_median_survival",
    }.issubset(series_map)

    km_mp = series_map["km_survival:6-MP"]
    assert km_mp.x_values[0] == 0.0 and km_mp.y_values[0] == 1.0
    # At t=6 (3 events out of 21 at risk): S(6) = 18/21 = 0.857143
    t6_idx = km_mp.x_values.index(6.0)
    assert km_mp.y_values[t6_idx] == pytest.approx(18.0 / 21.0, rel=1e-6)
    for y_v, lo_v, hi_v in zip(km_mp.y_values, km_mp.lower_ci, km_mp.upper_ci, strict=True):
        assert y_v is not None and lo_v is not None and hi_v is not None
        assert 0.0 <= lo_v <= y_v <= hi_v <= 1.0

    med_series = series_map["km_median_survival"]
    assert med_series.x_values == ("6-MP", "Placebo")
    assert med_series.y_values == (pytest.approx(23.0), pytest.approx(8.0))


def test_survival_unreached_km_median_is_none_and_zero_event_arm_peto_hr_finite() -> None:
    """Arm with 0 events has KM median=None and still yields finite Peto HR vs event arm."""
    rows = tuple(
        [("ZeroEventArm", 100.0 + i, 0) for i in range(30)]
        + [("EventArm", 10.0 + i * 3.0, 1 if i < 20 else 0) for i in range(30)]
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=rows,
        )
    )[0]
    by_arm = {g.group_label: g for g in res.group_summaries}
    assert by_arm["ZeroEventArm"].median is None  # True KM median never reached
    assert by_arm["EventArm"].median is not None
    assert res.raw_p_value is not None and res.raw_p_value < 0.001
    assert res.effect_size is not None and res.ci_95 is not None
    assert math.isfinite(res.effect_size.value) and res.effect_size.value > 0.0
    assert 0.0 < res.ci_95.lower <= res.effect_size.value <= res.ci_95.upper


def test_survival_three_arm_omnibus_and_pairwise_bh_fdr() -> None:
    """3-arm survival emits omnibus log_rank_cramers_v + 3 pairwise Peto HR BH-FDR C7s."""
    rows = tuple(
        [("Arm_A", 5.0 + i, 1) for i in range(30)]
        + [("Arm_B", 30.0 + i, 1 if i % 2 == 0 else 0) for i in range(30)]
        + [("Arm_C", 80.0 + i, 1 if i % 5 == 0 else 0) for i in range(30)]
    )
    results = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=rows,
        )
    )
    assert len(results) == 4
    omnibus, *pairs = results
    assert omnibus.effect_size is not None and omnibus.ci_95 is not None
    assert omnibus.effect_size.metric_name == "log_rank_cramers_v"
    assert 0.0 <= omnibus.ci_95.lower <= omnibus.effect_size.value <= omnibus.ci_95.upper <= 1.0
    assert omnibus.raw_p_value is not None and omnibus.raw_p_value < 1e-4
    assert all(p.fdr_adjusted_p_value is not None for p in pairs)
    assert all(
        p.effect_size is not None and p.effect_size.metric_name == "hazard_ratio" for p in pairs
    )


def test_survival_single_arm_all_censored_small_cell_and_empty() -> None:
    """Single-arm, all-censored, small-cell, negative durations, and empty inputs stay valid."""
    # Single-arm descriptive KM
    one_arm = tuple((10.0 + i, 1 if i < 15 else 0) for i in range(30))
    res_one = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("duration_days", "event_flag"),
            rows=one_arm,
        )
    )[0]
    assert res_one.raw_p_value is None
    assert res_one.group_summaries[0].group_label == "All Cohort"

    # All-censored (zero events across both arms)
    all_cens = tuple(
        [("A", 50.0 + i, 0) for i in range(15)] + [("B", 60.0 + i, 0) for i in range(15)]
    )
    res_cens = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=all_cens,
        )
    )[0]
    assert res_cens.raw_p_value is None
    assert "Zero observed events" in res_cens.parametric_assumption_rationale

    # Small cell + negative duration filtering
    small_rows = tuple(
        [("A", 10.0 + i, 1) for i in range(6)]
        + [("A", -5.0, 1)]
        + [("B", 20.0 + i, 1) for i in range(15)]
    )
    res_small = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=small_rows,
        )
    )[0]
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_small.guardrails
    assert res_small.raw_p_value is None
    assert "Dropped 1 negative-duration" in res_small.parametric_assumption_rationale

    # Empty input
    res_empty = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=(),
        )
    )[0]
    assert res_empty.group_summaries[0].group_label == "empty_cohort"
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_empty.guardrails


def test_critical02_imbalanced_arms_mantel_haenszel_hr_no_blowup() -> None:
    """CRITICAL-02: Strongly imbalanced arms (112 vs 2705) yield realistic finite MH HR."""
    # High-hazard small arm (n=112, 85 events) vs large low-hazard arm (n=2705, 180 events)
    rows = tuple(
        [("furosemide", float(20 + (i % 45) * 20), 1 if i < 85 else 0) for i in range(112)]
        + [("lisinopril", float(20 + (i % 45) * 20), 1 if i < 180 else 0) for i in range(2705)]
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=rows,
            expected_groups=("furosemide", "lisinopril"),
        )
    )[0]
    assert res.effect_size is not None and res.ci_95 is not None
    # True hazard ratio is ~15-25x (whereas Peto exp((O-E)/V) diverges to >1e10!)
    assert 5.0 < res.effect_size.value < 40.0
    assert 1.0 < res.ci_95.lower < res.effect_size.value < res.ci_95.upper < 60.0
    assert [g.group_label for g in res.group_summaries] == ["furosemide", "lisinopril"]


def test_critical03_and_medium02_zero_arm_dropout_and_terminal_bc_upper_ci() -> None:
    """CRITICAL-03 & MEDIUM-02: Absent arm blocks p-value; terminal drop keeps upper_ci=None."""
    # 3 expected arms where Arm3 has 0 rows -> SMALL_CELL_BLOCKED
    rows = tuple(
        [("DrugA", 20.0 + i, 1) for i in range(20)] + [("DrugB", 40.0 + i, 1) for i in range(20)]
    )
    res_zero = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=rows,
            expected_groups=("DrugB", "DrugA", "DrugC_Empty"),
        )
    )[0]
    assert [g.group_label for g in res_zero.group_summaries] == ["DrugB", "DrugA", "DrugC_Empty"]
    assert res_zero.group_summaries[2].n == 0
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_zero.guardrails
    assert res_zero.raw_p_value is None

    # MEDIUM-02: Upper log-log band stays > 0.5 until final uncensored event (d_i == n_risk)
    # 10 subjects: 8 censored early before t=100, then 2 events at t=100 and t=200
    bc_rows = tuple(
        [("All", float(10 + i * 5), 0) for i in range(8)] + [("All", 100.0, 1), ("All", 200.0, 1)]
    )
    res_bc = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=bc_rows,
        )
    )[0]
    med_s = next(s for s in res_bc.plotting_arrays if s.series_name == "km_median_survival")
    assert med_s.y_values[0] == pytest.approx(150.0)
    assert med_s.upper_ci[0] is None
