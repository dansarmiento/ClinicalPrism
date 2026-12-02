"""Family 2 tests: 2x2 & RxC Chi-Square/Fisher Exact, OR/RR CIs, Haldane-Anscombe, dual inputs."""

from __future__ import annotations

import math

import pytest

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import StatGuardrail, StatTestFamily

HASH = "b" * 64


def test_agresti_physicians_health_study_2x2_gold_fixture() -> None:
    """Agresti Physicians' Health Study 2x2 table matches exact Pearson chi2, OR, RR, and CIs."""
    # Aspirin: 104 MI / 10933 No MI (n=11037); Placebo: 189 MI / 10845 No MI (n=11034)
    rows = (
        ("Aspirin", "event", 104),
        ("Aspirin", "no_event", 10933),
        ("Placebo", "event", 189),
        ("Placebo", "no_event", 10845),
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label", "person_count"),
            rows=rows,
        )
    )[0]

    assert res.test_family == StatTestFamily.CHI_SQUARE
    assert res.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)
    # Published exact Pearson chi2 = 25.0139
    assert res.test_statistic == pytest.approx(25.0139, abs=1e-3)
    assert res.raw_p_value == pytest.approx(5.692e-7, rel=1e-2)
    assert res.effect_size is not None and res.ci_95 is not None
    assert res.effect_size.metric_name == "odds_ratio"
    # Exact OR = (104 * 10845) / (10933 * 189) = 0.545343
    exp_or = (104 * 10845) / (10933 * 189)
    assert res.effect_size.value == pytest.approx(exp_or, rel=1e-6)
    assert res.ci_95.lower < res.effect_size.value < res.ci_95.upper

    # Verify explicit 2x2 orientation disclosure
    assert "exposed='Aspirin' vs reference='Placebo'" in res.parametric_assumption_rationale
    assert "positive_event='event' vs negative='no_event'" in res.parametric_assumption_rationale

    # Verify risk_metrics series has both OR and RR
    risk = next(s for s in res.plotting_arrays if s.series_name == "risk_metrics")
    assert risk.x_values == ("odds_ratio", "relative_risk")
    exp_rr = (104 / 11037) / (189 / 11034)
    assert risk.y_values[0] == pytest.approx(exp_or, rel=1e-6)
    assert risk.y_values[1] == pytest.approx(exp_rr, rel=1e-6)
    assert risk.lower_ci[1] is not None and risk.upper_ci[1] is not None
    assert risk.lower_ci[1] < exp_rr < risk.upper_ci[1]


def test_fisher_exact_and_haldane_anscombe_zero_cell_finite() -> None:
    """Small expected cell routes to FISHER_EXACT; zero cell uses Haldane-Anscombe +0.5 for CI."""
    # Exposed: 0 events, 20 non-events (n=20); Control: 6 events, 14 non-events (n=20)
    # Min expected cell = 20 * 6 / 40 = 3.0 < 5.0 -> FISHER_EXACT
    rows = (
        ("Drug_X", True, 0),
        ("Drug_X", False, 20),
        ("Control", True, 6),
        ("Control", False, 14),
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_flag", "person_count"),
            rows=rows,
        )
    )[0]
    assert res.test_family == StatTestFamily.FISHER_EXACT
    assert StatGuardrail.LOW_POWER in res.guardrails
    assert res.raw_p_value is not None and res.raw_p_value == pytest.approx(0.02016, abs=1e-3)
    assert res.effect_size is not None and res.ci_95 is not None
    # Haldane-Anscombe OR = (0.5 * 14.5) / (20.5 * 6.5) = 0.054409
    exp_ha_or = (0.5 * 14.5) / (20.5 * 6.5)
    assert res.effect_size.value == pytest.approx(exp_ha_or, rel=1e-6)
    assert math.isfinite(res.ci_95.lower) and math.isfinite(res.ci_95.upper)
    assert 0.0 < res.ci_95.lower < res.effect_size.value < res.ci_95.upper
    assert "Haldane-Anscombe +0.5" in res.parametric_assumption_rationale


def test_dual_input_preaggregated_vs_patient_level_exact_parity() -> None:
    """Pre-aggregated count table and patient-level rows produce identical statistics and CIs."""
    agg_rows = (
        ("Exposed", "Yes", 25),
        ("Exposed", "No", 75),
        ("Unexposed", "Yes", 10),
        ("Unexposed", "No", 90),
    )
    patient_rows = tuple(
        [("Exposed", "Yes")] * 25
        + [("Exposed", "No")] * 75
        + [("Unexposed", "Yes")] * 10
        + [("Unexposed", "No")] * 90
    )
    res_agg = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label", "person_count"),
            rows=agg_rows,
        )
    )[0]
    res_pat = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label"),
            rows=patient_rows,
        )
    )[0]
    assert res_agg.test_family == res_pat.test_family == StatTestFamily.CHI_SQUARE
    assert res_agg.test_statistic == pytest.approx(res_pat.test_statistic, rel=1e-12)
    assert res_agg.raw_p_value == pytest.approx(res_pat.raw_p_value, rel=1e-12)
    assert res_agg.effect_size == res_pat.effect_size
    assert res_agg.ci_95 == res_pat.ci_95
    assert res_agg.plotting_arrays == res_pat.plotting_arrays


def test_rxc_chi_square_cramers_v_bounded_ci() -> None:
    """RxC (3x3) contingency table emits CHI_SQUARE + Cramer's V with bounded [0, 1] 95% CI."""
    rows = (
        ("Age_18_44", "Low", 40),
        ("Age_18_44", "Med", 20),
        ("Age_18_44", "High", 10),
        ("Age_45_64", "Low", 25),
        ("Age_45_64", "Med", 30),
        ("Age_45_64", "High", 25),
        ("Age_65_plus", "Low", 10),
        ("Age_65_plus", "Med", 25),
        ("Age_65_plus", "High", 45),
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("age_band", "outcome", "person_count"),
            rows=rows,
        )
    )[0]
    assert res.test_family == StatTestFamily.CHI_SQUARE
    assert res.effect_size is not None and res.ci_95 is not None
    assert res.effect_size.metric_name == "cramers_v"
    assert 0.0 <= res.ci_95.lower <= res.effect_size.value <= res.ci_95.upper <= 1.0
    # HIGH-04: General RxC (C >= 3) leaves GroupSummaryStats.mean=None
    assert all(g.mean is None and g.sd is None for g in res.group_summaries)
    prop = next(s for s in res.plotting_arrays if s.series_name == "group_proportion_ci")
    assert len(prop.x_values) == 9
    assert all(" | " in str(lbl) for lbl in prop.x_values)


def test_high04_rx2_binary_mean_and_critical03_expected_zero_arm() -> None:
    """HIGH-04 & CRITICAL-03: Rx2 binary tables report event share; missing arm blocks p-value."""
    rx2_rows = (
        ("Arm_1", "event", 10),
        ("Arm_1", "no_event", 90),
        ("Arm_2", "event", 30),
        ("Arm_2", "no_event", 70),
        ("Arm_3", "event", 50),
        ("Arm_3", "no_event", 50),
    )
    res_rx2 = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label", "person_count"),
            rows=rx2_rows,
            expected_groups=("Arm_3", "Arm_1", "Arm_2"),
        )
    )[0]
    assert [g.group_label for g in res_rx2.group_summaries] == ["Arm_3", "Arm_1", "Arm_2"]
    assert res_rx2.group_summaries[0].mean == pytest.approx(0.5)
    assert res_rx2.group_summaries[1].mean == pytest.approx(0.1)
    assert res_rx2.group_summaries[2].mean == pytest.approx(0.3)

    # Absent expected group materializes n=0 -> SMALL_CELL_BLOCKED
    res_zero = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label", "person_count"),
            rows=rx2_rows[:4],
            expected_groups=("Arm_1", "Arm_2", "MissingArm"),
        )
    )[0]
    assert res_zero.group_summaries[2].group_label == "MissingArm"
    assert res_zero.group_summaries[2].n == 0
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_zero.guardrails
    assert res_zero.raw_p_value is None


def test_categorical_small_cell_and_degenerate_tables() -> None:
    """Small-cell arm omits risk_metrics/p-value; 1-outcome / zero-col-sum tables never crash."""
    small_rows = (("A", 1, 3), ("A", 0, 4), ("B", 1, 10), ("B", 0, 20))
    res_small = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_flag", "person_count"),
            rows=small_rows,
        )
    )[0]
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_small.guardrails
    assert res_small.raw_p_value is None
    assert all(s.series_name != "risk_metrics" for s in res_small.plotting_arrays)

    # Single outcome level (all 0s -> zero column sum for positive event)
    one_outcome = (("A", "No", 30), ("B", "No", 35))
    res_degen = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label", "person_count"),
            rows=one_outcome,
        )
    )[0]
    assert res_degen.raw_p_value is None
    assert res_degen.test_statistic is None
    assert "Degenerate contingency table" in res_degen.parametric_assumption_rationale

    # Empty input
    res_empty = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label"),
            rows=(),
        )
    )[0]
    assert res_empty.group_summaries[0].group_label == "empty_cohort"
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_empty.guardrails
