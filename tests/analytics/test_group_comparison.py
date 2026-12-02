"""Family 1 tests: Welch t, Mann-Whitney U, ANOVA, Kruskal-Wallis, BH-FDR, and bounded CIs."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.analytics.guardrails import (
    ncf_eta_squared_ci_95,
    ncx2_bounded_effect_ci_95,
    newcombe_rank_biserial_ci_95,
)
from engine.contracts import StatGuardrail, StatTestFamily

HASH = "a" * 64


def test_two_group_parametric_welch_t_gold_fixture() -> None:
    """Symmetric normal 2-arm cohort routes to WELCH_T_TEST with exact textbook statistics."""
    rng = np.random.default_rng(12345)
    arm_a = rng.normal(loc=7.1, scale=0.8, size=45)
    arm_b = rng.normal(loc=7.9, scale=1.1, size=40)

    rows = tuple(
        [("Metformin", float(v)) for v in arm_a] + [("Sulfonylurea", float(v)) for v in arm_b]
    )
    req = StatisticalComputeRequest(
        family=AnalyticsFamily.GROUP_COMPARISON,
        query_hash=HASH,
        column_names=("arm_label", "value_as_number"),
        rows=rows,
    )
    results = compute_statistical_results(req)
    assert len(results) == 1
    res = results[0]

    assert res.test_family == StatTestFamily.WELCH_T_TEST
    assert res.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)
    assert res.fdr_adjusted_p_value is None

    exp_t, exp_p = stats.ttest_ind(arm_a, arm_b, equal_var=False)
    s_welch = math.sqrt(0.5 * (float(np.var(arm_a, ddof=1)) + float(np.var(arm_b, ddof=1))))
    exp_d = (float(np.mean(arm_a)) - float(np.mean(arm_b))) / s_welch
    assert res.test_statistic == pytest.approx(float(exp_t), rel=1e-9)
    assert res.raw_p_value == pytest.approx(float(exp_p), rel=1e-9)
    assert res.effect_size is not None
    assert res.effect_size.metric_name == "cohens_d"
    assert res.effect_size.value == pytest.approx(exp_d, rel=1e-9)
    assert res.ci_95 is not None
    assert res.ci_95.lower < res.effect_size.value < res.ci_95.upper

    series_names = {s.series_name for s in res.plotting_arrays}
    assert {
        "group_mean_ci",
        "group_median_iqr",
        "group_whiskers",
        "group_density:Metformin",
        "group_density:Sulfonylurea",
    }.issubset(series_names)


def test_two_group_skewed_mann_whitney_and_complete_separation() -> None:
    """Skewed 2-arm cohort routes to MANN_WHITNEY_U; complete separation stays finite in [-1, 1]."""
    rng = np.random.default_rng(7)
    arm_a = rng.exponential(scale=2.0, size=35)
    arm_b = rng.exponential(scale=8.0, size=35) + 1.5

    req = StatisticalComputeRequest(
        family=AnalyticsFamily.GROUP_COMPARISON,
        query_hash=HASH,
        column_names=("arm_label", "value_as_number"),
        rows=tuple([("Arm_A", float(v)) for v in arm_a] + [("Arm_B", float(v)) for v in arm_b]),
    )
    res = compute_statistical_results(req)[0]
    assert res.test_family == StatTestFamily.MANN_WHITNEY_U
    exp_u, exp_p = stats.mannwhitneyu(arm_a, arm_b, alternative="two-sided", method="auto")
    exp_r = (2.0 * float(exp_u)) / (35 * 35) - 1.0
    assert res.test_statistic == pytest.approx(float(exp_u), rel=1e-9)
    assert res.raw_p_value == pytest.approx(float(exp_p), rel=1e-9)
    assert res.effect_size is not None and res.ci_95 is not None
    assert res.effect_size.metric_name == "rank_biserial_r"
    assert res.effect_size.value == pytest.approx(exp_r, rel=1e-9)
    assert res.effect_size.value < 0.0  # Arm_A < Arm_B orientation preserved
    assert -1.0 <= res.ci_95.lower <= res.effect_size.value <= res.ci_95.upper <= 1.0

    # Complete separation (+1.0 and -1.0) on skewed arms: zero atanh overflow, orientation preserved
    sep_pos = tuple(
        [("Arm_A", 100.0 + float(2**i)) for i in range(15)]
        + [("Arm_B", float(i)) for i in range(15)]
    )
    res_pos = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=sep_pos,
        )
    )[0]
    assert res_pos.test_family == StatTestFamily.MANN_WHITNEY_U
    assert res_pos.effect_size is not None and res_pos.ci_95 is not None
    assert res_pos.effect_size.value == pytest.approx(1.0)
    assert -1.0 <= res_pos.ci_95.lower < 1.0 and res_pos.ci_95.upper == pytest.approx(1.0)

    ci_neg = newcombe_rank_biserial_ci_95(0.0, 15, 15)
    assert ci_neg.lower == pytest.approx(-1.0) and -1.0 < ci_neg.upper <= 1.0


def test_large_symmetric_cohort_uses_clt_gate_not_shapiro() -> None:
    """Large symmetric uniform cohort (n=500) passes CLT+skewness gate -> WELCH_T_TEST."""
    rng = np.random.default_rng(99)
    arm_a = rng.uniform(5.0, 9.0, size=500)
    arm_b = rng.uniform(5.5, 9.5, size=500)
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=tuple([("A", float(v)) for v in arm_a] + [("B", float(v)) for v in arm_b]),
        )
    )[0]
    assert res.test_family == StatTestFamily.WELCH_T_TEST
    assert "clt_normal=True" in res.parametric_assumption_rationale


def test_three_group_anova_and_bh_fdr_pairwise_posthoc() -> None:
    """3-arm homoscedastic normal cohort emits omnibus ANOVA + 3 BH-FDR Welch post-hoc C7s."""
    rng = np.random.default_rng(2025)
    g1 = rng.normal(7.0, 0.8, size=40)
    g2 = rng.normal(7.6, 0.8, size=40)
    g3 = rng.normal(8.4, 0.8, size=40)
    rows = tuple(
        [("Arm_1", float(v)) for v in g1]
        + [("Arm_2", float(v)) for v in g2]
        + [("Arm_3", float(v)) for v in g3]
    )
    results = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=rows,
        )
    )
    assert len(results) == 4
    omnibus, *pairs = results
    assert omnibus.test_family == StatTestFamily.ANOVA
    assert omnibus.fdr_adjusted_p_value is None
    exp_f, exp_p = stats.f_oneway(g1, g2, g3)
    assert omnibus.test_statistic == pytest.approx(float(exp_f), rel=1e-9)
    assert omnibus.raw_p_value == pytest.approx(float(exp_p), rel=1e-9)
    assert omnibus.effect_size is not None and omnibus.ci_95 is not None
    assert omnibus.effect_size.metric_name == "eta_squared"
    assert 0.0 <= omnibus.ci_95.lower <= omnibus.effect_size.value <= omnibus.ci_95.upper <= 1.0

    raw_ps = [p.raw_p_value for p in pairs]
    assert all(p is not None for p in raw_ps)
    expected_fdr = stats.false_discovery_control(np.asarray(raw_ps, dtype=float), method="bh")
    for pair_res, exp_adj in zip(pairs, expected_fdr, strict=True):
        assert pair_res.test_family == StatTestFamily.WELCH_T_TEST
        assert pair_res.fdr_adjusted_p_value == pytest.approx(float(exp_adj), rel=1e-9)


def test_three_group_heteroscedastic_routes_to_kruskal_wallis() -> None:
    """3-arm cohort violating Levene equal-variance routes to KRUSKAL_WALLIS + MWU BH-FDR."""
    rng = np.random.default_rng(42)
    g1 = rng.normal(10.0, 0.2, size=40)
    g2 = rng.normal(11.0, 3.0, size=40)
    g3 = rng.normal(12.5, 6.0, size=40)
    rows = tuple(
        [("A", float(v)) for v in g1]
        + [("B", float(v)) for v in g2]
        + [("C", float(v)) for v in g3]
    )
    results = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=rows,
        )
    )
    assert len(results) == 4
    omnibus, *pairs = results
    assert omnibus.test_family == StatTestFamily.KRUSKAL_WALLIS
    assert "equal_var=False" in omnibus.parametric_assumption_rationale
    assert omnibus.effect_size is not None and omnibus.ci_95 is not None
    assert omnibus.effect_size.metric_name == "epsilon_squared"
    assert 0.0 <= omnibus.ci_95.lower <= omnibus.effect_size.value <= omnibus.ci_95.upper <= 1.0
    assert all(p.test_family == StatTestFamily.MANN_WHITNEY_U for p in pairs)
    assert all(p.fdr_adjusted_p_value is not None for p in pairs)


@pytest.mark.parametrize(
    ("f_stat", "df1", "df2"),
    [(0.01, 2, 57), (0.5, 3, 20), (3.5, 2, 90), (25.0, 4, 300), (5000.0, 2, 10000)],
)
def test_noncentral_f_and_chi2_ci_bounds_never_invert(f_stat: float, df1: int, df2: int) -> None:
    """Bounded [0, 1] non-central CIs satisfy 0 <= lower <= point_est <= upper <= 1 everywhere."""
    eta_sq = (df1 * f_stat) / (df1 * f_stat + df2)
    ci_f = ncf_eta_squared_ci_95(f_stat, df1, df2, eta_sq)
    assert 0.0 <= ci_f.lower <= eta_sq <= ci_f.upper <= 1.0

    chi2_stat = df1 * f_stat
    n_tot = df1 + df2 + 1
    eps_sq = min(1.0, max(0.0, chi2_stat / float(n_tot - 1)))
    ci_eps = ncx2_bounded_effect_ci_95(
        chi2_stat,
        df1,
        float(n_tot - 1),
        eps_sq,
        sqrt_transform=False,
        add_df_offset_to_upper=True,
    )
    assert 0.0 <= ci_eps.lower <= eps_sq <= ci_eps.upper <= 1.0

    cramers_v = min(1.0, math.sqrt(chi2_stat / float(n_tot * df1)))
    ci_v = ncx2_bounded_effect_ci_95(
        chi2_stat,
        df1,
        float(n_tot * df1),
        cramers_v,
        sqrt_transform=True,
        add_df_offset_to_upper=True,
    )
    assert 0.0 <= ci_v.lower <= cramers_v <= ci_v.upper <= 1.0


def test_group_comparison_guardrails_and_degenerate_inputs() -> None:
    """SMALL_CELL_BLOCKED, LOW_POWER, n=1 arm, empty input, and zero-variance never crash."""
    # Empty rows -> valid C7 with empty_cohort n=0 and SMALL_CELL_BLOCKED
    empty_res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=(),
        )
    )[0]
    assert empty_res.group_summaries[0].group_label == "empty_cohort"
    assert empty_res.group_summaries[0].n == 0
    assert StatGuardrail.SMALL_CELL_BLOCKED in empty_res.guardrails
    assert StatGuardrail.OBSERVATIONAL_NON_CAUSAL in empty_res.guardrails
    assert empty_res.raw_p_value is None

    # n=1 arm -> sd=None and group_mean_ci lower_ci/upper_ci=None (no NaN)
    one_arm_rows = (("A", 5.0),) + tuple(("B", 6.0 + 0.1 * i) for i in range(15))
    n1_res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=one_arm_rows,
        )
    )[0]
    assert StatGuardrail.SMALL_CELL_BLOCKED in n1_res.guardrails
    assert n1_res.raw_p_value is None
    assert n1_res.group_summaries[0].n == 1
    assert n1_res.group_summaries[0].sd is None
    mean_ci = next(s for s in n1_res.plotting_arrays if s.series_name == "group_mean_ci")
    assert mean_ci.lower_ci[0] is None and mean_ci.upper_ci[0] is None

    # LOW_POWER (10 <= n < 30)
    lp_rows = tuple(
        [("A", 5.0 + 0.1 * i) for i in range(15)] + [("B", 7.0 + 0.1 * i) for i in range(18)]
    )
    lp_res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=lp_rows,
        )
    )[0]
    assert StatGuardrail.LOW_POWER in lp_res.guardrails
    assert StatGuardrail.SMALL_CELL_BLOCKED not in lp_res.guardrails
    assert lp_res.raw_p_value is not None

    # Zero-variance constant across both arms
    const_rows = tuple([("A", 7.0)] * 15 + [("B", 7.0)] * 15)
    zv_res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=const_rows,
        )
    )[0]
    assert zv_res.raw_p_value is None
    assert zv_res.test_statistic is None
    assert "zero-variance" in zv_res.parametric_assumption_rationale.lower()


def test_critical03_and_high04_expected_groups_zero_arm_and_order() -> None:
    """CRITICAL-03 & HIGH-04: Expected zero-count arm enforces SMALL_CELL_BLOCKED and arm order."""
    rows = tuple(
        [("Zebra", 6.0 + 0.1 * i) for i in range(25)]
        + [("Alpha", 7.5 + 0.1 * i) for i in range(25)]
    )
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=rows,
            expected_groups=("Zebra", "Alpha", "EmptyArm"),
        )
    )[0]
    assert [g.group_label for g in res.group_summaries] == ["Zebra", "Alpha", "EmptyArm"]
    assert res.group_summaries[2].n == 0
    assert StatGuardrail.SMALL_CELL_BLOCKED in res.guardrails
    assert res.raw_p_value is None

    # Default 2-arm ordering places active arm before "Not on ..." complement arm
    comp_rows = tuple(
        [("Not on albuterol", 6.0 + 0.1 * i) for i in range(30)]
        + [("albuterol", 7.5 + 0.1 * i) for i in range(30)]
    )
    res_comp = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=comp_rows,
        )
    )[0]
    assert [g.group_label for g in res_comp.group_summaries] == ["albuterol", "Not on albuterol"]
