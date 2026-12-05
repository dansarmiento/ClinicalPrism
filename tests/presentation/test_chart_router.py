"""Unit tests for Subsystem 2: Deterministic Data-Shape-to-Chart Routing Matrix."""

from __future__ import annotations

import pytest

from engine.contracts import (
    ChartType,
    GroupSummaryStats,
    PlottingSeriesData,
    ResponseStatus,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    VisualRenderMode,
)
from engine.presentation import PresentationRequest, profile_tabular_result, route_visual
from tests.contracts.fixtures import DUMMY_HASH, make_c5, make_c6, make_c7


def _req(
    *,
    status: ResponseStatus = ResponseStatus.SUCCESS,
    stats: tuple[StatisticalComputeResult, ...] = (),
    is_explain_prior: bool = False,
) -> PresentationRequest:
    return PresentationRequest(
        response_id="resp-r",
        trace_id="trace-r",
        session_id="sess-r",
        turn_index=0,
        user_query="test",
        status=status,
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
        statistical_results=stats,
        is_explain_prior=is_explain_prior,
    )


@pytest.mark.parametrize(
    "status",
    [
        ResponseStatus.AMBIGUOUS_CLARIFICATION,
        ResponseStatus.ZERO_COHORT,
        ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        ResponseStatus.EXECUTION_FAILED,
    ],
)
def test_short_circuit_and_failed_statuses_route_to_empty_state(status: ResponseStatus) -> None:
    dec = route_visual(None, _req(status=status))
    assert dec.render_mode == VisualRenderMode.EMPTY_STATE
    assert dec.chart_type is None


def test_explain_prior_without_rows_routes_to_empty_state() -> None:
    dec = route_visual(None, _req(is_explain_prior=True))
    assert dec.render_mode == VisualRenderMode.EMPTY_STATE


def test_tier1_edge_shapes_zero_rows_scalar_wide_and_mixed_units() -> None:
    empty_a = profile_tabular_result(
        query_hash=DUMMY_HASH, column_names=("age_band", "patient_count"), rows=()
    )
    assert route_visual(empty_a, _req()).render_mode == VisualRenderMode.EMPTY_STATE

    scalar_a = profile_tabular_result(
        query_hash=DUMMY_HASH, column_names=("patient_count",), rows=((819,),)
    )
    dec_kpi = route_visual(scalar_a, _req())
    assert dec_kpi.render_mode == VisualRenderMode.KPI_CARD
    assert dec_kpi.chart_type is None

    wide_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "m1", "m2", "m3", "m4"),
        rows=(("A", 1.0, 2.0, 3.0, 4.0), ("B", 2.0, 3.0, 4.0, 5.0)),
    )
    assert route_visual(wide_a, _req()).render_mode == VisualRenderMode.TABLE_ONLY

    mixed_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_value"),
        rows=(("A", 8840, 110.0), ("B", 8753, 6.2)),
    )
    dec_mixed = route_visual(mixed_a, _req())
    assert dec_mixed.render_mode == VisualRenderMode.TABLE_ONLY
    assert dec_mixed.caveat_messages


def test_doc05_bar_orientation_rule_and_dual_key_deduplication() -> None:
    # <= 6 distinct AND <= 18 chars -> vertical
    short_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("gender_concept_id", "gender_name", "patient_count"),
        rows=((8507, "Male", 5800), (8532, "Female", 6004)),
    )
    dec_v = route_visual(short_a, _req())
    assert dec_v.render_mode == VisualRenderMode.PLOTLY_CHART
    assert dec_v.chart_type == ChartType.BAR
    assert dec_v.orientation == "v"
    assert dec_v.x_field == "gender_name"

    # > 18 chars -> horizontal
    long_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_concept_id", "condition_name", "patient_count"),
        rows=(
            (201826, "Type 2 diabetes mellitus", 819),
            (320128, "Essential hypertension", 3100),
        ),
    )
    dec_h_len = route_visual(long_a, _req())
    assert dec_h_len.orientation == "h"
    assert dec_h_len.x_field == "condition_name"

    # > 6 distinct (even with short labels) -> horizontal
    seven_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("drug_name", "patient_count"),
        rows=tuple((f"Drug{i}", 100 - i) for i in range(7)),
    )
    dec_h_cnt = route_visual(seven_a, _req())
    assert dec_h_cnt.orientation == "h"

    # Ordinal band -> strictly vertical
    ord_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("age_band", "patient_count"),
        rows=(("75+", 1200), ("0-17", 2400), ("18-34", 2100)),
    )
    dec_ord = route_visual(ord_a, _req())
    assert dec_ord.chart_type == ChartType.BAR
    assert dec_ord.orientation == "v"


def test_high_cardinality_additive_vs_non_additive_and_two_categoricals() -> None:
    # > 12 additive counts -> Top-10 + Other horizontal BAR
    many_counts = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_name", "patient_count"),
        rows=tuple((f"Condition {i:02d}", 200 - i * 5) for i in range(15)),
    )
    dec_topn = route_visual(many_counts, _req())
    assert dec_topn.render_mode == VisualRenderMode.PLOTLY_CHART
    assert dec_topn.chart_type == ChartType.BAR
    assert dec_topn.orientation == "h"
    assert dec_topn.top_n_binned is True
    assert dec_topn.other_bucket_count == 5
    assert dec_topn.other_bucket_sum == sum(200 - i * 5 for i in range(10, 15))

    # > 12 non-additive rates -> TABLE_ONLY
    many_rates = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_name", "mean_hba1c"),
        rows=tuple((f"Condition {i:02d}", 6.0 + i * 0.1) for i in range(15)),
    )
    assert route_visual(many_rates, _req()).render_mode == VisualRenderMode.TABLE_ONLY

    # 2 categoricals (2-4 sub-groups) -> Grouped BAR
    grouped_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("age_band", "gender_name", "patient_count"),
        rows=(
            ("18-34", "Male", 400),
            ("18-34", "Female", 450),
            ("35-49", "Male", 600),
            ("35-49", "Female", 620),
        ),
    )
    dec_grp = route_visual(grouped_a, _req())
    assert dec_grp.chart_type == ChartType.BAR
    assert dec_grp.x_field == "age_band"
    assert dec_grp.series_field == "gender_name"

    # 2 categoricals (>=5 x >=5) -> HEATMAP
    matrix_rows = tuple(
        (f"Condition {i}", f"Region {j}", 20 + i + j) for i in range(5) for j in range(5)
    )
    heat_a = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_name", "region_name", "patient_count"),
        rows=matrix_rows,
    )
    dec_heat = route_visual(heat_a, _req())
    assert dec_heat.chart_type == ChartType.HEATMAP


def test_paired_and_grouped_temporal_routing() -> None:
    wide_temp = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("year_month", "systolic_bp", "diastolic_bp"),
        rows=(("2024-01", 128.0, 82.0), ("2024-03", 124.0, 80.0)),
    )
    dec_wide = route_visual(wide_temp, _req())
    assert dec_wide.chart_type == ChartType.LINE
    assert dec_wide.y_fields == ("systolic_bp", "diastolic_bp")
    assert dec_wide.caveat_messages  # calendar gap noted

    grouped_temp = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("year_month", "arm_label", "visit_count"),
        rows=(
            ("2024-01", "Metformin", 50),
            ("2024-01", "Insulin", 30),
            ("2024-02", "Metformin", 55),
            ("2024-02", "Insulin", 35),
        ),
    )
    dec_gt = route_visual(grouped_temp, _req())
    assert dec_gt.chart_type == ChartType.LINE
    assert dec_gt.series_field == "arm_label"


def test_tier2_all_five_families_and_pruned_sankey_fallback() -> None:
    # Family 1 -> BOX
    c7_f1 = make_c7().model_copy(
        update={
            "plotting_arrays": (
                PlottingSeriesData(
                    series_name="group_mean_ci",
                    x_values=("Metformin", "Sulfonylurea"),
                    y_values=(7.2, 7.7),
                    lower_ci=(7.1, 7.6),
                    upper_ci=(7.3, 7.8),
                ),
                PlottingSeriesData(
                    series_name="group_median_iqr",
                    x_values=("Metformin", "Sulfonylurea"),
                    y_values=(7.1, 7.6),
                    lower_ci=(6.6, 7.0),
                    upper_ci=(7.5, 8.1),
                ),
            )
        }
    )
    assert route_visual(None, _req(stats=(c7_f1,))).chart_type == ChartType.BOX

    # Family 2 (2x2 risk_metrics -> FOREST; R x C / small-cell -> BAR)
    c7_forest = StatisticalComputeResult(
        compute_id="stat-f2-forest",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.CHI_SQUARE,
        parametric_assumption_rationale="2x2 contingency",
        group_summaries=(
            GroupSummaryStats(group_label="Exposed", n=100),
            GroupSummaryStats(group_label="Control", n=100),
        ),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="risk_metrics",
                x_values=("odds_ratio", "relative_risk"),
                y_values=(1.8, 1.5),
                lower_ci=(1.2, 1.1),
                upper_ci=(2.7, 2.0),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    assert route_visual(None, _req(stats=(c7_forest,))).chart_type == ChartType.FOREST

    c7_prop = StatisticalComputeResult(
        compute_id="stat-f2-prop",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.FISHER_EXACT,
        parametric_assumption_rationale="Small cell suppressed",
        group_summaries=(
            GroupSummaryStats(group_label="Exposed", n=8),
            GroupSummaryStats(group_label="Control", n=100),
        ),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="group_proportion_ci",
                x_values=("Exposed | Event", "Control | Event"),
                y_values=(0.25, 0.10),
                lower_ci=(0.07, 0.05),
                upper_ci=(0.59, 0.17),
            ),
        ),
        guardrails=(StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL),
    )
    assert route_visual(None, _req(stats=(c7_prop,))).chart_type == ChartType.BAR

    # Family 3 -> KAPLAN_MEIER
    c7_km = StatisticalComputeResult(
        compute_id="stat-f3",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        parametric_assumption_rationale="KM",
        group_summaries=(GroupSummaryStats(group_label="Arm A", n=50),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="km_survival:Arm A",
                x_values=(0.0, 30.0),
                y_values=(1.0, 0.8),
                lower_ci=(1.0, 0.65),
                upper_ci=(1.0, 0.90),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    assert route_visual(None, _req(stats=(c7_km,))).chart_type == ChartType.KAPLAN_MEIER

    # Family 4 -> LINE
    c7_ts = StatisticalComputeResult(
        compute_id="stat-f4",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.MANN_KENDALL,
        parametric_assumption_rationale="MK",
        group_summaries=(GroupSummaryStats(group_label="Monthly", n=12),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="observed_rate",
                x_values=("2024-01", "2024-02"),
                y_values=(0.1, 0.2),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    assert route_visual(None, _req(stats=(c7_ts,))).chart_type == ChartType.LINE

    # Family 5 -> SANKEY (with transitions) vs TABLE_ONLY (pruned links)
    c7_sankey = StatisticalComputeResult(
        compute_id="stat-f5",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.SANKEY_PATHWAY,
        parametric_assumption_rationale="Pathway",
        group_summaries=(GroupSummaryStats(group_label="total_pathway_cohort", n=40),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="sankey_nodes",
                x_values=("L1: Metformin", "L2: Glipizide"),
                y_values=(40.0, 20.0),
            ),
            PlottingSeriesData(
                series_name="sankey_links_value",
                x_values=("L1: Metformin -> L2: Glipizide",),
                y_values=(20.0,),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    assert route_visual(None, _req(stats=(c7_sankey,))).chart_type == ChartType.SANKEY

    c7_pruned = c7_sankey.model_copy(
        update={
            "plotting_arrays": (
                PlottingSeriesData(
                    series_name="sankey_nodes",
                    x_values=("L1: Metformin",),
                    y_values=(40.0,),
                ),
                PlottingSeriesData(
                    series_name="sankey_links_value",
                    x_values=(),
                    y_values=(),
                ),
            )
        }
    )
    dec_pruned = route_visual(None, _req(stats=(c7_pruned,)))
    assert dec_pruned.render_mode == VisualRenderMode.TABLE_ONLY


def test_measurement_summary_prefers_mean_or_median_and_collapses_constant_categoricals() -> None:
    """Prove fixes for HIGH-01 (continuous measure priority) and HIGH-03 (constant dim collapse)."""
    # HIGH-01: MEASUREMENT_SUMMARY has patient_count before mean_value & median_value
    bp_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=(
            "measurement_name",
            "unit_name",
            "patient_count",
            "mean_value",
            "median_value",
        ),
        rows=(
            ("Systolic blood pressure", "mmHg", 819, 114.94, 114.0),
            ("Diastolic blood pressure", "mmHg", 819, 77.42, 77.0),
        ),
    )
    req_mean = PresentationRequest(
        response_id="resp-bp-mean",
        trace_id="trace-bp-mean",
        session_id="sess-bp",
        turn_index=0,
        user_query="What is the average blood pressure for patients with diabetes?",
        status=ResponseStatus.SUCCESS,
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
        plan_mode_hint="MEASUREMENT_SUMMARY",
    )
    dec_mean = route_visual(bp_prof, req_mean)
    assert dec_mean.render_mode == VisualRenderMode.PLOTLY_CHART
    assert dec_mean.chart_type == ChartType.BAR
    assert dec_mean.y_field == "mean_value"

    req_med = PresentationRequest(
        response_id="resp-bp-med",
        trace_id="trace-bp-med",
        session_id="sess-bp",
        turn_index=0,
        user_query="What is the median blood pressure for patients with diabetes?",
        status=ResponseStatus.SUCCESS,
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
        plan_mode_hint="MEASUREMENT_SUMMARY",
    )
    dec_med = route_visual(bp_prof, req_med)
    assert dec_med.y_field == "median_value"

    # HIGH-03: 2-categorical result where gender_name has distinct_count==1 collapses to 1D BAR
    const_sec = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("age_band", "gender_name", "patient_count"),
        rows=(("50-64", "Female", 310), ("65-74", "Female", 240), ("75+", "Female", 180)),
    )
    dec_collapsed = route_visual(const_sec, _req())
    assert dec_collapsed.render_mode == VisualRenderMode.PLOTLY_CHART
    assert dec_collapsed.chart_type == ChartType.BAR
    assert dec_collapsed.x_field == "age_band"
    assert dec_collapsed.series_field is None
    assert dec_collapsed.orientation == "v"


def test_pr2_cohort_line_list_and_chart_guidance_routing() -> None:
    """PR #2: COHORT_LINE_LIST forces TABLE_ONLY and KPI chart_guidance never draws 1-bar."""
    ll_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("person_id", "age_years", "age_band", "gender_name"),
        rows=((1, 55, "50-64", "FEMALE"), (2, 62, "50-64", "MALE")),
    )
    dec_ll = route_visual(
        ll_prof,
        _req().model_copy(update={})
        if False
        else PresentationRequest(
            response_id="resp-ll-route",
            trace_id="trace-ll-route",
            session_id="sess-ll",
            turn_index=0,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            plan_mode_hint="COHORT_LINE_LIST",
        ),
    )
    assert dec_ll.render_mode == VisualRenderMode.TABLE_ONLY
    assert dec_ll.chart_type is None

    kpi_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("patient_count", "cohort_pct"),
        rows=((819, 6.94),),
    )
    dec_kpi = route_visual(
        kpi_prof,
        PresentationRequest(
            response_id="resp-kpi-cg",
            trace_id="trace-kpi-cg",
            session_id="sess-cg",
            turn_index=1,
            user_query="Make a chart of this",
            status=ResponseStatus.SUCCESS,
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            plan_mode_hint="COHORT_PREVALENCE",
            readonly_action_kind="chart_guidance",
        ),
    )
    assert dec_kpi.render_mode == VisualRenderMode.KPI_CARD
    assert dec_kpi.chart_type is None
    assert dec_kpi.caveat_messages
