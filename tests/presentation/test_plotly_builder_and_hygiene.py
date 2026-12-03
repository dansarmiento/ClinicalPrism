"""Unit tests for Subsystem 3: Declarative Plotly Spec Builder & Clinical Visual Hygiene Gate."""

from __future__ import annotations

import copy
import json

from engine.contracts import (
    ChartType,
    GroupSummaryStats,
    PlottingSeriesData,
    ResponseStatus,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    VisualBlock,
    VisualRenderMode,
)
from engine.presentation import (
    PresentationRequest,
    assemble_trimodal_response,
    build_plotly_visual,
    profile_tabular_result,
    route_visual,
    validate_plotly_hygiene,
)
from tests.contracts.fixtures import DUMMY_HASH, make_c5, make_c6


def _run_visual(
    *,
    col_names: tuple[str, ...] = (),
    rows: tuple[tuple[object, ...], ...] = (),
    stats: tuple[StatisticalComputeResult, ...] = (),
):
    analysis = (
        profile_tabular_result(query_hash=DUMMY_HASH, column_names=col_names, rows=rows)
        if col_names
        else None
    )
    req = PresentationRequest(
        response_id="resp-v",
        trace_id="trace-v",
        session_id="sess-v",
        turn_index=0,
        user_query="test",
        status=ResponseStatus.SUCCESS,
        column_names=col_names,
        rows=rows,
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
        statistical_results=stats,
    )
    dec = route_visual(analysis, req)
    visual, ctx = build_plotly_visual(analysis, dec, req)
    assert ctx is not None
    report = validate_plotly_hygiene(
        visual,
        authorized_values=ctx.authorized_values,
        expected_unit=ctx.expected_unit,
        has_small_cells=ctx.has_small_cells,
        has_long_labels=ctx.has_long_labels,
        time_series_gap_flag=ctx.time_series_gap_flag,
        small_cell_blocked=ctx.small_cell_blocked,
        max_label_len=ctx.max_label_len,
    )
    return visual, ctx, report


def test_tier1_ordinal_preservation_long_hover_small_cell_and_calendar_gaps() -> None:
    # 1. Ordinal age_band preserves natural ascending order even when input rows unsorted
    vis_ord, _, rep_ord = _run_visual(
        col_names=("age_band", "patient_count"),
        rows=(("75+", 1200), ("0-17", 2400), ("18-34", 5), ("35-49", 1800)),
    )
    assert rep_ord.passed is True
    assert vis_ord.chart_spec.chart_type == ChartType.BAR
    trace = vis_ord.rendered_spec["data"][0]
    assert trace["x"] == ["0-17", "18-34", "35-49", "75+"]
    assert trace["y"] == [2400.0, 5.0, 1800.0, 1200.0]
    assert trace["marker"]["opacity"][1] <= 0.5  # small cell n=5 muted
    assert trace["marker"]["pattern"]["shape"][1] == "/"

    # 2. Long SNOMED labels truncate at <= 32 chars and keep full names in customdata
    long_name = "Essential hypertension without malignant complication stage II"
    vis_long, _, rep_long = _run_visual(
        col_names=("condition_name", "patient_count"),
        rows=((long_name, 3100), ("Type 2 diabetes mellitus", 819)),
    )
    assert rep_long.passed is True
    t_long = vis_long.rendered_spec["data"][0]
    assert t_long["orientation"] == "h"
    assert all(len(lbl) <= 32 for lbl in t_long["y"])
    assert t_long["customdata"][0][0] == long_name

    # 3. Temporal line inserts None breaks with connectgaps=False at missing calendar months
    vis_gap, _, rep_gap = _run_visual(
        col_names=("year_month", "systolic_bp", "diastolic_bp"),
        rows=(("2024-01", 128.0, 82.0), ("2024-04", 122.0, 78.0)),
    )
    assert rep_gap.passed is True
    assert vis_gap.rendered_spec["layout"]["hovermode"] == "x unified"
    for tr in vis_gap.rendered_spec["data"]:
        assert tr["connectgaps"] is False
        assert tr["x"] == ["2024-01", "2024-02", "2024-03", "2024-04"]
        assert tr["y"][1] is None and tr["y"][2] is None


def test_tier2_all_five_archetypes_pass_hygiene_and_fidelity() -> None:
    # Family 1: Precomputed BOX + group_mean_ci overlay (zero raw patient vectors)
    c7_box = StatisticalComputeResult(
        compute_id="stat-b1",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.WELCH_T_TEST,
        parametric_assumption_rationale="Welch t",
        group_summaries=(
            GroupSummaryStats(group_label="Metformin", n=40, mean=7.1, sd=0.8, median=7.0, iqr=0.9),
            GroupSummaryStats(group_label="Control", n=8, mean=7.9, sd=1.0, median=7.8, iqr=1.2),
        ),
        test_statistic=None,
        effect_size=None,
        ci_95=None,
        raw_p_value=None,
        fdr_adjusted_p_value=None,
        plotting_arrays=(
            PlottingSeriesData(
                series_name="group_mean_ci",
                x_values=("Metformin", "Control"),
                y_values=(7.1, 7.9),
                lower_ci=(6.85, 7.06),
                upper_ci=(7.35, 8.74),
            ),
            PlottingSeriesData(
                series_name="group_median_iqr",
                x_values=("Metformin", "Control"),
                y_values=(7.0, 7.8),
                lower_ci=(6.55, 7.20),
                upper_ci=(7.45, 8.40),
            ),
            PlottingSeriesData(
                series_name="group_whiskers",
                x_values=("Metformin", "Control"),
                y_values=(7.0, 7.8),
                lower_ci=(5.8, 6.2),
                upper_ci=(8.4, 9.2),
            ),
        ),
        guardrails=(StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL),
    )
    vis_box, _, rep_box = _run_visual(stats=(c7_box,))
    assert rep_box.passed is True
    box_tr = vis_box.rendered_spec["data"][0]
    assert box_tr["type"] == "box"
    assert box_tr["q1"] == [6.55, 7.20]
    assert box_tr["lowerfence"] == [5.8, 6.2]
    assert "p =" not in vis_box.rendered_spec["layout"]["annotations"][0]["text"]

    # Family 2: FOREST log x-axis + x=1.0 line
    c7_forest = StatisticalComputeResult(
        compute_id="stat-f2",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.CHI_SQUARE,
        parametric_assumption_rationale="2x2",
        group_summaries=(
            GroupSummaryStats(group_label="Exposed", n=100),
            GroupSummaryStats(group_label="Control", n=100),
        ),
        test_statistic=5.2,
        effect_size={"metric_name": "odds_ratio", "value": 1.8},
        ci_95={"lower": 1.2, "upper": 2.7},
        raw_p_value=0.022,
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
    vis_for, _, rep_for = _run_visual(stats=(c7_forest,))
    assert rep_for.passed is True
    assert vis_for.rendered_spec["layout"]["xaxis"]["type"] == "log"
    assert vis_for.rendered_spec["layout"]["shapes"][0]["x0"] == 1.0

    # Family 3: KAPLAN_MEIER step curves + CI ribbon + y=0.5 shape
    c7_km = StatisticalComputeResult(
        compute_id="stat-km",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        parametric_assumption_rationale="KM",
        group_summaries=(
            GroupSummaryStats(group_label="Drug", n=50, median=120.0),
            GroupSummaryStats(group_label="Control", n=50, median=90.0),
        ),
        test_statistic=4.1,
        effect_size={"metric_name": "hazard_ratio", "value": 0.65},
        ci_95={"lower": 0.43, "upper": 0.98},
        raw_p_value=0.042,
        plotting_arrays=(
            PlottingSeriesData(
                series_name="km_survival:Drug",
                x_values=(0.0, 60.0, 120.0),
                y_values=(1.0, 0.75, 0.50),
                lower_ci=(1.0, 0.60, 0.35),
                upper_ci=(1.0, 0.86, 0.63),
            ),
            PlottingSeriesData(
                series_name="km_at_risk:Drug",
                x_values=(0.0, 60.0, 120.0),
                y_values=(50.0, 38.0, 25.0),
            ),
            PlottingSeriesData(
                series_name="km_median_survival",
                x_values=("Drug", "Control"),
                y_values=(120.0, 90.0),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_km, _, rep_km = _run_visual(stats=(c7_km,))
    assert rep_km.passed is True
    assert vis_km.rendered_spec["layout"]["shapes"][0]["y0"] == 0.5
    assert any(tr["line"]["shape"] == "hv" for tr in vis_km.rendered_spec["data"])

    # Family 4: TIME SERIES (MANN_KENDALL + MAD_ANOMALY)
    c7_mk = StatisticalComputeResult(
        compute_id="stat-mk",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.MANN_KENDALL,
        parametric_assumption_rationale="MK",
        group_summaries=(GroupSummaryStats(group_label="monthly", n=12),),
        test_statistic=2.4,
        effect_size={"metric_name": "sens_slope_per_period", "value": 0.01},
        ci_95={"lower": 0.002, "upper": 0.02},
        raw_p_value=0.016,
        plotting_arrays=(
            PlottingSeriesData(
                series_name="observed_rate",
                x_values=("2024-01", "2024-02", "2024-03", "2024-04"),
                y_values=(0.10, 0.11, 0.35, 0.13),
            ),
            PlottingSeriesData(
                series_name="sens_trend_line",
                x_values=("2024-01", "2024-02", "2024-03", "2024-04"),
                y_values=(0.10, 0.11, 0.12, 0.13),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    c7_mad = StatisticalComputeResult(
        compute_id="stat-mad",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.MAD_ANOMALY,
        parametric_assumption_rationale="MAD",
        group_summaries=(GroupSummaryStats(group_label="monthly", n=12),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="rolling_mad_baseline",
                x_values=("2024-01", "2024-02", "2024-03", "2024-04"),
                y_values=(None, 0.10, 0.105, 0.11),
                lower_ci=(None, 0.08, 0.085, 0.09),
                upper_ci=(None, 0.12, 0.125, 0.13),
            ),
            PlottingSeriesData(
                series_name="robust_z_score",
                x_values=("2024-01", "2024-02", "2024-03", "2024-04"),
                y_values=(None, 0.5, 4.2, 0.8),
            ),
            PlottingSeriesData(
                series_name="anomaly_flag",
                x_values=("2024-01", "2024-02", "2024-03", "2024-04"),
                y_values=(0.0, 0.0, 1.0, 0.0),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_ts, _, rep_ts = _run_visual(stats=(c7_mk, c7_mad))
    assert rep_ts.passed is True
    assert any(tr.get("name") == "MAD Anomaly" for tr in vis_ts.rendered_spec["data"])

    # Family 5: SANKEY
    c7_sk = StatisticalComputeResult(
        compute_id="stat-sk",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.SANKEY_PATHWAY,
        parametric_assumption_rationale="Pathways",
        group_summaries=(GroupSummaryStats(group_label="total_pathway_cohort", n=45),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="sankey_nodes",
                x_values=("L1: Metformin", "L2: Glipizide"),
                y_values=(45.0, 22.0),
            ),
            PlottingSeriesData(
                series_name="sankey_links_source",
                x_values=("L1: Metformin -> L2: Glipizide",),
                y_values=(0.0,),
            ),
            PlottingSeriesData(
                series_name="sankey_links_target",
                x_values=("L1: Metformin -> L2: Glipizide",),
                y_values=(1.0,),
            ),
            PlottingSeriesData(
                series_name="sankey_links_value",
                x_values=("L1: Metformin -> L2: Glipizide",),
                y_values=(22.0,),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_sk, _, rep_sk = _run_visual(stats=(c7_sk,))
    assert rep_sk.passed is True
    json.dumps(vis_sk.rendered_spec, allow_nan=False)


def test_negative_hygiene_gate_catches_tampering_and_violations() -> None:
    vis_bar, ctx_bar, _ = _run_visual(
        col_names=("age_band", "patient_count"),
        rows=(("0-17", 2400), ("18-34", 5)),
    )

    # 1. Tampered Y coordinate fails Data-to-Chart Array Fidelity
    bad_y = copy.deepcopy(vis_bar.rendered_spec)
    bad_y["data"][0]["y"][0] = 9999.0
    rep_y = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_bar.alt_text,
            chart_spec=vis_bar.chart_spec,
            rendered_spec=bad_y,
        ),
        authorized_values=ctx_bar.authorized_values,
        expected_unit=ctx_bar.expected_unit,
        has_small_cells=ctx_bar.has_small_cells,
    )
    assert not rep_y.passed
    assert any("data_to_chart_array_fidelity" in v for v in rep_y.violations)

    # 2. Non-zero baseline on BAR rejected
    bad_base = copy.deepcopy(vis_bar.rendered_spec)
    bad_base["layout"]["yaxis"]["rangemode"] = "normal"
    rep_base = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_bar.alt_text,
            chart_spec=vis_bar.chart_spec,
            rendered_spec=bad_base,
        ),
        authorized_values=ctx_bar.authorized_values,
    )
    assert not rep_base.passed
    assert any("zero_baseline_bar" in v for v in rep_base.violations)

    # 3. Non-Okabe-Ito color rejected
    bad_col = copy.deepcopy(vis_bar.rendered_spec)
    bad_col["data"][0]["marker"]["color"] = "#FF00FF"
    rep_col = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_bar.alt_text,
            chart_spec=vis_bar.chart_spec,
            rendered_spec=bad_col,
        ),
        authorized_values=ctx_bar.authorized_values,
    )
    assert not rep_col.passed
    assert any("colorblind_safe_palette" in v for v in rep_col.violations)

    # 4. NaN rejected
    bad_nan = copy.deepcopy(vis_bar.rendered_spec)
    bad_nan["data"][0]["y"][0] = float("nan")
    rep_nan = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_bar.alt_text,
            chart_spec=vis_bar.chart_spec,
            rendered_spec=bad_nan,
        ),
        authorized_values=ctx_bar.authorized_values,
    )
    assert not rep_nan.passed
    assert any("json_finiteness" in v for v in rep_nan.violations)

    # 5. Tampered error_y.array fails reconstructed bound fidelity
    c7_prop = StatisticalComputeResult(
        compute_id="stat-err",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.CHI_SQUARE,
        parametric_assumption_rationale="CI",
        group_summaries=(GroupSummaryStats(group_label="Arm A", n=100),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="group_proportion_ci",
                x_values=("Arm A",),
                y_values=(0.25,),
                lower_ci=(0.17,),
                upper_ci=(0.34,),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_err, ctx_err, rep_err_ok = _run_visual(stats=(c7_prop,))
    assert rep_err_ok.passed
    bad_err = copy.deepcopy(vis_err.rendered_spec)
    bad_err["data"][0]["error_y"]["array"][0] = 0.99  # breaks 0.25 + 0.99 == 1.24 != 0.34
    rep_err_bad = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_err.alt_text,
            chart_spec=vis_err.chart_spec,
            rendered_spec=bad_err,
        ),
        authorized_values=ctx_err.authorized_values,
        expected_unit=ctx_err.expected_unit,
    )
    assert not rep_err_bad.passed
    assert any("data_to_chart_array_fidelity" in v for v in rep_err_bad.violations)

    # 6. Missing unit + missing small-cell hatch rejected
    bad_unit = copy.deepcopy(vis_bar.rendered_spec)
    bad_unit["layout"]["yaxis"]["title"]["text"] = "Count"
    bad_unit["data"][0]["marker"]["pattern"]["shape"] = ["", ""]
    rep_unit = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_bar.alt_text,
            chart_spec=vis_bar.chart_spec,
            rendered_spec=bad_unit,
        ),
        authorized_values=ctx_bar.authorized_values,
        expected_unit="patients",
        has_small_cells=True,
    )
    assert not rep_unit.passed
    assert any("explicit_units" in v for v in rep_unit.violations)
    assert any("small_cell_and_gap_hygiene" in v for v in rep_unit.violations)


def test_assembler_fails_closed_to_table_only_when_hygiene_fails(monkeypatch) -> None:
    """If validate_plotly_hygiene rejects a chart, assembler degrades cleanly to TABLE_ONLY."""
    from engine.presentation import assembler as asm_mod
    from engine.presentation.types import HygieneAuditReport

    monkeypatch.setattr(
        asm_mod,
        "validate_plotly_hygiene",
        lambda *_args, **_kwargs: HygieneAuditReport(
            passed=False,
            violations=("injected hygiene failure",),
            checked_rules=("schema_structure",),
        ),
    )
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-fc",
            trace_id="trace-fc",
            session_id="sess-fc",
            turn_index=0,
            user_query="patients by age band",
            status=ResponseStatus.SUCCESS,
            column_names=("age_band", "patient_count"),
            rows=(("0-17", 100), ("18-34", 200)),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
        )
    )
    assert res.envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
    assert res.envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert any("Clinical Visual Hygiene Gate" in b for b in res.envelope.narrative.caveat_banners)


def test_hygiene_and_builder_remediation_km_x_box_y_tier2_gaps_and_verbal_p() -> None:
    """Prove fixes for CRITICAL-04, HIGH-02, and MEDIUM-01."""
    # CRITICAL-04a: Tampered Kaplan-Meier x coordinate fails Data-to-Chart Array Fidelity
    c7_km = StatisticalComputeResult(
        compute_id="stat-km-x",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        parametric_assumption_rationale="KM",
        group_summaries=(GroupSummaryStats(group_label="Arm A", n=25),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="km_survival:Arm A",
                x_values=(0.0, 30.0, 90.0),
                y_values=(1.0, 0.88, 0.72),
                lower_ci=(1.0, 0.75, 0.58),
                upper_ci=(1.0, 0.96, 0.85),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_km, ctx_km, rep_km_ok = _run_visual(stats=(c7_km,))
    assert rep_km_ok.passed is True
    bad_km = copy.deepcopy(vis_km.rendered_spec)
    bad_km["data"][-1]["x"][1] = 30.5  # tamper x coordinate (30 -> 30.5)
    rep_km_bad = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_km.alt_text,
            chart_spec=vis_km.chart_spec,
            rendered_spec=bad_km,
        ),
        authorized_values=ctx_km.authorized_values,
        expected_unit=ctx_km.expected_unit,
    )
    assert not rep_km_bad.passed
    assert any("data_to_chart_array_fidelity" in v for v in rep_km_bad.violations)

    # CRITICAL-04b: Box trace carrying raw y array is rejected
    c7_box = StatisticalComputeResult(
        compute_id="stat-box-raw",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.WELCH_T_TEST,
        parametric_assumption_rationale="Welch",
        group_summaries=(GroupSummaryStats(group_label="Arm A", n=25, median=7.1, iqr=0.8),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="group_median_iqr",
                x_values=("Arm A",),
                y_values=(7.1,),
                lower_ci=(6.7,),
                upper_ci=(7.5,),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    vis_box, ctx_box, rep_box_ok = _run_visual(stats=(c7_box,))
    assert rep_box_ok.passed is True
    bad_box = copy.deepcopy(vis_box.rendered_spec)
    bad_box["data"][0]["y"] = [[6.7, 7.1, 7.5]]
    rep_box_bad = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_box.alt_text,
            chart_spec=vis_box.chart_spec,
            rendered_spec=bad_box,
        ),
        authorized_values=ctx_box.authorized_values,
        expected_unit=ctx_box.expected_unit,
    )
    assert not rep_box_bad.passed
    assert any("raw 'y' vector is forbidden" in v for v in rep_box_bad.violations)

    # HIGH-02: Tier 2 Family 4 calendar gap detection (analysis=None) & primary-trace break check
    c7_mk_gap = StatisticalComputeResult(
        compute_id="stat-mk-gap",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.MANN_KENDALL,
        parametric_assumption_rationale="MK",
        group_summaries=(GroupSummaryStats(group_label="monthly", n=12),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="observed_rate",
                x_values=("2024-01", "2024-03", "2024-04"),
                y_values=(0.10, 0.14, 0.16),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    c7_mad_gap = StatisticalComputeResult(
        compute_id="stat-mad-gap",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.MAD_ANOMALY,
        parametric_assumption_rationale="MAD",
        group_summaries=(GroupSummaryStats(group_label="monthly", n=12),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="rolling_mad_baseline",
                x_values=("2024-01", "2024-03", "2024-04"),
                y_values=(None, 0.12, 0.14),
                lower_ci=(None, 0.08, 0.10),
                upper_ci=(None, 0.16, 0.18),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    req_gap = PresentationRequest(
        response_id="resp-gap",
        trace_id="trace-gap",
        session_id="sess-gap",
        turn_index=0,
        user_query="trend",
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
        statistical_results=(c7_mk_gap, c7_mad_gap),
    )
    dec_gap = route_visual(None, req_gap)
    assert any("missing month(s): 2024-02" in c for c in dec_gap.caveat_messages)
    vis_gap, ctx_gap = build_plotly_visual(None, dec_gap, req_gap)
    assert ctx_gap is not None and ctx_gap.time_series_gap_flag is True
    assert validate_plotly_hygiene(
        vis_gap,
        authorized_values=ctx_gap.authorized_values,
        expected_unit=ctx_gap.expected_unit,
        time_series_gap_flag=ctx_gap.time_series_gap_flag,
    ).passed
    obs_trace = next(tr for tr in vis_gap.rendered_spec["data"] if tr["name"] == "Observed Series")
    assert "2024-02" in obs_trace["x"]
    assert None in obs_trace["y"]

    # Stripping None from Observed Series while MAD warm-up still has None must FAIL hygiene
    bad_gap = copy.deepcopy(vis_gap.rendered_spec)
    for tr in bad_gap["data"]:
        if tr.get("name") == "Observed Series":
            tr["x"] = ["2024-01", "2024-03", "2024-04"]
            tr["y"] = [0.10, 0.14, 0.16]
    rep_gap_bad = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_gap.alt_text,
            chart_spec=vis_gap.chart_spec,
            rendered_spec=bad_gap,
        ),
        authorized_values=ctx_gap.authorized_values,
        expected_unit=ctx_gap.expected_unit,
        time_series_gap_flag=True,
    )
    assert not rep_gap_bad.passed
    assert any("primary LINE trace" in v for v in rep_gap_bad.violations)

    # MEDIUM-01: Verbal p-value expression inside SMALL_CELL_BLOCKED annotation is rejected
    c7_blocked = StatisticalComputeResult(
        compute_id="stat-km-blocked",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        parametric_assumption_rationale="KM",
        group_summaries=(GroupSummaryStats(group_label="Arm A", n=8),),
        plotting_arrays=(
            PlottingSeriesData(
                series_name="km_survival:Arm A",
                x_values=(0.0, 30.0),
                y_values=(1.0, 0.8),
                lower_ci=(1.0, 0.5),
                upper_ci=(1.0, 0.95),
            ),
        ),
        guardrails=(StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL),
    )
    vis_blk, ctx_blk, rep_blk_ok = _run_visual(stats=(c7_blocked,))
    assert rep_blk_ok.passed
    bad_ann = copy.deepcopy(vis_blk.rendered_spec)
    bad_ann["layout"]["annotations"] = [{"text": "Log-Rank p-value of 0.04"}]
    rep_ann_bad = validate_plotly_hygiene(
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=vis_blk.alt_text,
            chart_spec=vis_blk.chart_spec,
            rendered_spec=bad_ann,
        ),
        authorized_values=ctx_blk.authorized_values,
        expected_unit=ctx_blk.expected_unit,
        small_cell_blocked=True,
    )
    assert not rep_ann_bad.passed
    assert any("must not display p-value" in v for v in rep_ann_bad.violations)
