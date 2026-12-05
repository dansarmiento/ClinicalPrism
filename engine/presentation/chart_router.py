"""Subsystem 2: Deterministic Data-Shape-to-Chart Routing Matrix."""

from __future__ import annotations

from collections.abc import Sequence

from engine.contracts import (
    ChartType,
    ColumnProfile,
    ColumnSemanticRole,
    PlottingSeriesData,
    ResponseStatus,
    StatisticalComputeResult,
    StatTestFamily,
    VisualRenderMode,
)
from engine.presentation.profiler import detect_missing_calendar_months, is_identifier_column
from engine.presentation.types import (
    ChartRoutingDecision,
    PresentationRequest,
    ProfileAnalysis,
)

_NON_DIMENSION_COL_NAMES = frozenset({"unit_name", "unit_source_value"})


def _find_series(
    stat: StatisticalComputeResult, prefix: str, *, exact: bool = True
) -> list[PlottingSeriesData]:
    if exact:
        return [s for s in stat.plotting_arrays if s.series_name == prefix]
    return [s for s in stat.plotting_arrays if s.series_name.startswith(prefix)]


def _has_finite_y(series: PlottingSeriesData) -> bool:
    return any(v is not None for v in series.y_values)


def _select_primary_stat(
    stats: Sequence[StatisticalComputeResult],
) -> StatisticalComputeResult | None:
    if not stats:
        return None
    for s in stats:
        if s.test_family == StatTestFamily.MANN_KENDALL:
            return s
    return stats[0]


def _select_primary_measure(
    measure_cols: Sequence[ColumnProfile],
    request: PresentationRequest,
) -> ColumnProfile:
    """Prefer continuous clinical measurement summaries over support counts when applicable."""
    continuous = [
        col for col in measure_cols if col.semantic_role == ColumnSemanticRole.CONTINUOUS_NUMERIC
    ]
    if continuous and (
        request.plan_mode_hint == "MEASUREMENT_SUMMARY"
        or any(
            col.name.casefold() in {"mean_value", "median_value", "avg_value", "mean", "median"}
            for col in continuous
        )
    ):
        q_low = request.user_query.casefold()
        if "median" in q_low:
            for col in continuous:
                if "median" in col.name.casefold():
                    return col
        for target_name in ("mean_value", "avg_value", "mean"):
            for col in continuous:
                if col.name.casefold() == target_name:
                    return col
        for col in continuous:
            low = col.name.casefold()
            if "mean" in low or "avg" in low:
                return col
        return continuous[0]
    return measure_cols[0]


def _compute_top_n_other_stats(
    analysis: ProfileAnalysis,
    *,
    cat_col: str,
    metric_col: str,
    top_n: int,
) -> tuple[float | None, int]:
    cat_idx = analysis.column_names.index(cat_col)
    met_idx = analysis.column_names.index(metric_col)
    totals: dict[str, float] = {}
    for row in analysis.normalized_rows:
        c_val = row[cat_idx]
        m_val = row[met_idx]
        if c_val is None or m_val is None or isinstance(m_val, bool):
            continue
        if isinstance(m_val, (int, float)):
            key = str(c_val)
            totals[key] = totals.get(key, 0.0) + float(m_val)
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) <= top_n:
        return (None, 0)
    tail = ranked[top_n:]
    return (sum(v for _, v in tail), len(tail))


def _route_tier2_stat(
    stat: StatisticalComputeResult,
    all_stats: Sequence[StatisticalComputeResult],
    request: PresentationRequest,
) -> ChartRoutingDecision:
    cfg = request.config
    fam = stat.test_family

    if fam == StatTestFamily.SANKEY_PATHWAY:
        links = _find_series(stat, "sankey_links_value")
        nodes = _find_series(stat, "sankey_nodes")
        if links and len(links[0].x_values) > 0:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.SANKEY,
                rationale="Tier 2 treatment pathway consolidation routed to Sankey diagram.",
                x_field="pathway_step",
                y_field="patient_flow",
                source_stat_family=fam,
            )
        if nodes and len(nodes[0].x_values) > 0:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.TABLE_ONLY,
                chart_type=None,
                rationale=(
                    "All longitudinal treatment transitions fell below minimum support threshold; "
                    "degraded Sankey diagram to TABLE_ONLY."
                ),
                source_stat_family=fam,
                caveat_messages=(
                    "All pathway transitions were below minimum support (n < 10); "
                    "Sankey flow diagram suppressed in favor of summary table.",
                ),
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale="Empty treatment pathway output routed to EMPTY_STATE.",
            source_stat_family=fam,
        )

    if fam == StatTestFamily.KAPLAN_MEIER_LOG_RANK:
        km_curves = _find_series(stat, "km_survival:", exact=False)
        if km_curves and any(len(s.x_values) > 0 for s in km_curves):
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.KAPLAN_MEIER,
                rationale="Tier 2 survival curves routed to Kaplan-Meier step plot with 95% CI.",
                x_field="duration_days",
                y_field="survival_probability",
                series_field="stratum",
                source_stat_family=fam,
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale="Empty survival curves routed to EMPTY_STATE.",
            source_stat_family=fam,
        )

    if fam in (StatTestFamily.MANN_KENDALL, StatTestFamily.MAD_ANOMALY):
        obs = _find_series(stat, "observed_rate")
        if not obs:
            for other in all_stats:
                obs = _find_series(other, "observed_rate")
                if obs:
                    break
        if obs and len(obs[0].x_values) >= 2:
            missing_months = detect_missing_calendar_months(obs[0].x_values)
            gap_caveat: tuple[str, ...] = ()
            if missing_months:
                gap_preview = ", ".join(missing_months[:5])
                suffix = "…" if len(missing_months) > 5 else ""
                gap_caveat = (
                    f"Calendar gaps detected in temporal series "
                    f"({len(missing_months)} missing month(s): "
                    f"{gap_preview}{suffix}); plotted with explicit breaks.",
                )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.LINE,
                rationale=(
                    "Tier 2 time-series trend & anomaly analysis routed to LINE chart with "
                    "rolling MAD envelope, Theil-Sen trend, and anomaly markers."
                ),
                x_field="period",
                y_field="observed_rate",
                source_stat_family=StatTestFamily.MANN_KENDALL,
                caveat_messages=gap_caveat,
            )
        if obs and len(obs[0].x_values) == 1:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.KPI_CARD,
                chart_type=None,
                rationale="Single-period time-series input routed to KPI_CARD.",
                source_stat_family=fam,
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale="Empty time-series input routed to EMPTY_STATE.",
            source_stat_family=fam,
        )

    if fam in (StatTestFamily.CHI_SQUARE, StatTestFamily.FISHER_EXACT):
        risk = _find_series(stat, "risk_metrics")
        if risk and _has_finite_y(risk[0]):
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.FOREST,
                rationale="2x2 categorical association with OR/RR routed to FOREST plot.",
                x_field="estimate",
                y_field="risk_metric",
                orientation="h",
                source_stat_family=fam,
            )
        prop = _find_series(stat, "group_proportion_ci")
        if prop and len(prop[0].x_values) > 0 and _has_finite_y(prop[0]):
            labels = [str(x) for x in prop[0].x_values]
            max_len = max((len(lbl) for lbl in labels), default=0)
            orient = (
                "h"
                if (
                    max_len > cfg.horizontal_label_length_threshold
                    or len(labels) > cfg.horizontal_distinct_threshold
                )
                else "v"
            )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BAR,
                rationale="Categorical proportions with Wilson 95% CI routed to BAR chart.",
                x_field="group_outcome",
                y_field="proportion",
                orientation=orient,
                source_stat_family=fam,
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale="Categorical output lacked plottable arrays; routed to TABLE_ONLY.",
            source_stat_family=fam,
        )

    if fam in (
        StatTestFamily.WELCH_T_TEST,
        StatTestFamily.MANN_WHITNEY_U,
        StatTestFamily.ANOVA,
        StatTestFamily.KRUSKAL_WALLIS,
    ):
        med = _find_series(stat, "group_median_iqr")
        mean = _find_series(stat, "group_mean_ci")
        if (med and _has_finite_y(med[0])) or (mean and _has_finite_y(mean[0])):
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BOX,
                rationale=(
                    "Group comparison routed to precomputed BOX plot with overlaid mean + 95% CI."
                ),
                x_field="group_label",
                y_field="value",
                source_stat_family=fam,
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale="Group comparison lacked finite summary arrays; routed to TABLE_ONLY.",
            source_stat_family=fam,
        )

    return ChartRoutingDecision(
        render_mode=VisualRenderMode.TABLE_ONLY,
        chart_type=None,
        rationale="Unhandled statistical family routed to TABLE_ONLY.",
        source_stat_family=fam,
    )


def route_visual(
    analysis: ProfileAnalysis | None,
    request: PresentationRequest,
) -> ChartRoutingDecision:
    """Deterministically route profiled query data or C7 stats to the canonical VisualRenderMode."""
    cfg = request.config

    if request.status in (
        ResponseStatus.AMBIGUOUS_CLARIFICATION,
        ResponseStatus.ZERO_COHORT,
        ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        ResponseStatus.EXECUTION_FAILED,
    ):
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale=f"Status {request.status.value} routes to EMPTY_STATE.",
        )

    if request.is_explain_prior and (analysis is None or analysis.profile.row_count == 0):
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale="EXPLAIN_PRIOR turn without new tabular rows routes to EMPTY_STATE.",
        )

    if analysis is not None and (
        analysis.profile.unit_homogeneity_checked and not analysis.profile.unit_homogeneous
    ):
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale=(
                "Mixed or missing measurement units detected; suppressed single-axis plotting "
                "to prevent silent unit mixing."
            ),
            caveat_messages=(
                "Mixed or missing measurement units detected across result rows; "
                "single-axis plotting is suppressed to prevent silent unit mixing.",
            ),
        )

    if request.statistical_results:
        primary_stat = _select_primary_stat(request.statistical_results)
        if primary_stat is not None:
            return _route_tier2_stat(primary_stat, request.statistical_results, request)

    if analysis is None or analysis.profile.row_count == 0:
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.EMPTY_STATE,
            chart_type=None,
            rationale="Zero-row tabular result routes to EMPTY_STATE.",
        )

    if request.plan_mode_hint == "COHORT_LINE_LIST":
        guidance = (
            (
                "Patient-level line-list tables cannot be plotted directly as a single chart; "
                "select a temporal trend or demographic/clinic breakdown instead.",
            )
            if request.readonly_action_kind == "chart_guidance"
            else ()
        )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale=(
                "Patient-level chart-review line list routes deterministically to TABLE_ONLY."
            ),
            caveat_messages=guidance,
        )

    profile = analysis.profile
    non_id_cols = [
        col
        for col in profile.columns
        if not is_identifier_column(col.name)
        and col.name.casefold() not in _NON_DIMENSION_COL_NAMES
    ]
    measure_cols = [
        col
        for col in non_id_cols
        if col.semantic_role
        in (ColumnSemanticRole.CONTINUOUS_NUMERIC, ColumnSemanticRole.COUNT_OR_RATE)
    ]
    temporal_cols = [col for col in non_id_cols if col.semantic_role == ColumnSemanticRole.TEMPORAL]
    cat_dims = [
        col
        for col in non_id_cols
        if col.semantic_role
        in (ColumnSemanticRole.ORDINAL_BAND, ColumnSemanticRole.NOMINAL_CATEGORICAL)
    ]

    if profile.row_count == 1:
        if len(measure_cols) >= cfg.wide_metric_threshold:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.TABLE_ONLY,
                chart_type=None,
                rationale="Wide single-row multi-metric record routes to TABLE_ONLY.",
            )
        if len(measure_cols) >= 1:
            primary_met = _select_primary_measure(measure_cols, request)
            guidance_cav = (
                (
                    "A single cohort summary row is displayed as a KPI card rather than a 1-bar "
                    "chart; select a temporal trend or demographic/clinic breakdown to plot.",
                )
                if request.readonly_action_kind == "chart_guidance"
                else ()
            )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.KPI_CARD,
                chart_type=None,
                rationale=(
                    "Single-row cohort summary retained as KPI_CARD with chartable pivot guidance."
                    if request.readonly_action_kind == "chart_guidance"
                    else "Single scalar result row routes to KPI_CARD."
                ),
                y_field=primary_met.name,
                caveat_messages=guidance_cav,
            )
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale="Single non-numeric row routes to TABLE_ONLY.",
        )

    if temporal_cols and temporal_cols[0].distinct_count >= 2 and measure_cols:
        t_col = temporal_cols[0]
        gap_caveat: tuple[str, ...] = ()
        if profile.time_series_gap_flag:
            gap_preview = ", ".join(analysis.missing_calendar_months[:5])
            suffix = "…" if len(analysis.missing_calendar_months) > 5 else ""
            gap_caveat = (
                f"Calendar gaps detected in temporal series "
                f"({len(analysis.missing_calendar_months)} "
                f"missing month(s): {gap_preview}{suffix}); plotted with explicit breaks.",
            )

        if len(cat_dims) == 1:
            series_col = cat_dims[0]
            if series_col.distinct_count > 5:
                return ChartRoutingDecision(
                    render_mode=VisualRenderMode.TABLE_ONLY,
                    chart_type=None,
                    rationale=(
                        f"Grouped temporal table has {series_col.distinct_count} series (> 5); "
                        "routed to TABLE_ONLY."
                    ),
                    caveat_messages=gap_caveat,
                )
            if series_col.distinct_count >= 2:
                return ChartRoutingDecision(
                    render_mode=VisualRenderMode.PLOTLY_CHART,
                    chart_type=ChartType.LINE,
                    rationale=(
                        "Long-format grouped temporal series routed to multi-line LINE chart."
                    ),
                    x_field=t_col.name,
                    y_field=measure_cols[0].name,
                    series_field=series_col.name,
                    caveat_messages=gap_caveat,
                )

        if len(cat_dims) <= 1 and len(measure_cols) <= 4:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.LINE,
                rationale=(
                    "Temporal trend routed to LINE chart"
                    + (" (paired multi-series)." if len(measure_cols) > 1 else ".")
                ),
                x_field=t_col.name,
                y_field=measure_cols[0].name,
                y_fields=tuple(m.name for m in measure_cols),
                caveat_messages=gap_caveat,
            )

        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale="Complex multi-dimension temporal table routed to TABLE_ONLY.",
            caveat_messages=gap_caveat,
        )

    if len(measure_cols) >= cfg.wide_metric_threshold:
        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale=(
                f"Wide multi-metric table ({len(measure_cols)} numeric columns >= "
                f"{cfg.wide_metric_threshold}) routes to TABLE_ONLY."
            ),
        )

    if len(cat_dims) >= 2:
        varying_cats = [col for col in cat_dims if col.distinct_count >= 2]
        if len(varying_cats) == 1:
            cat_dims = varying_cats

    if len(cat_dims) == 2 and measure_cols:
        c_a, c_b = cat_dims[0], cat_dims[1]
        if c_b.semantic_role == ColumnSemanticRole.ORDINAL_BAND and (
            c_a.semantic_role != ColumnSemanticRole.ORDINAL_BAND
        ):
            cat1, cat2 = c_b, c_a
        elif c_a.semantic_role == ColumnSemanticRole.ORDINAL_BAND:
            cat1, cat2 = c_a, c_b
        elif c_b.distinct_count > c_a.distinct_count:
            cat1, cat2 = c_b, c_a
        else:
            cat1, cat2 = c_a, c_b

        met = _select_primary_measure(measure_cols, request)
        if 2 <= cat2.distinct_count <= 4 and cat1.distinct_count <= cfg.max_nominal_categories:
            orient = (
                "h"
                if (
                    cat1.semantic_role != ColumnSemanticRole.ORDINAL_BAND
                    and (
                        cat1.max_label_length > cfg.horizontal_label_length_threshold
                        or cat1.distinct_count > cfg.horizontal_distinct_threshold
                    )
                )
                else "v"
            )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BAR,
                rationale="2-categorical (2-4 sub-groups) + 1 measure routed to grouped BAR.",
                x_field=cat1.name,
                y_field=met.name,
                series_field=cat2.name,
                orientation=orient,
            )

        if 5 <= cat1.distinct_count <= 30 and 5 <= cat2.distinct_count <= 30:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.HEATMAP,
                rationale="Dense 2-categorical (>=5x5) + 1 measure matrix routed to HEATMAP.",
                x_field=cat2.name,
                y_field=cat1.name,
                series_field=met.name,
            )

        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale=(
                "2-categorical matrix outside grouped-bar/heatmap bounds routes to TABLE_ONLY."
            ),
        )

    if len(cat_dims) == 1 and measure_cols:
        cat = cat_dims[0]
        met = _select_primary_measure(measure_cols, request)
        if cat.semantic_role == ColumnSemanticRole.ORDINAL_BAND:
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BAR,
                rationale="Ordinal band + measure routed to vertical BAR preserving natural order.",
                x_field=cat.name,
                y_field=met.name,
                orientation="v",
            )

        if cat.distinct_count <= cfg.max_nominal_categories:
            orient = (
                "h"
                if (
                    cat.max_label_length > cfg.horizontal_label_length_threshold
                    or cat.distinct_count > cfg.horizontal_distinct_threshold
                )
                else "v"
            )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BAR,
                rationale=(
                    "Nominal categorical + measure routed to "
                    f"{'horizontal' if orient == 'h' else 'vertical'} BAR."
                ),
                x_field=cat.name,
                y_field=met.name,
                orientation=orient,
            )

        if analysis.is_additive_metric.get(met.name, False):
            other_sum, other_cnt = _compute_top_n_other_stats(
                analysis,
                cat_col=cat.name,
                metric_col=met.name,
                top_n=cfg.top_n_categories,
            )
            return ChartRoutingDecision(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                chart_type=ChartType.BAR,
                rationale=(
                    f"High-cardinality additive count ({cat.distinct_count} > "
                    f"{cfg.max_nominal_categories}) routed to Top-{cfg.top_n_categories} + Other "
                    "horizontal BAR."
                ),
                x_field=cat.name,
                y_field=met.name,
                orientation="h",
                top_n_binned=True,
                other_bucket_sum=other_sum,
                other_bucket_count=other_cnt,
                caveat_messages=(
                    f"Displayed top {cfg.top_n_categories} categories and aggregated "
                    f"{other_cnt} remaining categories into 'Other'.",
                ),
            )

        return ChartRoutingDecision(
            render_mode=VisualRenderMode.TABLE_ONLY,
            chart_type=None,
            rationale=(
                f"High-cardinality non-additive metric '{met.name}' ({cat.distinct_count} "
                "categories) routed to TABLE_ONLY because summing rates/means is invalid."
            ),
        )

    return ChartRoutingDecision(
        render_mode=VisualRenderMode.TABLE_ONLY,
        chart_type=None,
        rationale="Tabular shape fell back to TABLE_ONLY.",
    )


def describe_column(col: ColumnProfile) -> str:
    """Format human-readable column label."""
    return col.name.replace("_", " ").strip().title()


__all__ = ["describe_column", "route_visual"]
