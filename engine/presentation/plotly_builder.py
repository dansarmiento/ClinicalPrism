"""Subsystem 3a: Zero-Data-Invention Declarative Plotly Spec Builder."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from engine.contracts import (
    ChartSpec,
    ChartType,
    PlottingSeriesData,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    VisualBlock,
    VisualRenderMode,
)
from engine.presentation.profiler import ORDINAL_AGE_BAND_ORDER, detect_missing_calendar_months
from engine.presentation.types import (
    ChartRoutingDecision,
    PresentationRequest,
    ProfileAnalysis,
)

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#000000",
)

OKABE_ITO_RGBA_FILL: tuple[str, ...] = (
    "rgba(0,114,178,0.18)",
    "rgba(230,159,0,0.18)",
    "rgba(0,158,115,0.18)",
    "rgba(204,121,167,0.18)",
    "rgba(86,180,233,0.18)",
    "rgba(213,94,0,0.18)",
    "rgba(240,228,66,0.18)",
    "rgba(0,0,0,0.18)",
)

CONTINUOUS_COLORSCALES: frozenset[str] = frozenset({"Viridis", "Cividis"})
BASE_PLOTLY_CONFIG: dict[str, Any] = {"responsive": True, "displaylogo": False}

_LEADING_INT_RE = re.compile(r"^(\d+)")
_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_YMD_PREFIX_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])")


@dataclass(frozen=True, slots=True)
class FidelityContext:
    """Metadata passed to the Clinical Visual Hygiene Gate for verification."""

    authorized_values: tuple[float, ...]
    expected_unit: str | None = None
    has_small_cells: bool = False
    has_long_labels: bool = False
    time_series_gap_flag: bool = False
    small_cell_blocked: bool = False
    max_label_len: int = 32


def _humanize_name(name: str) -> str:
    return name.replace("_", " ").strip().title()


def _truncate_label(label: str, limit: int) -> str:
    if len(label) <= limit:
        return label
    return label[: max(1, limit - 1)].rstrip() + "…"


def _format_axis_title(col_name: str, unit_label: str | None) -> str:
    base = _humanize_name(col_name)
    if unit_label and unit_label.casefold() not in base.casefold():
        return f"{base} ({unit_label})"
    return base


def _ordinal_sort_key(label: str) -> tuple[int, int, str]:
    if label in ORDINAL_AGE_BAND_ORDER:
        return (0, ORDINAL_AGE_BAND_ORDER.index(label), label)
    m = _LEADING_INT_RE.match(label.strip())
    if m:
        return (1, int(m.group(1)), label)
    return (2, 0, label)


def _to_ym_key(label: str) -> str | None:
    text = label.strip()
    if _YM_RE.match(text):
        return text
    m = _YMD_PREFIX_RE.match(text)
    if m and text[8:10] == "01":
        return f"{m.group(1)}-{m.group(2)}"
    return None


def _contiguous_months(ym_labels: Sequence[str]) -> list[str]:
    parsed: list[tuple[int, int]] = []
    for lbl in ym_labels:
        ym = _to_ym_key(lbl)
        if ym is None:
            return list(ym_labels)
        y_s, m_s = ym.split("-")
        parsed.append((int(y_s), int(m_s)))
    if len(parsed) < 2:
        return list(ym_labels)
    lo, hi = min(parsed), max(parsed)
    span = (hi[0] - lo[0]) * 12 + (hi[1] - lo[1]) + 1
    if span <= 1 or span > 2400:
        return list(ym_labels)
    out: list[str] = []
    cy, cm = lo
    while (cy, cm) <= hi:
        out.append(f"{cy:04d}-{cm:02d}")
        cm += 1
        if cm > 12:
            cm = 1
            cy += 1
    return out


def _collect_authorized_values(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    stats: Sequence[StatisticalComputeResult],
) -> tuple[float, ...]:
    vals: set[float] = set()
    if analysis is not None:
        for row in analysis.normalized_rows:
            for item in row:
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    fv = float(item)
                    if math.isfinite(fv):
                        vals.add(fv)
        for col_name, is_add in analysis.is_additive_metric.items():
            if is_add and col_name in analysis.column_names:
                c_idx = analysis.column_names.index(col_name)
                if decision.x_field and decision.x_field in analysis.column_names:
                    x_idx = analysis.column_names.index(decision.x_field)
                    grouped: dict[str, float] = {}
                    for row in analysis.normalized_rows:
                        xv = row[x_idx]
                        cv = row[c_idx]
                        if (
                            xv is not None
                            and isinstance(cv, (int, float))
                            and not isinstance(cv, bool)
                        ):
                            grouped[str(xv)] = grouped.get(str(xv), 0.0) + float(cv)
                    for g_sum in grouped.values():
                        if math.isfinite(g_sum):
                            vals.add(g_sum)
    if decision.top_n_binned and decision.other_bucket_sum is not None:
        vals.add(float(decision.other_bucket_sum))

    for stat in stats:
        for group in stat.group_summaries:
            vals.add(float(group.n))
            for num in (group.median, group.iqr, group.mean, group.sd):
                if num is not None:
                    vals.add(float(num))
        if stat.test_statistic is not None:
            vals.add(float(stat.test_statistic))
        if stat.effect_size is not None:
            vals.add(float(stat.effect_size.value))
        if stat.ci_95 is not None:
            vals.add(float(stat.ci_95.lower))
            vals.add(float(stat.ci_95.upper))
        for series in stat.plotting_arrays:
            for xv in series.x_values:
                if isinstance(xv, (int, float)) and not isinstance(xv, bool):
                    vals.add(float(xv))
            for arr in (series.y_values, series.lower_ci, series.upper_ci):
                for item in arr:
                    if item is not None:
                        vals.add(float(item))
    return tuple(sorted(vals))


def _series_map(stats: Sequence[StatisticalComputeResult]) -> dict[str, PlottingSeriesData]:
    mapping: dict[str, PlottingSeriesData] = {}
    for stat in stats:
        for s in stat.plotting_arrays:
            if s.series_name not in mapping:
                mapping[s.series_name] = s
    return mapping


def _format_p_text(stat: StatisticalComputeResult) -> str | None:
    if StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails:
        return None
    p = stat.fdr_adjusted_p_value if stat.fdr_adjusted_p_value is not None else stat.raw_p_value
    if p is None:
        return None
    if p < 0.0001:
        return "p < 0.0001"
    return f"p = {p:.4f}"


def _build_kpi_alt_text(analysis: ProfileAnalysis, decision: ChartRoutingDecision) -> str:
    row = analysis.normalized_rows[0]
    parts: list[str] = []
    for col_name, val in zip(analysis.column_names, row, strict=True):
        if val is None:
            continue
        unit = analysis.unit_labels_by_column.get(col_name)
        unit_sfx = f" {unit}" if unit else ""
        parts.append(f"{_humanize_name(col_name)}: {val}{unit_sfx}")
    if not parts:
        return "KPI summary card with zero non-null values."
    return "KPI Summary — " + "; ".join(parts)


def _build_tier1_bar(
    analysis: ProfileAnalysis,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    assert decision.x_field is not None and decision.y_field is not None
    x_idx = analysis.column_names.index(decision.x_field)
    y_idx = analysis.column_names.index(decision.y_field)
    is_ordinal = (
        next(c for c in analysis.profile.columns if c.name == decision.x_field).semantic_role.value
        == "ordinal_band"
    )
    is_additive = analysis.is_additive_metric.get(decision.y_field, False)
    unit_label = (
        analysis.unit_labels_by_column.get(decision.y_field) or analysis.resolved_unit_label
    )
    y_axis_title = _format_axis_title(decision.y_field, unit_label)
    x_axis_title = _humanize_name(decision.x_field)

    if decision.series_field is not None:
        s_idx = analysis.column_names.index(decision.series_field)
        grouped_vals: dict[tuple[str, str], float] = {}
        x_vals_set: list[str] = []
        s_vals_set: list[str] = []
        for row in analysis.normalized_rows:
            xv, sv, yv = row[x_idx], row[s_idx], row[y_idx]
            if xv is None or sv is None or not isinstance(yv, (int, float)) or isinstance(yv, bool):
                continue
            xs, ss = str(xv), str(sv)
            if xs not in x_vals_set:
                x_vals_set.append(xs)
            if ss not in s_vals_set:
                s_vals_set.append(ss)
            grouped_vals[(xs, ss)] = grouped_vals.get((xs, ss), 0.0) + float(yv)

        if is_ordinal:
            ordered_x = sorted(x_vals_set, key=_ordinal_sort_key)
        else:
            x_totals = {
                x: sum(grouped_vals.get((x, s), 0.0) for s in s_vals_set) for x in x_vals_set
            }
            ordered_x = sorted(x_vals_set, key=lambda x: (-x_totals[x], x))
        ordered_s = sorted(s_vals_set)

        has_long = any(len(x) > cfg.label_truncate_length for x in ordered_x)
        disp_x = [_truncate_label(x, cfg.label_truncate_length) for x in ordered_x]

        traces: list[dict[str, Any]] = []
        any_small_cell = False
        for idx, s_lbl in enumerate(ordered_s):
            y_series: list[float | None] = []
            custom_rows: list[list[str]] = []
            opacities: list[float] = []
            patterns: list[str] = []
            for full_x in ordered_x:
                val = grouped_vals.get((full_x, s_lbl))
                y_series.append(val)
                is_sc = (
                    is_additive and val is not None and 0.0 < val < float(cfg.small_cell_threshold)
                )
                if is_sc:
                    any_small_cell = True
                opacities.append(0.45 if is_sc else 0.9)
                patterns.append("/" if is_sc else "")
                warn = f" [Small cell n < {cfg.small_cell_threshold}]" if is_sc else ""
                custom_rows.append([full_x, s_lbl, warn])

            color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
            trace: dict[str, Any] = {
                "type": "bar",
                "name": s_lbl,
                "marker": {
                    "color": color,
                    "opacity": opacities,
                    "pattern": {"shape": patterns},
                },
                "customdata": custom_rows,
            }
            if decision.orientation == "h":
                trace["y"] = disp_x
                trace["x"] = y_series
                trace["orientation"] = "h"
                trace["hovertemplate"] = (
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    f"{y_axis_title}: %{{x}}%{{customdata[2]}}<extra></extra>"
                )
            else:
                trace["x"] = disp_x
                trace["y"] = y_series
                trace["hovertemplate"] = (
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    f"{y_axis_title}: %{{y}}%{{customdata[2]}}<extra></extra>"
                )
            traces.append(trace)

        title = (
            f"{_humanize_name(decision.y_field)} by {x_axis_title} "
            f"and {_humanize_name(decision.series_field)}"
        )
        layout: dict[str, Any] = {
            "title": {"text": title},
            "barmode": "group",
            "template": "plotly_white",
        }
        if decision.orientation == "h":
            layout["xaxis"] = {"title": {"text": y_axis_title}, "rangemode": "tozero"}
            layout["yaxis"] = {"title": {"text": x_axis_title}, "autorange": "reversed"}
        else:
            layout["xaxis"] = {"title": {"text": x_axis_title}}
            layout["yaxis"] = {"title": {"text": y_axis_title}, "rangemode": "tozero"}

        spec = ChartSpec(
            chart_type=ChartType.BAR,
            title=title,
            x_field=decision.x_field,
            y_field=decision.y_field,
            series_field=decision.series_field,
            x_label=x_axis_title,
            y_label=y_axis_title,
            source_query_hash=analysis.profile.query_hash,
        )
        rendered = {"data": traces, "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
        fidelity = FidelityContext(
            authorized_values=_collect_authorized_values(analysis, decision, ()),
            expected_unit=unit_label,
            has_small_cells=any_small_cell,
            has_long_labels=has_long,
            max_label_len=cfg.label_truncate_length,
        )
        return (spec, rendered, fidelity)

    # Single-series categorical/ordinal BAR
    totals: dict[str, float] = {}
    for row in analysis.normalized_rows:
        xv, yv = row[x_idx], row[y_idx]
        if xv is None or not isinstance(yv, (int, float)) or isinstance(yv, bool):
            continue
        totals[str(xv)] = totals.get(str(xv), 0.0) + float(yv)

    if is_ordinal:
        ordered_pairs = sorted(totals.items(), key=lambda kv: _ordinal_sort_key(kv[0]))
    else:
        ordered_pairs = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))

    if decision.top_n_binned and len(ordered_pairs) > cfg.top_n_categories:
        top_pairs = ordered_pairs[: cfg.top_n_categories]
        tail = ordered_pairs[cfg.top_n_categories :]
        other_sum = sum(v for _, v in tail)
        ordered_pairs = [*top_pairs, (f"Other ({len(tail)} categories)", other_sum)]

    full_labels = [lbl for lbl, _ in ordered_pairs]
    values = [val for _, val in ordered_pairs]
    has_long = any(len(lbl) > cfg.label_truncate_length for lbl in full_labels)
    disp_labels = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in full_labels]

    opacities_1d: list[float] = []
    patterns_1d: list[str] = []
    custom_1d: list[list[str]] = []
    any_small = False
    for full_lbl, val in ordered_pairs:
        is_sc = is_additive and 0.0 < val < float(cfg.small_cell_threshold)
        if is_sc:
            any_small = True
        opacities_1d.append(0.45 if is_sc else 0.9)
        patterns_1d.append("/" if is_sc else "")
        warn = f" [Small cell n < {cfg.small_cell_threshold}]" if is_sc else ""
        custom_1d.append([full_lbl, warn])

    trace_1d: dict[str, Any] = {
        "type": "bar",
        "name": _humanize_name(decision.y_field),
        "marker": {
            "color": OKABE_ITO_PALETTE[0],
            "opacity": opacities_1d,
            "pattern": {"shape": patterns_1d},
        },
        "customdata": custom_1d,
    }
    if decision.orientation == "h":
        trace_1d["y"] = disp_labels
        trace_1d["x"] = values
        trace_1d["orientation"] = "h"
        trace_1d["hovertemplate"] = (
            f"<b>%{{customdata[0]}}</b><br>{y_axis_title}: %{{x}}%{{customdata[1]}}<extra></extra>"
        )
    else:
        trace_1d["x"] = disp_labels
        trace_1d["y"] = values
        trace_1d["hovertemplate"] = (
            f"<b>%{{customdata[0]}}</b><br>{y_axis_title}: %{{y}}%{{customdata[1]}}<extra></extra>"
        )

    title_1d = f"{_humanize_name(decision.y_field)} by {x_axis_title}"
    layout_1d: dict[str, Any] = {
        "title": {"text": title_1d},
        "template": "plotly_white",
    }
    if decision.orientation == "h":
        layout_1d["xaxis"] = {"title": {"text": y_axis_title}, "rangemode": "tozero"}
        layout_1d["yaxis"] = {"title": {"text": x_axis_title}, "autorange": "reversed"}
    else:
        layout_1d["xaxis"] = {"title": {"text": x_axis_title}}
        layout_1d["yaxis"] = {"title": {"text": y_axis_title}, "rangemode": "tozero"}

    spec_1d = ChartSpec(
        chart_type=ChartType.BAR,
        title=title_1d,
        x_field=decision.x_field,
        y_field=decision.y_field,
        series_field=None,
        x_label=x_axis_title,
        y_label=y_axis_title,
        source_query_hash=analysis.profile.query_hash,
    )
    rendered_1d = {"data": [trace_1d], "layout": layout_1d, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity_1d = FidelityContext(
        authorized_values=_collect_authorized_values(analysis, decision, ()),
        expected_unit=unit_label,
        has_small_cells=any_small,
        has_long_labels=has_long,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec_1d, rendered_1d, fidelity_1d)


def _build_tier1_line(
    analysis: ProfileAnalysis,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    assert decision.x_field is not None and decision.y_field is not None
    x_idx = analysis.column_names.index(decision.x_field)
    x_axis_title = _humanize_name(decision.x_field)
    gap_flag = analysis.profile.time_series_gap_flag

    # Collect raw temporal keys in chronological order
    raw_x_vals = sorted(
        {str(row[x_idx]).strip() for row in analysis.normalized_rows if row[x_idx] is not None}
    )
    timeline = _contiguous_months(raw_x_vals) if gap_flag else raw_x_vals

    traces: list[dict[str, Any]] = []
    unit_label = (
        analysis.unit_labels_by_column.get(decision.y_field) or analysis.resolved_unit_label
    )
    y_axis_title = _format_axis_title(decision.y_field, unit_label)

    if decision.series_field is not None:
        s_idx = analysis.column_names.index(decision.series_field)
        y_idx = analysis.column_names.index(decision.y_field)
        series_names: list[str] = []
        lookup: dict[tuple[str, str], float] = {}
        for row in analysis.normalized_rows:
            xv, sv, yv = row[x_idx], row[s_idx], row[y_idx]
            if xv is None or sv is None or not isinstance(yv, (int, float)) or isinstance(yv, bool):
                continue
            xs = _to_ym_key(str(xv)) or str(xv).strip() if gap_flag else str(xv).strip()
            ss = str(sv)
            if ss not in series_names:
                series_names.append(ss)
            lookup[(ss, xs)] = float(yv)

        for idx, s_name in enumerate(sorted(series_names)):
            y_vals = [lookup.get((s_name, t)) for t in timeline]
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": s_name,
                    "x": timeline,
                    "y": y_vals,
                    "connectgaps": False,
                    "line": {"color": OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)], "width": 2},
                    "marker": {"color": OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)], "size": 6},
                    "hovertemplate": (
                        f"<b>{s_name}</b><br>{x_axis_title}: %{{x}}<br>"
                        f"{y_axis_title}: %{{y}}<extra></extra>"
                    ),
                }
            )
    else:
        y_fields = decision.y_fields or (decision.y_field,)
        for idx, yf in enumerate(y_fields):
            y_idx = analysis.column_names.index(yf)
            lookup_wide: dict[str, float] = {}
            for row in analysis.normalized_rows:
                xv, yv = row[x_idx], row[y_idx]
                if xv is None or not isinstance(yv, (int, float)) or isinstance(yv, bool):
                    continue
                xs = _to_ym_key(str(xv)) or str(xv).strip() if gap_flag else str(xv).strip()
                lookup_wide[xs] = float(yv)
            y_vals = [lookup_wide.get(t) for t in timeline]
            col_unit = analysis.unit_labels_by_column.get(yf) or unit_label
            yf_title = _format_axis_title(yf, col_unit)
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": _humanize_name(yf),
                    "x": timeline,
                    "y": y_vals,
                    "connectgaps": False,
                    "line": {"color": OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)], "width": 2},
                    "marker": {"color": OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)], "size": 6},
                    "hovertemplate": (
                        f"<b>{_humanize_name(yf)}</b><br>{x_axis_title}: %{{x}}<br>"
                        f"{yf_title}: %{{y}}<extra></extra>"
                    ),
                }
            )

    title = f"{_humanize_name(decision.y_field)} over {x_axis_title}"
    if len(traces) > 1 and decision.series_field is None:
        title = (
            " & ".join(_humanize_name(yf) for yf in (decision.y_fields or (decision.y_field,)))
            + f" over {x_axis_title}"
        )

    layout: dict[str, Any] = {
        "title": {"text": title},
        "xaxis": {"title": {"text": x_axis_title}},
        "yaxis": {"title": {"text": y_axis_title}},
        "template": "plotly_white",
    }
    if len(traces) > 1:
        layout["hovermode"] = "x unified"

    spec = ChartSpec(
        chart_type=ChartType.LINE,
        title=title,
        x_field=decision.x_field,
        y_field=decision.y_field,
        series_field=decision.series_field,
        x_label=x_axis_title,
        y_label=y_axis_title,
        source_query_hash=analysis.profile.query_hash,
    )
    rendered = {"data": traces, "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(analysis, decision, ()),
        expected_unit=unit_label,
        time_series_gap_flag=gap_flag,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier1_heatmap(
    analysis: ProfileAnalysis,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    assert decision.x_field and decision.y_field and decision.series_field
    x_idx = analysis.column_names.index(decision.x_field)
    y_idx = analysis.column_names.index(decision.y_field)
    z_idx = analysis.column_names.index(decision.series_field)

    x_labels = sorted({str(r[x_idx]) for r in analysis.normalized_rows if r[x_idx] is not None})
    y_labels = sorted({str(r[y_idx]) for r in analysis.normalized_rows if r[y_idx] is not None})
    cell_map: dict[tuple[str, str], float] = {}
    for r in analysis.normalized_rows:
        xv, yv, zv = r[x_idx], r[y_idx], r[z_idx]
        if (
            xv is not None
            and yv is not None
            and isinstance(zv, (int, float))
            and not isinstance(zv, bool)
        ):
            cell_map[(str(yv), str(xv))] = float(zv)

    z_matrix = [[cell_map.get((yl, xl)) for xl in x_labels] for yl in y_labels]
    has_long = any(len(lbl) > cfg.label_truncate_length for lbl in [*x_labels, *y_labels])
    disp_x = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in x_labels]
    disp_y = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in y_labels]
    custom_matrix = [[[yl, xl] for xl in x_labels] for yl in y_labels]

    unit_label = (
        analysis.unit_labels_by_column.get(decision.series_field) or analysis.resolved_unit_label
    )
    z_title = _format_axis_title(decision.series_field, unit_label)
    x_title = _humanize_name(decision.x_field)
    y_title = _humanize_name(decision.y_field)
    title = f"{_humanize_name(decision.series_field)} by {y_title} and {x_title}"

    trace: dict[str, Any] = {
        "type": "heatmap",
        "x": disp_x,
        "y": disp_y,
        "z": z_matrix,
        "colorscale": "Viridis",
        "colorbar": {"title": {"text": z_title}},
        "customdata": custom_matrix,
        "hovertemplate": (
            f"{y_title}: %{{customdata[0]}}<br>{x_title}: %{{customdata[1]}}<br>"
            f"{z_title}: %{{z}}<extra></extra>"
        ),
    }
    layout = {
        "title": {"text": title},
        "xaxis": {"title": {"text": x_title}},
        "yaxis": {"title": {"text": y_title}},
        "template": "plotly_white",
    }
    spec = ChartSpec(
        chart_type=ChartType.HEATMAP,
        title=title,
        x_field=decision.x_field,
        y_field=decision.y_field,
        series_field=decision.series_field,
        x_label=x_title,
        y_label=y_title,
        source_query_hash=analysis.profile.query_hash,
    )
    rendered = {"data": [trace], "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(analysis, decision, ()),
        expected_unit=unit_label,
        has_long_labels=has_long,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_box(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    stat = request.statistical_results[0]
    s_map = _series_map(request.statistical_results)
    med_s = s_map.get("group_median_iqr")
    mean_s = s_map.get("group_mean_ci")
    whisk_s = s_map.get("group_whiskers")

    primary = med_s or mean_s
    assert primary is not None
    full_labels = [str(x) for x in primary.x_values]
    has_long = any(len(lbl) > cfg.label_truncate_length for lbl in full_labels)
    disp_labels = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in full_labels]

    unit_label = analysis.resolved_unit_label if analysis is not None else None
    if unit_label is None and analysis is not None:
        for col_u in analysis.unit_labels_by_column.values():
            unit_label = col_u
            break
    y_title = _format_axis_title("measurement_value", unit_label)
    x_title = "Comparison Arm"
    title = f"Group Distribution & Mean 95% CI ({stat.test_family.value})"
    small_blocked = StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails
    small_arm_names = {
        g.group_label for g in stat.group_summaries if g.n < cfg.small_cell_threshold
    }

    traces: list[dict[str, Any]] = []
    if med_s is not None:
        q1_vals = list(med_s.lower_ci) if med_s.lower_ci else [None] * len(full_labels)
        med_vals = list(med_s.y_values)
        q3_vals = list(med_s.upper_ci) if med_s.upper_ci else [None] * len(full_labels)
        lo_f = list(whisk_s.lower_ci) if whisk_s is not None and whisk_s.lower_ci else q1_vals
        hi_f = list(whisk_s.upper_ci) if whisk_s is not None and whisk_s.upper_ci else q3_vals
        mean_vals = list(mean_s.y_values) if mean_s is not None else [None] * len(full_labels)
        box_trace: dict[str, Any] = {
            "type": "box",
            "name": "Median / IQR / Whiskers",
            "x": disp_labels,
            "q1": q1_vals,
            "median": med_vals,
            "q3": q3_vals,
            "lowerfence": lo_f,
            "upperfence": hi_f,
            "mean": mean_vals,
            "customdata": [
                [
                    lbl,
                    f" [Small cell n < {cfg.small_cell_threshold}]"
                    if lbl in small_arm_names
                    else "",
                ]
                for lbl in full_labels
            ],
            "marker": {"color": OKABE_ITO_PALETTE[0]},
            "line": {"color": OKABE_ITO_PALETTE[0]},
            "opacity": 0.45 if small_arm_names else 0.9,
            "hovertemplate": (
                "<b>%{customdata[0]}</b>%{customdata[1]}<br>"
                "Median: %{median}<br>Q1: %{q1} | Q3: %{q3}<extra></extra>"
            ),
        }
        traces.append(box_trace)

    if mean_s is not None:
        m_vals = list(mean_s.y_values)
        err_plus: list[float | None] = []
        err_minus: list[float | None] = []
        for idx, m_v in enumerate(m_vals):
            lo_v = mean_s.lower_ci[idx] if idx < len(mean_s.lower_ci) else None
            hi_v = mean_s.upper_ci[idx] if idx < len(mean_s.upper_ci) else None
            if m_v is not None and lo_v is not None and hi_v is not None:
                err_plus.append(float(hi_v) - float(m_v))
                err_minus.append(float(m_v) - float(lo_v))
            else:
                err_plus.append(None)
                err_minus.append(None)
        mean_trace: dict[str, Any] = {
            "type": "scatter",
            "mode": "markers",
            "name": "Mean (95% CI)",
            "x": disp_labels,
            "y": m_vals,
            "error_y": {
                "type": "data",
                "symmetric": False,
                "array": err_plus,
                "arrayminus": err_minus,
                "visible": True,
                "color": OKABE_ITO_PALETTE[5],
            },
            "marker": {"color": OKABE_ITO_PALETTE[5], "symbol": "diamond", "size": 9},
            "customdata": full_labels,
            "hovertemplate": (
                "<b>%{customdata}</b><br>"
                f"Mean ({unit_label or 'value'}): %{{y:.4g}}<extra></extra>"
            ),
        }
        traces.append(mean_trace)

    badge_parts: list[str] = [stat.test_family.value]
    if stat.effect_size is not None and stat.ci_95 is not None:
        badge_parts.append(
            f"{stat.effect_size.metric_name}={stat.effect_size.value:.3f} "
            f"(95% CI [{stat.ci_95.lower:.3f}, {stat.ci_95.upper:.3f}])"
        )
    p_str = _format_p_text(stat)
    if p_str is not None:
        badge_parts.append(p_str)
    elif small_blocked:
        badge_parts.append("Inferential statistics suppressed (n < 10)")

    annotations = [
        {
            "text": " | ".join(badge_parts),
            "xref": "paper",
            "yref": "paper",
            "x": 0.01,
            "y": 1.08,
            "showarrow": False,
            "align": "left",
            "font": {"size": 11, "color": "#000000"},
        }
    ]
    layout = {
        "title": {"text": title},
        "xaxis": {"title": {"text": x_title}},
        "yaxis": {"title": {"text": y_title}},
        "annotations": annotations,
        "template": "plotly_white",
    }
    q_hash = analysis.profile.query_hash if analysis is not None else stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.BOX,
        title=title,
        x_field="group_label",
        y_field="value",
        series_field=None,
        x_label=x_title,
        y_label=y_title,
        source_query_hash=q_hash,
    )
    rendered = {"data": traces, "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit=unit_label,
        has_small_cells=bool(small_arm_names),
        has_long_labels=has_long,
        small_cell_blocked=small_blocked,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_forest(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    stat = request.statistical_results[0]
    s_map = _series_map(request.statistical_results)
    risk = s_map["risk_metrics"]

    full_labels = [str(x).replace("_", " ").title() for x in risk.x_values]
    has_long = any(len(lbl) > cfg.label_truncate_length for lbl in full_labels)
    disp_labels = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in full_labels]

    pts = list(risk.y_values)
    err_plus: list[float | None] = []
    err_minus: list[float | None] = []
    all_positive = True
    for idx, pt in enumerate(pts):
        lo = risk.lower_ci[idx] if idx < len(risk.lower_ci) else None
        hi = risk.upper_ci[idx] if idx < len(risk.upper_ci) else None
        if pt is None or pt <= 0.0:
            all_positive = False
        if lo is not None and lo <= 0.0:
            all_positive = False
        if hi is not None and hi <= 0.0:
            all_positive = False
        if pt is not None and lo is not None and hi is not None:
            err_plus.append(float(hi) - float(pt))
            err_minus.append(float(pt) - float(lo))
        else:
            err_plus.append(None)
            err_minus.append(None)

    x_unit = "ratio (log scale, 95% CI)" if all_positive else "ratio (95% CI)"
    x_title = f"Effect {x_unit}"
    y_title = "Risk Metric"
    title = f"Association Risk Estimates ({stat.test_family.value})"

    trace: dict[str, Any] = {
        "type": "scatter",
        "mode": "markers",
        "name": "Effect Estimate (95% CI)",
        "x": pts,
        "y": disp_labels,
        "error_x": {
            "type": "data",
            "symmetric": False,
            "array": err_plus,
            "arrayminus": err_minus,
            "visible": True,
            "color": OKABE_ITO_PALETTE[0],
        },
        "marker": {"color": OKABE_ITO_PALETTE[0], "symbol": "square", "size": 10},
        "customdata": full_labels,
        "hovertemplate": ("<b>%{customdata}</b><br>Estimate: %{x:.4f}<extra></extra>"),
    }
    shapes = [
        {
            "type": "line",
            "x0": 1.0,
            "x1": 1.0,
            "y0": -0.5,
            "y1": max(0.5, len(disp_labels) - 0.5),
            "xref": "x",
            "yref": "y",
            "line": {"color": "#000000", "dash": "dash", "width": 1.5},
        }
    ]
    xaxis_cfg: dict[str, Any] = {"title": {"text": x_title}}
    if all_positive:
        xaxis_cfg["type"] = "log"

    p_str = _format_p_text(stat)
    annotations: list[dict[str, Any]] = []
    if p_str is not None:
        annotations.append(
            {
                "text": f"{stat.test_family.value} | {p_str}",
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": 1.08,
                "showarrow": False,
                "font": {"size": 11, "color": "#000000"},
            }
        )

    layout = {
        "title": {"text": title},
        "xaxis": xaxis_cfg,
        "yaxis": {"title": {"text": y_title}},
        "shapes": shapes,
        "annotations": annotations,
        "template": "plotly_white",
    }
    q_hash = analysis.profile.query_hash if analysis is not None else stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.FOREST,
        title=title,
        x_field="estimate",
        y_field="risk_metric",
        series_field=None,
        x_label=x_title,
        y_label=y_title,
        source_query_hash=q_hash,
    )
    rendered = {"data": [trace], "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit="ratio",
        has_long_labels=has_long,
        small_cell_blocked=StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_prop_bar(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    stat = request.statistical_results[0]
    s_map = _series_map(request.statistical_results)
    prop = s_map["group_proportion_ci"]

    full_labels = [str(x) for x in prop.x_values]
    has_long = any(len(lbl) > cfg.label_truncate_length for lbl in full_labels)
    disp_labels = [_truncate_label(lbl, cfg.label_truncate_length) for lbl in full_labels]

    small_blocked = StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails
    arm_n_map = {g.group_label: g.n for g in stat.group_summaries}

    vals = list(prop.y_values)
    err_plus: list[float | None] = []
    err_minus: list[float | None] = []
    opacities: list[float] = []
    patterns: list[str] = []
    custom_rows: list[list[str]] = []
    any_small = False

    for idx, full_lbl in enumerate(full_labels):
        arm_prefix = full_lbl.split(" | ")[0].strip()
        n_val = arm_n_map.get(arm_prefix)
        is_sc = (n_val is not None and n_val < cfg.small_cell_threshold) or (
            small_blocked and n_val is None
        )
        if is_sc:
            any_small = True
        opacities.append(0.45 if is_sc else 0.9)
        patterns.append("/" if is_sc else "")
        warn = f" [Small cell n < {cfg.small_cell_threshold}]" if is_sc else ""
        custom_rows.append([full_lbl, warn])

        yv = vals[idx]
        lo = prop.lower_ci[idx] if idx < len(prop.lower_ci) else None
        hi = prop.upper_ci[idx] if idx < len(prop.upper_ci) else None
        if yv is not None and lo is not None and hi is not None:
            err_plus.append(float(hi) - float(yv))
            err_minus.append(float(yv) - float(lo))
        else:
            err_plus.append(None)
            err_minus.append(None)

    y_title = "Proportion (95% Wilson CI)"
    x_title = "Group / Outcome"
    title = f"Outcome Proportions with Wilson 95% CI ({stat.test_family.value})"

    trace: dict[str, Any] = {
        "type": "bar",
        "name": "Proportion (95% CI)",
        "marker": {
            "color": OKABE_ITO_PALETTE[0],
            "opacity": opacities,
            "pattern": {"shape": patterns},
        },
        "customdata": custom_rows,
    }
    if decision.orientation == "h":
        trace["y"] = disp_labels
        trace["x"] = vals
        trace["orientation"] = "h"
        trace["error_x"] = {
            "type": "data",
            "symmetric": False,
            "array": err_plus,
            "arrayminus": err_minus,
            "visible": True,
            "color": "#000000",
        }
        trace["hovertemplate"] = (
            "<b>%{customdata[0]}</b><br>Proportion: %{x:.3f}%{customdata[1]}<extra></extra>"
        )
    else:
        trace["x"] = disp_labels
        trace["y"] = vals
        trace["error_y"] = {
            "type": "data",
            "symmetric": False,
            "array": err_plus,
            "arrayminus": err_minus,
            "visible": True,
            "color": "#000000",
        }
        trace["hovertemplate"] = (
            "<b>%{customdata[0]}</b><br>Proportion: %{y:.3f}%{customdata[1]}<extra></extra>"
        )

    layout: dict[str, Any] = {"title": {"text": title}, "template": "plotly_white"}
    if decision.orientation == "h":
        layout["xaxis"] = {"title": {"text": y_title}, "rangemode": "tozero"}
        layout["yaxis"] = {"title": {"text": x_title}, "autorange": "reversed"}
    else:
        layout["xaxis"] = {"title": {"text": x_title}}
        layout["yaxis"] = {"title": {"text": y_title}, "rangemode": "tozero"}

    q_hash = analysis.profile.query_hash if analysis is not None else stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        title=title,
        x_field="group_outcome",
        y_field="proportion",
        series_field=None,
        x_label=x_title,
        y_label=y_title,
        source_query_hash=q_hash,
    )
    rendered = {"data": [trace], "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit="Proportion",
        has_small_cells=any_small,
        has_long_labels=has_long,
        small_cell_blocked=small_blocked,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_kaplan_meier(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    stat = request.statistical_results[0]
    s_map = _series_map(request.statistical_results)
    small_blocked = StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails

    km_series = [s for s in stat.plotting_arrays if s.series_name.startswith("km_survival:")]
    traces: list[dict[str, Any]] = []
    max_t = 0.0

    for idx, surv_s in enumerate(km_series):
        arm = surv_s.series_name.split(":", 1)[1]
        risk_s = s_map.get(f"km_at_risk:{arm}")
        times = list(surv_s.x_values)
        for t in times:
            if isinstance(t, (int, float)) and float(t) > max_t:
                max_t = float(t)
        color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
        fill_rgba = OKABE_ITO_RGBA_FILL[idx % len(OKABE_ITO_RGBA_FILL)]

        if surv_s.lower_ci and surv_s.upper_ci:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{arm} 95% CI Lower",
                    "x": times,
                    "y": list(surv_s.lower_ci),
                    "line": {"shape": "hv", "width": 0, "color": "rgba(0,0,0,0)"},
                    "showlegend": False,
                    "hoverinfo": "skip",
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{arm} 95% CI",
                    "x": times,
                    "y": list(surv_s.upper_ci),
                    "line": {"shape": "hv", "width": 0, "color": "rgba(0,0,0,0)"},
                    "fill": "tonexty",
                    "fillcolor": fill_rgba,
                    "showlegend": False,
                    "hoverinfo": "skip",
                }
            )

        at_risk_vals = list(risk_s.y_values) if risk_s is not None else [None] * len(times)
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": arm,
                "x": times,
                "y": list(surv_s.y_values),
                "line": {"shape": "hv", "color": color, "width": 2.5},
                "customdata": at_risk_vals,
                "hovertemplate": (
                    f"<b>{arm}</b><br>Time (days): %{{x}}<br>"
                    "Survival: %{y:.3f}<br>At risk: %{customdata:.0f}<extra></extra>"
                ),
            }
        )

    shapes = [
        {
            "type": "line",
            "x0": 0.0,
            "x1": max_t if max_t > 0.0 else 1.0,
            "y0": 0.5,
            "y1": 0.5,
            "xref": "x",
            "yref": "y",
            "line": {"color": "#000000", "dash": "dot", "width": 1.2},
        }
    ]

    annotations: list[dict[str, Any]] = []
    med_s = s_map.get("km_median_survival")
    med_parts: list[str] = []
    if med_s is not None:
        for lbl, mv in zip(med_s.x_values, med_s.y_values, strict=True):
            if mv is not None:
                med_parts.append(f"{lbl} median={mv:.1f}d")
            else:
                med_parts.append(f"{lbl} median=NR")

    stat_parts: list[str] = []
    if not small_blocked:
        if stat.effect_size is not None and stat.ci_95 is not None:
            stat_parts.append(
                f"{stat.effect_size.metric_name}={stat.effect_size.value:.3f} "
                f"(95% CI [{stat.ci_95.lower:.3f}, {stat.ci_95.upper:.3f}])"
            )
        p_str = _format_p_text(stat)
        if p_str is not None:
            stat_parts.append(p_str)
    else:
        stat_parts.append("Log-Rank p-value & HR suppressed (n < 10)")

    summary_badge = " | ".join([*med_parts, *stat_parts])
    if summary_badge:
        annotations.append(
            {
                "text": summary_badge,
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": 1.08,
                "showarrow": False,
                "align": "left",
                "font": {"size": 11, "color": "#000000"},
            }
        )

    x_title = "Follow-Up Time (days)"
    y_title = "Survival Probability (proportion)"
    title = "Kaplan-Meier Survival Curves with 95% Log-Log Greenwood CI"
    layout = {
        "title": {"text": title},
        "xaxis": {"title": {"text": x_title}},
        "yaxis": {"title": {"text": y_title}, "range": [0.0, 1.05]},
        "shapes": shapes,
        "annotations": annotations,
        "template": "plotly_white",
    }
    q_hash = analysis.profile.query_hash if analysis is not None else stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.KAPLAN_MEIER,
        title=title,
        x_field="duration_days",
        y_field="survival_probability",
        series_field="stratum",
        x_label=x_title,
        y_label=y_title,
        source_query_hash=q_hash,
    )
    rendered = {"data": traces, "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit="proportion",
        small_cell_blocked=small_blocked,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_time_series(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    s_map = _series_map(request.statistical_results)
    obs_s = s_map["observed_rate"]
    sen_s = s_map.get("sens_trend_line")
    mad_s = s_map.get("rolling_mad_baseline")
    z_s = s_map.get("robust_z_score")
    anom_s = s_map.get("anomaly_flag")

    raw_periods = [str(x) for x in obs_s.x_values]
    missing_from_obs = detect_missing_calendar_months(obs_s.x_values)
    gap_flag = bool(missing_from_obs) or (
        analysis.profile.time_series_gap_flag if analysis is not None else False
    )
    timeline = _contiguous_months(raw_periods) if gap_flag else raw_periods

    def _align_series(
        series: PlottingSeriesData | None,
        attr: str = "y_values",
    ) -> list[float | None]:
        if series is None:
            return [None] * len(timeline)
        seq = getattr(series, attr)
        if not seq:
            return [None] * len(timeline)
        by_period: dict[str, float | None] = {}
        for px, pv in zip(series.x_values, seq, strict=True):
            key = _to_ym_key(str(px)) or str(px) if gap_flag else str(px)
            by_period[key] = float(pv) if pv is not None else None
        return [by_period.get(t) for t in timeline]

    traces: list[dict[str, Any]] = []
    if mad_s is not None and mad_s.lower_ci and mad_s.upper_ci:
        lo_vals = _align_series(mad_s, "lower_ci")
        hi_vals = _align_series(mad_s, "upper_ci")
        base_vals = _align_series(mad_s, "y_values")
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "MAD Envelope Lower",
                "x": timeline,
                "y": lo_vals,
                "connectgaps": False,
                "line": {"width": 0, "color": "rgba(0,0,0,0)"},
                "showlegend": False,
                "hoverinfo": "skip",
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Rolling MAD Envelope",
                "x": timeline,
                "y": hi_vals,
                "connectgaps": False,
                "line": {"width": 0, "color": "rgba(0,0,0,0)"},
                "fill": "tonexty",
                "fillcolor": OKABE_ITO_RGBA_FILL[4],
                "hoverinfo": "skip",
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Rolling MAD Baseline",
                "x": timeline,
                "y": base_vals,
                "connectgaps": False,
                "line": {"color": OKABE_ITO_PALETTE[4], "dash": "dot", "width": 1.8},
            }
        )

    obs_vals = _align_series(obs_s, "y_values")
    traces.append(
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Observed Series",
            "x": timeline,
            "y": obs_vals,
            "connectgaps": False,
            "line": {"color": OKABE_ITO_PALETTE[0], "width": 2.2},
            "marker": {"color": OKABE_ITO_PALETTE[0], "size": 6},
        }
    )

    if sen_s is not None:
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Theil-Sen Trend",
                "x": timeline,
                "y": _align_series(sen_s, "y_values"),
                "connectgaps": False,
                "line": {"color": OKABE_ITO_PALETTE[2], "dash": "dash", "width": 2},
            }
        )

    if anom_s is not None:
        anom_x: list[str] = []
        anom_y: list[float] = []
        anom_z: list[float | None] = []
        obs_by_p = {str(px): pv for px, pv in zip(obs_s.x_values, obs_s.y_values, strict=True)}
        z_by_p = (
            {str(px): zv for px, zv in zip(z_s.x_values, z_s.y_values, strict=True)}
            if z_s is not None
            else {}
        )
        for px, flag_v in zip(anom_s.x_values, anom_s.y_values, strict=True):
            if flag_v == 1.0:
                ov = obs_by_p.get(str(px))
                if ov is not None:
                    anom_x.append(str(px))
                    anom_y.append(float(ov))
                    anom_z.append(z_by_p.get(str(px)))
        if anom_x:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": "MAD Anomaly",
                    "x": anom_x,
                    "y": anom_y,
                    "marker": {"color": OKABE_ITO_PALETTE[5], "symbol": "diamond", "size": 11},
                    "customdata": anom_z,
                    "hovertemplate": (
                        "<b>Anomaly</b><br>Period: %{x}<br>Value: %{y}<br>"
                        "Robust Z: %{customdata:.2f}<extra></extra>"
                    ),
                }
            )

    unit_label = analysis.resolved_unit_label if analysis is not None else None
    if unit_label is None and analysis is not None:
        for col_u in analysis.unit_labels_by_column.values():
            unit_label = col_u
            break
    if unit_label is None:
        unit_label = "rate"
    x_title = "Period"
    y_title = _format_axis_title("observed_rate", unit_label)
    title = "Longitudinal Trend (Theil-Sen / Mann-Kendall) & Rolling MAD Anomalies"

    mk_stat = next(
        (s for s in request.statistical_results if s.test_family == StatTestFamily.MANN_KENDALL),
        request.statistical_results[0],
    )
    small_blocked = StatGuardrail.SMALL_CELL_BLOCKED in mk_stat.guardrails
    layout = {
        "title": {"text": title},
        "xaxis": {"title": {"text": x_title}},
        "yaxis": {"title": {"text": y_title}},
        "hovermode": "x unified",
        "template": "plotly_white",
    }
    q_hash = analysis.profile.query_hash if analysis is not None else mk_stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.LINE,
        title=title,
        x_field="period",
        y_field="observed_rate",
        series_field=None,
        x_label=x_title,
        y_label=y_title,
        source_query_hash=q_hash,
    )
    rendered = {"data": traces, "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit=unit_label,
        time_series_gap_flag=gap_flag,
        small_cell_blocked=small_blocked,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def _build_tier2_sankey(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[ChartSpec, dict[str, Any], FidelityContext]:
    cfg = request.config
    stat = request.statistical_results[0]
    s_map = _series_map(request.statistical_results)
    nodes_s = s_map["sankey_nodes"]
    src_s = s_map["sankey_links_source"]
    dst_s = s_map["sankey_links_target"]
    val_s = s_map["sankey_links_value"]

    full_nodes = [str(n) for n in nodes_s.x_values]
    has_long = any(len(n) > cfg.label_truncate_length for n in full_nodes)
    disp_nodes = [_truncate_label(n, cfg.label_truncate_length) for n in full_nodes]
    node_counts = [float(v) if v is not None else 0.0 for v in nodes_s.y_values]

    node_colors: list[str] = []
    for lbl in full_nodes:
        if lbl.startswith("L1:"):
            node_colors.append(OKABE_ITO_PALETTE[0])
        elif lbl.startswith("L2:"):
            node_colors.append(OKABE_ITO_PALETTE[2])
        elif lbl.startswith("L3:"):
            node_colors.append(OKABE_ITO_PALETTE[1])
        else:
            node_colors.append(OKABE_ITO_PALETTE[4])

    sources = [int(v) for v in src_s.y_values if v is not None]
    targets = [int(v) for v in dst_s.y_values if v is not None]
    values = [float(v) for v in val_s.y_values if v is not None]
    link_labels = [str(k) for k in val_s.x_values]

    trace: dict[str, Any] = {
        "type": "sankey",
        "arrangement": "snap",
        "node": {
            "pad": 15,
            "thickness": 20,
            "label": disp_nodes,
            "color": node_colors,
            "customdata": [[fn, cnt] for fn, cnt in zip(full_nodes, node_counts, strict=True)],
            "hovertemplate": (
                "<b>%{customdata[0]}</b><br>Patients: %{customdata[1]:.0f}<extra></extra>"
            ),
        },
        "link": {
            "source": sources,
            "target": targets,
            "value": values,
            "customdata": link_labels,
            "hovertemplate": "%{customdata}<br>Patients: %{value:.0f}<extra></extra>",
        },
    }
    title = "Longitudinal Treatment Pathway Transitions (L1 → L2 → L3)"
    layout = {"title": {"text": title}, "template": "plotly_white"}
    q_hash = analysis.profile.query_hash if analysis is not None else stat.query_hash
    spec = ChartSpec(
        chart_type=ChartType.SANKEY,
        title=title,
        x_field="pathway_step",
        y_field="patient_flow",
        series_field=None,
        x_label="Line of Therapy",
        y_label="Patient Flow (patients)",
        source_query_hash=q_hash,
    )
    rendered = {"data": [trace], "layout": layout, "config": dict(BASE_PLOTLY_CONFIG)}
    fidelity = FidelityContext(
        authorized_values=_collect_authorized_values(
            analysis, decision, request.statistical_results
        ),
        expected_unit=None,
        has_long_labels=has_long,
        small_cell_blocked=StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails,
        max_label_len=cfg.label_truncate_length,
    )
    return (spec, rendered, fidelity)


def build_plotly_visual(
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    request: PresentationRequest,
) -> tuple[VisualBlock, FidelityContext | None]:
    """Build Block 3 VisualBlock (plus FidelityContext when render_mode == PLOTLY_CHART)."""
    if decision.render_mode == VisualRenderMode.EMPTY_STATE:
        reason = request.short_circuit_reason or decision.rationale
        return (
            VisualBlock(
                render_mode=VisualRenderMode.EMPTY_STATE,
                alt_text=f"Empty visual state: {reason}",
                chart_spec=None,
                rendered_spec=None,
            ),
            None,
        )

    if decision.render_mode == VisualRenderMode.KPI_CARD:
        assert analysis is not None
        return (
            VisualBlock(
                render_mode=VisualRenderMode.KPI_CARD,
                alt_text=_build_kpi_alt_text(analysis, decision),
                chart_spec=None,
                rendered_spec=None,
            ),
            None,
        )

    if decision.render_mode == VisualRenderMode.TABLE_ONLY:
        return (
            VisualBlock(
                render_mode=VisualRenderMode.TABLE_ONLY,
                alt_text=f"Tabular view rendered: {decision.rationale}",
                chart_spec=None,
                rendered_spec=None,
            ),
            None,
        )

    # VisualRenderMode.PLOTLY_CHART
    chart_type = decision.chart_type
    if decision.source_stat_family is not None:
        if chart_type == ChartType.BOX:
            spec, rendered, fidelity = _build_tier2_box(analysis, decision, request)
        elif chart_type == ChartType.FOREST:
            spec, rendered, fidelity = _build_tier2_forest(analysis, decision, request)
        elif chart_type == ChartType.BAR:
            spec, rendered, fidelity = _build_tier2_prop_bar(analysis, decision, request)
        elif chart_type == ChartType.KAPLAN_MEIER:
            spec, rendered, fidelity = _build_tier2_kaplan_meier(analysis, decision, request)
        elif chart_type == ChartType.LINE:
            spec, rendered, fidelity = _build_tier2_time_series(analysis, decision, request)
        elif chart_type == ChartType.SANKEY:
            spec, rendered, fidelity = _build_tier2_sankey(analysis, decision, request)
        else:
            raise ValueError(f"Unsupported Tier 2 ChartType: {chart_type}")
    else:
        assert analysis is not None
        if chart_type == ChartType.BAR:
            spec, rendered, fidelity = _build_tier1_bar(analysis, decision, request)
        elif chart_type == ChartType.LINE:
            spec, rendered, fidelity = _build_tier1_line(analysis, decision, request)
        elif chart_type == ChartType.HEATMAP:
            spec, rendered, fidelity = _build_tier1_heatmap(analysis, decision, request)
        else:
            raise ValueError(f"Unsupported Tier 1 ChartType: {chart_type}")

    alt_text = f"{spec.title} ({spec.chart_type.value} chart; {spec.x_label} vs {spec.y_label})."
    return (
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=alt_text,
            chart_spec=spec,
            rendered_spec=rendered,
        ),
        fidelity,
    )


__all__ = [
    "BASE_PLOTLY_CONFIG",
    "CONTINUOUS_COLORSCALES",
    "FidelityContext",
    "OKABE_ITO_PALETTE",
    "OKABE_ITO_RGBA_FILL",
    "build_plotly_visual",
]
