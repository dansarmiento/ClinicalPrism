"""Subsystem 3b: Clinical Visual Hygiene Gate & Data-to-Chart Array Fidelity Validator."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from engine.contracts import ChartType, VisualBlock, VisualRenderMode
from engine.presentation.plotly_builder import (
    CONTINUOUS_COLORSCALES,
    OKABE_ITO_PALETTE,
    OKABE_ITO_RGBA_FILL,
)
from engine.presentation.types import HygieneAuditReport

_ALLOWED_TRACE_TYPES = frozenset(
    {"bar", "scatter", "box", "violin", "heatmap", "sankey", "histogram"}
)
_ALLOWED_COLORS = frozenset(
    c.casefold() for c in (*OKABE_ITO_PALETTE, *OKABE_ITO_RGBA_FILL, "rgba(0,0,0,0)")
)
_P_VALUE_TEXT_RE = re.compile(
    r"\bp(?:-value)?\s*(?:(?:<=|>=|<|>|=|≤|≥|:)|(?:of|is|was)\b)\s*[0-9.eE+-]+",
    re.IGNORECASE,
)
_OVERLAY_TRACE_NAMES = frozenset(
    {
        "MAD Envelope Lower",
        "Rolling MAD Envelope",
        "Rolling MAD Baseline",
        "Theil-Sen Trend",
    }
)


def _is_authorized(value: float, authorized: Sequence[float]) -> bool:
    return any(math.isclose(value, auth, rel_tol=1e-6, abs_tol=1e-5) for auth in authorized)


def _is_numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_error_bounds(
    *,
    base_vals: Sequence[Any],
    err_cfg: dict[str, Any],
    authorized: Sequence[float],
    trace_idx: int,
    axis_name: str,
    violations: list[str],
) -> None:
    arr_plus = err_cfg.get("array")
    arr_minus = err_cfg.get("arrayminus")
    if arr_plus is not None:
        if not isinstance(arr_plus, list) or len(arr_plus) != len(base_vals):
            violations.append(
                f"array_length_parity: trace[{trace_idx}].error_{axis_name}.array length mismatch."
            )
        else:
            for i, (bv, dv) in enumerate(zip(base_vals, arr_plus, strict=True)):
                if bv is not None and dv is not None:
                    if not (_is_numeric(bv) and _is_numeric(dv)):
                        violations.append(
                            f"data_to_chart_array_fidelity: non-numeric error_{axis_name} "
                            f"bound at trace[{trace_idx}][{i}]."
                        )
                    else:
                        reconstructed = float(bv) + float(dv)
                        if not _is_authorized(reconstructed, authorized):
                            violations.append(
                                f"data_to_chart_array_fidelity: "
                                f"trace[{trace_idx}].error_{axis_name} "
                                f"upper bound {reconstructed} not in authorized source data."
                            )
    if arr_minus is not None:
        if not isinstance(arr_minus, list) or len(arr_minus) != len(base_vals):
            violations.append(
                f"array_length_parity: trace[{trace_idx}].error_{axis_name}.arrayminus "
                "length mismatch."
            )
        else:
            for i, (bv, dv) in enumerate(zip(base_vals, arr_minus, strict=True)):
                if bv is not None and dv is not None:
                    if not (_is_numeric(bv) and _is_numeric(dv)):
                        violations.append(
                            f"data_to_chart_array_fidelity: non-numeric error_{axis_name} "
                            f"lower bound at trace[{trace_idx}][{i}]."
                        )
                    else:
                        reconstructed = float(bv) - float(dv)
                        if not _is_authorized(reconstructed, authorized):
                            violations.append(
                                f"data_to_chart_array_fidelity: "
                                f"trace[{trace_idx}].error_{axis_name} "
                                f"lower bound {reconstructed} not in authorized source data."
                            )


def _extract_trace_colors(trace: dict[str, Any]) -> list[str]:
    colors: list[str] = []
    for key in ("marker", "line"):
        sub = trace.get(key)
        if isinstance(sub, dict):
            c = sub.get("color")
            if isinstance(c, str):
                colors.append(c)
            elif isinstance(c, list):
                colors.extend(str(item) for item in c if isinstance(item, str))
    fc = trace.get("fillcolor")
    if isinstance(fc, str):
        colors.append(fc)
    node = trace.get("node")
    if isinstance(node, dict):
        nc = node.get("color")
        if isinstance(nc, str):
            colors.append(nc)
        elif isinstance(nc, list):
            colors.extend(str(item) for item in nc if isinstance(item, str))
    return colors


def validate_plotly_hygiene(
    visual: VisualBlock,
    *,
    authorized_values: Sequence[float],
    expected_unit: str | None = None,
    has_small_cells: bool = False,
    has_long_labels: bool = False,
    time_series_gap_flag: bool = False,
    small_cell_blocked: bool = False,
    max_label_len: int = 32,
) -> HygieneAuditReport:
    """Enforce the 9-rule Clinical Visual Hygiene Gate & Data-to-Chart Array Fidelity check."""
    checked_rules = (
        "schema_structure",
        "json_finiteness",
        "array_length_parity",
        "data_to_chart_array_fidelity",
        "zero_baseline_bar",
        "explicit_units",
        "colorblind_safe_palette",
        "label_truncation_and_hover",
        "small_cell_and_gap_hygiene",
    )
    violations: list[str] = []

    if visual.render_mode != VisualRenderMode.PLOTLY_CHART:
        return HygieneAuditReport(passed=True, violations=(), checked_rules=checked_rules)

    if visual.chart_spec is None or not isinstance(visual.rendered_spec, dict):
        violations.append("schema_structure: PLOTLY_CHART requires chart_spec and rendered_spec.")
        return HygieneAuditReport(
            passed=False, violations=tuple(violations), checked_rules=checked_rules
        )

    spec = visual.rendered_spec
    data = spec.get("data")
    layout = spec.get("layout")
    config = spec.get("config")

    # 1. Schema Structure
    if not isinstance(data, list) or len(data) == 0:
        violations.append("schema_structure: rendered_spec.data must be a non-empty list.")
        return HygieneAuditReport(
            passed=False, violations=tuple(violations), checked_rules=checked_rules
        )
    if not isinstance(layout, dict):
        violations.append("schema_structure: rendered_spec.layout must be a dict.")
        return HygieneAuditReport(
            passed=False, violations=tuple(violations), checked_rules=checked_rules
        )
    title_obj = layout.get("title")
    title_text = title_obj.get("text") if isinstance(title_obj, dict) else title_obj
    if not isinstance(title_text, str) or not title_text.strip():
        violations.append("schema_structure: layout.title.text must be non-empty.")
    if not isinstance(config, dict) or config.get("responsive") is not True:
        violations.append("schema_structure: config.responsive must be True.")

    # 2. JSON Finiteness (allow_nan=False)
    try:
        json.dumps(spec, allow_nan=False)
    except (TypeError, ValueError) as exc:
        violations.append(f"json_finiteness: non-finite or non-JSON value ({exc}).")

    # 3 & 4. Array Length Parity + Data-to-Chart Array Fidelity + 7. Palette
    chart_type = visual.chart_spec.chart_type
    has_small_cell_marker_ok = False
    has_primary_gap_none_break = False

    for idx, trace in enumerate(data):
        if not isinstance(trace, dict):
            violations.append(f"schema_structure: data[{idx}] must be a dict.")
            continue
        t_type = trace.get("type")
        if t_type not in _ALLOWED_TRACE_TYPES:
            violations.append(f"schema_structure: unsupported trace type '{t_type}'.")
            continue

        # Palette check
        for col_str in _extract_trace_colors(trace):
            if col_str.casefold() not in _ALLOWED_COLORS:
                violations.append(
                    f"colorblind_safe_palette: unauthorized color '{col_str}' in trace[{idx}]."
                )
        if t_type == "heatmap":
            cscale = trace.get("colorscale")
            if cscale not in CONTINUOUS_COLORSCALES:
                violations.append(
                    f"colorblind_safe_palette: heatmap colorscale '{cscale}' "
                    "must be Viridis/Cividis."
                )

        # Trace-specific array parity & fidelity
        if t_type == "sankey":
            node = trace.get("node") or {}
            link = trace.get("link") or {}
            labels = node.get("label") or []
            src = link.get("source") or []
            dst = link.get("target") or []
            vals = link.get("value") or []
            if not (len(src) == len(dst) == len(vals)):
                violations.append(
                    f"array_length_parity: sankey link source/target/value lengths "
                    f"differ in trace[{idx}]."
                )
            n_nodes = len(labels)
            for si, di in zip(src, dst, strict=False):
                if not (
                    isinstance(si, int) and not isinstance(si, bool) and 0 <= si < n_nodes
                ) or not (isinstance(di, int) and not isinstance(di, bool) and 0 <= di < n_nodes):
                    violations.append(
                        f"array_length_parity: sankey index ({si} -> {di}) "
                        f"out of [0, {n_nodes - 1}]."
                    )
            for lv in vals:
                if not _is_numeric(lv) or not _is_authorized(float(lv), authorized_values):
                    violations.append(
                        f"data_to_chart_array_fidelity: sankey link value {lv} not authorized."
                    )
            if has_long_labels and any(len(str(lbl)) > max_label_len for lbl in labels):
                violations.append(
                    f"label_truncation_and_hover: sankey node label exceeds {max_label_len} chars."
                )
            continue

        if t_type == "heatmap":
            x_arr = trace.get("x") or []
            y_arr = trace.get("y") or []
            z_mat = trace.get("z") or []
            if len(z_mat) != len(y_arr) or any(len(row) != len(x_arr) for row in z_mat):
                violations.append(
                    f"array_length_parity: heatmap z matrix shape mismatch in trace[{idx}]."
                )
            for row in z_mat:
                for zv in row:
                    if zv is not None and (
                        not _is_numeric(zv) or not _is_authorized(float(zv), authorized_values)
                    ):
                        violations.append(
                            f"data_to_chart_array_fidelity: heatmap z cell {zv} not authorized."
                        )
            if has_long_labels:
                for lbl in [*x_arr, *y_arr]:
                    if isinstance(lbl, str) and len(lbl) > max_label_len:
                        violations.append(
                            f"label_truncation_and_hover: heatmap label '{lbl}' "
                            f"exceeds {max_label_len} chars."
                        )
                if not trace.get("customdata") or not trace.get("hovertemplate"):
                    violations.append(
                        f"label_truncation_and_hover: heatmap trace[{idx}] with long labels "
                        "must provide customdata and hovertemplate."
                    )
            continue

        if t_type == "box":
            if trace.get("y") is not None:
                violations.append(
                    f"data_to_chart_array_fidelity: box trace[{idx}] must use precomputed "
                    "quantiles only; raw 'y' vector is forbidden."
                )
            x_arr = trace.get("x")
            q1_arr = trace.get("q1")
            med_arr = trace.get("median")
            q3_arr = trace.get("q3")
            lf_arr = trace.get("lowerfence")
            uf_arr = trace.get("upperfence")
            mean_arr = trace.get("mean")
            if not isinstance(x_arr, list) or not x_arr:
                violations.append(f"array_length_parity: box trace[{idx}] missing x labels.")
                continue
            expected_len = len(x_arr)
            for fname, arr in (
                ("q1", q1_arr),
                ("median", med_arr),
                ("q3", q3_arr),
                ("lowerfence", lf_arr),
                ("upperfence", uf_arr),
                ("mean", mean_arr),
            ):
                if arr is None:
                    continue
                if not isinstance(arr, list) or len(arr) != expected_len:
                    violations.append(
                        f"array_length_parity: box trace[{idx}].{fname} length mismatch."
                    )
                else:
                    for val in arr:
                        if val is not None and (
                            not _is_numeric(val)
                            or not _is_authorized(float(val), authorized_values)
                        ):
                            violations.append(
                                f"data_to_chart_array_fidelity: box {fname} value {val} "
                                "not in authorized source data."
                            )
            continue

        # Standard x/y traces (bar, scatter, histogram)
        x_arr = trace.get("x")
        y_arr = trace.get("y")
        if not isinstance(x_arr, list) or not isinstance(y_arr, list):
            violations.append(f"array_length_parity: trace[{idx}] must define x and y lists.")
            continue
        if len(x_arr) != len(y_arr):
            violations.append(
                f"array_length_parity: trace[{idx}] len(x)={len(x_arr)} != len(y)={len(y_arr)}."
            )
            continue

        cdata = trace.get("customdata")
        if isinstance(cdata, list) and len(cdata) != len(x_arr):
            violations.append(f"array_length_parity: trace[{idx}] customdata length mismatch.")

        is_horiz_bar = t_type == "bar" and trace.get("orientation") == "h"
        if is_horiz_bar or chart_type == ChartType.FOREST:
            cat_arr, num_arr = y_arr, x_arr
        else:
            cat_arr, num_arr = x_arr, y_arr

        is_primary_line_trace = (
            t_type == "scatter"
            and "lines" in str(trace.get("mode", ""))
            and str(trace.get("name", "")) not in _OVERLAY_TRACE_NAMES
            and trace.get("hoverinfo") != "skip"
        )
        for nv in num_arr:
            if nv is None:
                if is_primary_line_trace:
                    has_primary_gap_none_break = True
                continue
            if not _is_numeric(nv) or not _is_authorized(float(nv), authorized_values):
                violations.append(
                    f"data_to_chart_array_fidelity: trace[{idx}] value {nv} "
                    "not in authorized source data."
                )

        has_numeric_x = any(_is_numeric(xv) for xv in x_arr if xv is not None)
        if chart_type == ChartType.KAPLAN_MEIER and t_type == "scatter":
            for xv in x_arr:
                if xv is not None and (
                    not _is_numeric(xv) or not _is_authorized(float(xv), authorized_values)
                ):
                    violations.append(
                        f"data_to_chart_array_fidelity: KM trace[{idx}] x value {xv} "
                        "not in authorized source data."
                    )
        elif has_numeric_x and not is_horiz_bar and chart_type != ChartType.FOREST:
            for xv in x_arr:
                if _is_numeric(xv) and not _is_authorized(float(xv), authorized_values):
                    violations.append(
                        f"data_to_chart_array_fidelity: trace[{idx}] numeric x value {xv} "
                        "not in authorized source data."
                    )

        if isinstance(trace.get("error_y"), dict):
            _check_error_bounds(
                base_vals=y_arr,
                err_cfg=trace["error_y"],
                authorized=authorized_values,
                trace_idx=idx,
                axis_name="y",
                violations=violations,
            )
        if isinstance(trace.get("error_x"), dict):
            _check_error_bounds(
                base_vals=x_arr,
                err_cfg=trace["error_x"],
                authorized=authorized_values,
                trace_idx=idx,
                axis_name="x",
                violations=violations,
            )

        # Label truncation + untruncated hover check
        if has_long_labels and t_type == "bar":
            for cv in cat_arr:
                if isinstance(cv, str) and len(cv) > max_label_len:
                    violations.append(
                        f"label_truncation_and_hover: bar label '{cv}' "
                        f"exceeds {max_label_len} chars."
                    )
            if not trace.get("customdata") or not trace.get("hovertemplate"):
                violations.append(
                    f"label_truncation_and_hover: trace[{idx}] with long labels must provide "
                    "customdata and hovertemplate."
                )

        # Small-cell bar marker check
        if has_small_cells and t_type == "bar":
            marker = trace.get("marker") or {}
            op_val = marker.get("opacity")
            pat = (marker.get("pattern") or {}).get("shape")
            has_low_op = (isinstance(op_val, (int, float)) and op_val <= 0.5) or (
                isinstance(op_val, list)
                and any(isinstance(o, (int, float)) and o <= 0.5 for o in op_val)
            )
            has_hatch = pat == "/" or (isinstance(pat, list) and "/" in pat)
            has_hover_warn = any(
                "small cell" in str(item).casefold()
                for item in (cdata if isinstance(cdata, list) else [])
            )
            if has_low_op and has_hatch and has_hover_warn:
                has_small_cell_marker_ok = True

        # Calendar-gap line check
        if time_series_gap_flag and chart_type == ChartType.LINE and t_type == "scatter":
            mode_str = str(trace.get("mode", ""))
            if "lines" in mode_str and trace.get("connectgaps") is not False:
                violations.append(
                    f"small_cell_and_gap_hygiene: gap-flagged line trace[{idx}] "
                    "must set connectgaps=False."
                )

    # 5. Zero-Baseline BAR Check
    if chart_type == ChartType.BAR:
        any_horiz = any(isinstance(t, dict) and t.get("orientation") == "h" for t in data)
        num_axis_key = "xaxis" if any_horiz else "yaxis"
        num_axis = layout.get(num_axis_key)
        if not isinstance(num_axis, dict) or num_axis.get("rangemode") != "tozero":
            violations.append(
                f"zero_baseline_bar: {num_axis_key}.rangemode must equal 'tozero' on BAR charts."
            )

    # 6. Explicit Measurement Unit Check
    if expected_unit:
        unit_low = expected_unit.casefold()
        if chart_type == ChartType.HEATMAP:
            cb_title = (
                ((data[0].get("colorbar") or {}).get("title") or {}).get("text")
                if isinstance(data[0], dict)
                else None
            )
            if not isinstance(cb_title, str) or unit_low not in cb_title.casefold():
                violations.append(
                    f"explicit_units: heatmap colorbar title must include '{expected_unit}'."
                )
        elif chart_type == ChartType.FOREST:
            x_ax = layout.get("xaxis") or {}
            x_t = (x_ax.get("title") or {}).get("text") if isinstance(x_ax, dict) else None
            if not isinstance(x_t, str) or unit_low not in x_t.casefold():
                violations.append(
                    f"explicit_units: FOREST xaxis title must include '{expected_unit}'."
                )
        elif chart_type in (ChartType.BAR, ChartType.LINE, ChartType.BOX):
            any_horiz = chart_type == ChartType.BAR and any(
                isinstance(t, dict) and t.get("orientation") == "h" for t in data
            )
            ax_key = "xaxis" if any_horiz else "yaxis"
            ax_obj = layout.get(ax_key) or {}
            ax_t = (ax_obj.get("title") or {}).get("text") if isinstance(ax_obj, dict) else None
            if not isinstance(ax_t, str) or unit_low not in ax_t.casefold():
                violations.append(
                    f"explicit_units: {ax_key} title '{ax_t}' must include unit '{expected_unit}'."
                )

    # 9. Small-cell BAR & Calendar-Gap & SMALL_CELL_BLOCKED annotation checks
    if has_small_cells and chart_type == ChartType.BAR and not has_small_cell_marker_ok:
        violations.append(
            "small_cell_and_gap_hygiene: small-cell BAR requires opacity <= 0.5, "
            "hatch pattern '/', and hover warning."
        )
    if time_series_gap_flag and chart_type == ChartType.LINE and not has_primary_gap_none_break:
        violations.append(
            "small_cell_and_gap_hygiene: time_series_gap_flag=True requires explicit None "
            "breaks in primary LINE trace arrays."
        )
    if small_cell_blocked:
        for ann in layout.get("annotations") or []:
            if isinstance(ann, dict):
                txt = str(ann.get("text", ""))
                if _P_VALUE_TEXT_RE.search(txt):
                    violations.append(
                        "small_cell_and_gap_hygiene: SMALL_CELL_BLOCKED chart annotation "
                        f"must not display p-value ('{txt}')."
                    )

    return HygieneAuditReport(
        passed=(len(violations) == 0),
        violations=tuple(violations),
        checked_rules=checked_rules,
    )


__all__ = ["validate_plotly_hygiene"]
