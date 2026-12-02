"""Family 4: Deterministic Mann-Kendall trend, Theil-Sen slope CI, and Rolling MAD anomaly."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy import stats

from engine.analytics.guardrails import (
    Z_975,
    evaluate_guardrails,
    extract_row_label,
    make_compute_id,
    resolve_column_index,
    to_finite_float,
    to_optional_finite_float,
)
from engine.analytics.types import StatisticalComputeRequest
from engine.contracts import (
    ConfidenceInterval95,
    EffectSizeEstimate,
    GroupSummaryStats,
    PlottingSeriesData,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)

_TIME_COL_CANDIDATES: tuple[str, ...] = (
    "year_month",
    "period_start",
    "month",
    "date",
    "period",
    "time",
)
_RATE_COL_CANDIDATES: tuple[str, ...] = (
    "rate_per_1000_person_months",
    "rate_per_1000",
    "prevalence_per_1000",
    "incidence_per_1000_py",
    "rate",
    "value",
    "event_count",
    "patient_count",
)

# Gaussian consistency constant: Phi^-1(0.75) = 0.6744897501960817
_MAD_CONSISTENCY_K: float = float(stats.norm.ppf(0.75))
_IQR_CONSISTENCY_K: float = 2.0 * _MAD_CONSISTENCY_K


def _mann_kendall_and_sen(
    y: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float, bool]:
    """Compute tie-corrected Mann-Kendall (S, var_S, Z, p) and Theil-Sen (slope, lo, hi, intercept).

    Returns (s_stat, var_s, z_stat, p_val, sen_slope, slope_lo, slope_hi, intercept, is_degenerate).
    """
    n = int(y.size)
    s_int = 0
    slopes: list[float] = []
    for i in range(n - 1):
        yi = float(y[i])
        for j in range(i + 1, n):
            diff = float(y[j]) - yi
            if diff > 0.0:
                s_int += 1
            elif diff < 0.0:
                s_int -= 1
            slopes.append(diff / float(j - i))

    tie_counts = Counter(float(v) for v in y)
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in tie_counts.values() if t > 1)
    var_s = (float(n * (n - 1) * (2 * n + 5)) - float(tie_term)) / 18.0

    slopes_arr = np.sort(np.asarray(slopes, dtype=float))
    m = int(slopes_arr.size)
    sen_slope = float(np.median(slopes_arr))
    t_idx = np.arange(n, dtype=float)
    intercept = float(np.median(y - sen_slope * t_idx))

    if var_s <= 1e-15 or m == 0:
        return (
            float(s_int),
            max(0.0, var_s),
            0.0,
            1.0,
            sen_slope,
            sen_slope,
            sen_slope,
            intercept,
            True,
        )

    sigma_s = math.sqrt(var_s)
    if s_int > 0:
        z_stat = (float(s_int) - 1.0) / sigma_s
    elif s_int < 0:
        z_stat = (float(s_int) + 1.0) / sigma_s
    else:
        z_stat = 0.0
    p_val = min(1.0, max(0.0, 2.0 * float(stats.norm.sf(abs(z_stat)))))

    # Gilbert (1987) exact order-statistic 95% CI on pairwise Theil-Sen slopes
    c_alpha = Z_975 * sigma_s
    m1 = 0.5 * (float(m) - c_alpha)
    m2 = 0.5 * (float(m) + c_alpha)
    # 1-based rank floor(m1) -> 0-based floor(m1) - 1; 1-based ceil(m2) + 1 -> 0-based ceil(m2)
    lo_idx = max(0, min(m - 1, math.floor(m1) - 1))
    hi_idx = max(0, min(m - 1, math.ceil(m2)))
    slope_lo = min(sen_slope, float(slopes_arr[lo_idx]))
    slope_hi = max(sen_slope, float(slopes_arr[hi_idx]))

    return (
        float(s_int),
        var_s,
        z_stat,
        p_val,
        sen_slope,
        slope_lo,
        slope_hi,
        intercept,
        False,
    )


def _rolling_mad_anomalies(
    y: np.ndarray,
    *,
    window: int,
    min_periods: int,
    z_threshold: float,
) -> tuple[
    tuple[float | None, ...],
    tuple[float | None, ...],
    tuple[float | None, ...],
    tuple[float | None, ...],
    tuple[float, ...],
    int,
    float | None,
]:
    """Strictly-prior rolling robust MAD Z-score anomaly detector with full-series scale floor."""
    n = int(y.size)
    baselines: list[float | None] = []
    env_lo: list[float | None] = []
    env_hi: list[float | None] = []
    z_scores: list[float | None] = []
    flags: list[float] = []
    anomaly_count = 0
    max_abs_z: float | None = None

    if n >= 2:
        g_med = float(np.median(y))
        g_mad_scale = float(np.median(np.abs(y - g_med))) / _MAD_CONSISTENCY_K
        g_q25, g_q75 = np.percentile(y, [25.0, 75.0])
        g_iqr_scale = float(g_q75 - g_q25) / _IQR_CONSISTENCY_K
        g_std_floor = 0.25 * float(np.std(y, ddof=1))
        global_scale_floor = max(g_mad_scale, g_iqr_scale, g_std_floor)
    elif n == 1:
        g_med = float(y[0])
        global_scale_floor = 0.0
    else:
        g_med = 0.0
        global_scale_floor = 0.0

    for t in range(n):
        # Strictly prior trailing history y[start:t] so candidate y[t] never contaminates baseline
        start = max(0, t - window)
        hist = y[start:t]
        if int(hist.size) < min_periods:
            baselines.append(None)
            env_lo.append(None)
            env_hi.append(None)
            z_scores.append(None)
            flags.append(0.0)
            continue

        med = float(np.median(hist))
        abs_dev = np.abs(hist - med)
        mad = float(np.median(abs_dev))
        if mad > 0.0:
            local_scale = mad / _MAD_CONSISTENCY_K
        else:
            q25, q75 = np.percentile(hist, [25.0, 75.0])
            iqr_w = float(q75 - q25)
            local_scale = (iqr_w / _IQR_CONSISTENCY_K) if iqr_w > 0.0 else 0.0

        resolution_floor = max(1e-3, 0.005 * max(abs(g_med), abs(med)))
        scale = max(local_scale, global_scale_floor, resolution_floor)
        yt = float(y[t])
        diff = yt - med
        z_val = 0.0 if abs(diff) == 0.0 else diff / scale
        lo_b = med - z_threshold * scale
        hi_b = med + z_threshold * scale

        z_f = to_finite_float(z_val)
        is_anom = abs(z_f) > z_threshold
        if is_anom:
            anomaly_count += 1
        if max_abs_z is None or abs(z_f) > max_abs_z:
            max_abs_z = abs(z_f)

        baselines.append(to_finite_float(med))
        env_lo.append(to_finite_float(lo_b))
        env_hi.append(to_finite_float(hi_b))
        z_scores.append(z_f)
        flags.append(1.0 if is_anom else 0.0)

    return (
        tuple(baselines),
        tuple(env_lo),
        tuple(env_hi),
        tuple(z_scores),
        tuple(flags),
        anomaly_count,
        to_finite_float(max_abs_z) if max_abs_z is not None else None,
    )


def run_time_series_analysis(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Execute Family 4, returning the canonical 2-element (MANN_KENDALL, MAD_ANOMALY) tuple."""
    config = request.config
    if not request.column_names or not request.rows:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        empty_guard = evaluate_guardrails(empty_summary, config)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_KENDALL, "empty"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_KENDALL,
                parametric_assumption_rationale=(
                    "Empty time-series input; Mann-Kendall trend test suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=empty_guard,
            ),
            StatisticalComputeResult(
                compute_id=make_compute_id(request.query_hash, StatTestFamily.MAD_ANOMALY, "empty"),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MAD_ANOMALY,
                parametric_assumption_rationale=(
                    "Empty time-series input; rolling MAD anomaly detection suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=empty_guard,
            ),
        )

    t_idx_col = resolve_column_index(
        request.column_names,
        request.time_column,
        _TIME_COL_CANDIDATES,
        required=True,
        role_label="time_column",
    )
    r_idx_col = resolve_column_index(
        request.column_names,
        request.rate_column,
        _RATE_COL_CANDIDATES,
        required=True,
        role_label="rate_column",
    )
    assert t_idx_col is not None and r_idx_col is not None

    # Deduplicate/aggregate identical period labels deterministically, sorted chronologically ASC
    period_buckets: dict[str, list[float]] = {}
    for row in request.rows:
        t_lbl = extract_row_label(row[t_idx_col])
        r_val = to_optional_finite_float(row[r_idx_col])
        if t_lbl is None or r_val is None:
            continue
        period_buckets.setdefault(t_lbl, []).append(r_val)

    if not period_buckets:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        empty_guard = evaluate_guardrails(empty_summary, config)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_KENDALL, "empty_nulls"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_KENDALL,
                parametric_assumption_rationale=(
                    "All time-series rows contained null or non-finite values; "
                    "Mann-Kendall trend test suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=empty_guard,
            ),
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MAD_ANOMALY, "empty_nulls"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MAD_ANOMALY,
                parametric_assumption_rationale=(
                    "All time-series rows contained null or non-finite values; "
                    "rolling MAD anomaly detection suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=empty_guard,
            ),
        )

    sorted_periods = tuple(sorted(period_buckets))
    rates = np.asarray([float(np.mean(period_buckets[p])) for p in sorted_periods], dtype=float)
    n_periods = int(rates.size)

    q25, med_v, q75 = np.percentile(rates, [25.0, 50.0, 75.0])
    summary = (
        GroupSummaryStats(
            group_label="time_series_periods",
            n=n_periods,
            median=to_finite_float(med_v),
            iqr=to_finite_float(q75 - q25),
            mean=to_finite_float(np.mean(rates)),
            sd=to_finite_float(np.std(rates, ddof=1)) if n_periods >= 2 else None,
        ),
    )
    guardrails = evaluate_guardrails(summary, config)
    is_small_cell = StatGuardrail.SMALL_CELL_BLOCKED in guardrails

    observed_series = PlottingSeriesData(
        series_name="observed_rate",
        x_values=sorted_periods,
        y_values=tuple(to_finite_float(v) for v in rates),
    )

    # 1. Mann-Kendall & Theil-Sen
    if n_periods < 2:
        mk_result = StatisticalComputeResult(
            compute_id=make_compute_id(
                request.query_hash, StatTestFamily.MANN_KENDALL, "too_short"
            ),
            query_hash=request.query_hash,
            test_family=StatTestFamily.MANN_KENDALL,
            parametric_assumption_rationale=(
                f"Only {n_periods} time period available; "
                "SMALL_CELL_BLOCKED and Mann-Kendall trend test suppressed."
            ),
            group_summaries=summary,
            plotting_arrays=(observed_series,),
            guardrails=guardrails,
        )
    else:
        s_stat, var_s, z_stat, p_val, sen_slope, slope_lo, slope_hi, intercept, is_degen = (
            _mann_kendall_and_sen(rates)
        )
        t_grid = np.arange(n_periods, dtype=float)
        fitted = intercept + sen_slope * t_grid
        t_mid = 0.5 * float(n_periods - 1)
        y_mid = intercept + sen_slope * t_mid

        if is_small_cell:
            trend_series = PlottingSeriesData(
                series_name="sens_trend_line",
                x_values=sorted_periods,
                y_values=tuple(to_finite_float(v) for v in fitted),
            )
            mk_result = StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_KENDALL, "small_cell"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_KENDALL,
                parametric_assumption_rationale=(
                    f"Non-parametric Mann-Kendall trend test over T={n_periods} periods "
                    f"({sorted_periods[0]}..{sorted_periods[-1]}). "
                    f"SMALL_CELL_BLOCKED (T < {config.small_cell_threshold}): "
                    "p-value and Sen slope CI suppressed."
                ),
                group_summaries=summary,
                plotting_arrays=(observed_series, trend_series),
                guardrails=guardrails,
            )
        elif is_degen:
            trend_series = PlottingSeriesData(
                series_name="sens_trend_line",
                x_values=sorted_periods,
                y_values=tuple(to_finite_float(v) for v in fitted),
            )
            mk_result = StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_KENDALL, "all_tied"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_KENDALL,
                parametric_assumption_rationale=(
                    f"Non-parametric Mann-Kendall over T={n_periods} periods "
                    f"({sorted_periods[0]}..{sorted_periods[-1]}): all-tied / zero-variance "
                    "series (Var(S)=0); inferential p-value omitted."
                ),
                group_summaries=summary,
                plotting_arrays=(observed_series, trend_series),
                guardrails=guardrails,
            )
        else:
            lo_line: list[float] = []
            hi_line: list[float] = []
            for t_val in t_grid:
                delta = float(t_val) - t_mid
                v1 = y_mid + slope_lo * delta
                v2 = y_mid + slope_hi * delta
                lo_line.append(to_finite_float(min(v1, v2)))
                hi_line.append(to_finite_float(max(v1, v2)))
            trend_series = PlottingSeriesData(
                series_name="sens_trend_line",
                x_values=sorted_periods,
                y_values=tuple(to_finite_float(v) for v in fitted),
                lower_ci=tuple(lo_line),
                upper_ci=tuple(hi_line),
            )
            mk_result = StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_KENDALL, "trend"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_KENDALL,
                parametric_assumption_rationale=(
                    f"Non-parametric tie-corrected Mann-Kendall monotonic trend test "
                    f"(T={n_periods}, {sorted_periods[0]}..{sorted_periods[-1]}, "
                    f"S={s_stat:.1f}, Var(S)={var_s:.2f}) with Theil-Sen median slope "
                    "and Gilbert (1987) order-statistic 95% CI."
                ),
                group_summaries=summary,
                test_statistic=to_finite_float(z_stat),
                effect_size=EffectSizeEstimate(
                    metric_name="sens_slope_per_period", value=to_finite_float(sen_slope)
                ),
                ci_95=ConfidenceInterval95(
                    lower=to_finite_float(slope_lo),
                    upper=to_finite_float(slope_hi),
                ),
                raw_p_value=to_finite_float(p_val),
                fdr_adjusted_p_value=None,
                plotting_arrays=(observed_series, trend_series),
                guardrails=guardrails,
            )

    # 2. Rolling Robust MAD Z-Score Anomaly Detection (always descriptive: raw_p_value=None)
    baselines, env_lo, env_hi, z_scores, flags, anom_count, max_abs_z = _rolling_mad_anomalies(
        rates,
        window=int(config.mad_window),
        min_periods=int(config.mad_min_periods),
        z_threshold=float(config.mad_z_threshold),
    )
    mad_plots = (
        PlottingSeriesData(
            series_name="rolling_mad_baseline",
            x_values=sorted_periods,
            y_values=baselines,
            lower_ci=env_lo,
            upper_ci=env_hi,
        ),
        PlottingSeriesData(
            series_name="robust_z_score",
            x_values=sorted_periods,
            y_values=z_scores,
        ),
        PlottingSeriesData(
            series_name="anomaly_flag",
            x_values=sorted_periods,
            y_values=flags,
        ),
    )
    mad_result = StatisticalComputeResult(
        compute_id=make_compute_id(request.query_hash, StatTestFamily.MAD_ANOMALY, "anomaly"),
        query_hash=request.query_hash,
        test_family=StatTestFamily.MAD_ANOMALY,
        parametric_assumption_rationale=(
            f"Strictly-prior trailing rolling robust MAD Z-score anomaly detector "
            f"(window={config.mad_window}, min_periods={config.mad_min_periods}, "
            f"|Z|>{config.mad_z_threshold} threshold; full-series scale floor applied). "
            f"Detected {anom_count} anomalous period(s) across T={n_periods} periods."
            + (
                f" SMALL_CELL_BLOCKED (T < {config.small_cell_threshold}): "
                "descriptive anomaly summary only."
                if is_small_cell
                else ""
            )
        ),
        group_summaries=summary,
        test_statistic=None if is_small_cell else max_abs_z,
        effect_size=(
            None
            if is_small_cell
            else EffectSizeEstimate(metric_name="anomaly_count", value=float(anom_count))
        ),
        ci_95=None,
        raw_p_value=None,
        fdr_adjusted_p_value=None,
        plotting_arrays=mad_plots,
        guardrails=guardrails,
    )

    return (mk_result, mad_result)


__all__ = ["run_time_series_analysis"]
