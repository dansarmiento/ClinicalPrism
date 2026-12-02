"""Family 3: Deterministic Kaplan-Meier survival estimation and Mantel-Haenszel Log-Rank test."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import stats

from engine.analytics.guardrails import (
    Z_975,
    apply_bh_fdr,
    evaluate_guardrails,
    extract_row_label,
    make_compute_id,
    ncx2_bounded_effect_ci_95,
    order_group_labels,
    resolve_column_index,
    to_finite_float,
    to_optional_finite_float,
)
from engine.analytics.types import ScalarValue, StatisticalComputeRequest
from engine.contracts import (
    ConfidenceInterval95,
    EffectSizeEstimate,
    GroupSummaryStats,
    PlottingSeriesData,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)

_GROUP_COL_CANDIDATES: tuple[str, ...] = (
    "group_id",
    "arm_label",
    "group_label",
    "arm_id",
    "stratum",
    "cohort",
    "gender_name",
    "age_band",
)
_DURATION_COL_CANDIDATES: tuple[str, ...] = (
    "duration_days",
    "duration",
    "time_days",
    "time",
    "followup_days",
    "observation_days",
    "survival_time",
)
_EVENT_COL_CANDIDATES: tuple[str, ...] = (
    "event_flag",
    "event",
    "is_deceased",
    "status",
    "observed",
    "died",
)

_TRUE_TOKENS: frozenset[str] = frozenset({"1", "true", "t", "yes", "y", "event", "deceased"})
_FALSE_TOKENS: frozenset[str] = frozenset({"0", "false", "f", "no", "n", "censored", "alive"})


@dataclass(frozen=True, slots=True)
class _KMCurve:
    label: str
    n: int
    n_events: int
    times: tuple[float, ...]
    survival: tuple[float, ...]
    ci_lower: tuple[float, ...]
    ci_upper: tuple[float, ...]
    at_risk: tuple[float, ...]
    median_survival: float | None
    median_ci_lower: float | None
    median_ci_upper: float | None
    iqr_survival: float | None
    rmst: float
    rmst_se: float | None


def _parse_event_flag(value: ScalarValue) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return 1 if bool(value) else 0
    if isinstance(value, (int, float, np.integer, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return 1 if fval != 0.0 else 0
    if isinstance(value, str):
        low = value.strip().casefold()
        if low in _TRUE_TOKENS:
            return 1
        if low in _FALSE_TOKENS:
            return 0
    return None


def _km_quantile(
    times: list[float],
    surv: list[float],
    prob_threshold: float,
) -> float | None:
    """Exact survival quantile matching R survival::survfit (midpoint on exact plateau)."""
    for idx, s_val in enumerate(surv):
        if s_val < prob_threshold - 1e-12:
            return to_finite_float(times[idx])
        if abs(s_val - prob_threshold) <= 1e-12:
            if idx + 1 < len(times):
                return to_finite_float(0.5 * (times[idx] + times[idx + 1]))
            return to_finite_float(times[idx])
    return None


def _km_band_crossing(times: list[float], band: list[float], target: float = 0.5) -> float | None:
    """Smallest time where a survival confidence band drops to <= target."""
    for t_val, b_val in zip(times, band, strict=True):
        if b_val <= target + 1e-12:
            return to_finite_float(t_val)
    return None


def _fit_kaplan_meier(label: str, durations: np.ndarray, events: np.ndarray) -> _KMCurve:
    """Fit deterministic Kaplan-Meier curve with log-log Greenwood 95% CIs and RMST."""
    n = int(durations.size)
    n_events = int(np.sum(events == 1))
    unique_times = np.unique(durations)
    max_time = float(unique_times[-1]) if unique_times.size > 0 else 0.0

    step_times: list[float] = []
    step_surv: list[float] = []
    step_lo: list[float] = []
    step_hi: list[float] = []
    step_at_risk: list[float] = []
    # Track Brookmeyer-Crowley upper CI strictly across steps where Greenwood SE is defined
    # (excluding terminal uncensored drop n_risk == d_i where S(t) hits 0, matching R survfit).
    bc_upper_times: list[float] = []
    bc_upper_band: list[float] = []

    if unique_times.size == 0 or unique_times[0] > 0.0:
        step_times.append(0.0)
        step_surv.append(1.0)
        step_lo.append(1.0)
        step_hi.append(1.0)
        step_at_risk.append(float(n))
        bc_upper_times.append(0.0)
        bc_upper_band.append(1.0)

    s_curr = 1.0
    greenwood_sum = 0.0
    event_jump_records: list[tuple[float, float, int, int]] = []  # (t, s_after, d, n_risk)

    for t_val in unique_times:
        t_f = float(t_val)
        n_risk = int(np.sum(durations >= t_f))
        d_i = int(np.sum((durations == t_f) & (events == 1)))
        is_terminal_zero = False
        if d_i > 0 and n_risk > 0:
            s_curr = s_curr * (1.0 - float(d_i) / float(n_risk))
            if n_risk > d_i:
                greenwood_sum += float(d_i) / float(n_risk * (n_risk - d_i))
            else:
                is_terminal_zero = True
            event_jump_records.append((t_f, s_curr, d_i, n_risk))

        if s_curr >= 1.0 - 1e-15:
            lo_ci, hi_ci = 1.0, 1.0
        elif s_curr <= 1e-15:
            lo_ci, hi_ci = 0.0, 0.0
        elif greenwood_sum <= 0.0:
            lo_ci, hi_ci = s_curr, s_curr
        else:
            # Kalbfleisch & Prentice log-log Greenwood 95% CI (strictly inside (0, 1))
            se_ll = math.sqrt(greenwood_sum) / abs(math.log(s_curr))
            exp_pos = math.exp(min(50.0, Z_975 * se_ll))
            exp_neg = math.exp(max(-50.0, -Z_975 * se_ll))
            lo_ci = max(0.0, min(s_curr, math.pow(s_curr, exp_pos)))
            hi_ci = min(1.0, max(s_curr, math.pow(s_curr, exp_neg)))

        step_times.append(to_finite_float(t_f))
        step_surv.append(to_finite_float(s_curr))
        step_lo.append(to_finite_float(lo_ci))
        step_hi.append(to_finite_float(hi_ci))
        step_at_risk.append(float(n_risk))
        if not is_terminal_zero:
            bc_upper_times.append(to_finite_float(t_f))
            bc_upper_band.append(to_finite_float(hi_ci))

    # True KM quantiles (only event times determine jumps; step_times includes t=0 and unique times)
    event_only_times = [0.0] + [rec[0] for rec in event_jump_records]
    event_only_surv = [1.0] + [rec[1] for rec in event_jump_records]
    km_median = _km_quantile(event_only_times, event_only_surv, 0.5)
    t_25 = _km_quantile(event_only_times, event_only_surv, 0.75)
    t_75 = _km_quantile(event_only_times, event_only_surv, 0.25)
    km_iqr = (
        to_finite_float(t_75 - t_25)
        if (t_25 is not None and t_75 is not None and t_75 >= t_25)
        else None
    )

    median_ci_lo = _km_band_crossing(step_times, step_lo, target=0.5)
    median_ci_hi = _km_band_crossing(bc_upper_times, bc_upper_band, target=0.5)
    if km_median is not None and median_ci_lo is not None and median_ci_lo > km_median:
        median_ci_lo = km_median
    if km_median is not None and median_ci_hi is not None and median_ci_hi < km_median:
        median_ci_hi = km_median

    # Restricted Mean Survival Time (RMST) up to tau = max_time + Greenwood SE
    rmst = 0.0
    for idx in range(len(step_times) - 1):
        dt = step_times[idx + 1] - step_times[idx]
        if dt > 0.0:
            rmst += step_surv[idx] * dt

    # Remaining area A_j = integral from t_j to tau of S(u) du
    rmst_var = 0.0
    if event_jump_records and max_time > 0.0:
        for t_j, _, d_j, n_risk_j in event_jump_records:
            if n_risk_j <= d_j:
                continue
            area_after = 0.0
            for idx in range(len(step_times) - 1):
                seg_start = max(step_times[idx], t_j)
                seg_end = step_times[idx + 1]
                if seg_end > seg_start:
                    area_after += step_surv[idx] * (seg_end - seg_start)
            rmst_var += (area_after * area_after) * (
                float(d_j) / float(n_risk_j * (n_risk_j - d_j))
            )
    rmst_se = to_finite_float(math.sqrt(rmst_var)) if (n_events > 0 and rmst_var > 0.0) else None

    return _KMCurve(
        label=label,
        n=n,
        n_events=n_events,
        times=tuple(step_times),
        survival=tuple(step_surv),
        ci_lower=tuple(step_lo),
        ci_upper=tuple(step_hi),
        at_risk=tuple(step_at_risk),
        median_survival=km_median,
        median_ci_lower=median_ci_lo,
        median_ci_upper=median_ci_hi,
        iqr_survival=km_iqr,
        rmst=to_finite_float(rmst),
        rmst_se=rmst_se,
    )


def _mantel_haenszel_log_rank(
    strata: Sequence_Strata,
) -> tuple[float, float, np.ndarray, np.ndarray, float, float]:
    """Compute tie-corrected K-group Mantel-Haenszel Log-Rank and 2-arm MH (R, S) sums.

    Returns (chi2, p_value, O - E, V_cov, mh_r, mh_s), where for 2 strata:
      R = sum(d1_j * n2_j / N_j), S = sum(d2_j * n1_j / N_j), HR_MH = R / S.
    """
    k = len(strata)
    all_event_times = (
        np.unique(np.concatenate([dur[ev == 1] for _, dur, ev in strata if np.any(ev == 1)]))
        if any(np.any(ev == 1) for _, _, ev in strata)
        else np.asarray([], dtype=float)
    )

    observed = np.zeros(k, dtype=float)
    expected = np.zeros(k, dtype=float)
    cov = np.zeros((k, k), dtype=float)
    mh_r = 0.0
    mh_s = 0.0

    for t_val in all_event_times:
        n_vec = np.asarray([np.sum(dur >= t_val) for _, dur, _ in strata], dtype=float)
        d_vec = np.asarray(
            [np.sum((dur == t_val) & (ev == 1)) for _, dur, ev in strata], dtype=float
        )
        n_tot = float(np.sum(n_vec))
        d_tot = float(np.sum(d_vec))
        if n_tot <= 0.0 or d_tot <= 0.0:
            continue
        observed += d_vec
        expected += n_vec * (d_tot / n_tot)
        if k == 2:
            mh_r += float(d_vec[0] * n_vec[1]) / n_tot
            mh_s += float(d_vec[1] * n_vec[0]) / n_tot
        if n_tot > 1.0:
            factor = (d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))
            cov += factor * (n_tot * np.diag(n_vec) - np.outer(n_vec, n_vec))

    diff = observed - expected
    if k == 2:
        v00 = float(cov[0, 0])
        if v00 <= 1e-15:
            return 0.0, 1.0, diff, cov, mh_r, mh_s
        chi2_stat = float((diff[0] * diff[0]) / v00)
        p_val = float(stats.chi2.sf(chi2_stat, df=1))
        return chi2_stat, p_val, diff, cov, mh_r, mh_s

    u_sub = diff[:-1]
    v_sub = cov[:-1, :-1]
    if float(np.max(np.abs(v_sub))) <= 1e-15:
        return 0.0, 1.0, diff, cov, 0.0, 0.0
    chi2_stat = float(max(0.0, float(u_sub @ np.linalg.pinv(v_sub) @ u_sub)))
    p_val = float(stats.chi2.sf(chi2_stat, df=k - 1))
    return chi2_stat, p_val, diff, cov, 0.0, 0.0


Sequence_Strata = tuple[tuple[str, np.ndarray, np.ndarray], ...]


def _curves_to_summaries_and_plots(
    curves: tuple[_KMCurve, ...],
    *,
    include_step_curves: bool = True,
) -> tuple[tuple[GroupSummaryStats, ...], tuple[PlottingSeriesData, ...]]:
    summaries = tuple(
        GroupSummaryStats(
            group_label=c.label,
            n=c.n,
            median=c.median_survival,
            iqr=c.iqr_survival,
            mean=c.rmst,
            sd=c.rmst_se,
        )
        for c in curves
    )
    plots: list[PlottingSeriesData] = []
    if include_step_curves:
        for c in curves:
            plots.append(
                PlottingSeriesData(
                    series_name=f"km_survival:{c.label}",
                    x_values=c.times,
                    y_values=c.survival,
                    lower_ci=c.ci_lower,
                    upper_ci=c.ci_upper,
                )
            )
            plots.append(
                PlottingSeriesData(
                    series_name=f"km_at_risk:{c.label}",
                    x_values=c.times,
                    y_values=c.at_risk,
                )
            )
    plots.append(
        PlottingSeriesData(
            series_name="km_median_survival",
            x_values=tuple(c.label for c in curves),
            y_values=tuple(c.median_survival for c in curves),
            lower_ci=tuple(c.median_ci_lower for c in curves),
            upper_ci=tuple(c.median_ci_upper for c in curves),
        )
    )
    return summaries, tuple(plots)


def _mantel_haenszel_hr(
    mh_r: float,
    mh_s: float,
    v00: float,
) -> tuple[EffectSizeEstimate, ConfidenceInterval95, bool]:
    """Exact Mantel-Haenszel survival Hazard Ratio R / S with Var(ln HR) = V / (R * S).

    Applies +0.5 continuity smoothing strictly when R == 0 or S == 0 so zero-event arms remain
    strictly positive and finite without the Peto one-step divergence under imbalanced arms.
    """
    smoothed = mh_r <= 0.0 or mh_s <= 0.0
    r_eff = (mh_r + 0.5) if smoothed else mh_r
    s_eff = (mh_s + 0.5) if smoothed else mh_s
    hr_est = r_eff / s_eff
    log_hr = math.log(hr_est)
    var_log_hr = max(0.0, v00 / (r_eff * s_eff))
    se = math.sqrt(var_log_hr)
    hr_lo = math.exp(log_hr - Z_975 * se)
    hr_hi = math.exp(log_hr + Z_975 * se)
    return (
        EffectSizeEstimate(metric_name="hazard_ratio", value=to_finite_float(hr_est)),
        ConfidenceInterval95(
            lower=to_finite_float(min(hr_est, hr_lo)),
            upper=to_finite_float(max(hr_est, hr_hi)),
        ),
        smoothed,
    )


def run_survival_analysis(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Execute Family 3 (Kaplan-Meier curves, Greenwood log-log CIs, and Log-Rank test)."""
    config = request.config
    if not request.column_names or not request.rows:
        if request.expected_groups:
            empty_summary = tuple(
                GroupSummaryStats(group_label=lbl, n=0)
                for lbl in order_group_labels((), request.expected_groups)
            )
        else:
            empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "empty"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    "Empty input result set; Kaplan-Meier survival analysis suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    g_idx = resolve_column_index(
        request.column_names,
        request.group_column,
        _GROUP_COL_CANDIDATES,
        required=False,
        role_label="group_column",
    )
    d_idx = resolve_column_index(
        request.column_names,
        request.duration_column,
        _DURATION_COL_CANDIDATES,
        required=True,
        role_label="duration_column",
    )
    e_idx = resolve_column_index(
        request.column_names,
        request.event_column,
        _EVENT_COL_CANDIDATES,
        required=True,
        role_label="event_column",
    )
    assert d_idx is not None and e_idx is not None

    buckets: dict[str, tuple[list[float], list[int]]] = defaultdict(lambda: ([], []))
    dropped_negative = 0
    for row in request.rows:
        g_lbl = extract_row_label(row[g_idx]) if g_idx is not None else "All Cohort"
        dur = to_optional_finite_float(row[d_idx])
        ev = _parse_event_flag(row[e_idx])
        if g_lbl is None or dur is None or ev is None:
            continue
        if dur < 0.0:
            dropped_negative += 1
            continue
        buckets[g_lbl][0].append(dur)
        buckets[g_lbl][1].append(ev)

    if not buckets and not request.expected_groups:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "empty_valid"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    "No valid non-negative survival follow-up rows present; "
                    "Kaplan-Meier analysis suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    sorted_labels = order_group_labels(tuple(buckets.keys()), request.expected_groups)
    strata_list: list[tuple[str, np.ndarray, np.ndarray]] = []
    for lbl in sorted_labels:
        # Sort (duration, event) pairs per stratum for bitwise row-order invariance.
        durs_raw, evs_raw = buckets.get(lbl, ([], []))
        pairs_sorted = sorted(zip(durs_raw, evs_raw, strict=True))
        strata_list.append(
            (
                lbl,
                np.asarray([p[0] for p in pairs_sorted], dtype=float),
                np.asarray([p[1] for p in pairs_sorted], dtype=int),
            )
        )
    strata: Sequence_Strata = tuple(strata_list)
    curves = tuple(_fit_kaplan_meier(lbl, dur, ev) for lbl, dur, ev in strata)
    summaries, plots = _curves_to_summaries_and_plots(curves, include_step_curves=True)
    guardrails = evaluate_guardrails(summaries, config)

    neg_note = (
        f" Dropped {dropped_negative} negative-duration rows." if dropped_negative > 0 else ""
    )
    stratum_events = ", ".join(f"{c.label}(n={c.n}, events={c.n_events})" for c in curves)
    base_rationale = (
        f"Non-parametric Kaplan-Meier estimator with Kalbfleisch-Prentice log-log Greenwood "
        f"95% CI bands; true KM median reported (None when S(t) never reaches <=0.5). "
        f"Strata: {stratum_events}.{neg_note}"
    )

    if len(curves) == 1:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "single_stratum"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    f"{base_rationale} Single stratum: descriptive Kaplan-Meier emitted "
                    "without Log-Rank hypothesis test."
                ),
                group_summaries=summaries,
                plotting_arrays=plots,
                guardrails=guardrails,
            ),
        )

    if StatGuardrail.SMALL_CELL_BLOCKED in guardrails:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "small_cell"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    f"{base_rationale} SMALL_CELL_BLOCKED "
                    f"(min stratum n < {config.small_cell_threshold}): "
                    "Log-Rank p-value and HR suppressed while retaining KM curves."
                ),
                group_summaries=summaries,
                plotting_arrays=plots,
                guardrails=guardrails,
            ),
        )

    total_events = sum(c.n_events for c in curves)
    if total_events == 0:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "zero_events"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    f"{base_rationale} Zero observed events across all strata; "
                    "Log-Rank test omitted."
                ),
                group_summaries=summaries,
                plotting_arrays=plots,
                guardrails=guardrails,
            ),
        )

    chi2_stat, p_val, diff, cov, mh_r, mh_s = _mantel_haenszel_log_rank(strata)

    if len(curves) == 2:
        v00 = float(cov[0, 0])
        if v00 <= 1e-15:
            return (
                StatisticalComputeResult(
                    compute_id=make_compute_id(
                        request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "zero_var"
                    ),
                    query_hash=request.query_hash,
                    test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                    parametric_assumption_rationale=(
                        f"{base_rationale} Log-Rank hypergeometric variance is zero "
                        "(non-overlapping risk sets at event times); inferential test omitted."
                    ),
                    group_summaries=summaries,
                    plotting_arrays=plots,
                    guardrails=guardrails,
                ),
            )
        effect_size, ci_95, mh_smoothed = _mantel_haenszel_hr(mh_r, mh_s, v00)
        smooth_note = " (+0.5 continuity smoothing for zero-event arm)" if mh_smoothed else ""
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash,
                    StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                    f"2arm:{sorted_labels[0]}__vs__{sorted_labels[1]}",
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    f"{base_rationale} Tie-corrected Mantel-Haenszel Log-Rank test (df=1). "
                    f"Mantel-Haenszel HR orientation: '{sorted_labels[0]}' vs reference "
                    f"'{sorted_labels[1]}' (R={mh_r:.4f}, S={mh_s:.4f}, V={v00:.4f}){smooth_note}."
                ),
                group_summaries=summaries,
                test_statistic=to_finite_float(chi2_stat),
                effect_size=effect_size,
                ci_95=ci_95,
                raw_p_value=min(1.0, max(0.0, to_finite_float(p_val))),
                fdr_adjusted_p_value=None,
                plotting_arrays=plots,
                guardrails=guardrails,
            ),
        )

    # 3+ strata: Omnibus Log-Rank + pairwise Mantel-Haenszel HR Log-Rank with BH-FDR
    k = len(curves)
    n_total = sum(c.n for c in curves)
    v_sub = cov[:-1, :-1]
    if float(np.max(np.abs(v_sub))) <= 1e-15:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "omnibus_zero_var"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                parametric_assumption_rationale=(
                    f"{base_rationale} Omnibus Log-Rank variance is zero; test omitted."
                ),
                group_summaries=summaries,
                plotting_arrays=plots,
                guardrails=guardrails,
            ),
        )

    scale_denom = float(n_total * (k - 1))
    om_val = min(1.0, max(0.0, math.sqrt(chi2_stat / scale_denom)))
    om_ci = ncx2_bounded_effect_ci_95(
        chi2_stat,
        k - 1,
        scale_denom,
        om_val,
        sqrt_transform=True,
        add_df_offset_to_upper=True,
    )
    omnibus_res = StatisticalComputeResult(
        compute_id=make_compute_id(
            request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, "omnibus"
        ),
        query_hash=request.query_hash,
        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        parametric_assumption_rationale=(
            f"{base_rationale} Omnibus {k}-stratum Mantel-Haenszel Log-Rank test (df={k - 1}) "
            "with standardized log_rank_cramers_v effect size and non-central chi2 95% CI."
        ),
        group_summaries=summaries,
        test_statistic=to_finite_float(chi2_stat),
        effect_size=EffectSizeEstimate(
            metric_name="log_rank_cramers_v", value=to_finite_float(om_val)
        ),
        ci_95=om_ci,
        raw_p_value=min(1.0, max(0.0, to_finite_float(p_val))),
        fdr_adjusted_p_value=None,
        plotting_arrays=plots,
        guardrails=guardrails,
    )

    pair_drafts: list[tuple[StatisticalComputeResult, float | None]] = []
    for idx_a, idx_b in combinations(range(k), 2):
        sub_strata: Sequence_Strata = (strata[idx_a], strata[idx_b])
        sub_curves = (curves[idx_a], curves[idx_b])
        sub_sum, sub_plots = _curves_to_summaries_and_plots(sub_curves, include_step_curves=False)
        sub_guard = evaluate_guardrails(sub_sum, config)
        p_chi2, p_raw, p_diff, p_cov, p_r, p_s = _mantel_haenszel_log_rank(sub_strata)
        p_v00 = float(p_cov[0, 0])
        disc = f"pair:{sub_curves[0].label}__vs__{sub_curves[1].label}"
        if p_v00 <= 1e-15 or (sub_curves[0].n_events + sub_curves[1].n_events) == 0:
            pair_drafts.append(
                (
                    StatisticalComputeResult(
                        compute_id=make_compute_id(
                            request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, disc
                        ),
                        query_hash=request.query_hash,
                        test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                        parametric_assumption_rationale=(
                            f"Pairwise Log-Rank ('{sub_curves[0].label}' vs "
                            f"'{sub_curves[1].label}'): zero variance or zero events; omitted."
                        ),
                        group_summaries=sub_sum,
                        plotting_arrays=sub_plots,
                        guardrails=sub_guard,
                    ),
                    None,
                )
            )
            continue
        p_eff, p_ci, p_smoothed = _mantel_haenszel_hr(p_r, p_s, p_v00)
        p_smooth_note = " (+0.5 continuity smoothing)" if p_smoothed else ""
        p_val_f = min(1.0, max(0.0, to_finite_float(p_raw)))
        pair_drafts.append(
            (
                StatisticalComputeResult(
                    compute_id=make_compute_id(
                        request.query_hash, StatTestFamily.KAPLAN_MEIER_LOG_RANK, disc
                    ),
                    query_hash=request.query_hash,
                    test_family=StatTestFamily.KAPLAN_MEIER_LOG_RANK,
                    parametric_assumption_rationale=(
                        f"Pairwise Mantel-Haenszel Log-Rank: '{sub_curves[0].label}' vs "
                        f"reference '{sub_curves[1].label}' "
                        f"(R={p_r:.4f}, S={p_s:.4f}, V={p_v00:.4f}){p_smooth_note}."
                    ),
                    group_summaries=sub_sum,
                    test_statistic=to_finite_float(p_chi2),
                    effect_size=p_eff,
                    ci_95=p_ci,
                    raw_p_value=p_val_f,
                    fdr_adjusted_p_value=None,
                    plotting_arrays=sub_plots,
                    guardrails=sub_guard,
                ),
                p_val_f,
            )
        )

    valid_idx = [i for i, (_, pv) in enumerate(pair_drafts) if pv is not None]
    fdr_vals = apply_bh_fdr([pair_drafts[i][1] for i in valid_idx if pair_drafts[i][1] is not None])
    fdr_map = dict(zip(valid_idx, fdr_vals, strict=True))

    final_pairs: list[StatisticalComputeResult] = []
    for i, (draft, _) in enumerate(pair_drafts):
        if i in fdr_map:
            final_pairs.append(
                draft.model_copy(
                    update={
                        "fdr_adjusted_p_value": fdr_map[i],
                        "parametric_assumption_rationale": (
                            f"{draft.parametric_assumption_rationale} "
                            f"Benjamini-Hochberg FDR applied across {len(valid_idx)} pairs."
                        ),
                    }
                )
            )
        else:
            final_pairs.append(draft)

    return (omnibus_res, *final_pairs)


__all__ = ["run_survival_analysis"]
