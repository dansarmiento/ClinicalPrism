"""Family 2: Deterministic 2x2 and RxC categorical association & risk analysis."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats

from engine.analytics.guardrails import (
    Z_975,
    evaluate_guardrails,
    extract_row_label,
    make_compute_id,
    ncx2_bounded_effect_ci_95,
    order_group_labels,
    resolve_column_index,
    to_finite_float,
    to_optional_finite_float,
    wilson_score_ci_95,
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

_GROUP_COL_CANDIDATES: tuple[str, ...] = (
    "arm_label",
    "group_label",
    "group_id",
    "arm_id",
    "exposure",
    "stratum",
    "gender_name",
    "age_band",
)
_OUTCOME_COL_CANDIDATES: tuple[str, ...] = (
    "outcome_label",
    "outcome_flag",
    "outcome",
    "is_deceased",
    "is_30d_readmission",
    "event_flag",
    "status",
    "category",
)
_COUNT_COL_CANDIDATES: tuple[str, ...] = (
    "person_count",
    "patient_count",
    "count",
    "n",
    "freq",
    "frequency",
    "cell_count",
)

_POSITIVE_OUTCOME_TOKENS: frozenset[str] = frozenset(
    {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "positive",
        "pos",
        "event",
        "deceased",
        "dead",
        "case",
        "readmitted",
        "present",
        "occurred",
    }
)
_NEGATIVE_OUTCOME_TOKENS: frozenset[str] = frozenset(
    {
        "0",
        "false",
        "f",
        "no",
        "n",
        "negative",
        "neg",
        "no_event",
        "none",
        "alive",
        "living",
        "control",
        "absent",
        "not_readmitted",
        "not_deceased",
    }
)


def _has_binary_positive_outcome(labels: list[str]) -> bool:
    """Return True when a 2-level outcome contains an identifiable positive or negative token."""
    if len(labels) != 2:
        return False
    lows = {lbl.strip().casefold() for lbl in labels}
    return bool(lows & _POSITIVE_OUTCOME_TOKENS) or bool(lows & _NEGATIVE_OUTCOME_TOKENS)


def _order_two_outcomes(labels: list[str]) -> tuple[str, str]:
    """Deterministically place the positive outcome label first for 2x2 orientation."""
    ordered = sorted(labels)
    a, b = ordered[0], ordered[1]
    a_low = a.strip().casefold()
    b_low = b.strip().casefold()
    a_pos = a_low in _POSITIVE_OUTCOME_TOKENS
    b_pos = b_low in _POSITIVE_OUTCOME_TOKENS
    a_neg = a_low in _NEGATIVE_OUTCOME_TOKENS
    b_neg = b_low in _NEGATIVE_OUTCOME_TOKENS
    if b_pos and not a_pos:
        return (b, a)
    if a_pos and not b_pos:
        return (a, b)
    if a_neg and not b_neg:
        return (b, a)
    if b_neg and not a_neg:
        return (a, b)
    return (a, b)


def _compute_2x2_or_rr(
    a: int,
    b: int,
    c: int,
    d: int,
) -> tuple[float, float, float, float, float, float, bool]:
    """Compute Odds Ratio & Relative Risk with Woolf/Katz 95% CIs (+0.5 only if any cell == 0)."""
    zero_cell = min(a, b, c, d) == 0
    if zero_cell:
        a_f, b_f, c_f, d_f = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        a_f, b_f, c_f, d_f = float(a), float(b), float(c), float(d)

    or_est = (a_f * d_f) / (b_f * c_f)
    se_log_or = math.sqrt((1.0 / a_f) + (1.0 / b_f) + (1.0 / c_f) + (1.0 / d_f))
    log_or = math.log(or_est)
    or_lo = math.exp(log_or - Z_975 * se_log_or)
    or_hi = math.exp(log_or + Z_975 * se_log_or)

    n1 = a_f + b_f
    n2 = c_f + d_f
    p1 = a_f / n1
    p2 = c_f / n2
    rr_est = p1 / p2
    se_log_rr = math.sqrt(max(0.0, ((1.0 / a_f) - (1.0 / n1)) + ((1.0 / c_f) - (1.0 / n2))))
    log_rr = math.log(rr_est)
    rr_lo = math.exp(log_rr - Z_975 * se_log_rr)
    rr_hi = math.exp(log_rr + Z_975 * se_log_rr)

    return (
        to_finite_float(or_est),
        to_finite_float(or_lo),
        to_finite_float(or_hi),
        to_finite_float(rr_est),
        to_finite_float(rr_lo),
        to_finite_float(rr_hi),
        zero_cell,
    )


def run_categorical_association(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Execute Family 2 (2x2 or RxC Chi-Square / Fisher Exact with OR, RR & Wilson CIs)."""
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
                    request.query_hash, StatTestFamily.FISHER_EXACT, "empty"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.FISHER_EXACT,
                parametric_assumption_rationale=(
                    "Empty input result set; categorical association test suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    g_idx = resolve_column_index(
        request.column_names,
        request.group_column,
        _GROUP_COL_CANDIDATES,
        required=True,
        role_label="group_column",
    )
    o_idx = resolve_column_index(
        request.column_names,
        request.outcome_column,
        _OUTCOME_COL_CANDIDATES,
        required=True,
        role_label="outcome_column",
    )
    c_idx = resolve_column_index(
        request.column_names,
        request.count_column,
        _COUNT_COL_CANDIDATES,
        required=False,
        role_label="count_column",
    )
    assert g_idx is not None and o_idx is not None

    # Dual input support: pre-aggregated contingency count table OR patient-level rows.
    input_mode = "pre_aggregated_counts" if c_idx is not None else "patient_level_rows"
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_outcomes: set[str] = set()

    for row in request.rows:
        g_lbl = extract_row_label(row[g_idx])
        o_lbl = extract_row_label(row[o_idx])
        if g_lbl is None or o_lbl is None:
            continue
        if c_idx is not None:
            c_val = to_optional_finite_float(row[c_idx])
            if c_val is None or c_val < 0.0:
                continue
            cell_int = int(round(c_val))
            counts[g_lbl][o_lbl] += cell_int
            all_outcomes.add(o_lbl)
        else:
            counts[g_lbl][o_lbl] += 1
            all_outcomes.add(o_lbl)

    row_keys = [k for k in counts if sum(counts[k].values()) > 0]
    if (not row_keys and not request.expected_groups) or not all_outcomes:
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
                    request.query_hash, StatTestFamily.FISHER_EXACT, "empty_counts"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.FISHER_EXACT,
                parametric_assumption_rationale=(
                    "No valid non-null rows/counts for categorical contingency table; "
                    "inferential test suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    row_labels = order_group_labels(row_keys, request.expected_groups)
    is_binary_outcome = len(all_outcomes) == 2
    has_named_pos = _has_binary_positive_outcome(list(all_outcomes))
    col_labels = (
        _order_two_outcomes(list(all_outcomes))
        if is_binary_outcome
        else tuple(sorted(all_outcomes))
    )
    is_2x2_shape = len(row_labels) == 2 and len(col_labels) == 2

    matrix = np.asarray(
        [[counts[r].get(c, 0) for c in col_labels] for r in row_labels],
        dtype=int,
    )
    row_totals = matrix.sum(axis=1)
    col_totals = matrix.sum(axis=0)
    n_total = int(matrix.sum())

    # Build group summaries & proportion CI plotting arrays
    summaries: list[GroupSummaryStats] = []
    prop_x: list[str] = []
    prop_y: list[float] = []
    prop_lo: list[float] = []
    prop_hi: list[float] = []

    if is_2x2_shape:
        for r_idx, r_lbl in enumerate(row_labels):
            n_r = int(row_totals[r_idx])
            k_pos = int(matrix[r_idx, 0])
            p_r = float(k_pos) / float(n_r) if n_r > 0 else None
            sd_r = (
                math.sqrt(max(0.0, p_r * (1.0 - p_r))) if (p_r is not None and n_r >= 2) else None
            )
            w_lo, w_hi = wilson_score_ci_95(k_pos, n_r)
            summaries.append(
                GroupSummaryStats(
                    group_label=r_lbl,
                    n=n_r,
                    median=None,
                    iqr=None,
                    mean=to_finite_float(p_r) if p_r is not None else None,
                    sd=to_finite_float(sd_r) if sd_r is not None else None,
                )
            )
            prop_x.append(r_lbl)
            prop_y.append(to_finite_float(p_r) if p_r is not None else 0.0)
            prop_lo.append(w_lo)
            prop_hi.append(w_hi)
    else:
        for r_idx, r_lbl in enumerate(row_labels):
            n_r = int(row_totals[r_idx])
            if is_binary_outcome and has_named_pos and n_r > 0:
                k_pos = int(matrix[r_idx, 0])
                p_pos = float(k_pos) / float(n_r)
                sd_pos = math.sqrt(max(0.0, p_pos * (1.0 - p_pos))) if n_r >= 2 else None
                mean_out: float | None = to_finite_float(p_pos)
                sd_out: float | None = to_finite_float(sd_pos) if sd_pos is not None else None
            else:
                # General RxC (C >= 3) has no single scalar outcome proportion mean.
                mean_out = None
                sd_out = None
            summaries.append(
                GroupSummaryStats(
                    group_label=r_lbl,
                    n=n_r,
                    median=None,
                    iqr=None,
                    mean=mean_out,
                    sd=sd_out,
                )
            )
            for c_idx_col, c_lbl in enumerate(col_labels):
                k_rc = int(matrix[r_idx, c_idx_col])
                p_rc = float(k_rc) / float(n_r) if n_r > 0 else 0.0
                w_lo, w_hi = wilson_score_ci_95(k_rc, n_r)
                prop_x.append(f"{r_lbl} | {c_lbl}")
                prop_y.append(to_finite_float(p_rc))
                prop_lo.append(w_lo)
                prop_hi.append(w_hi)

    summary_tuple = tuple(summaries)
    guardrails = evaluate_guardrails(summary_tuple, config)
    prop_series = PlottingSeriesData(
        series_name="group_proportion_ci",
        x_values=tuple(prop_x),
        y_values=tuple(prop_y),
        lower_ci=tuple(prop_lo),
        upper_ci=tuple(prop_hi),
    )

    # Remove unused _REFERENCE_ARM_PREFIXES if superseded by guardrails.order_group_labels
    orientation_note = (
        f"2x2 orientation: exposed='{row_labels[0]}' vs reference='{row_labels[1]}'; "
        f"positive_event='{col_labels[0]}' vs negative='{col_labels[1]}'."
        if is_2x2_shape
        else f"Contingency shape={matrix.shape[0]}x{matrix.shape[1]} "
        f"(rows={list(row_labels)}, cols={list(col_labels)})."
    )

    # Degenerate table guard (< 2 rows, < 2 columns, or zero marginal sum)
    is_degenerate = (
        matrix.shape[0] < 2
        or matrix.shape[1] < 2
        or bool(np.any(row_totals <= 0))
        or bool(np.any(col_totals <= 0))
    )
    if is_degenerate:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.CHI_SQUARE, "degenerate_table"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.CHI_SQUARE,
                parametric_assumption_rationale=(
                    f"Input={input_mode}. {orientation_note} Degenerate contingency table "
                    "(fewer than 2 non-empty rows or outcome levels / zero marginal sum); "
                    "inferential test omitted."
                ),
                group_summaries=summary_tuple,
                plotting_arrays=(prop_series,),
                guardrails=guardrails,
            ),
        )

    expected = stats.contingency.expected_freq(matrix)
    min_expected = float(np.min(expected))
    use_fisher = is_2x2_shape and min_expected < config.expected_cell_min
    test_family = StatTestFamily.FISHER_EXACT if use_fisher else StatTestFamily.CHI_SQUARE

    if StatGuardrail.SMALL_CELL_BLOCKED in guardrails:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(request.query_hash, test_family, "small_cell"),
                query_hash=request.query_hash,
                test_family=test_family,
                parametric_assumption_rationale=(
                    f"Input={input_mode}. {orientation_note} "
                    f"Min expected cell={min_expected:.2f}. "
                    f"SMALL_CELL_BLOCKED (min arm n < {config.small_cell_threshold}): "
                    "p-values and risk ratios suppressed."
                ),
                group_summaries=summary_tuple,
                plotting_arrays=(prop_series,),
                guardrails=guardrails,
            ),
        )

    if is_2x2_shape:
        a, b = int(matrix[0, 0]), int(matrix[0, 1])
        c, d = int(matrix[1, 0]), int(matrix[1, 1])
        or_est, or_lo, or_hi, rr_est, rr_lo, rr_hi, used_haldane = _compute_2x2_or_rr(a, b, c, d)

        if use_fisher:
            odds_fisher, p_val = stats.fisher_exact(matrix, alternative="two-sided")
            raw_p = min(1.0, max(0.0, to_finite_float(p_val)))
            stat_val = to_finite_float(odds_fisher) if math.isfinite(float(odds_fisher)) else or_est
            method_note = (
                f"Min expected cell={min_expected:.2f} < {config.expected_cell_min}: "
                "routed to FISHER_EXACT (unmodified integer counts)."
            )
        else:
            chi2_stat, p_val, _, _ = stats.chi2_contingency(matrix, correction=False)
            stat_val = to_finite_float(chi2_stat)
            raw_p = min(1.0, max(0.0, to_finite_float(p_val)))
            method_note = (
                f"Min expected cell={min_expected:.2f} >= {config.expected_cell_min}: "
                "routed to Pearson CHI_SQUARE (correction=False)."
            )

        haldane_note = (
            " Haldane-Anscombe +0.5 continuity correction applied to OR/RR and 95% CIs "
            "due to observed zero cell."
            if used_haldane
            else ""
        )
        rr_note = f" Relative Risk={rr_est:.4f} (95% CI [{rr_lo:.4f}, {rr_hi:.4f}])."

        risk_series = PlottingSeriesData(
            series_name="risk_metrics",
            x_values=("odds_ratio", "relative_risk"),
            y_values=(or_est, rr_est),
            lower_ci=(or_lo, rr_lo),
            upper_ci=(or_hi, rr_hi),
        )
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(request.query_hash, test_family, "2x2"),
                query_hash=request.query_hash,
                test_family=test_family,
                parametric_assumption_rationale=(
                    f"Input={input_mode}. {orientation_note} {method_note}{haldane_note}{rr_note}"
                ),
                group_summaries=summary_tuple,
                test_statistic=stat_val,
                effect_size=EffectSizeEstimate(metric_name="odds_ratio", value=or_est),
                ci_95=ConfidenceInterval95(lower=or_lo, upper=or_hi),
                raw_p_value=raw_p,
                fdr_adjusted_p_value=None,
                plotting_arrays=(prop_series, risk_series),
                guardrails=guardrails,
            ),
        )

    # RxC (> 2x2): Pearson Chi-Square + Cramer's V with non-central chi2 95% CI
    chi2_stat, p_val, dof, _ = stats.chi2_contingency(matrix, correction=False)
    stat_val = to_finite_float(chi2_stat)
    raw_p = min(1.0, max(0.0, to_finite_float(p_val)))
    min_dim = min(matrix.shape[0] - 1, matrix.shape[1] - 1)
    scale_denom = float(n_total * min_dim)
    cramers_v = min(1.0, max(0.0, math.sqrt(stat_val / scale_denom)))
    ci_95 = ncx2_bounded_effect_ci_95(
        stat_val,
        int(dof),
        scale_denom,
        cramers_v,
        sqrt_transform=True,
        add_df_offset_to_upper=True,
    )
    low_exp_note = (
        f" WARNING: min expected cell={min_expected:.2f} < {config.expected_cell_min}; "
        "interpret asymptotic RxC Chi-Square with caution."
        if min_expected < config.expected_cell_min
        else f" All expected cells >= {config.expected_cell_min} (min={min_expected:.2f})."
    )
    return (
        StatisticalComputeResult(
            compute_id=make_compute_id(request.query_hash, StatTestFamily.CHI_SQUARE, "rxc"),
            query_hash=request.query_hash,
            test_family=StatTestFamily.CHI_SQUARE,
            parametric_assumption_rationale=(
                f"Input={input_mode}. {orientation_note} Pearson CHI_SQUARE (df={int(dof)})."
                f"{low_exp_note}"
            ),
            group_summaries=summary_tuple,
            test_statistic=stat_val,
            effect_size=EffectSizeEstimate(
                metric_name="cramers_v", value=to_finite_float(cramers_v)
            ),
            ci_95=ci_95,
            raw_p_value=raw_p,
            fdr_adjusted_p_value=None,
            plotting_arrays=(prop_series,),
            guardrails=guardrails,
        ),
    )


__all__ = ["run_categorical_association"]
