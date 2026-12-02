"""Family 1: Deterministic two-group and multi-group continuous comparison."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import stats

from engine.analytics.guardrails import (
    Z_975,
    apply_bh_fdr,
    evaluate_guardrails,
    extract_row_label,
    make_compute_id,
    ncf_eta_squared_ci_95,
    ncx2_bounded_effect_ci_95,
    newcombe_rank_biserial_ci_95,
    order_group_labels,
    resolve_column_index,
    to_finite_float,
    to_optional_finite_float,
)
from engine.analytics.types import AnalyticsComputeConfig, StatisticalComputeRequest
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
    "group",
    "stratum",
    "cohort",
    "gender_name",
    "age_band",
)
_VALUE_COL_CANDIDATES: tuple[str, ...] = (
    "value_as_number",
    "value",
    "measurement_value",
    "age_years",
    "observation_days",
    "duration_days",
    "score",
)


def _summarize_group(label: str, arr: np.ndarray) -> GroupSummaryStats:
    n = int(arr.size)
    if n == 0:
        return GroupSummaryStats(group_label=label, n=0)
    median = to_finite_float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = to_finite_float(q75 - q25)
    mean = to_finite_float(np.mean(arr))
    sd = to_finite_float(np.std(arr, ddof=1)) if n >= 2 else None
    return GroupSummaryStats(
        group_label=label,
        n=n,
        median=median,
        iqr=iqr,
        mean=mean,
        sd=sd,
    )


def _build_group_plotting_arrays(
    labels: tuple[str, ...],
    arrays: tuple[np.ndarray, ...],
    config: AnalyticsComputeConfig,
    *,
    include_density: bool = True,
) -> tuple[PlottingSeriesData, ...]:
    means: list[float | None] = []
    mean_lo: list[float | None] = []
    mean_hi: list[float | None] = []
    medians: list[float | None] = []
    q25s: list[float | None] = []
    q75s: list[float | None] = []
    whisker_lo: list[float | None] = []
    whisker_hi: list[float | None] = []
    density_series: list[PlottingSeriesData] = []

    for label, arr in zip(labels, arrays, strict=True):
        n = int(arr.size)
        if n == 0:
            means.append(None)
            mean_lo.append(None)
            mean_hi.append(None)
            medians.append(None)
            q25s.append(None)
            q75s.append(None)
            whisker_lo.append(None)
            whisker_hi.append(None)
            continue

        mean_val = to_finite_float(np.mean(arr))
        means.append(mean_val)
        if n >= 2:
            sd_val = float(np.std(arr, ddof=1))
            if sd_val > 0.0:
                t_crit = float(stats.t.ppf(0.975, df=n - 1))
                half = t_crit * sd_val / math.sqrt(float(n))
                mean_lo.append(to_finite_float(mean_val - half))
                mean_hi.append(to_finite_float(mean_val + half))
            else:
                mean_lo.append(mean_val)
                mean_hi.append(mean_val)
        else:
            mean_lo.append(None)
            mean_hi.append(None)

        q25_v, med_v, q75_v = np.percentile(arr, [25.0, 50.0, 75.0])
        iqr_v = float(q75_v - q25_v)
        low_fence = float(q25_v - 1.5 * iqr_v)
        high_fence = float(q75_v + 1.5 * iqr_v)
        in_low = arr[arr >= low_fence]
        in_high = arr[arr <= high_fence]
        w_lo = float(np.min(in_low)) if in_low.size > 0 else float(np.min(arr))
        w_hi = float(np.max(in_high)) if in_high.size > 0 else float(np.max(arr))

        medians.append(to_finite_float(med_v))
        q25s.append(to_finite_float(q25_v))
        q75s.append(to_finite_float(q75_v))
        whisker_lo.append(to_finite_float(w_lo))
        whisker_hi.append(to_finite_float(w_hi))

        if include_density and n >= 2 and float(np.std(arr, ddof=1)) > 0.0:
            try:
                kde = stats.gaussian_kde(arr)
                lo_x = float(np.min(arr))
                hi_x = float(np.max(arr))
                if hi_x > lo_x:
                    grid = np.linspace(lo_x, hi_x, int(config.kde_grid_points))
                    pdf_vals = kde(grid)
                    if np.all(np.isfinite(pdf_vals)):
                        density_series.append(
                            PlottingSeriesData(
                                series_name=f"group_density:{label}",
                                x_values=tuple(to_finite_float(v) for v in grid),
                                y_values=tuple(to_finite_float(v) for v in pdf_vals),
                            )
                        )
            except (np.linalg.LinAlgError, ValueError):
                pass

    series: list[PlottingSeriesData] = [
        PlottingSeriesData(
            series_name="group_mean_ci",
            x_values=labels,
            y_values=tuple(means),
            lower_ci=tuple(mean_lo),
            upper_ci=tuple(mean_hi),
        ),
        PlottingSeriesData(
            series_name="group_median_iqr",
            x_values=labels,
            y_values=tuple(medians),
            lower_ci=tuple(q25s),
            upper_ci=tuple(q75s),
        ),
    ]
    if include_density:
        series.append(
            PlottingSeriesData(
                series_name="group_whiskers",
                x_values=labels,
                y_values=tuple(medians),
                lower_ci=tuple(whisker_lo),
                upper_ci=tuple(whisker_hi),
            )
        )
        series.extend(density_series)
    return tuple(series)


def _assess_parametric_assumptions(
    labels: tuple[str, ...],
    arrays: tuple[np.ndarray, ...],
    config: AnalyticsComputeConfig,
) -> tuple[bool, bool, str]:
    """Evaluate hybrid CLT+skewness normality gate and Levene homogeneity check."""
    normality_passed = True
    arm_notes: list[str] = []

    for label, arr in zip(labels, arrays, strict=True):
        n = int(arr.size)
        if n < 3:
            normality_passed = False
            arm_notes.append(f"{label}(n={n}: too small for normality check)")
            continue
        sd = float(np.std(arr, ddof=1))
        if sd == 0.0:
            normality_passed = False
            arm_notes.append(f"{label}(n={n}: zero variance)")
            continue

        skew_val = float(stats.skew(arr, bias=False))
        kurt_val = float(stats.kurtosis(arr, fisher=True, bias=False))
        if math.isfinite(skew_val) and abs(skew_val) < 1e-12:
            skew_val = 0.0
        if math.isfinite(kurt_val) and abs(kurt_val) < 1e-12:
            kurt_val = 0.0
        skew_ok = math.isfinite(skew_val) and abs(skew_val) < config.skewness_threshold

        if n < config.low_power_threshold:
            _, shapiro_p = stats.shapiro(arr)
            shapiro_p_f = float(shapiro_p)
            arm_ok = (
                skew_ok and math.isfinite(shapiro_p_f) and shapiro_p_f >= config.normality_alpha
            )
            arm_notes.append(
                f"{label}(n={n}, skew={skew_val:.3f}, shapiro_p={shapiro_p_f:.4f}, normal={arm_ok})"
            )
        else:
            kurt_ok = math.isfinite(kurt_val) and abs(kurt_val) < config.kurtosis_threshold
            arm_ok = skew_ok and kurt_ok
            arm_notes.append(
                f"{label}(n={n}, skew={skew_val:.3f}, excess_kurt={kurt_val:.3f}, "
                f"clt_normal={arm_ok})"
            )
        if not arm_ok:
            normality_passed = False

    levene_equal_var = True
    levene_note = "Levene=skipped"
    if len(arrays) >= 2 and all(arr.size >= 2 for arr in arrays):
        if any(float(np.std(arr, ddof=1)) > 0.0 for arr in arrays):
            lev_stat, lev_p = stats.levene(*arrays, center="median")
            if math.isfinite(float(lev_stat)) and math.isfinite(float(lev_p)):
                levene_equal_var = float(lev_p) >= config.levene_alpha
                levene_note = (
                    f"Levene(median-centered)={float(lev_stat):.4f}, "
                    f"p={float(lev_p):.4f}, equal_var={levene_equal_var}"
                )
            else:
                levene_equal_var = False
                levene_note = "Levene=non-finite"
        else:
            levene_equal_var = False
            levene_note = "Levene=zero_variance"

    rationale = (
        f"Parametric diagnostics (|skew|<{config.skewness_threshold}, "
        f"Shapiro p>={config.normality_alpha} for n<{config.low_power_threshold} / "
        f"|excess_kurt|<{config.kurtosis_threshold} for n>={config.low_power_threshold}): "
        f"{'; '.join(arm_notes)}; {levene_note}."
    )
    return normality_passed, levene_equal_var, rationale


def _run_two_group_core(
    *,
    label_a: str,
    arr_a: np.ndarray,
    label_b: str,
    arr_b: np.ndarray,
    force_parametric: bool | None,
    query_hash: str,
    config: AnalyticsComputeConfig,
    discriminator: str,
    include_density: bool,
) -> tuple[StatisticalComputeResult, float | None]:
    """Compute a 2-arm Welch t-test or Mann-Whitney U result with full guardrails."""
    labels = (label_a, label_b)
    arrays = (arr_a, arr_b)
    summaries = (_summarize_group(label_a, arr_a), _summarize_group(label_b, arr_b))
    guardrails = evaluate_guardrails(summaries, config)
    plotting = _build_group_plotting_arrays(labels, arrays, config, include_density=include_density)

    norm_ok, _, diag_note = _assess_parametric_assumptions(labels, arrays, config)
    use_parametric = norm_ok if force_parametric is None else force_parametric

    sd_a = float(np.std(arr_a, ddof=1)) if arr_a.size >= 2 else 0.0
    sd_b = float(np.std(arr_b, ddof=1)) if arr_b.size >= 2 else 0.0
    combined = np.concatenate([arr_a, arr_b])
    all_constant = bool(combined.size == 0 or float(np.ptp(combined)) == 0.0)

    if use_parametric and (sd_a > 0.0 or sd_b > 0.0):
        chosen_family = StatTestFamily.WELCH_T_TEST
        route_msg = (
            f"Routed to WELCH_T_TEST (orientation: '{label_a}' minus '{label_b}'). {diag_note}"
        )
    else:
        chosen_family = StatTestFamily.MANN_WHITNEY_U
        route_msg = (
            f"Routed to MANN_WHITNEY_U (orientation: '{label_a}' vs '{label_b}'). {diag_note}"
        )

    if StatGuardrail.SMALL_CELL_BLOCKED in guardrails:
        result = StatisticalComputeResult(
            compute_id=make_compute_id(query_hash, chosen_family, discriminator),
            query_hash=query_hash,
            test_family=chosen_family,
            parametric_assumption_rationale=(
                f"{route_msg} SMALL_CELL_BLOCKED (min n < {config.small_cell_threshold}): "
                "inferential p-values and effect-size CIs suppressed."
            ),
            group_summaries=summaries,
            test_statistic=None,
            effect_size=None,
            ci_95=None,
            raw_p_value=None,
            fdr_adjusted_p_value=None,
            plotting_arrays=plotting,
            guardrails=guardrails,
        )
        return result, None

    if all_constant:
        result = StatisticalComputeResult(
            compute_id=make_compute_id(query_hash, chosen_family, discriminator),
            query_hash=query_hash,
            test_family=chosen_family,
            parametric_assumption_rationale=(
                f"{route_msg} Degenerate zero-variance input (all values identical across arms); "
                "inferential test omitted."
            ),
            group_summaries=summaries,
            test_statistic=None,
            effect_size=None,
            ci_95=None,
            raw_p_value=None,
            fdr_adjusted_p_value=None,
            plotting_arrays=plotting,
            guardrails=guardrails,
        )
        return result, None

    n1 = int(arr_a.size)
    n2 = int(arr_b.size)

    if chosen_family == StatTestFamily.WELCH_T_TEST:
        t_stat, p_val = stats.ttest_ind(arr_a, arr_b, equal_var=False)
        t_f = to_finite_float(t_stat)
        p_f = min(1.0, max(0.0, to_finite_float(p_val)))
        s_welch = math.sqrt(0.5 * (sd_a * sd_a + sd_b * sd_b))
        d_val = (float(np.mean(arr_a)) - float(np.mean(arr_b))) / s_welch
        se_d = math.sqrt(((n1 + n2) / float(n1 * n2)) + ((d_val * d_val) / (2.0 * float(n1 + n2))))
        ci_95 = ConfidenceInterval95(
            lower=to_finite_float(d_val - Z_975 * se_d),
            upper=to_finite_float(d_val + Z_975 * se_d),
        )
        effect_size = EffectSizeEstimate(metric_name="cohens_d", value=to_finite_float(d_val))
        stat_val = t_f
    else:
        u_stat, p_val = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided", method="auto")
        u_f = to_finite_float(u_stat)
        p_f = min(1.0, max(0.0, to_finite_float(p_val)))
        r_rb = (2.0 * u_f) / float(n1 * n2) - 1.0
        r_rb = min(1.0, max(-1.0, r_rb))
        ci_95 = newcombe_rank_biserial_ci_95(u_f, n1, n2)
        effect_size = EffectSizeEstimate(metric_name="rank_biserial_r", value=to_finite_float(r_rb))
        stat_val = u_f

    result = StatisticalComputeResult(
        compute_id=make_compute_id(query_hash, chosen_family, discriminator),
        query_hash=query_hash,
        test_family=chosen_family,
        parametric_assumption_rationale=route_msg,
        group_summaries=summaries,
        test_statistic=stat_val,
        effect_size=effect_size,
        ci_95=ci_95,
        raw_p_value=p_f,
        fdr_adjusted_p_value=None,
        plotting_arrays=plotting,
        guardrails=guardrails,
    )
    return result, p_f


def run_group_comparison(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Execute Family 1 (2-group Welch/MWU or 3+-group ANOVA/KW + BH-FDR post-hoc)."""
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
                    request.query_hash, StatTestFamily.MANN_WHITNEY_U, "empty"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_WHITNEY_U,
                parametric_assumption_rationale=(
                    "Empty input result set; inferential group comparison suppressed."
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
    v_idx = resolve_column_index(
        request.column_names,
        request.value_column,
        _VALUE_COL_CANDIDATES,
        required=True,
        role_label="value_column",
    )
    assert g_idx is not None and v_idx is not None

    buckets: dict[str, list[float]] = defaultdict(list)
    for row in request.rows:
        g_lbl = extract_row_label(row[g_idx])
        val = to_optional_finite_float(row[v_idx])
        if g_lbl is not None and val is not None:
            buckets[g_lbl].append(val)

    if not buckets and not request.expected_groups:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_WHITNEY_U, "empty_nulls"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_WHITNEY_U,
                parametric_assumption_rationale=(
                    "All rows contained null or non-finite values; "
                    "inferential group comparison suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    sorted_labels = order_group_labels(tuple(buckets.keys()), request.expected_groups)
    # Sort values per arm for bitwise IEEE-754 row-order permutation invariance.
    arrays = tuple(np.sort(np.asarray(buckets.get(lbl, ()), dtype=float)) for lbl in sorted_labels)

    if len(sorted_labels) == 1:
        summaries = (_summarize_group(sorted_labels[0], arrays[0]),)
        plotting = _build_group_plotting_arrays(sorted_labels, arrays, config, include_density=True)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.MANN_WHITNEY_U, "single_arm"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.MANN_WHITNEY_U,
                parametric_assumption_rationale=(
                    f"Only 1 comparison arm ('{sorted_labels[0]}') present; "
                    "descriptive statistics emitted and inferential test omitted."
                ),
                group_summaries=summaries,
                plotting_arrays=plotting,
                guardrails=evaluate_guardrails(summaries, config),
            ),
        )

    if len(sorted_labels) == 2:
        res, _ = _run_two_group_core(
            label_a=sorted_labels[0],
            arr_a=arrays[0],
            label_b=sorted_labels[1],
            arr_b=arrays[1],
            force_parametric=None,
            query_hash=request.query_hash,
            config=config,
            discriminator=f"pair:{sorted_labels[0]}__vs__{sorted_labels[1]}",
            include_density=True,
        )
        return (res,)

    # 3+ groups: Omnibus ANOVA / Kruskal-Wallis + pairwise BH-FDR post-hoc
    summaries = tuple(
        _summarize_group(lbl, arr) for lbl, arr in zip(sorted_labels, arrays, strict=True)
    )
    guardrails = evaluate_guardrails(summaries, config)
    plotting = _build_group_plotting_arrays(sorted_labels, arrays, config, include_density=True)
    norm_ok, levene_ok, diag_note = _assess_parametric_assumptions(sorted_labels, arrays, config)

    non_empty_arrays = [arr for arr in arrays if arr.size > 0]
    combined = np.concatenate(non_empty_arrays) if non_empty_arrays else np.asarray([], dtype=float)
    all_constant = bool(combined.size == 0 or float(np.ptp(combined)) == 0.0)
    k = len(arrays)
    n_total = int(combined.size)
    grand_mean = float(np.mean(combined)) if n_total > 0 else 0.0
    ss_between = float(
        sum(arr.size * ((float(np.mean(arr)) - grand_mean) ** 2) for arr in arrays if arr.size > 0)
    )
    ss_within = float(
        sum(float(np.sum((arr - float(np.mean(arr))) ** 2)) for arr in arrays if arr.size > 0)
    )
    ss_total = ss_between + ss_within

    use_anova = norm_ok and levene_ok and ss_within > 0.0
    omnibus_family = StatTestFamily.ANOVA if use_anova else StatTestFamily.KRUSKAL_WALLIS
    route_msg = f"Multi-group ({k} arms) routed to {omnibus_family.value}. {diag_note}"

    if StatGuardrail.SMALL_CELL_BLOCKED in guardrails:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(request.query_hash, omnibus_family, "omnibus"),
                query_hash=request.query_hash,
                test_family=omnibus_family,
                parametric_assumption_rationale=(
                    f"{route_msg} SMALL_CELL_BLOCKED (min n < {config.small_cell_threshold}): "
                    "omnibus and pairwise post-hoc p-values suppressed."
                ),
                group_summaries=summaries,
                plotting_arrays=plotting,
                guardrails=guardrails,
            ),
        )

    if all_constant or ss_total == 0.0:
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(request.query_hash, omnibus_family, "omnibus"),
                query_hash=request.query_hash,
                test_family=omnibus_family,
                parametric_assumption_rationale=(
                    f"{route_msg} Degenerate zero-variance input across all {k} arms; "
                    "omnibus and post-hoc inferential tests omitted."
                ),
                group_summaries=summaries,
                plotting_arrays=plotting,
                guardrails=guardrails,
            ),
        )

    if use_anova:
        f_stat, p_val = stats.f_oneway(*arrays)
        stat_val = to_finite_float(f_stat)
        raw_p = min(1.0, max(0.0, to_finite_float(p_val)))
        eta_sq = min(1.0, max(0.0, ss_between / ss_total))
        effect_size = EffectSizeEstimate(metric_name="eta_squared", value=to_finite_float(eta_sq))
        ci_95 = ncf_eta_squared_ci_95(stat_val, k - 1, n_total - k, eta_sq)
    else:
        h_stat, p_val = stats.kruskal(*arrays)
        stat_val = to_finite_float(h_stat)
        raw_p = min(1.0, max(0.0, to_finite_float(p_val)))
        # Standard ordinal Kruskal-Wallis epsilon^2 = H / (N - 1) (Tomczak & Tomczak 2014)
        eps_sq = min(1.0, max(0.0, stat_val / float(n_total - 1)))
        effect_size = EffectSizeEstimate(
            metric_name="epsilon_squared", value=to_finite_float(eps_sq)
        )
        ci_95 = ncx2_bounded_effect_ci_95(
            stat_val,
            k - 1,
            float(n_total - 1),
            eps_sq,
            sqrt_transform=False,
            add_df_offset_to_upper=True,
        )

    omnibus_result = StatisticalComputeResult(
        compute_id=make_compute_id(request.query_hash, omnibus_family, "omnibus"),
        query_hash=request.query_hash,
        test_family=omnibus_family,
        parametric_assumption_rationale=route_msg,
        group_summaries=summaries,
        test_statistic=stat_val,
        effect_size=effect_size,
        ci_95=ci_95,
        raw_p_value=raw_p,
        fdr_adjusted_p_value=None,
        plotting_arrays=plotting,
        guardrails=guardrails,
    )

    # Pairwise post-hoc comparisons with Benjamini-Hochberg FDR adjustment
    raw_pairs: list[tuple[StatisticalComputeResult, float | None]] = []
    for idx_a, idx_b in combinations(range(k), 2):
        pair_res, pair_p = _run_two_group_core(
            label_a=sorted_labels[idx_a],
            arr_a=arrays[idx_a],
            label_b=sorted_labels[idx_b],
            arr_b=arrays[idx_b],
            force_parametric=use_anova,
            query_hash=request.query_hash,
            config=config,
            discriminator=f"posthoc:{sorted_labels[idx_a]}__vs__{sorted_labels[idx_b]}",
            include_density=False,
        )
        raw_pairs.append((pair_res, pair_p))

    valid_p_indices = [idx for idx, (_, p) in enumerate(raw_pairs) if p is not None]
    valid_p_vals = [raw_pairs[idx][1] for idx in valid_p_indices]
    fdr_vals = apply_bh_fdr([p for p in valid_p_vals if p is not None])
    fdr_by_idx = dict(zip(valid_p_indices, fdr_vals, strict=True))

    final_pairs: list[StatisticalComputeResult] = []
    for idx, (pair_res, _) in enumerate(raw_pairs):
        if idx in fdr_by_idx:
            final_pairs.append(
                pair_res.model_copy(
                    update={
                        "fdr_adjusted_p_value": fdr_by_idx[idx],
                        "parametric_assumption_rationale": (
                            f"{pair_res.parametric_assumption_rationale} "
                            f"Benjamini-Hochberg FDR applied across {len(valid_p_indices)} "
                            "pairwise comparisons."
                        ),
                    }
                )
            )
        else:
            final_pairs.append(pair_res)

    return (omnibus_result, *final_pairs)


__all__ = ["run_group_comparison"]
