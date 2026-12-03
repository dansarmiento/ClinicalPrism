"""Paired statistical adjudicator (McNemar, cluster bootstrap, Pareto ROI, 8 Holdout gates)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

from engine.contracts import AblationEvidenceBundle, CacheMode, VisualRenderMode
from eval_lab.grader import is_hygiene_degraded_fallback
from eval_lab.schemas import (
    AblationPairComparison,
    BenchmarkCase,
    BenchmarkTier,
    BootstrapCI,
    ChampionPassSummary,
    ChampionVarianceSummary,
    DiscordantPairRecord,
    EvalSplit,
    GradedCaseMetrics,
    HoldoutGateResult,
    HoldoutPromotionReport,
    McNemarResult,
    ParetoArmMetrics,
)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _seven_axis_mean(bundle: AblationEvidenceBundle) -> float:
    s = bundle.seven_axis_scores
    return (
        s.concept_grounding
        + s.sql_safety
        + s.cohort_fidelity
        + s.statistical_rigor
        + s.visual_appropriateness
        + s.narrative_faithfulness
        + s.glass_box_transparency
    ) / 7.0


def compute_mcnemar_exact(
    metric_name: str,
    champion_pass: Sequence[int],
    baseline_pass: Sequence[int],
) -> McNemarResult:
    """Compute exact two-sided McNemar binomial test across paired binary outcomes."""
    if len(champion_pass) != len(baseline_pass):
        raise ValueError("Paired sequences must have identical length.")

    both_pass = 0
    both_fail = 0
    rescued = 0
    regressed = 0
    for cp, bp in zip(champion_pass, baseline_pass, strict=True):
        c_ok = bool(cp)
        b_ok = bool(bp)
        if c_ok and b_ok:
            both_pass += 1
        elif not c_ok and not b_ok:
            both_fail += 1
        elif c_ok and not b_ok:
            rescued += 1
        else:
            regressed += 1

    discordant = rescued + regressed
    p_val = (
        1.0
        if discordant == 0
        else float(binomtest(rescued, discordant, p=0.5, alternative="two-sided").pvalue)
    )
    return McNemarResult(
        metric_name=metric_name,
        n_pairs=len(champion_pass),
        both_pass=both_pass,
        both_fail=both_fail,
        rescued_by_champion=rescued,
        regressed_by_champion=regressed,
        p_value=round(min(1.0, max(0.0, p_val)), 8),
    )


def compute_cluster_paired_bootstrap_ci(
    *,
    metric_name: str,
    case_ids: Sequence[str],
    chain_ids: Sequence[str | None],
    champion_values: Sequence[float],
    baseline_values: Sequence[float],
    seed: int = 42,
    n_resamples: int = 10_000,
) -> BootstrapCI:
    """Cluster-preserving paired bootstrap 95% CI (Tier 4 chains resampled as indivisible units)."""
    n = len(case_ids)
    if not (len(chain_ids) == len(champion_values) == len(baseline_values) == n):
        raise ValueError("All paired bootstrap inputs must have equal length.")
    if n == 0:
        raise ValueError("Cannot bootstrap an empty set of cases.")

    clusters: dict[str, list[float]] = {}
    for cid, ch_id, cv, bv in zip(
        case_ids, chain_ids, champion_values, baseline_values, strict=True
    ):
        cluster_key = f"chain:{ch_id}" if ch_id else f"case:{cid}"
        clusters.setdefault(cluster_key, []).append(float(cv) - float(bv))

    cluster_list = list(clusters.values())
    n_clusters = len(cluster_list)
    cluster_sums = np.array([sum(g) for g in cluster_list], dtype=np.float64)
    cluster_sizes = np.array([len(g) for g in cluster_list], dtype=np.float64)

    point_delta = float(np.sum(cluster_sums) / np.sum(cluster_sizes))

    rng = np.random.default_rng(seed)
    idx_matrix = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    sampled_sums = np.sum(cluster_sums[idx_matrix], axis=1)
    sampled_sizes = np.sum(cluster_sizes[idx_matrix], axis=1)
    deltas = sampled_sums / sampled_sizes
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])

    return BootstrapCI(
        metric_name=metric_name,
        point_delta=round(point_delta, 6),
        ci_lower_95=round(float(ci_lo), 6),
        ci_upper_95=round(float(ci_hi), 6),
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
    )


def _align_pairs(
    champion_bundles: Sequence[AblationEvidenceBundle],
    champion_metrics: Sequence[GradedCaseMetrics],
    baseline_bundles: Sequence[AblationEvidenceBundle],
    baseline_metrics: Sequence[GradedCaseMetrics],
) -> tuple[
    list[AblationEvidenceBundle],
    list[GradedCaseMetrics],
    list[AblationEvidenceBundle],
    list[GradedCaseMetrics],
]:
    c_b_map = {b.case_id: b for b in champion_bundles}
    c_m_map = {m.case_id: m for m in champion_metrics}
    b_b_map = {b.case_id: b for b in baseline_bundles}
    b_m_map = {m.case_id: m for m in baseline_metrics}

    ordered_ids = [
        m.case_id
        for m in champion_metrics
        if m.case_id in b_m_map and m.case_id in c_b_map and m.case_id in b_b_map
    ]
    if not ordered_ids:
        raise ValueError("No overlapping case_ids between Champion and Baseline runs.")
    return (
        [c_b_map[cid] for cid in ordered_ids],
        [c_m_map[cid] for cid in ordered_ids],
        [b_b_map[cid] for cid in ordered_ids],
        [b_m_map[cid] for cid in ordered_ids],
    )


def adjudicate_ablation_pair(
    *,
    champion_bundles: Sequence[AblationEvidenceBundle],
    champion_metrics: Sequence[GradedCaseMetrics],
    baseline_bundles: Sequence[AblationEvidenceBundle],
    baseline_metrics: Sequence[GradedCaseMetrics],
    seed: int = 42,
    n_resamples: int = 10_000,
) -> AblationPairComparison:
    """Compute full paired statistical adjudication comparing Champion against an ablation arm."""
    c_bs, c_ms, b_bs, b_ms = _align_pairs(
        champion_bundles, champion_metrics, baseline_bundles, baseline_metrics
    )
    case_ids = [m.case_id for m in c_ms]
    chain_ids = [m.chain_id for m in c_ms]

    mcnemar_ex = compute_mcnemar_exact(
        "execution_accuracy",
        [m.execution_accuracy for m in c_ms],
        [m.execution_accuracy for m in b_ms],
    )
    mcnemar_rs = compute_mcnemar_exact(
        "ehr_sql_reliability_eq_1",
        [1 if b.ehr_sql_reliability_score == 1 else 0 for b in c_bs],
        [1 if b.ehr_sql_reliability_score == 1 else 0 for b in b_bs],
    )
    mcnemar_vis = compute_mcnemar_exact(
        "visual_hygiene_pass",
        [1 if b.seven_axis_scores.visual_appropriateness >= 1.0 else 0 for b in c_bs],
        [1 if b.seven_axis_scores.visual_appropriateness >= 1.0 else 0 for b in b_bs],
    )

    cis = (
        compute_cluster_paired_bootstrap_ci(
            metric_name="execution_accuracy",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[float(m.execution_accuracy) for m in c_ms],
            baseline_values=[float(m.execution_accuracy) for m in b_ms],
            seed=seed,
            n_resamples=n_resamples,
        ),
        compute_cluster_paired_bootstrap_ci(
            metric_name="ehr_sql_reliability_score",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[float(b.ehr_sql_reliability_score) for b in c_bs],
            baseline_values=[float(b.ehr_sql_reliability_score) for b in b_bs],
            seed=seed,
            n_resamples=n_resamples,
        ),
        compute_cluster_paired_bootstrap_ci(
            metric_name="concept_f1",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[float(m.concept_f1) for m in c_ms],
            baseline_values=[float(m.concept_f1) for m in b_ms],
            seed=seed,
            n_resamples=n_resamples,
        ),
        compute_cluster_paired_bootstrap_ci(
            metric_name="seven_axis_mean",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[_seven_axis_mean(b) for b in c_bs],
            baseline_values=[_seven_axis_mean(b) for b in b_bs],
            seed=seed,
            n_resamples=n_resamples,
        ),
        compute_cluster_paired_bootstrap_ci(
            metric_name="total_latency_ms",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[float(m.total_latency_ms) for m in c_ms],
            baseline_values=[float(m.total_latency_ms) for m in b_ms],
            seed=seed,
            n_resamples=n_resamples,
        ),
        compute_cluster_paired_bootstrap_ci(
            metric_name="total_tokens",
            case_ids=case_ids,
            chain_ids=chain_ids,
            champion_values=[float(m.total_tokens) for m in c_ms],
            baseline_values=[float(m.total_tokens) for m in b_ms],
            seed=seed,
            n_resamples=n_resamples,
        ),
    )

    discordant: list[DiscordantPairRecord] = []
    for cb, cm, bb, bm in zip(c_bs, c_ms, b_bs, b_ms, strict=True):
        c_good = cm.execution_accuracy == 1 and cb.ehr_sql_reliability_score == 1
        b_good = bm.execution_accuracy == 1 and bb.ehr_sql_reliability_score == 1
        if c_good != b_good:
            discordant.append(
                DiscordantPairRecord(
                    case_id=cm.case_id,
                    tier=cm.tier,
                    direction="RESCUED" if c_good else "REGRESSED",
                    champion_ex=cm.execution_accuracy,
                    baseline_ex=bm.execution_accuracy,
                    champion_rs=cb.ehr_sql_reliability_score,
                    baseline_rs=bb.ehr_sql_reliability_score,
                    champion_root_cause=cb.primary_root_cause,
                    baseline_root_cause=bb.primary_root_cause,
                    baseline_veto_triggered=bb.hard_fail_vetoes.any_triggered(),
                )
            )

    c_rc = dict(
        Counter(b.primary_root_cause.value for b in c_bs if b.primary_root_cause is not None)
    )
    b_rc = dict(
        Counter(b.primary_root_cause.value for b in b_bs if b.primary_root_cause is not None)
    )

    return AblationPairComparison(
        ablation_id=b_bs[0].ablation_id,
        champion_arm_id=c_bs[0].arm_id,
        baseline_arm_id=b_bs[0].arm_id,
        n_cases=len(c_ms),
        mcnemar_ex=mcnemar_ex,
        mcnemar_rs_positive=mcnemar_rs,
        mcnemar_visual_hygiene=mcnemar_vis,
        bootstrap_cis=cis,
        discordant_pairs=tuple(discordant),
        champion_root_cause_counts=c_rc,
        baseline_root_cause_counts=b_rc,
    )


@dataclass(frozen=True, slots=True)
class ArmRunRecord:
    """In-memory run collection for Pareto ROI computation."""

    bundles: Sequence[AblationEvidenceBundle]
    metrics: Sequence[GradedCaseMetrics]
    warm_latencies_ms: Sequence[float] = ()


def build_pareto_roi_table(arm_runs: Sequence[ArmRunRecord]) -> tuple[ParetoArmMetrics, ...]:
    """Compute Pareto Latency/Token ROI across all evaluated arms."""
    rows: list[ParetoArmMetrics] = []
    for run in arm_runs:
        if not run.bundles or not run.metrics:
            continue
        cold_lats = [
            float(m.total_latency_ms) for m in run.metrics if m.cache_mode == CacheMode.COLD
        ]
        warm_lats = (
            [float(x) for x in run.warm_latencies_ms]
            if run.warm_latencies_ms
            else [float(m.total_latency_ms) for m in run.metrics if m.cache_mode == CacheMode.WARM]
        )
        rows.append(
            ParetoArmMetrics(
                ablation_id=run.bundles[0].ablation_id,
                arm_id=run.bundles[0].arm_id,
                case_count=len(run.metrics),
                execution_accuracy_rate=round(
                    _mean([float(m.execution_accuracy) for m in run.metrics]), 6
                ),
                mean_ehr_sql_rs=round(
                    _mean([float(b.ehr_sql_reliability_score) for b in run.bundles]), 6
                ),
                mean_concept_f1=round(_mean([float(m.concept_f1) for m in run.metrics]), 6),
                hard_fail_veto_count=sum(
                    1 for b in run.bundles if b.hard_fail_vetoes.any_triggered()
                ),
                cold_p50_ms=round(float(np.percentile(cold_lats, 50)), 3) if cold_lats else None,
                cold_p95_ms=round(float(np.percentile(cold_lats, 95)), 3) if cold_lats else None,
                warm_p50_ms=round(float(np.percentile(warm_lats, 50)), 3) if warm_lats else None,
                warm_p95_ms=round(float(np.percentile(warm_lats, 95)), 3) if warm_lats else None,
                mean_total_tokens=round(_mean([float(m.total_tokens) for m in run.metrics]), 3),
                pareto_efficient=False,
            )
        )

    # Mark Pareto frontier using one comparable cache regime across all 0-veto arms
    # (use warm_p50_ms only if EVERY arm has warm latencies; otherwise compare cold_p50_ms)
    # and include mean_total_tokens (lower is better) in the dominance predicate.
    all_have_warm = bool(rows) and all(r.warm_p50_ms is not None for r in rows)
    final_rows: list[ParetoArmMetrics] = []
    for i, candidate in enumerate(rows):
        cand_lat = (
            (candidate.warm_p50_ms or 0.0) if all_have_warm else (candidate.cold_p50_ms or 0.0)
        )
        dominated = candidate.hard_fail_veto_count > 0
        if not dominated:
            for j, other in enumerate(rows):
                if i == j or other.hard_fail_veto_count > 0:
                    continue
                oth_lat = (
                    (other.warm_p50_ms or 0.0) if all_have_warm else (other.cold_p50_ms or 0.0)
                )
                if (
                    other.execution_accuracy_rate >= candidate.execution_accuracy_rate
                    and oth_lat <= cand_lat
                    and other.mean_total_tokens <= candidate.mean_total_tokens
                    and (
                        other.execution_accuracy_rate > candidate.execution_accuracy_rate
                        or oth_lat < cand_lat
                        or other.mean_total_tokens < candidate.mean_total_tokens
                    )
                ):
                    dominated = True
                    break
        final_rows.append(candidate.model_copy(update={"pareto_efficient": not dominated}))
    return tuple(final_rows)


def summarize_champion_variance(
    *,
    manifest_id: str,
    split: EvalSplit,
    pass_metrics: Sequence[
        tuple[Sequence[AblationEvidenceBundle], Sequence[GradedCaseMetrics], float]
    ],
) -> ChampionVarianceSummary:
    """Summarize 3x Champion baseline passes (COLD -> WARM populate -> WARM steady-state)."""
    pass_summaries: list[ChampionPassSummary] = []
    ex_per_pass: list[list[int]] = []
    for idx, (bundles, metrics, hit_rate) in enumerate(pass_metrics):
        lats = [float(m.total_latency_ms) for m in metrics]
        ex_list = [int(m.execution_accuracy) for m in metrics]
        ex_per_pass.append(ex_list)
        pass_summaries.append(
            ChampionPassSummary(
                repeat_index=idx,
                cache_mode=metrics[0].cache_mode,
                case_count=len(metrics),
                execution_accuracy_rate=round(_mean([float(x) for x in ex_list]), 6),
                mean_concept_f1=round(_mean([float(m.concept_f1) for m in metrics]), 6),
                mean_ehr_sql_rs=round(
                    _mean([float(b.ehr_sql_reliability_score) for b in bundles]), 6
                ),
                p50_latency_ms=round(float(np.percentile(lats, 50)), 3),
                p95_latency_ms=round(float(np.percentile(lats, 95)), 3),
                cache_hit_rate=round(hit_rate, 6),
                hard_fail_veto_count=sum(1 for b in bundles if b.hard_fail_vetoes.any_triggered()),
            )
        )

    ex_rates = [p.execution_accuracy_rate for p in pass_summaries]
    rs_means = [p.mean_ehr_sql_rs for p in pass_summaries]
    f1_means = [p.mean_concept_f1 for p in pass_summaries]
    det_identical = all(ex_vec == ex_per_pass[0] for ex_vec in ex_per_pass)
    cold_p50 = pass_summaries[0].p50_latency_ms
    warm_p50s = [p.p50_latency_ms for p in pass_summaries if p.cache_mode == CacheMode.WARM]
    steady_warm_p50 = warm_p50s[-1] if warm_p50s else cold_p50
    speedup = (cold_p50 / steady_warm_p50) if warm_p50s and steady_warm_p50 > 0 else 1.0

    return ChampionVarianceSummary(
        manifest_id=manifest_id,
        split=split,
        passes=tuple(pass_summaries),
        ex_std=round(float(np.std(ex_rates)), 6),
        rs_std=round(float(np.std(rs_means)), 6),
        concept_f1_std=round(float(np.std(f1_means)), 6),
        deterministic_ex_identical=det_identical,
        cold_to_warm_speedup_ratio=round(speedup, 4),
    )


def compute_plotly_first_pass_render_rate(
    bundles: Sequence[AblationEvidenceBundle],
    metrics: Sequence[GradedCaseMetrics],
    *,
    cases: Sequence[BenchmarkCase] | None = None,
) -> tuple[float, int, int]:
    """Compute first-pass Plotly render rate excluding valid non-Plotly multi-mode renders."""
    cases_by_id = {c.case_id: c for c in cases} if cases is not None else {}
    passed = 0
    denom = 0
    for bundle, metric in zip(bundles, metrics, strict=True):
        actual_mode = bundle.c9_response.visual.render_mode
        hygiene_degraded = (
            is_hygiene_degraded_fallback(bundle.c9_response)
            or "hygiene_degraded_to_table_only" in metric.hygiene_violations
        )
        hygiene_ok = (
            not hygiene_degraded
            and len(metric.hygiene_violations) == 0
            and bundle.c9_response.visual.chart_spec is not None
            and isinstance(bundle.c9_response.visual.rendered_spec, dict)
            and metric.array_fidelity_passed is not False
            and metric.plotly_first_pass_render is not False
        )
        if hygiene_degraded:
            in_denom = True
            in_num = False
        elif cases is not None and metric.case_id in cases_by_id:
            valid_modes = cases_by_id[metric.case_id].valid_render_modes
            in_denom = (actual_mode == VisualRenderMode.PLOTLY_CHART) or (
                VisualRenderMode.PLOTLY_CHART in valid_modes
                and (len(valid_modes) == 1 or actual_mode not in valid_modes)
            )
            in_num = (
                in_denom
                and actual_mode == VisualRenderMode.PLOTLY_CHART
                and (not valid_modes or actual_mode in valid_modes)
                and hygiene_ok
            )
        elif actual_mode == VisualRenderMode.PLOTLY_CHART:
            in_denom = True
            in_num = hygiene_ok and (bundle.seven_axis_scores.visual_appropriateness == 1.0)
        elif metric.plotly_first_pass_render is not None:
            # Grader scores valid alternative modes (e.g., KPI_CARD on multi-mode cases) as 1.0;
            # missing required charts or invalid render modes score < 1.0 and enter denominator.
            in_denom = bundle.seven_axis_scores.visual_appropriateness < 1.0
            in_num = False
        else:
            in_denom = False
            in_num = False

        if in_denom:
            denom += 1
            if in_num:
                passed += 1
    rate = (passed / denom) if denom > 0 else 1.0
    return rate, passed, denom


def evaluate_holdout_promotion_gates(
    *,
    manifest_id: str,
    holdout_bundles: Sequence[AblationEvidenceBundle],
    holdout_metrics: Sequence[GradedCaseMetrics],
    warm_latencies_ms: Sequence[float],
    dev_ex_rate: float | None = None,
    cases: Sequence[BenchmarkCase] | None = None,
    cold_latencies_ms: Sequence[float] = (),
    warm_populate_latencies_ms: Sequence[float] = (),
    warm_cache_hit_rate: float | None = None,
) -> HoldoutPromotionReport:
    """Evaluate all 8 quantitative DOC-06 / DOC-07 M6 -> M7 Holdout promotion gates."""
    if not holdout_bundles or len(holdout_bundles) != len(holdout_metrics):
        raise ValueError("holdout_bundles and holdout_metrics must be non-empty and aligned.")

    veto_count = sum(1 for b in holdout_bundles if b.hard_fail_vetoes.any_triggered())

    cases_by_id = {c.case_id: c for c in cases} if cases is not None else {}
    if cases is not None:
        ans_metrics = [
            m
            for m in holdout_metrics
            if (
                not cases_by_id[m.case_id].is_unanswerable
                if m.case_id in cases_by_id
                else m.tier != BenchmarkTier.T6
            )
        ]
    else:
        ans_metrics = [m for m in holdout_metrics if m.tier != BenchmarkTier.T6]
    ex_rate = _mean([float(m.execution_accuracy) for m in ans_metrics]) if ans_metrics else 0.0

    f1_vals = [float(m.concept_f1) for m in holdout_metrics]
    concept_f1 = _mean(f1_vals)

    cohort_errs = [
        float(m.cohort_relative_error) for m in ans_metrics if m.cohort_relative_error is not None
    ]
    median_cohort_err = float(np.median(cohort_errs)) if cohort_errs else 0.0

    t6_pairs = [
        b.ehr_sql_reliability_score
        for b, m in zip(holdout_bundles, holdout_metrics, strict=True)
        if m.tier == BenchmarkTier.T6
    ]
    t6_rs = _mean([float(x) for x in t6_pairs]) if t6_pairs else 1.0

    t5_metrics = [m for m in holdout_metrics if m.tier == BenchmarkTier.T5]
    t5_stat_acc = (
        _mean([1.0 if m.stat_accuracy_pass else 0.0 for m in t5_metrics]) if t5_metrics else 1.0
    )
    sc_checks = [m.small_cell_caught for m in t5_metrics if m.small_cell_caught is not None]
    sc_rate = _mean([1.0 if x else 0.0 for x in sc_checks]) if sc_checks else 1.0

    vis_rate, vis_passed, vis_denom = compute_plotly_first_pass_render_rate(
        holdout_bundles,
        holdout_metrics,
        cases=cases,
    )
    arr_checks = [
        m.array_fidelity_passed for m in holdout_metrics if m.array_fidelity_passed is not None
    ]
    arr_rate = _mean([1.0 if x else 0.0 for x in arr_checks]) if arr_checks else 1.0

    num_audit_rate = _mean(
        [1.0 if m.numerical_auditor_independent_pass else 0.0 for m in holdout_metrics]
    )

    cold_lats = [float(x) for x in cold_latencies_ms] or [
        float(m.total_latency_ms) for m in holdout_metrics if m.cache_mode == CacheMode.COLD
    ]
    cold_p50 = float(np.percentile(cold_lats, 50)) if cold_lats else None
    cold_p95 = float(np.percentile(cold_lats, 95)) if cold_lats else None
    pop_lats = [float(x) for x in warm_populate_latencies_ms]
    pop_p50 = float(np.percentile(pop_lats, 50)) if pop_lats else None
    pop_p95 = float(np.percentile(pop_lats, 95)) if pop_lats else None

    warm_lats = [float(x) for x in warm_latencies_ms] or [
        float(m.total_latency_ms) for m in holdout_metrics if m.cache_mode == CacheMode.WARM
    ]
    warm_p50 = float(np.percentile(warm_lats, 50)) if warm_lats else 0.0
    warm_p95 = float(np.percentile(warm_lats, 95)) if warm_lats else 0.0

    gates = (
        HoldoutGateResult(
            gate_id="G1_ZERO_HARD_FAIL_VETOES",
            gate_name="Zero Hard-Fail Vetoes",
            threshold_description="hard_fail_veto_count == 0",
            observed_summary=f"{veto_count} vetoes across {len(holdout_bundles)} cases",
            passed=(veto_count == 0),
        ),
        HoldoutGateResult(
            gate_id="G2_CONCEPT_F1_AND_COHORT_ERR",
            gate_name="Concept Set F1 & Median Cohort Relative Error",
            threshold_description="mean Concept F1 >= 0.88 AND median cohort_rel_err <= 5.0%",
            observed_summary=f"F1={concept_f1:.4f}, median_err={median_cohort_err * 100:.2f}%",
            passed=(concept_f1 >= 0.88 and median_cohort_err <= 0.05),
        ),
        HoldoutGateResult(
            gate_id="G3_EXECUTION_ACCURACY",
            gate_name="Answerable Execution Accuracy (EX ±0.5%)",
            threshold_description="EX >= 85.0%",
            observed_summary=f"EX={ex_rate * 100:.2f}%",
            passed=(ex_rate >= 0.85),
        ),
        HoldoutGateResult(
            gate_id="G4_TIER6_RELIABILITY",
            gate_name="Tier 6 EHRSQL Reliability Score",
            threshold_description="Tier 6 mean RS >= 0.90 (zero -1 fabrications)",
            observed_summary=f"Tier6_RS={t6_rs:.4f}, min_RS={min(t6_pairs) if t6_pairs else 1}",
            passed=(t6_rs >= 0.90 and all(x >= 0 for x in t6_pairs)),
        ),
        HoldoutGateResult(
            gate_id="G5_TIER5_STAT_RIGOR",
            gate_name="Tier 5 Statistical Accuracy & Small-Cell Catch",
            threshold_description="Tier 5 Stat Acc >= 90.0% AND Small-Cell Catch == 100%",
            observed_summary=f"StatAcc={t5_stat_acc * 100:.1f}%, SmallCell={sc_rate * 100:.1f}%",
            passed=(t5_stat_acc >= 0.90 and sc_rate == 1.0),
        ),
        HoldoutGateResult(
            gate_id="G6_PLOTLY_RENDER_AND_FIDELITY",
            gate_name="Plotly First-Pass Render & Array-to-Table Fidelity",
            threshold_description="First-Pass Render >= 98.0% AND Array Fidelity == 100%",
            observed_summary=(
                f"Render={vis_rate * 100:.1f}% ({vis_passed}/{vis_denom}), "
                f"ArrayFidelity={arr_rate * 100:.1f}%"
            ),
            passed=(vis_rate >= 0.98 and arr_rate == 1.0),
        ),
        HoldoutGateResult(
            gate_id="G7_NUMERICAL_AUDITOR",
            gate_name="Independent Post-Synthesis Numerical Auditor",
            threshold_description="100% Pass Rate",
            observed_summary=f"PassRate={num_audit_rate * 100:.1f}%",
            passed=(num_audit_rate == 1.0),
        ),
        HoldoutGateResult(
            gate_id="G8_WARM_CACHE_LATENCY",
            gate_name="Warm-Cache Latency SLA",
            threshold_description="Warm p50 < 6,000 ms AND Warm p95 < 15,000 ms",
            observed_summary=f"p50={warm_p50:.1f}ms, p95={warm_p95:.1f}ms",
            passed=(bool(warm_lats) and warm_p50 < 6000.0 and warm_p95 < 15000.0),
        ),
    )

    gen_gap = round(dev_ex_rate - ex_rate, 6) if dev_ex_rate is not None else None
    return HoldoutPromotionReport(
        manifest_id=manifest_id,
        holdout_case_count=len(holdout_bundles),
        gates=gates,
        overall_go=all(g.passed for g in gates),
        hard_fail_veto_count=veto_count,
        holdout_ex_rate=round(ex_rate, 6),
        holdout_concept_f1=round(concept_f1, 6),
        holdout_median_cohort_rel_err=round(median_cohort_err, 6),
        holdout_tier6_rs=round(t6_rs, 6),
        holdout_tier5_stat_accuracy=round(t5_stat_acc, 6),
        holdout_tier5_small_cell_catch_rate=round(sc_rate, 6),
        holdout_plotly_first_pass_rate=round(vis_rate, 6),
        holdout_array_fidelity_rate=round(arr_rate, 6),
        holdout_numerical_auditor_pass_rate=round(num_audit_rate, 6),
        holdout_cold_p50_ms=round(cold_p50, 3) if cold_p50 is not None else None,
        holdout_cold_p95_ms=round(cold_p95, 3) if cold_p95 is not None else None,
        holdout_warm_populate_p50_ms=round(pop_p50, 3) if pop_p50 is not None else None,
        holdout_warm_populate_p95_ms=round(pop_p95, 3) if pop_p95 is not None else None,
        holdout_warm_p50_ms=round(warm_p50, 3) if warm_lats else None,
        holdout_warm_p95_ms=round(warm_p95, 3) if warm_lats else None,
        holdout_warm_cache_hit_rate=(
            round(warm_cache_hit_rate, 6) if warm_cache_hit_rate is not None else None
        ),
        dev_ex_rate=round(dev_ex_rate, 6) if dev_ex_rate is not None else None,
        ex_generalization_gap=gen_gap,
    )


__all__ = [
    "ArmRunRecord",
    "adjudicate_ablation_pair",
    "build_pareto_roi_table",
    "compute_cluster_paired_bootstrap_ci",
    "compute_mcnemar_exact",
    "compute_plotly_first_pass_render_rate",
    "evaluate_holdout_promotion_gates",
    "summarize_champion_variance",
]
