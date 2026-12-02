"""Family 5: Deterministic longitudinal treatment pathway consolidation & Sankey flow matrix."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from engine.analytics.guardrails import (
    evaluate_guardrails,
    extract_row_label,
    make_compute_id,
    resolve_column_index,
    to_finite_float,
    to_optional_finite_float,
)
from engine.analytics.types import StatisticalComputeRequest
from engine.contracts import (
    EffectSizeEstimate,
    GroupSummaryStats,
    PlottingSeriesData,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)

_PERSON_COL_CANDIDATES: tuple[str, ...] = (
    "person_id",
    "patient_id",
    "subject_id",
    "id",
)
_STEP_COL_CANDIDATES: tuple[str, ...] = (
    "step_index",
    "step",
    "line_number",
    "era_rank",
    "seq",
    "sequence_index",
    "order_index",
)
_INGREDIENT_COL_CANDIDATES: tuple[str, ...] = (
    "ingredient_name",
    "era_name",
    "drug_name",
    "primary_ingredient_name",
    "treatment_name",
    "medication_name",
)


def _collapse_consecutive(items: list[str], max_steps: int) -> tuple[str, ...]:
    """Collapse consecutive duplicate ingredients (A->A->B => A->B) and truncate to max_steps."""
    collapsed: list[str] = []
    for item in items:
        if not collapsed or collapsed[-1] != item:
            collapsed.append(item)
        if len(collapsed) >= max_steps:
            break
    return tuple(collapsed)


def run_treatment_pathways(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Execute Family 5 (1st->2nd->3rd-line RxNorm ingredient consolidation & Sankey arrays)."""
    config = request.config
    if not request.column_names or not request.rows:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.SANKEY_PATHWAY, "empty"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.SANKEY_PATHWAY,
                parametric_assumption_rationale=(
                    "Empty treatment-pathway input; Sankey consolidation suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    p_idx = resolve_column_index(
        request.column_names,
        request.person_column,
        _PERSON_COL_CANDIDATES,
        required=True,
        role_label="person_column",
    )
    s_idx = resolve_column_index(
        request.column_names,
        request.step_column,
        _STEP_COL_CANDIDATES,
        required=True,
        role_label="step_column",
    )
    i_idx = resolve_column_index(
        request.column_names,
        request.ingredient_column,
        _INGREDIENT_COL_CANDIDATES,
        required=True,
        role_label="ingredient_column",
    )
    assert p_idx is not None and s_idx is not None and i_idx is not None

    patient_steps: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for row in request.rows:
        pid = extract_row_label(row[p_idx])
        step_val = to_optional_finite_float(row[s_idx])
        ing = extract_row_label(row[i_idx])
        if pid is None or step_val is None or ing is None:
            continue
        patient_steps[pid].append((step_val, ing))

    if not patient_steps:
        empty_summary = (GroupSummaryStats(group_label="empty_cohort", n=0),)
        return (
            StatisticalComputeResult(
                compute_id=make_compute_id(
                    request.query_hash, StatTestFamily.SANKEY_PATHWAY, "empty_valid"
                ),
                query_hash=request.query_hash,
                test_family=StatTestFamily.SANKEY_PATHWAY,
                parametric_assumption_rationale=(
                    "No valid (person_id, step_index, ingredient_name) tuples present; "
                    "Sankey consolidation suppressed."
                ),
                group_summaries=empty_summary,
                guardrails=evaluate_guardrails(empty_summary, config),
            ),
        )

    max_steps = int(config.sankey_max_steps)
    min_support = int(config.sankey_min_support)

    pathway_counts: Counter[tuple[str, ...]] = Counter()
    line1_counts: Counter[str] = Counter()
    transition_counts: Counter[tuple[str, str]] = Counter()
    all_node_counts: Counter[str] = Counter()
    step_lengths: list[int] = []

    for pid in sorted(patient_steps):
        ordered = sorted(patient_steps[pid], key=lambda item: (item[0], item[1]))
        seq = _collapse_consecutive([ing for _, ing in ordered], max_steps=max_steps)
        if not seq:
            continue
        pathway_counts[seq] += 1
        step_lengths.append(len(seq))
        line1_counts[seq[0]] += 1
        for step_num, ing in enumerate(seq, start=1):
            all_node_counts[f"L{step_num}: {ing}"] += 1
        for step_num in range(1, len(seq)):
            src = f"L{step_num}: {seq[step_num - 1]}"
            dst = f"L{step_num + 1}: {seq[step_num]}"
            transition_counts[(src, dst)] += 1

    total_patients = len(step_lengths)
    lens_arr = np.asarray(step_lengths, dtype=float)
    q25, med_l, q75 = np.percentile(lens_arr, [25.0, 50.0, 75.0])

    # Cohort-level summary only (L1 node counts live in sankey_nodes; avoids spurious LOW_POWER)
    summary_tuple = (
        GroupSummaryStats(
            group_label="total_pathway_cohort",
            n=total_patients,
            median=to_finite_float(med_l),
            iqr=to_finite_float(q75 - q25),
            mean=to_finite_float(np.mean(lens_arr)),
            sd=to_finite_float(np.std(lens_arr, ddof=1)) if total_patients >= 2 else None,
        ),
    )
    retained_l1 = [
        (ing, cnt)
        for ing, cnt in sorted(line1_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= min_support
    ]
    guardrails = evaluate_guardrails(summary_tuple, config)
    is_small_cell = StatGuardrail.SMALL_CELL_BLOCKED in guardrails

    # Prune transitions below min_support
    retained_transitions = [
        (src, dst, cnt)
        for (src, dst), cnt in sorted(
            transition_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
        if cnt >= min_support
    ]
    pruned_transitions = [
        (src, dst, cnt) for (src, dst), cnt in transition_counts.items() if cnt < min_support
    ]
    pruned_flow_count = sum(cnt for _, _, cnt in pruned_transitions)

    # Assemble canonical node list so every source/target index lies strictly in [0, len(nodes)-1]
    retained_node_set: set[str] = {f"L1: {ing}" for ing, _ in retained_l1}
    for src, dst, _ in retained_transitions:
        retained_node_set.add(src)
        retained_node_set.add(dst)

    def _node_sort_key(lbl: str) -> tuple[int, int, str]:
        step_prefix = int(lbl[1]) if len(lbl) >= 2 and lbl[0] == "L" and lbl[1].isdigit() else 99
        return (step_prefix, -all_node_counts[lbl], lbl)

    ordered_nodes = tuple(sorted(retained_node_set, key=_node_sort_key))
    node_to_idx = {lbl: idx for idx, lbl in enumerate(ordered_nodes)}
    node_y = tuple(float(all_node_counts[lbl]) for lbl in ordered_nodes)

    link_keys: list[str] = []
    link_sources: list[float] = []
    link_targets: list[float] = []
    link_values: list[float] = []
    for src, dst, cnt in retained_transitions:
        link_keys.append(f"{src} -> {dst}")
        link_sources.append(float(node_to_idx[src]))
        link_targets.append(float(node_to_idx[dst]))
        link_values.append(float(cnt))

    plotting_arrays = (
        PlottingSeriesData(
            series_name="sankey_nodes",
            x_values=ordered_nodes,
            y_values=node_y,
        ),
        PlottingSeriesData(
            series_name="sankey_links_source",
            x_values=tuple(link_keys),
            y_values=tuple(link_sources),
        ),
        PlottingSeriesData(
            series_name="sankey_links_target",
            x_values=tuple(link_keys),
            y_values=tuple(link_targets),
        ),
        PlottingSeriesData(
            series_name="sankey_links_value",
            x_values=tuple(link_keys),
            y_values=tuple(link_values),
        ),
    )

    top_seq, top_cnt = sorted(pathway_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    top_share = to_finite_float(float(top_cnt) / float(total_patients))
    effect_size = (
        None
        if (is_small_cell or top_cnt < config.small_cell_threshold)
        else EffectSizeEstimate(metric_name="top_pathway_share", value=top_share)
    )
    top_note = (
        f"Top pathway: {' -> '.join(top_seq)} (n={top_cnt}, {top_share * 100.0:.1f}%)."
        if top_cnt >= config.small_cell_threshold
        else f"Top pathway suppressed (n < {config.small_cell_threshold} small-cell threshold)."
    )

    pruning_note = (
        f"Retained {len(retained_transitions)} transition(s) with support >= {min_support}; "
        f"pruned {len(pruned_transitions)} rare transition(s) ({pruned_flow_count} flow events)."
    )
    if not retained_transitions:
        pruning_note += (
            " All transitions were below minimum support or patients had single-step monotherapy."
        )

    return (
        StatisticalComputeResult(
            compute_id=make_compute_id(
                request.query_hash, StatTestFamily.SANKEY_PATHWAY, "pathways"
            ),
            query_hash=request.query_hash,
            test_family=StatTestFamily.SANKEY_PATHWAY,
            parametric_assumption_rationale=(
                f"Descriptive longitudinal treatment pathway consolidation (max_steps={max_steps}, "
                f"consecutive duplicates collapsed, min_support={min_support}) across "
                f"N={total_patients} unique patients. {top_note} {pruning_note}"
            ),
            group_summaries=summary_tuple,
            test_statistic=None,
            effect_size=effect_size,
            ci_95=None,
            raw_p_value=None,
            fdr_adjusted_p_value=None,
            plotting_arrays=plotting_arrays,
            guardrails=guardrails,
        ),
    )


__all__ = ["run_treatment_pathways"]
