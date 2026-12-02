"""Family 5 tests: Longitudinal pathway consolidation, Sankey index integrity, and pruning."""

from __future__ import annotations

import pytest

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import StatGuardrail, StatTestFamily

HASH = "e" * 64


def test_sankey_pathway_consolidation_pruning_and_index_integrity() -> None:
    """Consecutive collapse, 3-line cap, min_support=10 pruning, and valid node indices."""
    rows: list[tuple[int, int, str]] = []
    # 20 patients: Metformin -> Metformin (collapsed) -> Glipizide -> Insulin -> Empagliflozin (L3)
    for pid in range(1, 21):
        rows.extend(
            [
                (pid, 1, "Metformin"),
                (pid, 2, "Metformin"),
                (pid, 3, "Glipizide"),
                (pid, 4, "Insulin"),
                (pid, 5, "Empagliflozin"),
            ]
        )
    # 12 patients: Metformin -> Insulin
    for pid in range(21, 33):
        rows.extend([(pid, 1, "Metformin"), (pid, 2, "Insulin")])
    # 4 rare patients (< min_support=10): Lisinopril -> Amlodipine -> pruned!
    for pid in range(33, 37):
        rows.extend([(pid, 1, "Lisinopril"), (pid, 2, "Amlodipine")])

    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=tuple(rows),
        )
    )[0]

    assert res.test_family == StatTestFamily.SANKEY_PATHWAY
    assert res.raw_p_value is None
    assert res.fdr_adjusted_p_value is None
    assert res.test_statistic is None
    assert res.ci_95 is None
    assert res.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)

    assert len(res.group_summaries) == 1
    assert res.group_summaries[0].group_label == "total_pathway_cohort"
    assert res.group_summaries[0].n == 36

    assert res.effect_size is not None
    assert res.effect_size.metric_name == "top_pathway_share"
    assert res.effect_size.value == pytest.approx(20.0 / 36.0, rel=1e-6)

    series = {s.series_name: s for s in res.plotting_arrays}
    nodes = series["sankey_nodes"]
    node_map = dict(zip(nodes.x_values, nodes.y_values, strict=True))
    assert node_map["L1: Metformin"] == 32.0
    assert "L1: Lisinopril" not in node_map  # Below min_support=10
    src = series["sankey_links_source"]
    tgt = series["sankey_links_target"]
    val = series["sankey_links_value"]

    assert src.x_values == tgt.x_values == val.x_values
    # Exact 3 supported links: L1:Met->L2:Glip (20), L2:Glip->L3:Ins (20), L1:Met->L2:Ins (12)
    link_map = dict(zip(val.x_values, val.y_values, strict=True))
    assert link_map == {
        "L1: Metformin -> L2: Glipizide": 20.0,
        "L2: Glipizide -> L3: Insulin": 20.0,
        "L1: Metformin -> L2: Insulin": 12.0,
    }
    assert "L1: Lisinopril -> L2: Amlodipine" not in link_map

    # Safeguard #4: Every source/target index is a valid integer in [0, len(nodes) - 1]
    n_nodes = len(nodes.x_values)
    for key, s_idx, t_idx in zip(src.x_values, src.y_values, tgt.y_values, strict=True):
        assert s_idx is not None and t_idx is not None
        assert s_idx.is_integer() and t_idx.is_integer()
        assert 0 <= int(s_idx) < n_nodes
        assert 0 <= int(t_idx) < n_nodes
        assert f"{nodes.x_values[int(s_idx)]} -> {nodes.x_values[int(t_idx)]}" == key


def test_sankey_all_transitions_pruned_small_cell_and_empty() -> None:
    """All-pruned transitions, small-cell cohorts (<10), and empty inputs validate cleanly."""
    # 15 patients with unique rare transitions (all transitions count=1 < min_support=10)
    rare_rows = tuple(
        item
        for pid in range(1, 16)
        for item in ((pid, 1, "Metformin"), (pid, 2, f"RareDrug_{pid}"))
    )
    res_pruned = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=rare_rows,
        )
    )[0]
    series = {s.series_name: s for s in res_pruned.plotting_arrays}
    assert series["sankey_nodes"].x_values == ("L1: Metformin",)
    assert series["sankey_links_source"].x_values == ()
    assert series["sankey_links_target"].x_values == ()
    assert series["sankey_links_value"].x_values == ()
    assert (
        "All transitions were below minimum support" in res_pruned.parametric_assumption_rationale
    )

    # Small cell total cohort (n=6 < 10) -> SMALL_CELL_BLOCKED
    small_rows = tuple((pid, 1, "Metformin") for pid in range(1, 7))
    res_small = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=small_rows,
        )
    )[0]
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_small.guardrails
    assert res_small.effect_size is None

    # Empty input
    res_empty = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=(),
        )
    )[0]
    assert res_empty.group_summaries[0].group_label == "empty_cohort"
    assert StatGuardrail.SMALL_CELL_BLOCKED in res_empty.guardrails


def test_sankey_no_spurious_low_power_and_small_top_pathway_suppressed() -> None:
    """MEDIUM-01: Large cohort with small L1 counts avoids LOW_POWER; rare top_cnt is suppressed."""
    # 45 patients: 15 distinct pathways of size 3 each -> N=45 (>=30, no LOW_POWER), top_cnt=3 (<10)
    rows = tuple((pid, 1, f"Drug_{(pid - 1) // 3}") for pid in range(1, 46))
    res = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=rows,
        )
    )[0]
    assert res.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)
    assert res.effect_size is None
    assert "Top pathway suppressed" in res.parametric_assumption_rationale
    assert "n=3" not in res.parametric_assumption_rationale
