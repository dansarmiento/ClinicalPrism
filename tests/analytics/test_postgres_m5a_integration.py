"""Live PostgreSQL 18 + pinned SapBERT end-to-end tests for Milestone M5A (`-m postgres`)."""

from __future__ import annotations

import pytest

from engine.contracts import (
    CacheMode,
    PostgresReadOnlyRole,
    ResponseStatus,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)
from engine.orchestrator import (
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    PlanMode,
    SchemaTargetArm,
    StatisticalComputeArm,
    load_calibrated_explain_config,
)
from engine.terminology import (
    SAPBERT_MODEL_ID,
    SAPBERT_MODEL_REVISION,
    ConceptResolver,
    PhraseCache,
    PostgresTerminologyRepository,
    SapBERTEmbedder,
    TerminologyConfig,
    load_environment_manifest,
)

pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def live_m3_resolver() -> ConceptResolver:
    cfg = TerminologyConfig(cache_path=None)
    embedder = SapBERTEmbedder(
        model_id=SAPBERT_MODEL_ID,
        model_revision=SAPBERT_MODEL_REVISION,
        local_files_only=True,
    )
    resolver = ConceptResolver(
        manifest=load_environment_manifest(),
        repository=PostgresTerminologyRepository(cfg),
        embedder=embedder,
        cache=PhraseCache(None),
        config=cfg,
        local_files_only=True,
    )
    yield resolver
    resolver.close()


def _assert_common_arm_b_invariants(res, expected_mode: PlanMode) -> None:
    assert res.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert res.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
    assert res.query_plan is not None
    assert res.query_plan.plan_mode == expected_mode
    assert res.sql_receipts
    receipt = res.sql_receipts[-1]
    assert receipt.execution_succeeded is True
    assert receipt.ast_passed is True
    assert receipt.executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert receipt.explain_plan is not None
    assert "stage5b_statistical_compute" in [s.stage_name for s in res.stage_waterfall]
    assert len(res.statistical_results) >= 1
    for stat in res.statistical_results:
        assert stat.query_hash == receipt.query_hash
        assert StatGuardrail.OBSERVATIONAL_NON_CAUSAL in stat.guardrails
        roundtripped = StatisticalComputeResult.model_validate_json(stat.model_dump_json())
        assert roundtripped == stat


def _assert_common_arm_a_invariants(res, expected_mode: PlanMode) -> None:
    assert res.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
    assert res.query_plan is not None
    assert res.query_plan.plan_mode == expected_mode
    assert res.sql_receipts
    receipt = res.sql_receipts[-1]
    assert receipt.execution_succeeded is True
    assert receipt.ast_passed is True
    assert receipt.executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert res.statistical_results == ()
    assert "stage5b_statistical_compute" not in [s.stage_name for s in res.stage_waterfall]


def test_live_m5a_family1_group_comparison_arm_b_vs_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Family 1 live PG18: unit-locked HbA1c metformin vs lisinopril (Arm B vs Arm A)."""
    query = "Compare HbA1c between patients taking metformin vs lisinopril"
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f1-b",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_b, PlanMode.COMPARE_ARMS_EXTRACT)
    stat = res_b.statistical_results[0]
    assert stat.test_family in (StatTestFamily.WELCH_T_TEST, StatTestFamily.MANN_WHITNEY_U)
    assert len(stat.group_summaries) == 2
    assert all(g.n >= 30 for g in stat.group_summaries)
    assert stat.raw_p_value is not None
    assert stat.effect_size is not None and stat.ci_95 is not None
    assert stat.ci_95.lower <= stat.effect_size.value <= stat.ci_95.upper

    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f1-a",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_a_invariants(res_a, PlanMode.COMPARE_ARMS_EXTRACT)
    assert res_a.tabular_result is not None
    assert res_a.tabular_result.row_count == 2


def test_live_m5a_family2_categorical_association_arm_b_vs_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Family 2 live PG18: mortality odds ratio metformin vs lisinopril (Arm B vs Arm A)."""
    query = "Compare mortality odds ratio between patients taking metformin vs lisinopril"
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f2-b",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_b, PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT)
    stat = res_b.statistical_results[0]
    assert stat.test_family in (StatTestFamily.CHI_SQUARE, StatTestFamily.FISHER_EXACT)
    assert len(stat.group_summaries) == 2
    assert stat.raw_p_value is not None
    assert stat.effect_size is not None and stat.effect_size.metric_name == "odds_ratio"
    assert stat.ci_95 is not None and stat.ci_95.lower <= stat.effect_size.value <= stat.ci_95.upper
    assert any(s.series_name == "risk_metrics" for s in stat.plotting_arrays)

    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f2-a",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_a_invariants(res_a, PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT)


def test_live_m5a_family3_survival_analysis_arm_b_vs_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Family 3 live PG18: non-negative disjoint KM survival metformin vs lisinopril."""
    query = "Compare Kaplan-Meier survival between patients taking metformin vs lisinopril"
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f3-b",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_b, PlanMode.SURVIVAL_EXTRACT)
    assert res_b.tabular_result is not None
    records = res_b.tabular_result.to_records()
    # Non-negative follow-up durations & zero person overlap across arms
    assert all(int(r["duration_days"]) >= 0 for r in records)
    groups = sorted({str(r["group_id"]) for r in records})
    assert len(groups) == 2
    pids_0 = {r["person_id"] for r in records if r["group_id"] == groups[0]}
    pids_1 = {r["person_id"] for r in records if r["group_id"] == groups[1]}
    assert len(pids_0 & pids_1) == 0

    stat = res_b.statistical_results[0]
    assert stat.test_family == StatTestFamily.KAPLAN_MEIER_LOG_RANK
    assert stat.raw_p_value is not None
    assert stat.effect_size is not None and stat.effect_size.metric_name == "hazard_ratio"
    assert (
        stat.ci_95 is not None
        and 0.0 < stat.ci_95.lower <= stat.effect_size.value <= stat.ci_95.upper
    )
    assert any(s.series_name == "km_median_survival" for s in stat.plotting_arrays)

    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f3-a",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_a_invariants(res_a, PlanMode.SURVIVAL_EXTRACT)


def test_live_m5a_family4_time_series_trend_anomaly_arm_b_vs_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Family 4 live PG18: Mann-Kendall + MAD anomaly on monthly diabetes prevalence since 2020."""
    query = (
        "Run Mann-Kendall trend and MAD anomaly detection on monthly diabetes mellitus "
        "prevalence since 2020"
    )
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f4-b",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_b, PlanMode.TEMPORAL_TREND)
    assert len(res_b.statistical_results) == 2
    mk, mad = res_b.statistical_results
    assert mk.test_family == StatTestFamily.MANN_KENDALL
    assert mad.test_family == StatTestFamily.MAD_ANOMALY
    assert mk.group_summaries[0].n >= 12
    assert mk.raw_p_value is not None
    assert mk.effect_size is not None and mk.effect_size.metric_name == "sens_slope_per_period"
    assert mad.raw_p_value is None
    assert mad.effect_size is not None and mad.effect_size.metric_name == "anomaly_count"
    # HIGH-02: Strictly-prior MAD with global scale floor eliminates rounding-jitter false positives
    assert mad.effect_size.value <= 3.0
    z_series = next(s for s in mad.plotting_arrays if s.series_name == "robust_z_score")
    assert z_series.y_values[:3] == (None, None, None)

    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f4-a",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_a_invariants(res_a, PlanMode.TEMPORAL_TREND)


def test_live_m5a_family5_treatment_pathways_arm_b_vs_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Family 5 live PG18: mart_clinical_eras Sankey pathways for diabetes mellitus."""
    query = "Show longitudinal treatment pathways for diabetes mellitus"
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f5-b",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_b, PlanMode.TREATMENT_PATHWAY_EXTRACT)
    assert "analytics_mart.mart_clinical_eras" in res_b.sql_receipts[-1].sql_text
    assert "era_domain = 'Drug'" in res_b.sql_receipts[-1].sql_text
    # HIGH-01: Post-diagnosis anchoring via cohort_index_dates
    assert "cohort_index_dates" in res_b.sql_receipts[-1].sql_text
    assert "mce.era_start_date >= cid.first_index_date" in res_b.sql_receipts[-1].sql_text

    stat = res_b.statistical_results[0]
    assert stat.test_family == StatTestFamily.SANKEY_PATHWAY
    assert stat.raw_p_value is None
    # MEDIUM-01: Cohort-level summary only; zero spurious LOW_POWER on large diabetic cohort
    assert len(stat.group_summaries) == 1
    assert stat.group_summaries[0].group_label == "total_pathway_cohort"
    assert stat.group_summaries[0].n >= 500
    assert stat.guardrails == (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)
    series = {s.series_name: s for s in stat.plotting_arrays}
    assert {
        "sankey_nodes",
        "sankey_links_source",
        "sankey_links_target",
        "sankey_links_value",
    }.issubset(series)
    n_nodes = len(series["sankey_nodes"].x_values)
    assert n_nodes > 0
    for s_idx, t_idx in zip(
        series["sankey_links_source"].y_values,
        series["sankey_links_target"].y_values,
        strict=True,
    ):
        assert s_idx is not None and t_idx is not None
        assert 0 <= int(s_idx) < n_nodes
        assert 0 <= int(t_idx) < n_nodes

    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-f5-a",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_a_invariants(res_a, PlanMode.TREATMENT_PATHWAY_EXTRACT)


def test_live_m5a_remediation_three_arm_group_comparison_and_bh_fdr(
    live_m3_resolver: ConceptResolver,
) -> None:
    """LOW-01 & HIGH-03/04: Live 3-arm HbA1c comparison with omnibus + 3 BH-FDR pairwise C7s."""
    query = "Compare HbA1c across patients taking metformin, lisinopril, and simvastatin"
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-3arm-hba1c",
                user_query=query,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res, PlanMode.COMPARE_ARMS_EXTRACT)
    assert len(res.statistical_results) == 4  # 1 omnibus + 3 pairwise
    omnibus = res.statistical_results[0]
    assert omnibus.test_family in (StatTestFamily.ANOVA, StatTestFamily.KRUSKAL_WALLIS)
    assert [g.group_label for g in omnibus.group_summaries] == [
        "metformin",
        "lisinopril",
        "simvastatin",
    ]
    assert omnibus.effect_size is not None and omnibus.ci_95 is not None
    assert omnibus.ci_95.lower <= omnibus.effect_size.value <= omnibus.ci_95.upper
    for pw in res.statistical_results[1:]:
        assert pw.raw_p_value is not None and pw.fdr_adjusted_p_value is not None
        assert pw.fdr_adjusted_p_value >= pw.raw_p_value - 1e-12


def test_live_m5a_remediation_three_arm_imbalanced_and_complement_survival(
    live_m3_resolver: ConceptResolver,
) -> None:
    """CRITICAL-02, HIGH-01, LOW-01: Imbalanced 3-arm MH HR + diabetic complement-arm survival."""
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())

    # 1. 3-arm imbalanced survival: metformin vs lisinopril vs furosemide
    q_3arm = (
        "Compare Kaplan-Meier survival across patients taking metformin, lisinopril, and furosemide"
    )
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-3arm-surv",
                user_query=q_3arm,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_3, PlanMode.SURVIVAL_EXTRACT)
    assert res_3.tabular_result is not None
    recs = res_3.tabular_result.to_records()
    assert all(int(r["duration_days"]) >= 0 for r in recs)
    # Initial-treatment assignment guarantees zero person overlap across all 3 arms
    pids_seen: set[int] = set()
    for r in recs:
        pid = int(r["person_id"])
        assert pid not in pids_seen
        pids_seen.add(pid)
    assert len(res_3.statistical_results) == 4  # 1 omnibus + 3 pairwise
    assert [g.group_label for g in res_3.statistical_results[0].group_summaries] == [
        "metformin",
        "lisinopril",
        "furosemide",
    ]
    for pw in res_3.statistical_results[1:]:
        assert pw.test_family == StatTestFamily.KAPLAN_MEIER_LOG_RANK
        assert pw.effect_size is not None and pw.ci_95 is not None
        # Exact Mantel-Haenszel HR stays bounded & realistic (no 485M Peto blowup!)
        assert 1e-4 < pw.effect_size.value < 1000.0
        assert 0.0 < pw.ci_95.lower <= pw.effect_size.value <= pw.ci_95.upper < 2000.0
        assert pw.fdr_adjusted_p_value is not None

    # 2. Complement-arm diabetic survival anchored to diabetes diagnosis date
    q_comp = (
        "Compare Kaplan-Meier survival between diabetic patients taking metformin "
        "vs those not on metformin"
    )
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_c = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-comp-surv",
                user_query=q_comp,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_c, PlanMode.SURVIVAL_EXTRACT)
    assert "cohort_index_dates" in res_c.sql_receipts[-1].sql_text
    assert res_c.tabular_result is not None
    c_recs = res_c.tabular_result.to_records()
    assert all(int(r["duration_days"]) >= 0 for r in c_recs)
    assert len({int(r["person_id"]) for r in c_recs}) == len(c_recs)
    stat_c = res_c.statistical_results[0]
    assert [g.group_label for g in stat_c.group_summaries] == ["metformin", "Not on metformin"]
    assert stat_c.effect_size is not None and 0.1 < stat_c.effect_size.value < 20.0


def test_live_m5a_remediation_small_cell_zero_arm_and_categorical_association(
    live_m3_resolver: ConceptResolver,
) -> None:
    """CRITICAL-03, HIGH-03, LOW-01: Live 1<=n<10 small-cell, n=0 arm dropout, and X-and-Y assoc."""
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())

    # 1. Live n == 0 arm dropout under "patients under 30"
    q_zero = "Compare HbA1c between patients under 30 taking metformin vs furosemide"
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_z = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-u30-zero",
                user_query=q_zero,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_z, PlanMode.COMPARE_ARMS_EXTRACT)
    stat_z = res_z.statistical_results[0]
    assert [g.group_label for g in stat_z.group_summaries] == ["metformin", "furosemide"]
    assert stat_z.group_summaries[0].n == 0
    assert StatGuardrail.SMALL_CELL_BLOCKED in stat_z.guardrails
    assert stat_z.raw_p_value is None and stat_z.fdr_adjusted_p_value is None
    assert stat_z.effect_size is None and stat_z.ci_95 is None

    # 2. Live 1 <= n < 10 small-cell under "patients under 36"
    q_small = "Compare HbA1c between patients under 36 taking metformin vs furosemide"
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_s = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-u36-small",
                user_query=q_small,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_s, PlanMode.COMPARE_ARMS_EXTRACT)
    stat_s = res_s.statistical_results[0]
    assert 1 <= stat_s.group_summaries[0].n < 10
    assert StatGuardrail.SMALL_CELL_BLOCKED in stat_s.guardrails
    assert stat_s.raw_p_value is None and stat_s.fdr_adjusted_p_value is None

    # 3. Live categorical "Test association between metformin and hypertension"
    q_assoc = "Test association between metformin and hypertension"
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_assoc = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5a-assoc-cat",
                user_query=q_assoc,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_assoc, PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT)
    stat_a = res_assoc.statistical_results[0]
    assert [g.group_label for g in stat_a.group_summaries] == ["metformin", "Not on metformin"]
    assert stat_a.raw_p_value is not None
    assert stat_a.effect_size is not None and stat_a.effect_size.metric_name == "odds_ratio"


def test_live_m5a_remediation_ablation1_arm_a_omop_cdm_exact_parity(
    live_m3_resolver: ConceptResolver,
) -> None:
    """CRITICAL-01 & LOW-01: ARM_A_RAW_OMOP_CDM clears EXPLAIN and matches ARM_B_ANALYTICS_MART."""
    cfg_mart = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_cdm = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM),
    )

    parity_cases = (
        (
            "pathways",
            "Show longitudinal treatment pathways for diabetes mellitus",
            PlanMode.TREATMENT_PATHWAY_EXTRACT,
        ),
        (
            "readmit",
            "Compare 30-day readmission odds ratio between patients taking metformin vs lisinopril",
            PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT,
        ),
        (
            "hba1c",
            "Compare HbA1c between patients taking metformin vs lisinopril",
            PlanMode.COMPARE_ARMS_EXTRACT,
        ),
    )

    for tag, query, expected_mode in parity_cases:
        with ClinicalPrismOrchestrator(
            config=cfg_mart, concept_resolver=live_m3_resolver, local_files_only=True
        ) as orch_m:
            res_m = orch_m.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-parity-m-{tag}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )
        with ClinicalPrismOrchestrator(
            config=cfg_cdm, concept_resolver=live_m3_resolver, local_files_only=True
        ) as orch_c:
            res_c = orch_c.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-parity-c-{tag}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )

        assert res_m.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert res_c.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert res_c.query_plan is not None and res_c.query_plan.plan_mode == expected_mode
        rec_c = res_c.sql_receipts[-1]
        assert rec_c.execution_succeeded is True
        assert rec_c.executed_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
        assert rec_c.explain_plan is not None
        assert res_m.tabular_result is not None and res_c.tabular_result is not None
        # Exact row-count & statistical parity between analytics_mart and raw omop_cdm
        assert res_c.tabular_result.row_count == res_m.tabular_result.row_count
        stat_m = res_m.statistical_results[0]
        stat_c = res_c.statistical_results[0]
        assert stat_c.test_family == stat_m.test_family
        assert stat_c.group_summaries == stat_m.group_summaries
        if stat_m.raw_p_value is not None:
            assert stat_c.raw_p_value == pytest.approx(stat_m.raw_p_value, rel=1e-9, abs=1e-12)
        if stat_m.effect_size is not None:
            assert stat_c.effect_size is not None
            assert stat_c.effect_size.value == pytest.approx(
                stat_m.effect_size.value, rel=1e-9, abs=1e-12
            )
        if tag == "readmit":
            assert "omop_cdm.visit_occurrence" in rec_c.sql_text
            assert "omop_cdm.death" not in rec_c.sql_text
        elif tag == "hba1c":
            assert "latest_meas" in rec_c.sql_text
            assert "omop_cdm.measurement" in rec_c.sql_text
        elif tag == "pathways":
            assert "omop_cdm.drug_era" in rec_c.sql_text


def test_live_m5a_remediation_high_b_and_medium_b_omop_age_band_and_symmetric_assoc(
    live_m3_resolver: ConceptResolver,
) -> None:
    """HIGH-B & MEDIUM-B: Bit-for-bit OMOP age/age_band parity & symmetric asthma-pneumonia."""
    cfg_mart = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_cdm = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM),
    )

    # 1. Exact 6-bin age_band parity on KM survival, 6x2 readmission chi-square, and over-65 HbA1c
    age_parity_cases = (
        (
            "surv_age_band",
            "Show Kaplan-Meier survival by age band for patients with diabetes mellitus",
            PlanMode.SURVIVAL_EXTRACT,
        ),
        (
            "readmit_age_band",
            "Chi-square test of 30-day readmission by age band",
            PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT,
        ),
        (
            "hba1c_over_65",
            "Compare HbA1c between patients over 65 taking metformin vs lisinopril",
            PlanMode.COMPARE_ARMS_EXTRACT,
        ),
    )

    for tag, query, expected_mode in age_parity_cases:
        with ClinicalPrismOrchestrator(
            config=cfg_mart, concept_resolver=live_m3_resolver, local_files_only=True
        ) as orch_m:
            res_m = orch_m.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-hb-m-{tag}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )
        with ClinicalPrismOrchestrator(
            config=cfg_cdm, concept_resolver=live_m3_resolver, local_files_only=True
        ) as orch_c:
            res_c = orch_c.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-hb-c-{tag}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )

        assert res_m.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert res_c.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert res_c.query_plan is not None and res_c.query_plan.plan_mode == expected_mode
        rec_c = res_c.sql_receipts[-1]
        assert rec_c.execution_succeeded is True
        assert rec_c.executed_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
        assert res_m.tabular_result is not None and res_c.tabular_result is not None
        assert res_c.tabular_result.row_count == res_m.tabular_result.row_count
        stat_m = res_m.statistical_results[0]
        stat_c = res_c.statistical_results[0]
        assert stat_c.test_family == stat_m.test_family
        assert stat_c.group_summaries == stat_m.group_summaries
        if stat_m.raw_p_value is not None:
            assert stat_c.raw_p_value == pytest.approx(stat_m.raw_p_value, rel=1e-9, abs=1e-12)
        if stat_m.effect_size is not None:
            assert stat_c.effect_size is not None
            assert stat_c.effect_size.value == pytest.approx(
                stat_m.effect_size.value, rel=1e-9, abs=1e-12
            )
        if tag == "readmit_age_band":
            assert len(stat_m.group_summaries) == 6
            assert {g.group_label for g in stat_m.group_summaries} == {
                "0-17",
                "18-34",
                "35-49",
                "50-64",
                "65-74",
                "75+",
            }
            assert stat_m.effect_size is not None
            assert stat_m.effect_size.metric_name == "cramers_v"
        elif tag == "surv_age_band":
            assert {g.group_label for g in stat_m.group_summaries}.issubset(
                {"0-17", "18-34", "35-49", "50-64", "65-74", "75+"}
            )
            assert len(stat_m.group_summaries) >= 4
        elif tag == "hba1c_over_65":
            assert "COALESCE(d_age.death_date, DATE '2026-12-01')" in rec_c.sql_text

    # 2. MEDIUM-B: Symmetric cross-sectional lookback + "Without asthma" complement label
    q_assoc = "Evaluate association between asthma and pneumonia"
    with ClinicalPrismOrchestrator(
        config=cfg_mart, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res_a = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-mb-asthma-pna",
                user_query=q_assoc,
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    _assert_common_arm_b_invariants(res_a, PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT)
    assert res_a.query_plan is not None
    assert "lookback=cross_sectional_symmetric" in res_a.query_plan.plan_notes
    assert "arm_index_date" not in res_a.sql_receipts[-1].sql_text
    stat_a = res_a.statistical_results[0]
    assert [g.group_label for g in stat_a.group_summaries] == ["asthma", "Without asthma"]
    assert stat_a.raw_p_value is not None
    assert stat_a.effect_size is not None and stat_a.effect_size.metric_name == "odds_ratio"
