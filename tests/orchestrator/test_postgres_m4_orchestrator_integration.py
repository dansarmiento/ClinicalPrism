"""Live PostgreSQL 18 + pinned SapBERT end-to-end tests for Milestone M4 (`-m postgres`)."""

from __future__ import annotations

import pytest

from engine.contracts import (
    CacheMode,
    PostgresReadOnlyRole,
    ResponseStatus,
)
from engine.orchestrator import (
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    SchemaTargetArm,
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


def test_live_tier4_multiturn_chain_locked_c4_undo_explain_and_topic_pivot(
    live_m3_resolver: ConceptResolver,
) -> None:
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch:
        # Turn 1: Initial NEW_ANALYSIS (T2DM -> 819 patients)
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="How many patients have T2DM?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t1.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t1.cohort_state is not None
        assert t1.cohort_state.state_version == 1
        assert t1.tabular_result is not None
        t1_count = int(t1.tabular_result.rows[0][0])
        assert t1_count == 819
        assert [c.concept_id for c in t1.concept_sets[0].concepts] == [201826]

        # Turn 2: REFINE_COHORT (add lisinopril -> intersection > 0 and < 819)
        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="Restrict to patients taking lisinopril",
                turn_index=1,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t2.routing.operation == ConversationalOperation.REFINE_COHORT
        assert t2.cohort_state is not None
        assert t2.cohort_state.state_version == 2
        assert t2.cohort_state.parent_version == 1
        assert len(t2.cohort_state.inclusion_criteria) == 2
        assert t2.tabular_result is not None
        t2_count = int(t2.tabular_result.rows[0][0])
        assert 0 < t2_count < t1_count

        # Turn 3: ADD_BREAKDOWN by gender (sum across gender strata equals t2_count)
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="Break down by gender",
                turn_index=2,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t3.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t3.routing.operation == ConversationalOperation.ADD_BREAKDOWN
        assert t3.cohort_state is not None
        assert t3.cohort_state.state_version == 3
        assert t3.cohort_state.parent_version == 2
        assert t3.tabular_result is not None
        gender_sum = sum(int(row[-1]) for row in t3.tabular_result.rows)
        assert gender_sum == t2_count

        # Turn 4: UNDO_STEP back to v2 -> emits v4 with parent_version=2
        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="Undo the last step",
                turn_index=3,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t4.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t4.routing.operation == ConversationalOperation.UNDO_STEP
        assert t4.cohort_state is not None
        assert t4.cohort_state.state_version == 4
        assert t4.cohort_state.parent_version == 2
        assert t4.tabular_result is not None
        assert int(t4.tabular_result.rows[0][0]) == t2_count

        # Turn 5: EXPLAIN_PRIOR -> zero SQL re-execution, returns prior provenance
        t5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="Explain the previous query",
                turn_index=4,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t5.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
        assert t5.tabular_result is None
        assert len(t5.sql_receipts) >= 1

        # Turn 6: Topic-pivot NEW_ANALYSIS (asthma -> 263 patients, prior criteria reset)
        t6 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-tier4-chain",
                user_query="How many patients have asthma?",
                turn_index=5,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t6.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t6.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t6.cohort_state is not None
        assert t6.cohort_state.state_version == 5
        assert t6.cohort_state.parent_version == 4
        assert [c.label for c in t6.cohort_state.inclusion_criteria] == ["asthma"]
        assert t6.tabular_result is not None
        assert int(t6.tabular_result.rows[0][0]) == 263


def test_live_m3_to_m4_procedure_depth3_exact_count_parity(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Prove M4 SQL COUNT(DISTINCT person_id) == M3 C4.matched_distinct_person_count."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch:
        res = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-proc-parity",
                user_query="How many patients had a surgical procedure?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert res.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert len(res.concept_sets) == 1
        c4_proc = res.concept_sets[0]
        assert c4_proc.concepts[0].concept_id == 4301351
        assert c4_proc.concepts[0].include_descendants is True
        assert "min_levels_of_separation <= 3" in res.sql_receipts[-1].sql_text
        assert res.tabular_result is not None
        sql_person_count = int(res.tabular_result.rows[0][0])
        assert sql_person_count == c4_proc.matched_distinct_person_count == 2380


def test_live_phase3_short_circuits_never_execute_sql(
    live_m3_resolver: ConceptResolver,
) -> None:
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch:
        for idx, (query, expected_status) in enumerate(
            [
                ("PE", ResponseStatus.AMBIGUOUS_CLARIFICATION),
                ("gestational diabetes", ResponseStatus.ZERO_COHORT),
                ("best pizza in Boston", ResponseStatus.ABSTAIN_OUT_OF_SCOPE),
            ]
        ):
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-sc-{idx}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )
            assert res.status == expected_status
            assert res.sql_receipts == ()
            assert res.tabular_result is None


def test_live_tier2_unit_locked_two_arm_extract_and_ablation1_parity(
    live_m3_resolver: ConceptResolver,
) -> None:
    cfg_arm_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg_arm_b,
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch_b:
        t2_extract = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-t2-compare",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t2_extract.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t2_extract.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
        assert t2_extract.routing.operation == ConversationalOperation.COMPARE_ARMS
        assert t2_extract.sql_receipts[-1].enforced_row_limit == 50_000
        assert t2_extract.tabular_result is not None
        assert t2_extract.tabular_result.row_count > 100
        records = t2_extract.tabular_result.to_records()
        arm_labels = {r["arm_label"] for r in records}
        unit_ids = {r["unit_concept_id"] for r in records}
        assert len(arm_labels) == 2
        assert unit_ids == {8554}

        # Ablation #1 Arm B (analytics_mart via clinicalprism_ro)
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-a1-arm-b",
                user_query="How many patients have T2DM?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert res_b.sql_receipts[-1].executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO
        assert res_b.tabular_result is not None
        count_b = int(res_b.tabular_result.rows[0][0])

    # Ablation #1 Arm A (omop_cdm via clinicalprism_ablation1_ro)
    cfg_arm_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM),
    )
    with ClinicalPrismOrchestrator(
        config=cfg_arm_a,
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-a1-arm-a",
                user_query="How many patients have T2DM?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert (
            res_a.sql_receipts[-1].executed_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
        )
        assert "omop_cdm.condition_occurrence" in res_a.sql_receipts[-1].sql_text
        assert res_a.tabular_result is not None
        count_a = int(res_a.tabular_result.rows[0][0])

    assert count_a == count_b == 819


def test_live_doc04_five_turn_walkthrough_visit_complement_undo_and_pivot(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Full DOC-04 5-turn conversational walkthrough live against PG18 + SapBERT."""
    with ClinicalPrismOrchestrator(
        config=OrchestratorConfig(),
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch:
        # Turn 1: Monthly emergency visits since 2021 (Visit-domain grounding)
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-doc04-walkthrough",
                user_query="Show monthly emergency visits since 2021",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t1.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t1.cohort_state is not None and t1.cohort_state.state_version == 1
        assert t1.tabular_result is not None and t1.tabular_result.row_count >= 60

        # Turn 2: Restrict that to patients with asthma
        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-doc04-walkthrough",
                user_query="Restrict that to patients with asthma",
                turn_index=1,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t2.routing.operation == ConversationalOperation.REFINE_COHORT
        assert t2.cohort_state is not None and t2.cohort_state.state_version == 2
        assert t2.cohort_state.parent_version == 1
        assert len(t2.cohort_state.inclusion_criteria) == 2

        # Turn 3: Compare patients on albuterol vs. those not on albuterol (0 overlap!)
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-doc04-walkthrough",
                user_query="Compare patients on albuterol vs. those not on albuterol",
                turn_index=2,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t3.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t3.routing.operation == ConversationalOperation.COMPARE_ARMS
        assert t3.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
        assert t3.cohort_state is not None and t3.cohort_state.state_version == 3
        assert t3.tabular_result is not None
        recs = t3.tabular_result.to_records()
        arm1_pids = {r["person_id"] for r in recs if r["arm_id"] == "arm-1"}
        arm2_pids = {r["person_id"] for r in recs if r["arm_id"] == "arm-2"}
        assert len(arm1_pids) > 0
        assert len(arm2_pids) > 0
        assert len(arm1_pids & arm2_pids) == 0

        # Turn 4: Undo the last step -> restores v2 as v4(parent=2)
        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-doc04-walkthrough",
                user_query="Undo the last step",
                turn_index=3,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t4.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t4.routing.operation == ConversationalOperation.UNDO_STEP
        assert t4.cohort_state is not None and t4.cohort_state.state_version == 4
        assert t4.cohort_state.parent_version == 2
        assert t4.cohort_state.comparison_arms == ()

        # Turn 5: Topic-pivot reset to myocardial infarction
        t5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-doc04-walkthrough",
                user_query="Show patients diagnosed with myocardial infarction",
                turn_index=4,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t5.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t5.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t5.cohort_state is not None and t5.cohort_state.state_version == 5
        assert [c.label for c in t5.cohort_state.inclusion_criteria] == ["myocardial infarction"]
        assert t5.tabular_result is not None and int(t5.tabular_result.rows[0][0]) > 0


def test_live_unseen_audit_clinical_probes_and_pivot_trap(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Live PG18 regression suite covering all unseen audit clinical queries and PIVOT-TRAP."""
    with ClinicalPrismOrchestrator(
        config=OrchestratorConfig(),
        concept_resolver=live_m3_resolver,
        local_files_only=True,
    ) as orch:
        # 1. Female patients over 65 with hypertension since 2020
        r1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u1",
                user_query="How many female patients over 65 have hypertension since 2020?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert r1.cohort_state is not None
        assert r1.cohort_state.base_population.demographics.min_age == 65
        assert r1.cohort_state.base_population.demographics.allowed_gender_concept_ids == (8532,)
        assert r1.tabular_result is not None and int(r1.tabular_result.rows[0][0]) > 0

        # 2. Average blood pressure for patients with diabetes (multi-entity + unit locked 8876)
        r2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u2",
                user_query="What is the average blood pressure for patients with diabetes?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert r2.cohort_state is not None and r2.cohort_state.active_unit_concept_id == 8876
        assert r2.tabular_result is not None and r2.tabular_result.row_count == 2

        # 3. Monthly prevalence of hypertension per 1,000 active patients since 2022 (era-overlap)
        r3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u3",
                user_query=(
                    "What is the monthly prevalence of hypertension per 1,000 active patients "
                    "since 2022?"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r3.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert "mart_clinical_eras" in r3.sql_receipts[-1].sql_text
        assert "era_domain = 'Condition'" in r3.sql_receipts[-1].sql_text
        assert r3.tabular_result is not None and r3.tabular_result.row_count >= 50

        # 4. New-onset incidence of hypertension per 1,000 person-years
        r4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u4",
                user_query=(
                    "What is the new-onset incidence of hypertension per 1,000 person-years?"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r4.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert "is_within_observation_period = TRUE" in r4.sql_receipts[-1].sql_text
        assert r4.tabular_result is not None and int(r4.tabular_result.rows[0][0]) > 0

        # 5. Median drug persistence duration for lisinopril
        r5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u5",
                user_query="What is the median drug persistence duration for lisinopril?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r5.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert "era_domain = 'Drug'" in r5.sql_receipts[-1].sql_text
        assert r5.tabular_result is not None and int(r5.tabular_result.rows[0][0]) > 0

        # 6. Compare HbA1c levels between diabetic patients on metformin versus insulin
        r6 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-u6",
                user_query=(
                    "Compare HbA1c levels between diabetic patients on metformin versus insulin"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert r6.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert r6.cohort_state is not None
        assert any("diabetes" in c.label.casefold() for c in r6.cohort_state.inclusion_criteria)
        assert r6.tabular_result is not None
        recs = r6.tabular_result.to_records()
        arm1_pids = {r["person_id"] for r in recs if r["arm_id"] == "arm-1"}
        arm2_pids = {r["person_id"] for r in recs if r["arm_id"] == "arm-2"}
        assert len(arm1_pids) > 0
        assert len(arm2_pids) > 0
        assert len(arm1_pids & arm2_pids) == 0

        # 7. PIVOT-TRAP: T2DM -> "How many female patients have asthma since 2022?" resets!
        p1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-pivot-trap",
                user_query="How many patients have Type 2 Diabetes?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert p1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        p2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-audit-pivot-trap",
                user_query="How many female patients have asthma since 2022?",
                turn_index=1,
                cache_mode=CacheMode.COLD,
            )
        )
        assert p2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert p2.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert p2.cohort_state is not None and p2.cohort_state.state_version == 2
        assert [c.label for c in p2.cohort_state.inclusion_criteria] == ["asthma"]
        assert p2.tabular_result is not None and int(p2.tabular_result.rows[0][0]) > 0
