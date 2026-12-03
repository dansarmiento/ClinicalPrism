"""Hermetic offline unit tests for Stages 1-4, Stage 6, and Control Plane (Milestone M4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.contracts import (
    CacheMode,
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    SQLFailureBucket,
    TemporalGranularity,
)
from engine.orchestrator import (
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    IntentTierRouter,
    LLMSQLResponse,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    PlanMode,
    SchemaExemplarLinker,
    SchemaTargetArm,
    ScriptedOrchestratorLLMClient,
    SQLGenerationMode,
    SQLiteSessionStore,
    TabularResultSet,
    build_query_plan,
    compile_deterministic_sql,
    load_semantic_catalog,
    validate_sql_ast,
)


def _c4(
    cid: str,
    span: str,
    *,
    band: ConfidenceBand = ConfidenceBand.HIGH,
    domain: OMOPDomain = OMOPDomain.CONDITION,
    concept_ids: tuple[int, ...] = (201826,),
    include_descendants: bool = True,
    matched_persons: int = 819,
    dominant_unit: int | None = None,
    unit_homogeneity: bool = True,
    excluded_ids: tuple[int, ...] = (),
) -> ConceptSetContract:
    concepts = ()
    if band != ConfidenceBand.ABSTAIN:
        concepts = tuple(
            GroundedConceptItem(
                concept_id=c,
                vocabulary_id="SNOMED"
                if domain in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE)
                else ("RxNorm" if domain == OMOPDomain.DRUG else "LOINC"),
                domain_id=domain,
                standard_concept="S",
                concept_name=f"{span} #{c}",
                include_descendants=include_descendants,
                include_mapped=False,
                is_excluded=False,
            )
            for c in concept_ids
        )
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=band,
        concepts=concepts,
        resolved_descendant_count=25
        if include_descendants and band != ConfidenceBand.ABSTAIN
        else 0,
        matched_distinct_person_count=0 if band == ConfidenceBand.ZERO_COHORT else matched_persons,
        dominant_unit_concept_id=dominant_unit,
        unit_homogeneity_flag=unit_homogeneity,
        excluded_concept_ids=excluded_ids,
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=concept_ids[0] if concept_ids else 1,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.03,
                matched_synonym=span,
            ),
        )
        if band != ConfidenceBand.ABSTAIN
        else (),
    )


@dataclass(frozen=True)
class _FakeResolutionResult:
    contract: ConceptSetContract


@dataclass
class FakeConceptResolver:
    contracts_by_phrase: dict[str, ConceptSetContract]
    calls: list[str] = field(default_factory=list)

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
    ) -> _FakeResolutionResult:
        del context_text, cache_mode
        self.calls.append(phrase)
        key = phrase.strip().casefold()
        if key in self.contracts_by_phrase:
            return _FakeResolutionResult(contract=self.contracts_by_phrase[key])
        return _FakeResolutionResult(
            contract=_c4(
                f"cs-auto-{len(self.calls)}",
                phrase,
                band=ConfidenceBand.ABSTAIN,
                concept_ids=(),
                matched_persons=0,
            )
        )


@dataclass
class FakeExecutionBackend:
    results_queue: list[TabularResultSet] = field(default_factory=list)
    explain_calls: int = 0
    execute_calls: int = 0
    executed_sqls: list[str] = field(default_factory=list)

    def verify_session_perimeter(self) -> dict[str, str]:
        return {
            "current_user": PostgresReadOnlyRole.CLINICALPRISM_RO.value,
            "default_transaction_read_only": "on",
            "statement_timeout": "15s",
            "lock_timeout": "5s",
            "work_mem": "32MB",
        }

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        del sql_text
        self.explain_calls += 1
        return {
            "Plan": {
                "Node Type": "Limit",
                "Total Cost": 2400.0,
                "Plan Rows": 10,
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "mart_conditions",
                        "Plan Rows": 10,
                        "Total Cost": 2400.0,
                    }
                ],
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del row_limit
        self.execute_calls += 1
        self.executed_sqls.append(sql_text)
        if len(self.results_queue) > 1:
            return self.results_queue.pop(0)
        if self.results_queue:
            return self.results_queue[0]
        return TabularResultSet(
            column_names=("patient_count", "cohort_pct"),
            rows=((819, 6.94),),
            row_count=1,
            enforced_row_limit=5_000,
        )


# ---------------------------------------------------------------------------
# Stage 1: Intent, Analytical Tier & Topic-Pivot Router
# ---------------------------------------------------------------------------


def test_stage1_router_operations_tiers_and_topic_pivot() -> None:
    router = IntentTierRouter()
    c4_dm = _c4("cs-t2dm", "T2DM", concept_ids=(201826,))
    locked = {"cs-t2dm": c4_dm}

    d1 = router.route("How many patients have T2DM?")
    assert d1.routing.operation == ConversationalOperation.NEW_ANALYSIS
    assert d1.routing.analytical_tier == AnalyticalTier.TIER_1_DESCRIPTIVE
    assert d1.inclusion_phrases == ("T2DM",)

    # Create a mock prior state to test multi-turn operations
    resolver = FakeConceptResolver({"t2dm": c4_dm})
    backend = FakeExecutionBackend()
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        r1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-router",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        prior_state = r1.cohort_state
        assert prior_state is not None

        d_ref = router.route(
            "Restrict to female patients age >= 50 taking lisinopril",
            prior_state=prior_state,
            locked_concept_sets=locked,
        )
        assert d_ref.routing.operation == ConversationalOperation.REFINE_COHORT
        assert d_ref.min_age == 50
        assert d_ref.allowed_gender_concept_ids == (8532,)
        assert d_ref.inclusion_phrases == ("lisinopril",)

        d_bd = router.route(
            "Break down by gender and month",
            prior_state=prior_state,
            locked_concept_sets=locked,
        )
        assert d_bd.routing.operation == ConversationalOperation.ADD_BREAKDOWN
        assert d_bd.is_pure_modifier_turn is True
        assert d_bd.routing.requested_granularity == TemporalGranularity.MONTH
        assert "gender" in d_bd.routing.breakdown_dimensions

        d_cmp = router.route(
            "Compare HbA1c between patients taking metformin vs lisinopril",
            prior_state=prior_state,
            locked_concept_sets=locked,
        )
        assert d_cmp.routing.operation == ConversationalOperation.COMPARE_ARMS
        assert d_cmp.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
        assert d_cmp.outcome_phrase == "HbA1c"
        assert d_cmp.arm_phrases == ("metformin", "lisinopril")

        d_undo = router.route("Undo and go back to version 1", prior_state=prior_state)
        assert d_undo.routing.operation == ConversationalOperation.UNDO_STEP
        assert d_undo.routing.requested_undo_version == 1

        d_exp = router.route("Explain the previous SQL query", prior_state=prior_state)
        assert d_exp.routing.operation == ConversationalOperation.EXPLAIN_PRIOR

        d_pivot = router.route(
            "How many patients have asthma?",
            prior_state=prior_state,
            locked_concept_sets=locked,
        )
        assert d_pivot.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert d_pivot.topic_pivot_detected is True


# ---------------------------------------------------------------------------
# Stage 2: C5 DAG, Locked C4 Retention, Short-Circuits & SQLite Store
# ---------------------------------------------------------------------------


def test_stage2_multiturn_c5_dag_locked_c4_retention_undo_and_explain(
    tmp_path: Path,
) -> None:
    c4_dm = _c4("cs-t2dm", "T2DM", concept_ids=(201826,), matched_persons=819)
    c4_lis = _c4(
        "cs-lis",
        "lisinopril",
        domain=OMOPDomain.DRUG,
        concept_ids=(1308216,),
        matched_persons=3095,
    )
    c4_asthma = _c4("cs-asthma", "asthma", concept_ids=(317009,), matched_persons=263)

    resolver = FakeConceptResolver({"t2dm": c4_dm, "lisinopril": c4_lis, "asthma": c4_asthma})
    backend = FakeExecutionBackend(
        results_queue=[
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((819, 6.94),),
                row_count=1,
                enforced_row_limit=5_000,
            ),
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((412, 3.49),),
                row_count=1,
                enforced_row_limit=5_000,
            ),
            TabularResultSet(
                column_names=("gender_concept_id", "gender_name", "patient_count"),
                rows=((8507, "MALE", 200), (8532, "FEMALE", 212)),
                row_count=2,
                enforced_row_limit=5_000,
            ),
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((412, 3.49),),
                row_count=1,
                enforced_row_limit=5_000,
            ),
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((263, 2.23),),
                row_count=1,
                enforced_row_limit=5_000,
            ),
        ]
    )

    sqlite_path = tmp_path / "m4_sessions.sqlite3"
    store = SQLiteSessionStore(sqlite_path)
    with ClinicalPrismOrchestrator(
        concept_resolver=resolver,
        backend=backend,
        session_store=store,
    ) as orch:
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert t1.cohort_state is not None
        assert t1.cohort_state.state_version == 1
        assert t1.cohort_state.parent_version is None
        assert len(resolver.calls) == 1

        # Turn 2: refine with lisinopril (T2DM stays locked; only lisinopril resolved)
        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="Restrict to patients taking lisinopril",
                turn_index=1,
            )
        )
        assert t2.cohort_state is not None
        assert t2.cohort_state.state_version == 2
        assert t2.cohort_state.parent_version == 1
        assert len(t2.cohort_state.inclusion_criteria) == 2
        assert len(resolver.calls) == 2

        # Turn 3: breakdown by gender (ZERO new Phase 3 calls; also re-verify locked reuse)
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="Break down by gender",
                turn_index=2,
            )
        )
        assert t3.cohort_state is not None
        assert t3.cohort_state.state_version == 3
        assert t3.cohort_state.parent_version == 2
        assert len(resolver.calls) == 2

        # Turn 4: UNDO_STEP back to v2 -> emits v4 with parent_version=2
        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="Undo the last step",
                turn_index=3,
            )
        )
        assert t4.cohort_state is not None
        assert t4.cohort_state.state_version == 4
        assert t4.cohort_state.parent_version == 2
        assert "Rolled back from v3 to v2" in t4.cohort_state.turn_diff_summary

        # Turn 5: EXPLAIN_PRIOR -> zero SQL executions!
        execs_before_explain = backend.execute_calls
        t5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="Explain the previous query",
                turn_index=4,
            )
        )
        assert backend.execute_calls == execs_before_explain
        assert t5.tabular_result is None
        assert len(t5.sql_receipts) >= 1

        # Turn 6: Topic-pivot NEW_ANALYSIS -> v5(parent=4) resets T2DM/lisinopril
        t6 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-1",
                user_query="How many patients have asthma?",
                turn_index=5,
            )
        )
        assert t6.cohort_state is not None
        assert t6.cohort_state.state_version == 5
        assert t6.cohort_state.parent_version == 4
        assert [c.label for c in t6.cohort_state.inclusion_criteria] == ["asthma"]
        assert "Topic-pivot reset" in t6.cohort_state.turn_diff_summary

    # Verify lazy SQLite persistence round-trip
    reopened = SQLiteSessionStore(sqlite_path)
    try:
        versions = reopened.list_versions("sess-1")
        assert [v.state_version for v in versions] == [1, 2, 3, 4, 5]
        locked_after = reopened.get_locked_concept_sets("sess-1")
        assert set(locked_after) == {"cs-t2dm", "cs-lis", "cs-asthma"}
    finally:
        reopened.close()


def test_stage2_hard_short_circuits_never_execute_sql_or_corrupt_c5() -> None:
    c4_dm = _c4("cs-t2dm", "T2DM", concept_ids=(201826,))
    c4_ambig = _c4(
        "cs-pe",
        "PE",
        band=ConfidenceBand.AMBIGUOUS,
        concept_ids=(440417, 439393),
        include_descendants=False,
        matched_persons=69,
    )
    c4_zero = _c4(
        "cs-gdm",
        "gestational diabetes",
        band=ConfidenceBand.ZERO_COHORT,
        concept_ids=(4024659,),
        matched_persons=0,
    )
    c4_abstain = _c4(
        "cs-pizza",
        "best pizza in Boston",
        band=ConfidenceBand.ABSTAIN,
        concept_ids=(),
        matched_persons=0,
    )

    resolver = FakeConceptResolver(
        {
            "t2dm": c4_dm,
            "pe": c4_ambig,
            "gestational diabetes": c4_zero,
            "best pizza in boston": c4_abstain,
        }
    )
    backend = FakeExecutionBackend()
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        baseline = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-sc",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert baseline.cohort_state is not None
        assert backend.execute_calls == 1

        for idx, (phrase, expected_status) in enumerate(
            [
                ("PE", ResponseStatus.AMBIGUOUS_CLARIFICATION),
                ("gestational diabetes", ResponseStatus.ZERO_COHORT),
                ("best pizza in Boston", ResponseStatus.ABSTAIN_OUT_OF_SCOPE),
            ],
            start=1,
        ):
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-sc",
                    user_query=phrase,
                    turn_index=idx,
                )
            )
            assert res.status == expected_status
            assert res.sql_receipts == ()
            assert res.tabular_result is None
            assert res.cohort_state == baseline.cohort_state
        assert backend.execute_calls == 1


# ---------------------------------------------------------------------------
# Stage 3 & Stage 4: Schema Linking, Zero eval_lab, SQL Compiler & LLM Retries
# ---------------------------------------------------------------------------


def test_stage3_c3_scoping_exemplars_and_zero_eval_lab_references() -> None:
    catalog = load_semantic_catalog()
    linker = SchemaExemplarLinker(catalog)
    ctx = linker.link(
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        domains=(OMOPDomain.MEASUREMENT, OMOPDomain.DRUG),
        plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
    )
    table_names = {t.table_name for t in ctx.tables}
    assert "mart_measurements" in table_names
    assert "mart_drug_exposures" in table_names
    assert "mart_patient_summary" in table_names
    assert 2 <= len(ctx.exemplars) <= 4
    assert "C3 Catalog" in ctx.prompt_text

    # Governance check: zero eval_lab references anywhere in engine/orchestrator/
    orch_dir = Path(__file__).resolve().parents[2] / "engine" / "orchestrator"
    for py_file in orch_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "eval_lab" not in text, f"Forbidden eval_lab reference in {py_file.name}"


def test_stage4_sql_compiler_clinical_invariants_and_a1_omop_cdm() -> None:
    cfg = OrchestratorConfig()
    router = IntentTierRouter()

    # 1. Procedure M3 ADR-0004 min_levels_of_separation <= 3
    c4_proc = _c4(
        "cs-proc",
        "surgical procedure",
        domain=OMOPDomain.PROCEDURE,
        concept_ids=(4301351,),
        include_descendants=True,
        matched_persons=2380,
    )
    resolver_p = FakeConceptResolver({"surgical procedure": c4_proc})
    backend_p = FakeExecutionBackend(
        results_queue=[
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((2380, 20.16),),
                row_count=1,
                enforced_row_limit=5_000,
            )
        ]
    )
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=resolver_p, backend=backend_p
    ) as orch:
        r_proc = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-proc",
                user_query="How many patients had a surgical procedure?",
                turn_index=0,
            )
        )
        assert r_proc.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        sql_proc = r_proc.sql_receipts[-1].sql_text
        assert "min_levels_of_separation <= 3" in sql_proc
        assert "SELECT DISTINCT ca.descendant_concept_id" in sql_proc
        assert "mart_procedures" in sql_proc

    # 2. Diabetes with surgical exclusions + Combination-Drug Rule + LOINC panel separation
    c4_dm_exc = _c4(
        "cs-dm",
        "diabetes mellitus",
        domain=OMOPDomain.CONDITION,
        concept_ids=(201820,),
        excluded_ids=(4024659, 40482801),
    )
    c4_bp = _c4(
        "cs-bp",
        "blood pressure",
        domain=OMOPDomain.MEASUREMENT,
        concept_ids=(3004249, 3012888),
        include_descendants=False,
        matched_persons=11804,
        dominant_unit=8876,
    )
    d_bp = router.route("What is the latest blood pressure?")
    plan_bp = build_query_plan(
        user_query="What is the latest blood pressure?",
        directive=d_bp,
        cohort_state=_make_state_with_c4(c4_bp),
        concept_sets=(c4_bp,),
        outcome_concept_set=c4_bp,
        config=cfg,
    )
    sql_bp = compile_deterministic_sql(
        query_plan=plan_bp,
        cohort_state=_make_state_with_c4(c4_bp),
        concept_sets=(c4_bp,),
        outcome_concept_set=c4_bp,
        directive=d_bp,
        ablation=cfg.ablation,
    )
    assert "mm.unit_concept_id = 8876" in sql_bp
    assert "GROUP BY mm.measurement_concept_id, mm.measurement_name" in sql_bp
    assert validate_sql_ast(sql_bp, ablation=cfg.ablation).passed is True

    # Excluded concept IDs preserved in Condition CTE
    d_dm = router.route("How many patients have diabetes mellitus?")
    state_dm = _make_state_with_c4(c4_dm_exc)
    plan_dm = build_query_plan(
        user_query="How many patients have diabetes mellitus?",
        directive=d_dm,
        cohort_state=state_dm,
        concept_sets=(c4_dm_exc,),
        outcome_concept_set=None,
        config=cfg,
    )
    sql_dm = compile_deterministic_sql(
        query_plan=plan_dm,
        cohort_state=state_dm,
        concept_sets=(c4_dm_exc,),
        outcome_concept_set=None,
        directive=d_dm,
        ablation=cfg.ablation,
    )
    assert "ca.descendant_concept_id NOT IN (4024659, 40482801)" in sql_dm

    # 3. Ablation #1 Arm A raw omop_cdm SQL passes Layer 1 under clinicalprism_ablation1_ro.
    a1_ablation = OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM)
    sql_a1 = compile_deterministic_sql(
        query_plan=plan_dm,
        cohort_state=state_dm,
        concept_sets=(c4_dm_exc,),
        outcome_concept_set=None,
        directive=d_dm,
        ablation=a1_ablation,
    )
    assert "omop_cdm.condition_occurrence" in sql_a1
    assert "omop_cdm.person" in sql_a1
    assert validate_sql_ast(sql_a1, ablation=a1_ablation).passed is True


def _make_state_with_c4(cs: ConceptSetContract):
    from engine.contracts import (
        BasePopulationSpec,
        CohortFilterCriterion,
        DateWindow,
        DemographicBounds,
        SessionCohortState,
    )

    return SessionCohortState(
        session_id="test",
        state_version=1,
        parent_version=None,
        base_population=BasePopulationSpec(
            observation_period_rule="Active Synthea",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=(cs.concept_set_id,),
        inclusion_criteria=(
            CohortFilterCriterion(
                criterion_id=f"inc-{cs.concept_set_id}",
                concept_set_id=cs.concept_set_id,
                label=cs.entity_span,
            ),
        ),
        active_unit_concept_id=cs.dominant_unit_concept_id,
        turn_diff_summary="init",
    )


def test_llm_primary_reflective_rescue_and_max3_exhaustion() -> None:
    c4_dm = _c4("cs-t2dm", "T2DM", concept_ids=(201826,), matched_persons=819)
    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )

    # Attempt 1 fails Layer 1 AST (SELECT *) -> Attempt 2 LLM refines & succeeds
    llm_rescue = ScriptedOrchestratorLLMClient(
        sql_responses=[
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions",
                prompt_tokens=120,
                completion_tokens=20,
            )
        ],
        refine_responses=[
            LLMSQLResponse(
                sql_text=valid_sql,
                prompt_tokens=150,
                completion_tokens=45,
            )
        ],
    )
    cfg_llm = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
    )
    with ClinicalPrismOrchestrator(
        config=cfg_llm,
        concept_resolver=FakeConceptResolver({"t2dm": c4_dm}),
        backend=FakeExecutionBackend(),
        llm_client=llm_rescue,
    ) as orch:
        rescued = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-ok",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert rescued.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert len(rescued.sql_receipts) == 2
        assert rescued.sql_receipts[0].failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR
        assert rescued.sql_receipts[1].execution_succeeded is True
        assert rescued.prompt_tokens == 270
        assert rescued.completion_tokens == 65
        assert [s.stage_name for s in rescued.stage_waterfall] == [
            "stage1_router",
            "stage2_concept_and_state",
            "stage3_schema_linker",
            "stage4_sql_planner",
            "stage5_safety_gate",
            "stage6_handoff",
        ]

    # Attempt 1-3 all fail with distinct invalid SQL -> EXECUTION_FAILED + UNRECOVERABLE
    llm_fail = ScriptedOrchestratorLLMClient(
        sql_responses=[
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions",
                prompt_tokens=100,
                completion_tokens=15,
            )
        ],
        refine_responses=[
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions LIMIT 100",
                prompt_tokens=110,
                completion_tokens=15,
            ),
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions LIMIT 50",
                prompt_tokens=110,
                completion_tokens=15,
            ),
        ],
    )
    with ClinicalPrismOrchestrator(
        config=cfg_llm,
        concept_resolver=FakeConceptResolver({"t2dm": c4_dm}),
        backend=FakeExecutionBackend(),
        llm_client=llm_fail,
    ) as orch:
        exhausted = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-fail",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert exhausted.status == ResponseStatus.EXECUTION_FAILED
        assert len(exhausted.sql_receipts) == 3
        assert (
            exhausted.sql_receipts[2].failure_bucket
            == SQLFailureBucket.UNRECOVERABLE_AFTER_MAX_RETRIES
        )
        assert exhausted.terminal_root_cause_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR

    # Anti-stall fallback: when LLM returns identical failing SQL, deterministic refiner rescues!
    llm_stalled = ScriptedOrchestratorLLMClient(
        sql_responses=[
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions",
                prompt_tokens=100,
                completion_tokens=15,
            )
        ],
        refine_responses=[
            LLMSQLResponse(
                sql_text="SELECT * FROM analytics_mart.mart_conditions",
                prompt_tokens=100,
                completion_tokens=15,
            )
        ],
    )
    with ClinicalPrismOrchestrator(
        config=cfg_llm,
        concept_resolver=FakeConceptResolver({"t2dm": c4_dm}),
        backend=FakeExecutionBackend(),
        llm_client=llm_stalled,
    ) as orch:
        rescued_from_stall = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-stall-rescue",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert rescued_from_stall.status in (
            ResponseStatus.SUCCESS,
            ResponseStatus.SUCCESS_WITH_CAVEATS,
        )
        assert len(rescued_from_stall.sql_receipts) == 2


def test_high05_ast_deterministic_refiner_rewrites_cleanly() -> None:
    from engine.contracts import CohortSanityStatus, SQLSafetyExecutionReceipt
    from engine.orchestrator.sql_planner import refine_sql_deterministically
    from engine.orchestrator.types import AttemptDiagnostic

    c4_dm = _c4("cs-t2dm", "T2DM", concept_ids=(201826,), matched_persons=819)
    state = _make_state_with_c4(c4_dm)
    directive = IntentTierRouter().route("How many patients have T2DM?")
    ablation = OrchestratorAblationConfig()

    def _diag(bucket: SQLFailureBucket, feedback: str) -> AttemptDiagnostic:
        receipt = SQLSafetyExecutionReceipt(
            receipt_id="c6-refiner",
            attempt_number=1,
            sql_text="SELECT 1",
            query_hash="a" * 64,
            executed_role=ablation.effective_role,
            referenced_schemas=(),
            referenced_tables=(),
            ast_passed=False,
            ast_violations=("err",),
            cohort_sanity_status=CohortSanityStatus.SKIPPED,
            failure_bucket=bucket,
            execution_succeeded=False,
            enforced_row_limit=5_000,
            row_count=0,
            elapsed_ms=1.0,
        )
        return AttemptDiagnostic(
            attempt_number=1,
            receipt=receipt,
            root_cause_bucket=bucket,
            refiner_feedback=feedback,
        )

    # 1. COUNT(DISTINCT visit_occurrence_id) division safely wrapped in NULLIF via AST
    div_sql = (
        "SELECT COUNT(*) / COUNT(DISTINCT me.visit_occurrence_id) AS avg_rows "
        "FROM analytics_mart.mart_encounters AS me"
    )
    repaired_div = refine_sql_deterministically(
        div_sql,
        _diag(SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR, "UNGUARDED_DIVISION_MISSING_NULLIF"),
        query_plan=None,
        cohort_state=state,
        concept_sets=(c4_dm,),
        outcome_concept_set=None,
        directive=directive,
        ablation=ablation,
    )
    assert repaired_div is not None
    assert "NULLIF(COUNT(DISTINCT me.visit_occurrence_id), 0)" in repaired_div
    assert validate_sql_ast(repaired_div, ablation=ablation).passed is True

    # 2. COALESCE(mc.condition_concept_id, 0) & ABS(...) unwrapped via AST
    wrap_sql = (
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "WHERE COALESCE(mc.condition_concept_id, 0) = 201826"
    )
    repaired_wrap = refine_sql_deterministically(
        wrap_sql,
        _diag(SQLFailureBucket.COST_OR_TIMEOUT_REJECTION, "CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART"),
        query_plan=None,
        cohort_state=state,
        concept_sets=(c4_dm,),
        outcome_concept_set=None,
        directive=directive,
        ablation=ablation,
    )
    assert repaired_wrap is not None
    assert "COALESCE" not in repaired_wrap.upper()
    assert validate_sql_ast(repaired_wrap, ablation=ablation).passed is True

    # 3. Un-deduplicated vocab.concept_ancestor hoisted to SELECT DISTINCT CTE via AST
    fanout_sql = (
        "SELECT mc.person_id, COUNT(*) AS n "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN vocab.concept_ancestor AS ca ON ca.descendant_concept_id = mc.condition_concept_id "
        "GROUP BY mc.person_id LIMIT 100"
    )
    repaired_fanout = refine_sql_deterministically(
        fanout_sql,
        _diag(SQLFailureBucket.COST_OR_TIMEOUT_REJECTION, "NESTED_LOOP_OR_FANOUT_EXPLOSION"),
        query_plan=None,
        cohort_state=state,
        concept_sets=(c4_dm,),
        outcome_concept_set=None,
        directive=directive,
        ablation=ablation,
    )
    assert repaired_fanout is not None
    assert "dedup_concept_ancestor" in repaired_fanout
    assert "SELECT DISTINCT" in repaired_fanout.upper()
    assert validate_sql_ast(repaired_fanout, ablation=ablation).passed is True


def test_critical03_and_high06_router_visit_grounding_complement_disjoint_and_plans() -> None:
    from engine.orchestrator.visit_grounder import ground_visit_phrase

    router = IntentTierRouter()
    cfg = OrchestratorConfig()

    # 1. "over 65" + female + since 2020
    d1 = router.route("How many female patients over 65 have hypertension since 2020?")
    assert d1.allowed_gender_concept_ids == (8532,)
    assert d1.min_age == 65
    assert d1.start_date is not None and d1.start_date.isoformat() == "2020-01-01"
    assert d1.inclusion_phrases == ("hypertension",)

    # 2. Multi-entity BP + diabetes decomposition
    d2 = router.route("What is the average blood pressure for patients with diabetes?")
    assert d2.outcome_phrase == "blood pressure"
    assert d2.inclusion_phrases == ("diabetes mellitus",)

    # 3. "Restrict that to patients with asthma" strips "that" cleanly
    c4_ed = _c4(
        "cs-ed",
        "emergency visits",
        concept_ids=(9203,),
        domain=OMOPDomain.VISIT,
        include_descendants=False,
        matched_persons=8_607,
    )
    state_ed = _make_state_with_c4(c4_ed)
    d3 = router.route(
        "Restrict that to patients with asthma",
        prior_state=state_ed,
        locked_concept_sets={c4_ed.concept_set_id: c4_ed},
    )
    assert d3.routing.operation == ConversationalOperation.REFINE_COHORT
    assert d3.inclusion_phrases == ("asthma",)

    # 4. Complement arm with "vs." period boundary
    d4 = router.route(
        "Compare patients on albuterol vs. those not on albuterol",
        prior_state=state_ed,
        locked_concept_sets={c4_ed.concept_set_id: c4_ed},
    )
    assert d4.routing.operation == ConversationalOperation.COMPARE_ARMS
    assert d4.arm_phrases == ("albuterol", "albuterol")
    assert d4.complement_arm_indices == (1,)

    # 5. Two-arm shared cohort + disjoint compile
    d5 = router.route("Compare HbA1c levels between diabetic patients on metformin versus insulin")
    assert d5.routing.operation == ConversationalOperation.COMPARE_ARMS
    assert d5.outcome_phrase == "HbA1c"
    assert d5.inclusion_phrases == ("diabetes mellitus",)
    assert d5.arm_phrases == ("metformin", "insulin")

    # 6. Topic-pivot trap: "How many female patients have asthma since 2022?" after T2DM resets!
    c4_dm = _c4("cs-t2dm", "Type 2 Diabetes", concept_ids=(201826,), matched_persons=1_984)
    state_dm = _make_state_with_c4(c4_dm)
    d_pivot = router.route(
        "How many female patients have asthma since 2022?",
        prior_state=state_dm,
        locked_concept_sets={c4_dm.concept_set_id: c4_dm},
    )
    assert d_pivot.routing.operation == ConversationalOperation.NEW_ANALYSIS
    assert d_pivot.topic_pivot_detected is True
    assert d_pivot.inclusion_phrases == ("asthma",)

    # 7. COHORT_INCIDENCE, DRUG_PERSISTENCE & Condition era-overlap TEMPORAL_TREND SQL
    c4_htn = _c4("cs-htn", "hypertension", concept_ids=(316866,), matched_persons=4_404)
    state_htn = _make_state_with_c4(c4_htn)
    d_inc = router.route("What is the new-onset incidence of hypertension per 1,000 person-years?")
    assert d_inc.inclusion_phrases == ("hypertension",)
    plan_inc = build_query_plan(
        user_query="What is the new-onset incidence of hypertension per 1,000 person-years?",
        directive=d_inc,
        cohort_state=state_htn,
        concept_sets=(c4_htn,),
        outcome_concept_set=None,
        config=cfg,
    )
    assert plan_inc.plan_mode == PlanMode.COHORT_INCIDENCE
    sql_inc = compile_deterministic_sql(
        query_plan=plan_inc,
        cohort_state=state_htn,
        concept_sets=(c4_htn,),
        outcome_concept_set=None,
        directive=d_inc,
        ablation=cfg.ablation,
    )
    assert "is_within_observation_period = TRUE" in sql_inc
    assert "active_person_years" in sql_inc
    assert validate_sql_ast(sql_inc, ablation=cfg.ablation).passed is True

    c4_lis = _c4(
        "cs-lis",
        "lisinopril",
        concept_ids=(1308216,),
        domain=OMOPDomain.DRUG,
        matched_persons=3_095,
    )
    state_lis = _make_state_with_c4(c4_lis)
    d_pers = router.route("What is the median drug persistence duration for lisinopril?")
    assert d_pers.inclusion_phrases == ("lisinopril",)
    plan_pers = build_query_plan(
        user_query="What is the median drug persistence duration for lisinopril?",
        directive=d_pers,
        cohort_state=state_lis,
        concept_sets=(c4_lis,),
        outcome_concept_set=None,
        config=cfg,
    )
    assert plan_pers.plan_mode == PlanMode.DRUG_PERSISTENCE
    sql_pers = compile_deterministic_sql(
        query_plan=plan_pers,
        cohort_state=state_lis,
        concept_sets=(c4_lis,),
        outcome_concept_set=None,
        directive=d_pers,
        ablation=cfg.ablation,
    )
    assert "mart_clinical_eras" in sql_pers
    assert "era_domain = 'Drug'" in sql_pers
    assert "PERCENTILE_CONT(0.5)" in sql_pers
    assert validate_sql_ast(sql_pers, ablation=cfg.ablation).passed is True

    # 8. Visit grounder emits valid C4 ConceptSetContract with domain=VISIT from backend
    class _VisitBackend(FakeExecutionBackend):
        def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
            if "FROM vocab.concept" in sql_text:
                return TabularResultSet(
                    column_names=("concept_id", "concept_name", "vocabulary_id"),
                    rows=((9203, "Emergency Room Visit", "Visit"),),
                    row_count=1,
                    enforced_row_limit=row_limit,
                )
            return TabularResultSet(
                column_names=("person_count",),
                rows=((8_607,),),
                row_count=1,
                enforced_row_limit=row_limit,
            )

    visit_c4 = ground_visit_phrase("emergency visits", backend=_VisitBackend())
    assert visit_c4 is not None
    assert visit_c4.concepts[0].domain_id == OMOPDomain.VISIT
    assert visit_c4.concepts[0].concept_id == 9203
    assert visit_c4.matched_distinct_person_count == 8_607


def test_router_compound_splits_and_empty_exclusion_a_minus_empty_equals_a() -> None:
    router = IntentTierRouter()

    # 1. Compound "both X and Y" and clinical event predicates split in inclusion_phrases
    d_both = router.route(
        "How many patients have both essential hypertension and chronic kidney disease?"
    )
    assert d_both.inclusion_phrases == ("essential hypertension", "chronic kidney disease")

    d_event = router.route("How many patients with HTN had a heart attack?")
    assert d_event.inclusion_phrases == ("HTN", "heart attack")

    d_dev = router.route("How many patients with essential hypertension developed stroke?")
    assert d_dev.inclusion_phrases == ("essential hypertension", "stroke")

    d_proc = router.route("How many patients had a surgical procedure?")
    assert d_proc.inclusion_phrases == ("surgical procedure",)

    # 2. Exclusion resolving to ZERO_COHORT (n=0) does NOT abort inclusion cohort (A \ ∅ = A)
    c4_dm = _c4(
        "cs-dm-inc",
        "diabetes mellitus",
        domain=OMOPDomain.CONDITION,
        concept_ids=(201820,),
        matched_persons=819,
    )
    c4_gdm_zero = _c4(
        "cs-gdm-exc",
        "gestational diabetes",
        domain=OMOPDomain.CONDITION,
        concept_ids=(4024659,),
        band=ConfidenceBand.ZERO_COHORT,
    )
    resolver = FakeConceptResolver(
        {
            "diabetes mellitus": c4_dm,
            "gestational diabetes": c4_gdm_zero,
        }
    )
    backend = FakeExecutionBackend(
        results_queue=[
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((819, 6.94),),
                row_count=1,
                enforced_row_limit=5_000,
            )
        ]
    )
    cfg = OrchestratorConfig()
    with ClinicalPrismOrchestrator(config=cfg, concept_resolver=resolver, backend=backend) as orch:
        r_exc = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-empty-exc",
                user_query=(
                    "How many patients have diabetes mellitus excluding gestational diabetes?"
                ),
                turn_index=0,
            )
        )
        assert r_exc.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert r_exc.cohort_state is not None
        assert "empty_exclusions=[gestational diabetes (n=0; A\\∅=A)]" in (
            r_exc.cohort_state.turn_diff_summary
        )
        assert len(r_exc.cohort_state.exclusion_criteria) == 0

        # Standalone gestational diabetes as INCLUSION must still short-circuit to ZERO_COHORT
        r_inc_zero = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-zero-inc",
                user_query="How many patients have gestational diabetes?",
                turn_index=0,
            )
        )
        assert r_inc_zero.status == ResponseStatus.ZERO_COHORT


def test_router_general_exposure_verbs_dangling_connectors_and_pathway_adjectives() -> None:
    router = IntentTierRouter()

    # 1. Present/base clinical exposure verbs in cohort refinements ("who also take/receive/use X")
    d_take = router.route("Restrict to patients who also take atorvastatin")
    assert d_take.inclusion_phrases == ("atorvastatin",)

    d_recv = router.route("Filter to patients who also receive insulin")
    assert d_recv.inclusion_phrases == ("insulin",)

    d_use = router.route("Show patients who use albuterol")
    assert d_use.inclusion_phrases == ("albuterol",)

    # 2. Dangling conjunctions/prepositions after time-series & anomaly cues
    d_mk = router.route("Show monthly trend and Mann-Kendall anomaly on asthma since 2020")
    assert d_mk.inclusion_phrases == ("asthma",)
    assert d_mk.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL

    # 3. Intervening clinical adjectives before treatment pathways / sequences
    d_pw = router.route("Show longitudinal drug treatment pathways for atrial fibrillation")
    assert d_pw.inclusion_phrases == ("atrial fibrillation",)
    assert d_pw.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL

    d_seq = router.route("Analyze medication sequences for heart failure")
    assert d_seq.inclusion_phrases == ("heart failure",)
    assert d_seq.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL

    # 4. Internal prepositions & non-pathway biomedical terms preserved cleanly
    d_cis = router.route("How many patients have carcinoma in situ?")
    assert d_cis.inclusion_phrases == ("carcinoma in situ",)

    d_dna = router.route("How many patients have DNA sequence variant?")
    assert d_dna.inclusion_phrases == ("DNA sequence variant",)
    assert d_dna.routing.analytical_tier == AnalyticalTier.TIER_1_DESCRIPTIVE


def test_high01_unseen_clinical_probe_routing_generalization() -> None:
    router = IntentTierRouter()

    # Probe 1: Exposure adverbs ("currently on") + drug-with-condition splitting
    d1 = router.route("How many patients are currently on warfarin with heart failure?")
    assert d1.inclusion_phrases == ("warfarin", "heart failure")

    # Preserve compound SNOMED conditions containing 'with'
    d1_snomed = router.route("How many patients have diabetes mellitus with neuropathy?")
    assert d1_snomed.inclusion_phrases == ("diabetes mellitus with neuropathy",)

    # Probe 2: Condition -> Drug ("with <Condition> on <Drug>")
    d2 = router.route("How many patients with Parkinson disease on levodopa?")
    assert d2.inclusion_phrases == ("Parkinson disease", "levodopa")

    # Probe 3: General "X and Y" splitting vs atomic clinical "and" phrases
    d3 = router.route("How many patients have Crohn's disease and ulcerative colitis?")
    assert d3.inclusion_phrases == ("Crohn's disease", "ulcerative colitis")

    d3_atomic = router.route("How many patients have nausea and vomiting?")
    assert d3_atomic.inclusion_phrases == ("nausea and vomiting",)

    # Probe 4: Bare biological "pathway" stays Tier 1 (only clinical pathways trigger Tier 2)
    d4 = router.route("How many patients have disorder of carbohydrate pathway?")
    assert d4.routing.analytical_tier == AnalyticalTier.TIER_1_DESCRIPTIVE
    assert d4.inclusion_phrases == ("disorder of carbohydrate pathway",)

    # Probe 5: No stray 'are' on "are currently on ..."
    d5 = router.route("How many patients are currently on dialysis?")
    assert d5.inclusion_phrases == ("dialysis",)
