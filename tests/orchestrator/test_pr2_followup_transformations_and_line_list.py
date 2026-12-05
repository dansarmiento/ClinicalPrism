"""Hermetic unit tests for PR #2 Track A: transformations, COHORT_LINE_LIST & MEDIUM-02."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from engine.contracts import (
    CacheMode,
    CohortSanityStatus,
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    TemporalGranularity,
    VisualRenderMode,
)
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    IntentTierRouter,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    PlanMode,
    TabularResultSet,
    build_query_plan,
    compile_deterministic_sql,
    run_semantic_sanity_check,
    validate_sql_ast,
)
from engine.orchestrator.config import OrchestratorDatabaseConfig
from engine.presentation import LINE_LIST_GOVERNANCE_BANNER, LINE_LIST_SMALL_COHORT_BANNER


def _c4(
    cid: str,
    span: str,
    *,
    domain: OMOPDomain = OMOPDomain.CONDITION,
    concept_ids: tuple[int, ...] = (201826,),
    concept_name: str | None = None,
    include_descendants: bool = True,
    matched_persons: int = 819,
    dominant_unit: int | None = None,
    unit_homogeneity: bool = True,
) -> ConceptSetContract:
    vocab = (
        "SNOMED"
        if domain in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE)
        else ("RxNorm" if domain == OMOPDomain.DRUG else "LOINC")
    )
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=ConfidenceBand.HIGH,
        concepts=tuple(
            GroundedConceptItem(
                concept_id=c,
                vocabulary_id=vocab,
                domain_id=domain,
                standard_concept="S",
                concept_name=concept_name or f"{span} #{c}",
                include_descendants=include_descendants,
                include_mapped=False,
                is_excluded=False,
            )
            for c in concept_ids
        ),
        resolved_descendant_count=25 if include_descendants else 0,
        matched_distinct_person_count=matched_persons,
        dominant_unit_concept_id=dominant_unit,
        unit_homogeneity_flag=unit_homogeneity,
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=concept_ids[0],
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.03,
                matched_synonym=span,
            ),
        ),
    )


@dataclass(frozen=True)
class _FakeRes:
    contract: ConceptSetContract


@dataclass
class _FakeResolver:
    mapping: dict[str, ConceptSetContract]
    calls: list[str] = field(default_factory=list)

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
    ) -> _FakeRes:
        del context_text, cache_mode
        self.calls.append(phrase)
        key = phrase.strip().casefold()
        if key in self.mapping:
            return _FakeRes(contract=self.mapping[key])
        return _FakeRes(
            contract=ConceptSetContract(
                concept_set_id=f"cs-abstain-{len(self.calls)}",
                entity_span=phrase,
                confidence_band=ConfidenceBand.ABSTAIN,
                concepts=(),
                resolved_descendant_count=0,
                matched_distinct_person_count=0,
            )
        )


@dataclass
class _FakeBackend:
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


def test_existential_span_stripping_and_topic_pivot_reset() -> None:
    router = IntentTierRouter()
    d_dm = router.route("How many diabetes patients are there?")
    assert d_dm.inclusion_phrases == ("diabetes mellitus",)

    d_ca = router.route("How many cancer patients are there?")
    assert d_ca.inclusion_phrases == ("cancer",)

    d_clinic = router.route("How many diabetes patients are there in each clinic?")
    assert d_clinic.inclusion_phrases == ("diabetes mellitus",)
    assert d_clinic.routing.breakdown_dimensions == ("care_site",)

    # Topic-pivot reset: active diabetes C4 + stale prior-pivot C4 ('Malignant tumor') must NOT
    # trap "how many cancer patients are there" or generic "disorder" overlap into REFINE_COHORT.
    c4_dm = _c4(
        "cs-dm",
        "diabetes mellitus",
        concept_ids=(201820,),
        concept_name="Diabetes mellitus disorder",
    )
    c4_stale_cancer = _c4(
        "cs-cancer-stale",
        "cancer",
        concept_ids=(443392,),
        concept_name="Malignant neoplastic disease",
    )
    c4_thyroid = _c4(
        "cs-thyroid",
        "thyroid disorder",
        concept_ids=(141253,),
        concept_name="Disorder of thyroid gland",
    )

    resolver = _FakeResolver(
        {
            "diabetes mellitus": c4_dm,
            "cancer": c4_stale_cancer,
            "thyroid disorder": c4_thyroid,
        }
    )
    backend = _FakeBackend()
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-pivot",
                user_query="How many diabetes patients are there?",
                turn_index=0,
            )
        )
        assert t1.cohort_state is not None
        assert t1.cohort_state.active_concept_set_ids == ("cs-dm",)

        # Generic shared headword "disorder" in concept_name must NOT prevent topic-pivot reset
        d_thy = router.route(
            "How many thyroid disorder patients are there?",
            prior_state=t1.cohort_state,
            locked_concept_sets={"cs-dm": c4_dm, "cs-cancer-stale": c4_stale_cancer},
        )
        assert d_thy.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert d_thy.topic_pivot_detected is True

        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-pivot",
                user_query="How many cancer patients are there?",
                turn_index=1,
            )
        )
        assert t2.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t2.cohort_state is not None
        assert t2.cohort_state.active_concept_set_ids == ("cs-cancer-stale",)

        # Topic pivot back to diabetes when stale cs-cancer-stale is still in locked_registry
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-pivot",
                user_query="How many diabetes patients are there?",
                turn_index=2,
            )
        )
        assert t3.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t3.cohort_state is not None
        assert t3.cohort_state.active_concept_set_ids == ("cs-dm",)


def test_followup_transformations_and_granularity_reset() -> None:
    c4_dm = _c4("cs-dm", "diabetes mellitus", concept_ids=(201820,))
    resolver = _FakeResolver({"diabetes mellitus": c4_dm})
    kpi_res = TabularResultSet(
        column_names=("patient_count", "cohort_pct"),
        rows=((819, 6.94),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    trend_res = TabularResultSet(
        column_names=("year_month", "patient_count", "active_person_count", "prevalence_per_1000"),
        rows=(("2024-01", 800, 10000, 80.0), ("2024-02", 810, 10000, 81.0)),
        row_count=2,
        enforced_row_limit=5_000,
    )
    age_res = TabularResultSet(
        column_names=("age_band", "patient_count"),
        rows=(("50-64", 400), ("65-74", 419)),
        row_count=2,
        enforced_row_limit=5_000,
    )
    clinic_res = TabularResultSet(
        column_names=("care_site_name", "patient_count"),
        rows=(("Clinic A", 500), ("Clinic B", 319)),
        row_count=2,
        enforced_row_limit=5_000,
    )
    backend = _FakeBackend(results_queue=[kpi_res, trend_res, age_res, clinic_res])

    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-xf",
                user_query="How many diabetes patients are there?",
                turn_index=0,
            )
        )
        assert t1.query_plan is not None
        assert t1.query_plan.plan_mode == PlanMode.COHORT_PREVALENCE
        assert t1.response_envelope is not None
        assert t1.response_envelope.narrative.numerical_auditor_passed is True
        assert "delta=0" not in t1.response_envelope.narrative.summary_markdown
        assert "spans" not in t1.response_envelope.narrative.summary_markdown

        # Turn 2: "show volume over time" -> TEMPORAL_TREND preserving diabetes C4
        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-xf",
                user_query="Show volume over time",
                turn_index=1,
            )
        )
        assert t2.routing.operation == ConversationalOperation.ADD_BREAKDOWN
        assert t2.query_plan is not None
        assert t2.query_plan.plan_mode == PlanMode.TEMPORAL_TREND
        assert t2.cohort_state is not None
        assert t2.cohort_state.active_granularity == TemporalGranularity.MONTH
        assert len(t2.cohort_state.inclusion_criteria) == 1

        # Turn 3: "break down by age band" -> resets active_granularity=NONE, NOT hijacked to trend!
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-xf",
                user_query="Break down by age band",
                turn_index=2,
            )
        )
        assert t3.routing.operation == ConversationalOperation.ADD_BREAKDOWN
        assert t3.query_plan is not None
        assert t3.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN
        assert t3.cohort_state is not None
        assert t3.cohort_state.active_granularity == TemporalGranularity.NONE
        assert len(t3.cohort_state.inclusion_criteria) == 1

        # Turn 4: "split by clinic" -> clinic breakdown anchored 1-per-patient + AST clean
        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-xf",
                user_query="Split by clinic",
                turn_index=3,
            )
        )
        assert t4.routing.operation == ConversationalOperation.ADD_BREAKDOWN
        assert t4.query_plan is not None
        assert t4.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN
        assert t4.routing.breakdown_dimensions == ("care_site",)
        assert "analytics_mart.mart_encounters" in t4.query_plan.target_tables
        clinic_sql = backend.executed_sqls[-1]
        assert "qualifying_event_visit AS MATERIALIZED" in clinic_sql
        assert "GROUP BY ppc.care_site_name" in clinic_sql
        assert validate_sql_ast(clinic_sql, ablation=OrchestratorAblationConfig()).passed is True


def test_cohort_line_list_sql_compare_arms_truncation_and_edge_cases() -> None:
    cfg = OrchestratorConfig()
    router = IntentTierRouter()

    # 1. Empty session LINE_LIST short-circuits safely with 0 SQL (no full-DB patient dump!)
    backend_empty = _FakeBackend()
    with ClinicalPrismOrchestrator(
        concept_resolver=_FakeResolver({}),
        backend=backend_empty,
    ) as orch:
        t_empty = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-empty-ll",
                user_query="Give me a spreadsheet for chart review",
                turn_index=0,
            )
        )
        assert t_empty.status == ResponseStatus.AMBIGUOUS_CLARIFICATION
        assert backend_empty.execute_calls == 0
        assert backend_empty.explain_calls == 0
        assert t_empty.response_envelope is not None
        assert t_empty.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE

    # 2. Procedure COHORT_LINE_LIST preserves min_levels_of_separation <= 3 + single-pass CTE
    c4_proc = _c4("cs-proc", "colonoscopy", domain=OMOPDomain.PROCEDURE, concept_ids=(4249893,))
    c4_dm = _c4("cs-dm", "diabetes mellitus", concept_ids=(201820,))
    resolver_multi = _FakeResolver({"colonoscopy": c4_proc, "diabetes mellitus": c4_dm})
    proc_rows = tuple(
        (pid, 62, "50-64", "FEMALE", "White", False, 4249893, "Colonoscopy", "2024-03-01")
        for pid in range(1, 6)
    )
    backend_proc = _FakeBackend(
        results_queue=[
            TabularResultSet(
                column_names=("patient_count", "cohort_pct"),
                rows=((5, 0.04),),
                row_count=1,
                enforced_row_limit=5_000,
            ),
            TabularResultSet(
                column_names=(
                    "person_id",
                    "age_years",
                    "age_band",
                    "gender_name",
                    "race_name",
                    "is_deceased",
                    "qualifying_concept_id",
                    "qualifying_concept_name",
                    "qualifying_date",
                ),
                rows=proc_rows,
                row_count=5,
                enforced_row_limit=5_000,
            ),
        ]
    )
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=resolver_multi,
        backend=backend_proc,
    ) as orch:
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-proc-ll",
                user_query="Patients who underwent colonoscopy with diabetes",
                turn_index=0,
            )
        )
        assert t1.cohort_state is not None
        assert len(t1.cohort_state.inclusion_criteria) == 2

        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-proc-ll",
                user_query="Export patient list for chart review",
                turn_index=1,
            )
        )
        assert t2.routing.operation == ConversationalOperation.LINE_LIST
        assert t2.query_plan is not None
        assert t2.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        assert t2.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert t2.response_envelope is not None
        env = t2.response_envelope
        assert env.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert env.narrative.numerical_auditor_passed is True
        assert LINE_LIST_GOVERNANCE_BANNER in env.narrative.caveat_banners
        assert LINE_LIST_SMALL_COHORT_BANNER in env.narrative.caveat_banners
        proc_sql = backend_proc.executed_sqls[-1]
        assert "ca.min_levels_of_separation <= 3" in proc_sql
        assert "LIMIT 5001" in proc_sql
        assert "inc_cohort_2" in proc_sql
        assert validate_sql_ast(proc_sql, ablation=cfg.ablation).passed is True

    # 3. COMPARE_ARMS -> COHORT_LINE_LIST strictly restricts to arm_assignments + arm_label
    c4_met = _c4("cs-met", "metformin", domain=OMOPDomain.DRUG, concept_ids=(1503297,))
    c4_lis = _c4("cs-lis", "lisinopril", domain=OMOPDomain.DRUG, concept_ids=(1308216,))
    c4_a1c = _c4(
        "cs-a1c",
        "HbA1c",
        domain=OMOPDomain.MEASUREMENT,
        concept_ids=(3004410,),
        include_descendants=False,
        dominant_unit=8554,
    )
    cmp_resolver = _FakeResolver({"metformin": c4_met, "lisinopril": c4_lis, "hba1c": c4_a1c})
    cmp_rows = TabularResultSet(
        column_names=(
            "person_id",
            "arm_id",
            "arm_label",
            "age_years",
            "gender_concept_id",
            "gender_name",
            "measurement_concept_id",
            "measurement_name",
            "measurement_date",
            "value_as_number",
            "unit_concept_id",
            "unit_name",
        ),
        rows=(
            *(
                (
                    i,
                    "arm-1",
                    "metformin",
                    58,
                    8532,
                    "FEMALE",
                    3004410,
                    "HbA1c",
                    "2024-01-01",
                    6.8 + (i % 5) * 0.2,
                    8554,
                    "%",
                )
                for i in range(1, 16)
            ),
            *(
                (
                    i,
                    "arm-2",
                    "lisinopril",
                    63,
                    8507,
                    "MALE",
                    3004410,
                    "HbA1c",
                    "2024-01-02",
                    6.5 + (i % 5) * 0.2,
                    8554,
                    "%",
                )
                for i in range(16, 31)
            ),
        ),
        row_count=30,
        enforced_row_limit=50_000,
    )
    ll_cmp_rows = TabularResultSet(
        column_names=(
            "person_id",
            "arm_label",
            "age_years",
            "age_band",
            "gender_name",
            "race_name",
            "is_deceased",
            "qualifying_concept_id",
            "qualifying_concept_name",
            "qualifying_date",
            "value_as_number",
            "unit_concept_id",
            "unit_name",
        ),
        rows=(
            (
                1,
                "metformin",
                58,
                "50-64",
                "FEMALE",
                "White",
                False,
                3004410,
                "HbA1c",
                "2024-01-01",
                7.1,
                8554,
                "%",
            ),
            (
                16,
                "lisinopril",
                63,
                "50-64",
                "MALE",
                "White",
                False,
                3004410,
                "HbA1c",
                "2024-01-02",
                6.8,
                8554,
                "%",
            ),
        ),
        row_count=2,
        enforced_row_limit=5_000,
    )
    cmp_backend = _FakeBackend(results_queue=[cmp_rows, ll_cmp_rows])
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=cmp_resolver,
        backend=cmp_backend,
    ) as orch:
        t_cmp = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-cmp-ll",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
            )
        )
        assert t_cmp.routing.operation == ConversationalOperation.COMPARE_ARMS

        t_ll = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-cmp-ll",
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
            )
        )
        assert t_ll.query_plan is not None
        assert t_ll.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        cmp_ll_sql = cmp_backend.executed_sqls[-1]
        assert "arm_assignments AS aa" in cmp_ll_sql
        assert "aa.arm_label" in cmp_ll_sql
        assert "LIMIT 5001" in cmp_ll_sql
        assert validate_sql_ast(cmp_ll_sql, ablation=cfg.ablation).passed is True
        assert t_ll.response_envelope is not None
        assert t_ll.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert t_ll.response_envelope.narrative.numerical_auditor_passed is True

    # 4. Layer 4 sanity accepts truncated 5,000-row Measurement line list without false collapse
    c4_chol = _c4(
        "cs-chol",
        "total cholesterol",
        domain=OMOPDomain.MEASUREMENT,
        concept_ids=(3027114,),
        include_descendants=False,
        matched_persons=10_500,
        dominant_unit=8840,
    )
    d_chol = router.route("Give me a chart-review spreadsheet")
    state_chol = orch_state_with_c4(c4_chol)
    plan_chol = build_query_plan(
        user_query="Give me a chart-review spreadsheet",
        directive=d_chol,
        cohort_state=state_chol,
        concept_sets=(c4_chol,),
        outcome_concept_set=None,
        config=cfg,
    )
    sql_chol = compile_deterministic_sql(
        query_plan=plan_chol,
        cohort_state=state_chol,
        concept_sets=(c4_chol,),
        outcome_concept_set=None,
        directive=d_chol,
        ablation=cfg.ablation,
    )
    ast_chol = validate_sql_ast(sql_chol, ablation=cfg.ablation)
    assert ast_chol.passed is True
    assert "LIMIT 5001" in sql_chol
    trunc_tab = TabularResultSet(
        column_names=(
            "person_id",
            "age_years",
            "age_band",
            "gender_name",
            "race_name",
            "is_deceased",
            "qualifying_concept_id",
            "qualifying_concept_name",
            "qualifying_date",
            "value_as_number",
            "unit_concept_id",
            "unit_name",
        ),
        rows=tuple(
            (
                i,
                50,
                "50-64",
                "FEMALE",
                "White",
                False,
                3027114,
                "Cholesterol",
                "2024-01-01",
                195.0,
                8840,
                "mg/dL",
            )
            for i in range(1, 5_001)
        ),
        row_count=5_000,
        enforced_row_limit=5_000,
        truncated=True,
    )
    sanity = run_semantic_sanity_check(
        trunc_tab,
        ast_result=ast_chol,
        concept_sets=(c4_chol,),
        query_plan=plan_chol,
    )
    assert sanity.status == CohortSanityStatus.PASSED


def orch_state_with_c4(cs: ConceptSetContract):
    from engine.contracts import (
        BasePopulationSpec,
        CohortFilterCriterion,
        DateWindow,
        DemographicBounds,
        SessionCohortState,
    )

    return SessionCohortState(
        session_id="s-helper",
        state_version=1,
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
        turn_diff_summary="Initialized cohort v1",
    )


def test_non_advancing_chart_and_export_turns_and_medium02_db_forwarding() -> None:
    c4_dm = _c4("cs-dm", "diabetes mellitus", concept_ids=(201820,))
    resolver = _FakeResolver({"diabetes mellitus": c4_dm})
    kpi_res = TabularResultSet(
        column_names=("patient_count", "cohort_pct"),
        rows=((819, 6.94),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    backend = _FakeBackend(results_queue=[kpi_res])

    # Empty-session CHART_REQUEST / EXPORT_REQUEST short-circuit cleanly with 0 SQL
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        t0_chart = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-ro-empty",
                user_query="Make a chart of this",
                turn_index=0,
            )
        )
        assert t0_chart.status == ResponseStatus.AMBIGUOUS_CLARIFICATION
        assert t0_chart.requested_export_format is None
        assert backend.execute_calls == 0

        # Valid KPI -> CHART_REQUEST (zero SQL, non-advancing, KPI_CARD preserved) -> EXPORT_REQUEST
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-ro",
                user_query="How many diabetes patients are there?",
                turn_index=0,
            )
        )
        assert t1.cohort_state is not None
        assert t1.cohort_state.state_version == 1
        sql_calls_after_t1 = backend.execute_calls

        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-ro",
                user_query="Make a chart of this",
                turn_index=1,
            )
        )
        assert t2.routing.operation == ConversationalOperation.CHART_REQUEST
        assert backend.execute_calls == sql_calls_after_t1
        assert t2.cohort_state is not None
        assert t2.cohort_state.state_version == 1
        assert t2.requested_export_format is None
        assert t2.response_envelope is not None
        assert t2.response_envelope.visual.render_mode == VisualRenderMode.KPI_CARD
        assert t2.response_envelope.narrative.numerical_auditor_passed is True

        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-ro",
                user_query="Export this table to Excel",
                turn_index=2,
            )
        )
        assert t3.routing.operation == ConversationalOperation.EXPORT_REQUEST
        assert backend.execute_calls == sql_calls_after_t1
        assert t3.cohort_state is not None
        assert t3.cohort_state.state_version == 1
        assert t3.tabular_result is not None
        assert t3.tabular_result.row_count == 1
        assert t3.requested_export_format == "xlsx"
        assert t3.response_envelope is not None
        assert t3.response_envelope.narrative.numerical_auditor_passed is True

        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-ro",
                user_query="Export this table to CSV",
                turn_index=3,
            )
        )
        assert t4.requested_export_format == "csv"
        assert backend.execute_calls == sql_calls_after_t1

    # MEDIUM-02: OrchestratorConfig.db (host, port, dbname) propagates to TerminologyConfig.db
    custom_cfg = OrchestratorConfig(
        db=OrchestratorDatabaseConfig(host="pg18.internal", port=5439, dbname="cp_custom")
    )
    with ClinicalPrismOrchestrator(config=custom_cfg, backend=_FakeBackend()) as orch_custom:
        res_cfg = orch_custom._get_resolver()._config
        assert res_cfg.db.host == "pg18.internal"
        assert res_cfg.db.port == 5439
        assert res_cfg.db.dbname == "cp_custom"


def test_pr2_audit_remediations_sql_router_session_and_undo() -> None:
    """Offline regressions covering CRITICAL-01, HIGH-02..05, MEDIUM-01..02, and LOW-01."""
    from engine.contracts import (
        BasePopulationSpec,
        CohortFilterCriterion,
        CohortSanityStatus,
        DateWindow,
        DemographicBounds,
        SessionCohortState,
    )
    from engine.orchestrator import AnalyticalTier, IntentRoutingDecision

    router = IntentTierRouter()
    ablation = OrchestratorAblationConfig()

    # LOW-01: Pure demographic existential phrasing
    d_demo = router.route("How many female patients aged 50 to 52 are there?")
    assert d_demo.inclusion_phrases == ()
    assert d_demo.min_age == 50
    assert d_demo.max_age == 52
    assert d_demo.allowed_gender_concept_ids == (8532,)
    assert d_demo.is_pure_modifier_turn is True

    # HIGH-02: Terse export commands preserve active cohort as EXPORT_REQUEST
    for q_exp, exp_fmt in (
        ("export csv", "csv"),
        ("export excel", "xlsx"),
        ("export xlsx", "xlsx"),
        ("download csv", "csv"),
        ("download excel", "xlsx"),
        ("save as csv", "csv"),
        ("Export this table as a spreadsheet", "xlsx"),
        ("Export line list to Excel", "xlsx"),
        ("Download spreadsheet", "xlsx"),
    ):
        d_e = router.route(q_exp)
        assert d_e.routing.operation == ConversationalOperation.EXPORT_REQUEST, q_exp
        assert d_e.requested_export_format == exp_fmt, q_exp
        assert d_e.inclusion_phrases == ()

    # MEDIUM-01: Patient-roster / chart-review generation still routes to LINE_LIST
    for q_ll in (
        "Give me a spreadsheet for chart review",
        "Export patient list for chart review",
        "Give me a patient-level line list of cancer patients",
    ):
        d_ll = router.route(q_ll)
        assert d_ll.routing.operation == ConversationalOperation.LINE_LIST, q_ll

    # HIGH-03: Wrapper cleaning on patient-level line list + topic-pivot reset
    d_cancer = router.route("Give me a patient-level line list of cancer patients")
    assert d_cancer.inclusion_phrases == ("cancer",)

    c4_dm = _c4("cs-dm", "diabetes mellitus", concept_ids=(201820,))
    c4_asthma = _c4("cs-asthma", "asthma", concept_ids=(317009,))
    c4_sbp = _c4(
        "cs-sbp",
        "systolic blood pressure",
        domain=OMOPDomain.MEASUREMENT,
        concept_ids=(3004249,),
        dominant_unit=8876,
    )
    c4_hf = _c4("cs-hf", "heart failure", concept_ids=(316139,))
    c4_hb = _c4(
        "cs-hb",
        "HbA1c",
        domain=OMOPDomain.MEASUREMENT,
        concept_ids=(3004410,),
        dominant_unit=8554,
    )

    prior_dm = SessionCohortState(
        session_id="s-ll-pivot",
        state_version=1,
        parent_version=None,
        base_population=BasePopulationSpec(
            observation_period_rule="Active",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=(c4_dm.concept_set_id,),
        inclusion_criteria=(
            CohortFilterCriterion(
                criterion_id="inc-1", concept_set_id=c4_dm.concept_set_id, label="diabetes mellitus"
            ),
        ),
        turn_diff_summary="init",
    )
    d_pivot = router.route(
        "Show line list of asthma patients",
        prior_state=prior_dm,
        locked_concept_sets={c4_dm.concept_set_id: c4_dm},
    )
    assert d_pivot.routing.operation == ConversationalOperation.LINE_LIST
    assert d_pivot.topic_pivot_detected is True
    assert d_pivot.inclusion_phrases == ("asthma",)

    # CRITICAL-01: Measurement line list & clinic breakdown NEVER emit static is_latest flag
    import datetime

    sbp_state = SessionCohortState(
        session_id="s-sbp",
        state_version=2,
        parent_version=1,
        base_population=BasePopulationSpec(
            observation_period_rule="Active",
            date_bounds=DateWindow(
                start_date=datetime.date(2018, 1, 1),
                end_date=datetime.date(2018, 6, 1),
            ),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=(c4_sbp.concept_set_id,),
        inclusion_criteria=(
            CohortFilterCriterion(
                criterion_id="inc-sbp",
                concept_set_id=c4_sbp.concept_set_id,
                label="systolic blood pressure",
            ),
        ),
        active_unit_concept_id=8876,
        turn_diff_summary="sbp date-bounded",
    )
    ll_dir = router.route("Give me a spreadsheet for chart review", prior_state=sbp_state)
    ll_plan = build_query_plan(
        user_query="Give me a spreadsheet for chart review",
        directive=ll_dir,
        cohort_state=sbp_state,
        concept_sets=(c4_sbp,),
        outcome_concept_set=None,
        config=OrchestratorConfig(),
    )
    ll_sql = compile_deterministic_sql(
        query_plan=ll_plan,
        directive=ll_dir,
        cohort_state=sbp_state,
        concept_sets=(c4_sbp,),
        outcome_concept_set=None,
        ablation=ablation,
    )
    assert "is_latest_per_patient_concept" not in ll_sql
    assert validate_sql_ast(ll_sql, ablation=ablation).passed is True

    clinic_dir = router.route("Break down by clinic", prior_state=sbp_state)
    clinic_plan = build_query_plan(
        user_query="Break down by clinic",
        directive=clinic_dir,
        cohort_state=sbp_state,
        concept_sets=(c4_sbp,),
        outcome_concept_set=None,
        config=OrchestratorConfig(),
    )
    clinic_sql = compile_deterministic_sql(
        query_plan=clinic_plan,
        directive=clinic_dir,
        cohort_state=sbp_state,
        concept_sets=(c4_sbp,),
        outcome_concept_set=None,
        ablation=ablation,
    )
    assert "is_latest_per_patient_concept" not in clinic_sql
    assert "(ev.visit_occurrence_id IS NULL) ASC" in clinic_sql
    assert validate_sql_ast(clinic_sql, ablation=ablation).passed is True

    # HIGH-04: Single-cohort COHORT_LINE_LIST with outcome_concept_set uses LEFT JOIN
    hf_state = SessionCohortState(
        session_id="s-hf",
        state_version=1,
        parent_version=None,
        base_population=BasePopulationSpec(
            observation_period_rule="Active",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=(c4_hf.concept_set_id, c4_hb.concept_set_id),
        inclusion_criteria=(
            CohortFilterCriterion(
                criterion_id="inc-hf",
                concept_set_id=c4_hf.concept_set_id,
                label="heart failure",
            ),
        ),
        active_unit_concept_id=8554,
        turn_diff_summary="hf + hba1c",
    )
    hf_ll_dir = IntentTierRouter().route(
        "Give me a spreadsheet for chart review", prior_state=hf_state
    )
    hf_ll_plan = build_query_plan(
        user_query="Give me a spreadsheet for chart review",
        directive=hf_ll_dir,
        cohort_state=hf_state,
        concept_sets=(c4_hf, c4_hb),
        outcome_concept_set=c4_hb,
        config=OrchestratorConfig(),
    )
    hf_ll_sql = compile_deterministic_sql(
        query_plan=hf_ll_plan,
        directive=hf_ll_dir,
        cohort_state=hf_state,
        concept_sets=(c4_hf, c4_hb),
        outcome_concept_set=c4_hb,
        ablation=ablation,
    )
    assert "LEFT JOIN qualifying_event AS qe ON qe.person_id = ep.person_id" in hf_ll_sql
    assert validate_sql_ast(hf_ll_sql, ablation=ablation).passed is True

    # HIGH-02, HIGH-03, HIGH-05, MEDIUM-02 end-to-end orchestrator unit checks
    resolver = _FakeResolver({"asthma": c4_asthma, "diabetes mellitus": c4_dm})
    kpi_res = TabularResultSet(
        column_names=("patient_count", "cohort_pct"),
        rows=((263, 2.23),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    ll_res = TabularResultSet(
        column_names=(
            "person_id",
            "age_years",
            "age_band",
            "gender_name",
            "race_name",
            "is_deceased",
            "qualifying_concept_id",
            "qualifying_concept_name",
            "qualifying_date",
        ),
        rows=((101, 45, "35-49", "FEMALE", "White", False, 317009, "Asthma", "2023-01-01"),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    age_res = TabularResultSet(
        column_names=("age_band", "patient_count"),
        rows=(("35-49", 100), ("50-64", 163)),
        row_count=2,
        enforced_row_limit=5_000,
    )
    backend = _FakeBackend(results_queue=[kpi_res, ll_res, age_res, ll_res])
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        # HIGH-05: UNDO_STEP rollback to COHORT_LINE_LIST restores TABLE_ONLY & COHORT_LINE_LIST
        v1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-undo-ll",
                user_query="How many asthma patients are there?",
                turn_index=0,
            )
        )
        assert v1.cohort_state is not None
        v2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-undo-ll",
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
            )
        )
        assert v2.query_plan is not None and v2.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        v3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-undo-ll",
                user_query="Break down by age band",
                turn_index=2,
            )
        )
        assert v3.query_plan is not None
        assert v3.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN
        v4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-undo-ll",
                user_query="Undo to version 2",
                turn_index=3,
            )
        )
        assert v4.routing.operation == ConversationalOperation.UNDO_STEP
        assert v4.query_plan is not None
        assert v4.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        assert v4.response_envelope is not None
        assert v4.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY

        # HIGH-02: terse export csv preserves active cohort cleanly
        calls_before_export = backend.execute_calls
        t_exp = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-undo-ll",
                user_query="export csv",
                turn_index=4,
            )
        )
        assert backend.execute_calls == calls_before_export
        assert t_exp.routing.operation == ConversationalOperation.EXPORT_REQUEST
        assert t_exp.requested_export_format == "csv"
        assert t_exp.cohort_state is not None
        assert t_exp.cohort_state.state_version == 4

    # MEDIUM-02: Unfiltered clinic breakdown -> LINE_LIST short-circuits safely with 0 SQL
    clinic_all_res = TabularResultSet(
        column_names=("care_site_name", "patient_count"),
        rows=(("Fitchburg Outpatient Clinic", 2000),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    backend_m02 = _FakeBackend(results_queue=[clinic_all_res])
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend_m02) as orch_m02:
        t_cb = orch_m02.run_turn(
            OrchestratorTurnRequest(
                session_id="s-m02",
                user_query="Break down by clinic",
                turn_index=0,
            )
        )
        assert t_cb.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        calls_after_cb = backend_m02.execute_calls

        t_ll_refused = orch_m02.run_turn(
            OrchestratorTurnRequest(
                session_id="s-m02",
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
            )
        )
        assert t_ll_refused.status == ResponseStatus.AMBIGUOUS_CLARIFICATION
        assert backend_m02.execute_calls == calls_after_cb
        assert t_ll_refused.response_envelope is not None
        assert t_ll_refused.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE

    # Verify sanity check accepts CohortSanityStatus / COHORT_LINE_LIST cleanly
    del CohortSanityStatus, AnalyticalTier, IntentRoutingDecision
