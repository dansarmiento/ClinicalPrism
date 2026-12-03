"""Hermetic offline Stage 6 orchestrator + M5B C9 TriModalResponseEnvelope tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from engine.contracts import (
    CacheMode,
    ChartType,
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    TriModalResponseEnvelope,
    VisualRenderMode,
)
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    InMemorySessionStore,
    OrchestratorTurnRequest,
    TabularResultSet,
)
from engine.orchestrator.session_state import PriorTurnSnapshot
from engine.presentation import (
    FALLBACK_AUDIT_CAVEAT,
    LLMNarrativeResponse,
    NarrativeSynthesisMode,
    PresentationConfig,
    ScriptedPresentationLLMClient,
)


def _make_c4(
    cid: str,
    span: str,
    *,
    band: ConfidenceBand = ConfidenceBand.HIGH,
    domain: OMOPDomain = OMOPDomain.CONDITION,
    concept_id: int = 201826,
    matched_persons: int = 819,
) -> ConceptSetContract:
    concepts = ()
    if band != ConfidenceBand.ABSTAIN:
        concepts = (
            GroundedConceptItem(
                concept_id=concept_id,
                vocabulary_id="SNOMED" if domain == OMOPDomain.CONDITION else "LOINC",
                domain_id=domain,
                standard_concept="S",
                concept_name=span,
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        )
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=band,
        concepts=concepts,
        resolved_descendant_count=10 if band != ConfidenceBand.ABSTAIN else 0,
        matched_distinct_person_count=0 if band == ConfidenceBand.ZERO_COHORT else matched_persons,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            (
                RRFProvenanceRecord(
                    concept_id=concept_id,
                    lexical_rank=1,
                    vector_rank=1,
                    rrf_score=0.03,
                    matched_synonym=span,
                ),
            )
            if band != ConfidenceBand.ABSTAIN
            else ()
        ),
    )


@dataclass(frozen=True)
class _Res:
    contract: ConceptSetContract


@dataclass
class _FakeResolver:
    mapping: dict[str, ConceptSetContract]

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
    ) -> _Res:
        del context_text, cache_mode
        key = phrase.strip().casefold()
        if key in self.mapping:
            return _Res(contract=self.mapping[key])
        return _Res(
            contract=_make_c4(
                "cs-abstain",
                phrase,
                band=ConfidenceBand.ABSTAIN,
                matched_persons=0,
            )
        )


@dataclass
class _FakeBackend:
    results: list[TabularResultSet] = field(default_factory=list)
    sqls: list[str] = field(default_factory=list)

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
        return {
            "Plan": {
                "Node Type": "Limit",
                "Total Cost": 500.0,
                "Plan Rows": 6,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "mart_patient_summary",
                        "Plan Rows": 6,
                        "Total Cost": 500.0,
                    }
                ],
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del row_limit
        self.sqls.append(sql_text)
        if len(self.results) > 1:
            return self.results.pop(0)
        return self.results[0]


def test_stage6_pure_demographic_plain_success_and_waterfall_parity() -> None:
    """Pure mart_patient_summary query yields plain SUCCESS, zero DQ caveats, and 6 stages."""
    backend = _FakeBackend(
        results=[
            TabularResultSet(
                column_names=("age_band", "patient_count"),
                rows=(
                    ("0-17", 2100),
                    ("18-34", 2400),
                    ("35-49", 2300),
                    ("50-64", 2200),
                    ("65-74", 1600),
                    ("75+", 1204),
                ),
                row_count=6,
                enforced_row_limit=5000,
            )
        ]
    )
    with ClinicalPrismOrchestrator(
        concept_resolver=_FakeResolver({}),
        backend=backend,
    ) as orch:
        res = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-plain",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
    assert res.status == ResponseStatus.SUCCESS
    assert res.dq_caveat_refs == ()
    assert res.prompt_tokens == 0
    assert res.completion_tokens == 0
    assert [s.stage_name for s in res.stage_waterfall] == [
        "stage1_router",
        "stage2_concept_and_state",
        "stage3_schema_linker",
        "stage4_sql_planner",
        "stage5_safety_gate",
        "stage6_handoff",
    ]
    env = res.response_envelope
    assert env is not None
    assert env.status == ResponseStatus.SUCCESS
    assert env.telemetry.dq_caveat_refs == ()
    assert env.narrative.numerical_auditor_passed is True
    assert env.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    assert env.visual.chart_spec is not None
    assert env.visual.chart_spec.chart_type == ChartType.BAR
    assert TriModalResponseEnvelope.model_validate_json(env.model_dump_json()) == env


def test_stage6_c2_domain_matching_and_presentation_caveat_escalation() -> None:
    """C2 domain caveats (Condition) and presentation caveats elevate to SUCCESS_WITH_CAVEATS."""
    resolver = _FakeResolver(
        {
            "type 2 diabetes": _make_c4("cs-t2dm", "Type 2 diabetes"),
            "t2dm": _make_c4("cs-t2dm", "T2DM"),
        }
    )
    backend = _FakeBackend(
        results=[
            TabularResultSet(
                column_names=("patient_count",),
                rows=((819,),),
                row_count=1,
                enforced_row_limit=5000,
            ),
            # Mixed measurement units on a demographic/table query with no C4 -> TABLE_ONLY + caveat
            TabularResultSet(
                column_names=("age_band", "unit_concept_id", "mean_value"),
                rows=(("18-34", 8840, 120.0), ("35-49", 8753, 6.8)),
                row_count=2,
                enforced_row_limit=5000,
            ),
            # Calendar gap + small cell + truncated on demographic query -> SUCCESS_WITH_CAVEATS
            TabularResultSet(
                column_names=("year_month", "patient_count"),
                rows=(("2024-01", 25), ("2024-03", 6)),
                row_count=2,
                enforced_row_limit=5000,
                truncated=True,
            ),
        ]
    )
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=backend) as orch:
        r_cond = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-c2",
                user_query="How many patients have T2DM?",
                turn_index=0,
            )
        )
        assert r_cond.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert r_cond.response_envelope is not None
        assert r_cond.response_envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert r_cond.dq_caveat_refs == r_cond.response_envelope.telemetry.dq_caveat_refs
        assert "warn_completeness_condition_unmapped_rate" in r_cond.dq_caveat_refs
        assert r_cond.response_envelope.visual.render_mode == VisualRenderMode.KPI_CARD

        r_mix = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-mix",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
        assert r_mix.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert r_mix.response_envelope is not None
        assert r_mix.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY

        r_gap = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-gap",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
        assert r_gap.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert r_gap.response_envelope is not None
        assert r_gap.response_envelope.structured_evidence.dataframe_profile is not None
        assert r_gap.response_envelope.structured_evidence.dataframe_profile.time_series_gap_flag


def test_stage6_short_circuits_and_explain_prior_valid_and_empty_receipt_guard() -> None:
    """Short-circuits, fresh-session EXPLAIN_PRIOR, valid EXPLAIN_PRIOR, and empty receipts."""
    resolver = _FakeResolver(
        {
            "pe": _make_c4("cs-pe", "PE", band=ConfidenceBand.AMBIGUOUS, matched_persons=100),
            "gestational diabetes": _make_c4(
                "cs-gdm", "gestational diabetes", band=ConfidenceBand.ZERO_COHORT, matched_persons=0
            ),
            "t2dm": _make_c4("cs-t2dm", "T2DM"),
        }
    )
    backend = _FakeBackend(
        results=[
            TabularResultSet(
                column_names=("patient_count",),
                rows=((819,),),
                row_count=1,
                enforced_row_limit=5000,
            )
        ]
    )
    store = InMemorySessionStore()

    with ClinicalPrismOrchestrator(
        concept_resolver=resolver, backend=backend, session_store=store
    ) as orch:
        for idx, (q, expected) in enumerate(
            [
                ("PE", ResponseStatus.AMBIGUOUS_CLARIFICATION),
                ("gestational diabetes", ResponseStatus.ZERO_COHORT),
                ("best pizza in Boston", ResponseStatus.ABSTAIN_OUT_OF_SCOPE),
                ("Explain the previous query", ResponseStatus.EXECUTION_FAILED),
            ]
        ):
            r = orch.run_turn(
                OrchestratorTurnRequest(session_id=f"sess-sc-{idx}", user_query=q, turn_index=0)
            )
            assert r.status == expected
            assert r.response_envelope is not None
            assert r.response_envelope.status == expected
            assert r.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE
            assert r.response_envelope.narrative.numerical_auditor_passed is True

        # Valid Turn 0 -> Turn 1 EXPLAIN_PRIOR
        t0 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-ep", user_query="How many patients have T2DM?", turn_index=0
            )
        )
        assert t0.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-ep", user_query="Explain the previous query", turn_index=1
            )
        )
        assert t1.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
        assert t1.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert t1.response_envelope is not None
        assert t1.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE
        assert t1.response_envelope.narrative.numerical_auditor_passed is True

        # Empty sql_receipts snapshot safety downgrade (never raises C9 ValidationError)
        snap = store.get_latest_turn_snapshot("sess-ep")
        assert snap is not None
        store.save_turn_snapshot(
            "sess-ep-corrupt",
            PriorTurnSnapshot(
                state_version=snap.state_version,
                cohort_state=snap.cohort_state,
                concept_sets=snap.concept_sets,
                sql_receipts=(),
                query_plan=snap.query_plan,
                routing=snap.routing,
            ),
        )
        t_corrupt = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-ep-corrupt",
                user_query="Explain the previous query",
                turn_index=1,
            )
        )
        assert t_corrupt.status == ResponseStatus.EXECUTION_FAILED
        assert t_corrupt.response_envelope is not None
        assert t_corrupt.response_envelope.status == ResponseStatus.EXECUTION_FAILED
        assert t_corrupt.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE


def test_stage6_presentation_llm_repair_fallback_and_token_accounting() -> None:
    """PresentationLLMClient token counts sync across TurnResult, stage6_handoff, and C9."""
    backend = _FakeBackend(
        results=[
            TabularResultSet(
                column_names=("age_band", "patient_count"),
                rows=(("0-17", 2100), ("18-34", 2400)),
                row_count=2,
                enforced_row_limit=5000,
            )
        ]
    )
    cfg = PresentationConfig(narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK)

    # 1. Clean grounded LLM pass
    llm_ok = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort age groups 0-17 (2,100) and 18-34 (2,400) totaled 2 rows.",
                prompt_tokens=60,
                completion_tokens=20,
            )
        ]
    )
    with ClinicalPrismOrchestrator(
        concept_resolver=_FakeResolver({}),
        backend=backend,
        presentation_llm_client=llm_ok,
        presentation_config=cfg,
    ) as orch:
        r_ok = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-1",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
    assert r_ok.status == ResponseStatus.SUCCESS
    assert r_ok.prompt_tokens == 60
    assert r_ok.completion_tokens == 20
    assert r_ok.response_envelope is not None
    assert r_ok.response_envelope.telemetry.prompt_tokens == 60
    assert r_ok.stage_waterfall[-1].prompt_tokens == 60

    # 2. Ungrounded LLM -> 1-pass repair succeeds
    llm_rep = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort had 9,999 patients.",
                prompt_tokens=50,
                completion_tokens=15,
            )
        ],
        repair_responses=[
            LLMNarrativeResponse(
                summary_markdown="Age band 18-34 had 2,400 patients and 0-17 had 2,100.",
                prompt_tokens=40,
                completion_tokens=15,
            )
        ],
    )
    with ClinicalPrismOrchestrator(
        concept_resolver=_FakeResolver({}),
        backend=backend,
        presentation_llm_client=llm_rep,
        presentation_config=cfg,
    ) as orch:
        r_rep = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-2",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
    assert r_rep.prompt_tokens == 90
    assert r_rep.completion_tokens == 30
    assert r_rep.response_envelope is not None
    assert r_rep.response_envelope.telemetry.prompt_tokens == 90

    # 3. Failed repair -> fail-closed deterministic fallback + caveat banner -> SUCCESS_WITH_CAVEATS
    llm_fail = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort had 9,999 patients.",
                prompt_tokens=40,
                completion_tokens=10,
            )
        ],
        repair_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort still had 8,888 patients.",
                prompt_tokens=35,
                completion_tokens=10,
            )
        ],
    )
    with ClinicalPrismOrchestrator(
        concept_resolver=_FakeResolver({}),
        backend=backend,
        presentation_llm_client=llm_fail,
        presentation_config=cfg,
    ) as orch:
        r_fb = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-llm-3",
                user_query="Break down by age band",
                turn_index=0,
            )
        )
    assert r_fb.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert r_fb.prompt_tokens == 75
    assert r_fb.response_envelope is not None
    assert r_fb.response_envelope.narrative.numerical_auditor_passed is True
    assert FALLBACK_AUDIT_CAVEAT in r_fb.response_envelope.narrative.caveat_banners
    assert r_fb.total_latency_ms == r_fb.response_envelope.telemetry.total_latency_ms


def test_stage6_measurement_summary_narrative_and_latency_sync_across_all_exits() -> None:
    """Prove HIGH-01 narrative alignment and LOW-01 latency equality across all 3 exit paths."""
    resolver = _FakeResolver(
        {
            "diabetes mellitus": _make_c4("cs-dm", "Type 2 diabetes mellitus"),
            "blood pressure": _make_c4(
                "cs-bp",
                "Systolic blood pressure",
                domain=OMOPDomain.MEASUREMENT,
                concept_id=3004249,
            ),
            "pe": _make_c4("cs-pe", "PE", band=ConfidenceBand.AMBIGUOUS, matched_persons=100),
        }
    )
    bp_backend = _FakeBackend(
        results=[
            TabularResultSet(
                column_names=(
                    "measurement_name",
                    "unit_name",
                    "patient_count",
                    "mean_value",
                    "median_value",
                ),
                rows=(
                    ("Systolic blood pressure", "mmHg", 819, 114.94, 114.0),
                    ("Diastolic blood pressure", "mmHg", 819, 77.42, 77.0),
                ),
                row_count=2,
                enforced_row_limit=5000,
            )
        ]
    )
    with ClinicalPrismOrchestrator(concept_resolver=resolver, backend=bp_backend) as orch:
        # Exit 1: Stage 5/5B completion (MEASUREMENT_SUMMARY)
        r_bp = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-bp-unit",
                user_query="What is the average blood pressure for patients with diabetes?",
                turn_index=0,
            )
        )
        assert r_bp.response_envelope is not None
        assert r_bp.total_latency_ms == r_bp.response_envelope.telemetry.total_latency_ms
        assert r_bp.response_envelope.visual.chart_spec is not None
        assert r_bp.response_envelope.visual.chart_spec.y_field == "mean_value"
        assert "114.94" in r_bp.response_envelope.narrative.summary_markdown
        assert "77.42" in r_bp.response_envelope.narrative.summary_markdown

        # Exit 2: EXPLAIN_PRIOR
        r_ep = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-bp-unit",
                user_query="Explain the previous query",
                turn_index=1,
            )
        )
        assert r_ep.response_envelope is not None
        assert r_ep.total_latency_ms == r_ep.response_envelope.telemetry.total_latency_ms

        # Exit 3: Phase 3 short-circuit
        r_sc = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-sc-latency",
                user_query="PE",
                turn_index=0,
            )
        )
        assert r_sc.response_envelope is not None
        assert r_sc.total_latency_ms == r_sc.response_envelope.telemetry.total_latency_ms
