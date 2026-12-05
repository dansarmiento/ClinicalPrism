"""Control Plane & 6-Stage Directed Orchestration Graph (Milestone M4)."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import (
    CohortSanityStatus,
    ConceptSetContract,
    DQAuditSummary,
    DQCaveat,
    DQStatus,
    OMOPDomain,
    ResponseStatus,
    SemanticMetadataCatalog,
    SessionCohortState,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatisticalComputeResult,
)
from engine.orchestrator.config import OrchestratorConfig, SQLGenerationMode
from engine.orchestrator.llm import OrchestratorLLMClient
from engine.orchestrator.local_llm import (
    LocalLLMResponseError,
    LocalLLMTimeoutError,
    LocalLLMUnavailableError,
    LocalOpenAICompatLLMClient,
)
from engine.orchestrator.router import IntentTierRouter, TurnDirective
from engine.orchestrator.safety_gate import (
    ExecutionBackend,
    FourLayerSafetyGate,
    PostgresExecutionBackend,
)
from engine.orchestrator.schema_linker import (
    SchemaExemplarLinker,
    load_semantic_catalog,
)
from engine.orchestrator.session_state import (
    InMemorySessionStore,
    PriorTurnSnapshot,
    SessionCohortStateManager,
    SessionStore,
)
from engine.orchestrator.sql_planner import (
    build_query_plan,
    compile_deterministic_sql,
    refine_sql_deterministically,
)
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    AttemptDiagnostic,
    ConversationalOperation,
    IntentRoutingDecision,
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    PlanMode,
    StageLLMCallRecord,
    TabularResultSet,
    TurnLLMTelemetry,
)
from engine.orchestrator.visit_grounder import ground_visit_phrase
from engine.presentation import (
    NarrativeSynthesisMode,
    PresentationConfig,
    PresentationLLMClient,
    PresentationRequest,
    assemble_trimodal_response,
)
from engine.terminology import (
    ConceptResolver,
    TerminologyConfig,
    TerminologyLLMClient,
    load_environment_manifest,
)
from engine.terminology.config import MANIFESTS_DIR, TerminologyDatabaseConfig

DEFAULT_DQ_AUDIT_PATH = MANIFESTS_DIR / "dq_audit_summary.json"

_TABLE_TO_DOMAIN: dict[str, OMOPDomain] = {
    "mart_conditions": OMOPDomain.CONDITION,
    "condition_occurrence": OMOPDomain.CONDITION,
    "condition_era": OMOPDomain.CONDITION,
    "mart_procedures": OMOPDomain.PROCEDURE,
    "procedure_occurrence": OMOPDomain.PROCEDURE,
    "mart_measurements": OMOPDomain.MEASUREMENT,
    "measurement": OMOPDomain.MEASUREMENT,
    "mart_observations": OMOPDomain.OBSERVATION,
    "observation": OMOPDomain.OBSERVATION,
    "mart_drug_exposures": OMOPDomain.DRUG,
    "drug_exposure": OMOPDomain.DRUG,
    "drug_era": OMOPDomain.DRUG,
    "mart_encounters": OMOPDomain.VISIT,
    "visit_occurrence": OMOPDomain.VISIT,
    "device_exposure": OMOPDomain.DEVICE,
}


def load_dq_audit_summary(path: Path | None = None) -> DQAuditSummary | None:
    """Load frozen C2 DQAuditSummary read-only when present on disk."""
    target = path or DEFAULT_DQ_AUDIT_PATH
    if not target.exists():
        return None
    return DQAuditSummary.model_validate_json(target.read_text(encoding="utf-8"))


_POPULATION_WIDE_CUE_RE = re.compile(
    r"\b(?:all\s+patients|total\s+(?:patients|population|cohort)|"
    r"entire\s+(?:cohort|dataset|population)|overall\s+(?:population|cohort|patients)|"
    r"patient\s+population|population\s+size|cohort\s+size|"
    r"how\s+many\s+(?:total\s+)?patients\s+(?:do\s+we\s+have|(?:are\s+)?(?:in|there|overall|total))|"
    r"(?:average|mean|median)\s+(?:age|length\s+of\s+stay)\s+(?:of|among)\s+(?:the\s+)?patients|"
    r"(?:overall|hospital|cohort|population|30[- ]?day(?:\s+inpatient)?)?\s*"
    r"(?:mortality|death|readmission)\s+rate|"
    r"demographics\s+of\s+the\s+(?:cohort|dataset|population))\b",
    re.IGNORECASE,
)


def _select_relevant_dq_caveats(
    dq_summary: DQAuditSummary | None,
    concept_sets: Sequence[ConceptSetContract],
    sql_receipts: Sequence[SQLSafetyExecutionReceipt] = (),
) -> tuple[DQCaveat, ...]:
    if dq_summary is None:
        return ()
    active_domains: set[OMOPDomain] = {
        item.domain_id for cs in concept_sets for item in cs.concepts if not item.is_excluded
    }
    for rcpt in sql_receipts:
        for tbl in rcpt.referenced_tables:
            bare = tbl.strip().casefold().split(".")[-1]
            dom = _TABLE_TO_DOMAIN.get(bare)
            if dom is not None:
                active_domains.add(dom)
    if not active_domains:
        return ()
    selected: list[DQCaveat] = []
    seen_ids: set[str] = set()
    for cav in dq_summary.caveats:
        if (
            cav.severity == DQStatus.WARN
            and cav.domain in active_domains
            and cav.caveat_id not in seen_ids
        ):
            selected.append(cav)
            seen_ids.add(cav.caveat_id)
    return tuple(selected)


def _select_relevant_dq_caveat_refs(
    dq_summary: DQAuditSummary | None,
    concept_sets: Sequence[ConceptSetContract],
    sql_receipts: Sequence[SQLSafetyExecutionReceipt] = (),
) -> tuple[str, ...]:
    return tuple(
        cav.caveat_id for cav in _select_relevant_dq_caveats(dq_summary, concept_sets, sql_receipts)
    )


def _dispatch_stage5b_analytics(
    *,
    query_plan: AnalyticalQueryPlan,
    cohort_state: SessionCohortState,
    tabular_result: TabularResultSet,
    query_hash: str,
    sql_generation_mode: SQLGenerationMode = SQLGenerationMode.DETERMINISTIC_FIRST,
) -> tuple[StatisticalComputeResult, ...]:
    """Adapt Stage 5 TabularResultSet + AnalyticalQueryPlan into engine/analytics C7 outputs."""
    cols_lower = {c.casefold(): c for c in tabular_result.column_names}
    mode = query_plan.plan_mode
    expected_groups = tuple(arm.label for arm in cohort_state.comparison_arms)

    if mode == PlanMode.TREATMENT_PATHWAY_EXTRACT:
        req = StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=query_hash,
            column_names=tabular_result.column_names,
            rows=tabular_result.rows,
        )
        return compute_statistical_results(req)

    if mode == PlanMode.SURVIVAL_EXTRACT:
        req = StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=query_hash,
            column_names=tabular_result.column_names,
            rows=tabular_result.rows,
            expected_groups=expected_groups,
        )
        return compute_statistical_results(req)

    if mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT:
        req = StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=query_hash,
            column_names=tabular_result.column_names,
            rows=tabular_result.rows,
            expected_groups=expected_groups,
        )
        return compute_statistical_results(req)

    if mode == PlanMode.TEMPORAL_TREND:
        req = StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=query_hash,
            column_names=tabular_result.column_names,
            rows=tabular_result.rows,
        )
        return compute_statistical_results(req)

    if mode == PlanMode.COMPARE_ARMS_EXTRACT:
        group_col = cols_lower.get("arm_label") or cols_lower.get("arm_id")
        if "value_as_number" in cols_lower:
            val_col = cols_lower["value_as_number"]
        elif "age_years" in cols_lower:
            val_col = cols_lower["age_years"]
        elif "observation_days" in cols_lower:
            val_col = cols_lower["observation_days"]
        else:
            val_col = None
        if group_col is not None and val_col is not None:
            req = StatisticalComputeRequest(
                family=AnalyticsFamily.GROUP_COMPARISON,
                query_hash=query_hash,
                column_names=tabular_result.column_names,
                rows=tabular_result.rows,
                group_column=group_col,
                value_column=val_col,
                expected_groups=expected_groups,
            )
            return compute_statistical_results(req)
        if group_col is not None and ("outcome_label" in cols_lower or "is_deceased" in cols_lower):
            out_col = cols_lower.get("outcome_label") or cols_lower.get("is_deceased")
            req = StatisticalComputeRequest(
                family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
                query_hash=query_hash,
                column_names=tabular_result.column_names,
                rows=tabular_result.rows,
                group_column=group_col,
                outcome_column=out_col,
                expected_groups=expected_groups,
            )
            return compute_statistical_results(req)
        if sql_generation_mode == SQLGenerationMode.LLM_PRIMARY and tabular_result.row_count > 0:
            raise ValueError(
                "COMPARE_ARMS_EXTRACT result lacks recognized arm/outcome/metric columns "
                "for Stage 5B statistical compute."
            )
        return ()

    if mode == PlanMode.PATIENT_LEVEL_EXTRACT:
        if "duration_days" in cols_lower and "event_flag" in cols_lower:
            return compute_statistical_results(
                StatisticalComputeRequest(
                    family=AnalyticsFamily.SURVIVAL_ANALYSIS,
                    query_hash=query_hash,
                    column_names=tabular_result.column_names,
                    rows=tabular_result.rows,
                )
            )
        if "observation_days" in cols_lower and "is_deceased" in cols_lower:
            return compute_statistical_results(
                StatisticalComputeRequest(
                    family=AnalyticsFamily.SURVIVAL_ANALYSIS,
                    query_hash=query_hash,
                    column_names=tabular_result.column_names,
                    rows=tabular_result.rows,
                    group_column=cols_lower.get("gender_name"),
                    duration_column=cols_lower["observation_days"],
                    event_column=cols_lower["is_deceased"],
                )
            )
        if "year_month" in cols_lower:
            return compute_statistical_results(
                StatisticalComputeRequest(
                    family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
                    query_hash=query_hash,
                    column_names=tabular_result.column_names,
                    rows=tabular_result.rows,
                )
            )
        if sql_generation_mode == SQLGenerationMode.LLM_PRIMARY and tabular_result.row_count > 0:
            raise ValueError(
                "PATIENT_LEVEL_EXTRACT result lacks recognized survival/trend columns "
                "for Stage 5B statistical compute."
            )
    return ()


class ClinicalPrismOrchestrator:
    """Headless 6-stage Control Plane coordinating Stages 1-6 with Glass-Box telemetry."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig | None = None,
        concept_resolver: ConceptResolver | None = None,
        backend: ExecutionBackend | None = None,
        session_store: SessionStore | None = None,
        llm_client: OrchestratorLLMClient | None = None,
        catalog: SemanticMetadataCatalog | None = None,
        dq_audit_path: Path | None = None,
        local_files_only: bool = True,
        presentation_llm_client: PresentationLLMClient | None = None,
        presentation_config: PresentationConfig | None = None,
        terminology_llm_client: TerminologyLLMClient | None = None,
        prefer_llm_routing: bool | None = None,
        allow_deterministic_sql_rescue: bool | None = None,
        fallback_on_terminology_llm_error: bool | None = None,
    ) -> None:
        self._config = config or OrchestratorConfig()
        self._owns_resolver = concept_resolver is None
        self._resolver = concept_resolver
        self._local_files_only = local_files_only
        self._owns_backend = backend is None
        self._backend: ExecutionBackend = backend or PostgresExecutionBackend(self._config)
        self._owns_store = session_store is None
        self._store: SessionStore = session_store or InMemorySessionStore()
        self._llm_client = llm_client
        self._terminology_llm_client = terminology_llm_client
        is_local_orch = isinstance(llm_client, LocalOpenAICompatLLMClient)
        self._prefer_llm_routing = (
            is_local_orch if prefer_llm_routing is None else prefer_llm_routing
        )
        self._allow_deterministic_sql_rescue = (
            (not is_local_orch)
            if allow_deterministic_sql_rescue is None
            else allow_deterministic_sql_rescue
        )
        self._fallback_on_terminology_llm_error = (
            isinstance(terminology_llm_client, LocalOpenAICompatLLMClient)
            if fallback_on_terminology_llm_error is None
            else fallback_on_terminology_llm_error
        )
        self._router = IntentTierRouter(
            llm_client=llm_client,
            prefer_llm_routing=self._prefer_llm_routing,
        )
        self._state_mgr = SessionCohortStateManager(self._store)
        self._linker = SchemaExemplarLinker(catalog or load_semantic_catalog())
        self._safety_gate = FourLayerSafetyGate(self._config, self._backend)
        self._dq_summary = load_dq_audit_summary(dq_audit_path)
        self._presentation_llm_client = presentation_llm_client
        if presentation_config is not None:
            self._presentation_config = presentation_config
        elif isinstance(presentation_llm_client, LocalOpenAICompatLLMClient):
            self._presentation_config = PresentationConfig(
                narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
            )
        else:
            self._presentation_config = PresentationConfig()

    def _get_resolver(self) -> ConceptResolver:
        if self._resolver is None:
            resolver_kwargs: dict[str, Any] = {
                "manifest": load_environment_manifest(),
                "config": TerminologyConfig(
                    db=TerminologyDatabaseConfig(
                        host=self._config.db.host,
                        port=self._config.db.port,
                        dbname=self._config.db.dbname,
                    )
                ),
                "local_files_only": self._local_files_only,
            }
            if self._terminology_llm_client is not None:
                resolver_kwargs["llm_client"] = self._terminology_llm_client
            if self._fallback_on_terminology_llm_error:
                resolver_kwargs["fallback_on_llm_error"] = True
            self._resolver = ConceptResolver(**resolver_kwargs)
        return self._resolver

    def close(self) -> None:
        if self._owns_store:
            self._store.close()
        if self._owns_backend and hasattr(self._backend, "close"):
            self._backend.close()
        if self._owns_resolver and self._resolver is not None:
            self._resolver.close()

    def __enter__(self) -> ClinicalPrismOrchestrator:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def dq_audit_summary(self) -> DQAuditSummary | None:
        """Read-only accessor for the loaded C2 DQAuditSummary."""
        return self._dq_summary

    def list_session_versions(self, session_id: str) -> tuple[SessionCohortState, ...]:
        """Read-only accessor listing C5 SessionCohortState versions for a session."""
        return self._store.list_versions(session_id)

    def get_turn_snapshot(self, session_id: str, state_version: int) -> PriorTurnSnapshot | None:
        """Read-only accessor retrieving a PriorTurnSnapshot for a session version."""
        return self._store.get_turn_snapshot(session_id, state_version)

    def _local_llm_clients(self) -> tuple[LocalOpenAICompatLLMClient, ...]:
        seen: set[int] = set()
        clients: list[LocalOpenAICompatLLMClient] = []
        for candidate in (
            self._llm_client,
            self._terminology_llm_client,
            self._presentation_llm_client,
        ):
            if isinstance(candidate, LocalOpenAICompatLLMClient) and id(candidate) not in seen:
                seen.add(id(candidate))
                clients.append(candidate)
        return tuple(clients)

    def _build_turn_llm_telemetry(
        self,
        *,
        calls: tuple[StageLLMCallRecord, ...],
        guardrail_fallback_count: int,
    ) -> TurnLLMTelemetry:
        is_agentic = (
            self._config.ablation.sql_generation_mode == SQLGenerationMode.LLM_PRIMARY
            and (
                self._llm_client is not None
                or self._terminology_llm_client is not None
                or self._presentation_llm_client is not None
            )
        )
        active_model: str | None = None
        for client in (
            self._llm_client,
            self._terminology_llm_client,
            self._presentation_llm_client,
        ):
            if client is not None and hasattr(client, "model_id"):
                active_model = str(client.model_id)
                break
        if active_model is None and calls:
            active_model = calls[0].model_id
        thinking_calls = sum(1 for c in calls if c.thinking_enabled)
        fast_calls = len(calls) - thinking_calls
        return TurnLLMTelemetry(
            execution_mode="agentic" if is_agentic else "deterministic",
            model_id=active_model,
            fast_call_count=fast_calls,
            thinking_call_count=thinking_calls,
            thinking_escalated=thinking_calls > 0,
            guardrail_fallback_count=guardrail_fallback_count,
            calls=calls,
        )

    def _build_offline_failure_result(
        self,
        *,
        request: OrchestratorTurnRequest,
        trace_id: str,
        turn_start: float,
        exc: LocalLLMUnavailableError | LocalLLMTimeoutError,
        prior_state: SessionCohortState | None,
        routing: IntentRoutingDecision | None,
        waterfall: list[StageTelemetryEntry],
        total_prompt_tokens: int,
        total_completion_tokens: int,
        drained_calls: tuple[StageLLMCallRecord, ...],
        guardrail_fallback_count: int,
    ) -> OrchestratorTurnResult:
        eff_routing = routing or IntentRoutingDecision(
            operation=request.explicit_operation or ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.0,
            routing_rationale="Turn aborted due to unavailable or timed-out local LLM endpoint.",
            used_llm=False,
        )
        fail_reason = (
            f"{exc} Verify the external local LLM server is running and reachable, "
            "or switch to Deterministic mode in the Inspector."
        )
        s6_start = time.perf_counter()
        rec_pt = sum(c.prompt_tokens for c in drained_calls)
        rec_ct = sum(c.completion_tokens for c in drained_calls)
        eff_pt = max(total_prompt_tokens, rec_pt)
        eff_ct = max(total_completion_tokens, rec_ct)
        pres_res = assemble_trimodal_response(
            PresentationRequest(
                response_id=f"resp-{trace_id}",
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                user_query=request.user_query,
                status=ResponseStatus.EXECUTION_FAILED,
                concept_sets=(),
                cohort_state=prior_state,
                sql_receipts=(),
                total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                prompt_tokens=eff_pt,
                completion_tokens=eff_ct,
                short_circuit_reason=fail_reason,
                config=PresentationConfig(),
            ),
            llm_client=None,
        )
        s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage6_handoff",
                latency_ms=s6_ms,
                prompt_tokens=0,
                completion_tokens=0,
            )
        )
        total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
        synced_envelope = pres_res.envelope.model_copy(
            update={
                "telemetry": pres_res.envelope.telemetry.model_copy(
                    update={
                        "total_latency_ms": total_ms,
                        "prompt_tokens": max(pres_res.envelope.telemetry.prompt_tokens, eff_pt),
                        "completion_tokens": max(
                            pres_res.envelope.telemetry.completion_tokens, eff_ct
                        ),
                    }
                )
            }
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.EXECUTION_FAILED,
            routing=eff_routing,
            query_plan=None,
            cohort_state=prior_state,
            concept_sets=(),
            sql_receipts=(),
            tabular_result=None,
            stage_waterfall=tuple(waterfall),
            dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
            total_latency_ms=total_ms,
            prompt_tokens=eff_pt,
            completion_tokens=eff_ct,
            short_circuit_reason=fail_reason,
            response_envelope=synced_envelope,
            llm_telemetry=self._build_turn_llm_telemetry(
                calls=drained_calls,
                guardrail_fallback_count=guardrail_fallback_count,
            ),
        )

    def run_turn(self, request: OrchestratorTurnRequest) -> OrchestratorTurnResult:
        """Execute Stages 1-6 for a single conversational turn with full telemetry."""
        local_clients = self._local_llm_clients()
        for client in local_clients:
            client.reset_turn_calls()

        def _drain_all_calls() -> tuple[StageLLMCallRecord, ...]:
            collected: list[StageLLMCallRecord] = []
            for client in local_clients:
                collected.extend(client.drain_turn_calls())
            return tuple(collected)

        def _recorded_token_totals() -> tuple[int, int]:
            pt_sum = 0
            ct_sum = 0
            for client in local_clients:
                for rec in client.peek_turn_calls():
                    pt_sum += rec.prompt_tokens
                    ct_sum += rec.completion_tokens
            return pt_sum, ct_sum

        def _mark_fallback(stage_name: str) -> None:
            for client in local_clients:
                client.mark_last_call_guardrail_fallback(stage_name)

        turn_start = time.perf_counter()
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        waterfall: list[StageTelemetryEntry] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        guardrail_fallback_count = 0
        prior_state = self._store.get_latest_state(request.session_id)
        directive: TurnDirective | None = None

        try:
            # ------------------------------------------------------------------
            # Stage 1: Intent & Analytical Tier Router
            # ------------------------------------------------------------------
            s1_start = time.perf_counter()
            s1_rec_pt0, s1_rec_ct0 = _recorded_token_totals()
            locked_c4 = self._store.get_locked_concept_sets(request.session_id)
            directive = self._router.route(
                request.user_query,
                prior_state=prior_state,
                locked_concept_sets=locked_c4,
                explicit_operation=request.explicit_operation,
                requested_undo_version=request.target_undo_version,
            )
            if directive.llm_guardrail_fallback:
                guardrail_fallback_count += 1
                _mark_fallback("stage1_router")
            s1_ms = round((time.perf_counter() - s1_start) * 1000.0, 3)
            s1_rec_pt1, s1_rec_ct1 = _recorded_token_totals()
            s1_pt = max(directive.prompt_tokens, s1_rec_pt1 - s1_rec_pt0)
            s1_ct = max(directive.completion_tokens, s1_rec_ct1 - s1_rec_ct0)
            total_prompt_tokens += s1_pt
            total_completion_tokens += s1_ct
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage1_router",
                    latency_ms=s1_ms,
                    prompt_tokens=s1_pt,
                    completion_tokens=s1_ct,
                )
            )

            # Explicit Stage 1 out-of-scope refusal or non-clinical empty-span NEW_ANALYSIS guard
            has_empty_clinical_scope = (
                directive.routing.used_llm
                and directive.routing.operation == ConversationalOperation.NEW_ANALYSIS
                and not directive.inclusion_phrases
                and not directive.exclusion_phrases
                and not directive.arm_phrases
                and directive.outcome_phrase is None
                and directive.min_age is None
                and directive.max_age is None
                and not directive.allowed_gender_concept_ids
                and directive.start_date is None
                and directive.end_date is None
                and not directive.routing.breakdown_dimensions
                and directive.routing.requested_granularity is None
                and not _POPULATION_WIDE_CUE_RE.search(request.user_query)
            )
            if directive.out_of_scope or has_empty_clinical_scope:
                sc_reason = (
                    directive.routing.routing_rationale
                    if directive.out_of_scope
                    else "Request is outside the clinical OMOP cohort analytics scope."
                )
                s6_start = time.perf_counter()
                s6_rec_pt0, s6_rec_ct0 = _recorded_token_totals()
                pres_res = assemble_trimodal_response(
                    PresentationRequest(
                        response_id=f"resp-{trace_id}",
                        trace_id=trace_id,
                        session_id=request.session_id,
                        turn_index=request.turn_index,
                        user_query=request.user_query,
                        status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
                        concept_sets=(),
                        cohort_state=None,
                        sql_receipts=(),
                        total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        short_circuit_reason=sc_reason,
                        config=self._presentation_config,
                    ),
                    llm_client=self._presentation_llm_client,
                )
                if pres_res.used_deterministic_fallback:
                    guardrail_fallback_count += 1
                    _mark_fallback("stage6_handoff")
                s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
                s6_rec_pt1, s6_rec_ct1 = _recorded_token_totals()
                s6_pt = max(pres_res.llm_prompt_tokens, s6_rec_pt1 - s6_rec_pt0)
                s6_ct = max(pres_res.llm_completion_tokens, s6_rec_ct1 - s6_rec_ct0)
                total_prompt_tokens += s6_pt
                total_completion_tokens += s6_ct
                waterfall.append(
                    StageTelemetryEntry(
                        stage_name="stage6_handoff",
                        latency_ms=s6_ms,
                        prompt_tokens=s6_pt,
                        completion_tokens=s6_ct,
                    )
                )
                total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
                synced_envelope = pres_res.envelope.model_copy(
                    update={
                        "telemetry": pres_res.envelope.telemetry.model_copy(
                            update={
                                "total_latency_ms": total_ms,
                                "prompt_tokens": max(
                                    pres_res.envelope.telemetry.prompt_tokens, total_prompt_tokens
                                ),
                                "completion_tokens": max(
                                    pres_res.envelope.telemetry.completion_tokens,
                                    total_completion_tokens,
                                ),
                            }
                        )
                    }
                )
                return OrchestratorTurnResult(
                    trace_id=trace_id,
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    status=synced_envelope.status,
                    routing=directive.routing,
                    query_plan=None,
                    cohort_state=None,
                    concept_sets=(),
                    sql_receipts=(),
                    tabular_result=None,
                    stage_waterfall=tuple(waterfall),
                    dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
                    total_latency_ms=total_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    short_circuit_reason=sc_reason,
                    response_envelope=synced_envelope,
                    llm_telemetry=self._build_turn_llm_telemetry(
                        calls=_drain_all_calls(),
                        guardrail_fallback_count=guardrail_fallback_count,
                    ),
                )

            # ------------------------------------------------------------------
            # Stage 2: Versioned C5 State Machine & Locked C4 Concept Merger
            # ------------------------------------------------------------------
            s2_start = time.perf_counter()
            s2_rec_pt0, s2_rec_ct0 = _recorded_token_totals()
            s2_prompt_tokens = 0
            s2_completion_tokens = 0

            def _resolve_phrase_cb(phrase: str, context_text: str | None) -> ConceptSetContract:
                nonlocal s2_prompt_tokens, s2_completion_tokens, guardrail_fallback_count
                visit_c4 = ground_visit_phrase(
                    phrase,
                    backend=self._backend,
                    schema_arm=self._config.ablation.schema_arm,
                )
                if visit_c4 is not None:
                    return visit_c4
                resolver = self._get_resolver()
                res = resolver.resolve_phrase(
                    phrase,
                    context_text=context_text,
                    cache_mode=request.cache_mode,
                )
                s2_prompt_tokens += int(getattr(res, "prompt_tokens", 0) or 0)
                s2_completion_tokens += int(getattr(res, "completion_tokens", 0) or 0)
                if bool(getattr(res, "llm_guardrail_fallback", False)):
                    guardrail_fallback_count += 1
                    _mark_fallback("stage2_concept_and_state")
                return res.contract

            s2_res = self._state_mgr.apply_turn(
                session_id=request.session_id,
                user_query=request.user_query,
                directive=directive,
                resolve_phrase=_resolve_phrase_cb,
            )
            s2_ms = round((time.perf_counter() - s2_start) * 1000.0, 3)
            s2_rec_pt1, s2_rec_ct1 = _recorded_token_totals()
            s2_pt = max(s2_prompt_tokens, s2_rec_pt1 - s2_rec_pt0)
            s2_ct = max(s2_completion_tokens, s2_rec_ct1 - s2_rec_ct0)
            total_prompt_tokens += s2_pt
            total_completion_tokens += s2_ct
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=s2_ms,
                    prompt_tokens=s2_pt,
                    completion_tokens=s2_ct,
                )
            )

            # EXPLAIN_PRIOR fast path (zero SQL execution, returns prior provenance verbatim)
            if (
                directive.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
                and s2_res.prior_snapshot_for_explain is not None
            ):
                prior_snap = s2_res.prior_snapshot_for_explain
                s6_start = time.perf_counter()
                dq_caveats = _select_relevant_dq_caveats(
                    self._dq_summary, prior_snap.concept_sets, prior_snap.sql_receipts
                )
                base_status = (
                    ResponseStatus.SUCCESS_WITH_CAVEATS if dq_caveats else ResponseStatus.SUCCESS
                )
                reason = "EXPLAIN_PRIOR read-only snapshot returned without SQL execution."
                pres_res = assemble_trimodal_response(
                    PresentationRequest(
                        response_id=f"resp-{trace_id}",
                        trace_id=trace_id,
                        session_id=request.session_id,
                        turn_index=request.turn_index,
                        user_query=request.user_query,
                        status=base_status,
                        concept_sets=prior_snap.concept_sets,
                        cohort_state=prior_snap.cohort_state,
                        sql_receipts=prior_snap.sql_receipts,
                        dq_caveats=dq_caveats,
                        total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        short_circuit_reason=reason,
                        is_explain_prior=True,
                        plan_mode_hint=(
                            prior_snap.query_plan.plan_mode.value
                            if prior_snap.query_plan is not None
                            else None
                        ),
                        config=PresentationConfig(),
                    ),
                    llm_client=None,
                )
                s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
                waterfall.append(
                    StageTelemetryEntry(
                        stage_name="stage6_handoff",
                        latency_ms=s6_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                    )
                )
                total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
                synced_envelope = pres_res.envelope.model_copy(
                    update={
                        "telemetry": pres_res.envelope.telemetry.model_copy(
                            update={"total_latency_ms": total_ms}
                        )
                    }
                )
                return OrchestratorTurnResult(
                    trace_id=trace_id,
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    status=synced_envelope.status,
                    routing=directive.routing,
                    query_plan=prior_snap.query_plan,
                    cohort_state=prior_snap.cohort_state,
                    concept_sets=prior_snap.concept_sets,
                    sql_receipts=prior_snap.sql_receipts,
                    tabular_result=None,
                    stage_waterfall=tuple(waterfall),
                    dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
                    total_latency_ms=total_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    short_circuit_reason=reason,
                    attempt_diagnostics=prior_snap.attempt_diagnostics,
                    response_envelope=synced_envelope,
                    llm_telemetry=self._build_turn_llm_telemetry(
                        calls=_drain_all_calls(),
                        guardrail_fallback_count=guardrail_fallback_count,
                    ),
                )

            # CHART_REQUEST / EXPORT_REQUEST read-only fast path (zero SQL, non-advancing)
            if (
                directive.routing.operation
                in (ConversationalOperation.CHART_REQUEST, ConversationalOperation.EXPORT_REQUEST)
                and s2_res.prior_snapshot_for_readonly is not None
                and s2_res.prior_snapshot_for_readonly.tabular_result is not None
            ):
                prior_snap = s2_res.prior_snapshot_for_readonly
                prior_tab = prior_snap.tabular_result
                assert prior_tab is not None
                is_export = directive.routing.operation == ConversationalOperation.EXPORT_REQUEST
                export_fmt = directive.requested_export_format if is_export else None
                s6_start = time.perf_counter()
                dq_caveats = _select_relevant_dq_caveats(
                    self._dq_summary, prior_snap.concept_sets, prior_snap.sql_receipts
                )
                base_status = (
                    ResponseStatus.SUCCESS_WITH_CAVEATS if dq_caveats else ResponseStatus.SUCCESS
                )
                pres_res = assemble_trimodal_response(
                    PresentationRequest(
                        response_id=f"resp-{trace_id}",
                        trace_id=trace_id,
                        session_id=request.session_id,
                        turn_index=request.turn_index,
                        user_query=request.user_query,
                        status=base_status,
                        column_names=prior_tab.column_names,
                        rows=prior_tab.rows,
                        truncated=prior_tab.truncated,
                        enforced_row_limit=prior_tab.enforced_row_limit,
                        concept_sets=prior_snap.concept_sets,
                        cohort_state=prior_snap.cohort_state,
                        sql_receipts=prior_snap.sql_receipts,
                        statistical_results=prior_snap.statistical_results,
                        dq_caveats=dq_caveats,
                        total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        plan_mode_hint=(
                            prior_snap.query_plan.plan_mode.value
                            if prior_snap.query_plan is not None
                            else None
                        ),
                        readonly_action_kind="export_confirm" if is_export else "chart_guidance",
                        requested_export_format=export_fmt,
                        config=PresentationConfig(),
                    ),
                    llm_client=None,
                )
                s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
                waterfall.append(
                    StageTelemetryEntry(
                        stage_name="stage6_handoff",
                        latency_ms=s6_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                    )
                )
                total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
                synced_envelope = pres_res.envelope.model_copy(
                    update={
                        "telemetry": pres_res.envelope.telemetry.model_copy(
                            update={"total_latency_ms": total_ms}
                        )
                    }
                )
                return OrchestratorTurnResult(
                    trace_id=trace_id,
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    status=synced_envelope.status,
                    routing=directive.routing,
                    query_plan=prior_snap.query_plan,
                    cohort_state=prior_snap.cohort_state,
                    concept_sets=prior_snap.concept_sets,
                    sql_receipts=prior_snap.sql_receipts,
                    tabular_result=prior_tab,
                    statistical_results=prior_snap.statistical_results,
                    stage_waterfall=tuple(waterfall),
                    dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
                    total_latency_ms=total_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    attempt_diagnostics=prior_snap.attempt_diagnostics,
                    response_envelope=synced_envelope,
                    requested_export_format=export_fmt,
                    llm_telemetry=self._build_turn_llm_telemetry(
                        calls=_drain_all_calls(),
                        guardrail_fallback_count=guardrail_fallback_count,
                    ),
                )

            # Hard Phase 3 Refusal Short-Circuit (AMBIGUOUS / ZERO_COHORT / ABSTAIN -> 0 SQL)
            if s2_res.short_circuit_status is not None or s2_res.cohort_state is None:
                sc_status = s2_res.short_circuit_status or ResponseStatus.EXECUTION_FAILED
                s6_start = time.perf_counter()
                s6_rec_pt0, s6_rec_ct0 = _recorded_token_totals()
                pres_res = assemble_trimodal_response(
                    PresentationRequest(
                        response_id=f"resp-{trace_id}",
                        trace_id=trace_id,
                        session_id=request.session_id,
                        turn_index=request.turn_index,
                        user_query=request.user_query,
                        status=sc_status,
                        concept_sets=s2_res.active_concept_sets,
                        cohort_state=s2_res.cohort_state,
                        sql_receipts=(),
                        total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        short_circuit_reason=s2_res.short_circuit_reason,
                        config=self._presentation_config,
                    ),
                    llm_client=self._presentation_llm_client,
                )
                if pres_res.used_deterministic_fallback:
                    guardrail_fallback_count += 1
                    _mark_fallback("stage6_handoff")
                s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
                s6_rec_pt1, s6_rec_ct1 = _recorded_token_totals()
                s6_pt = max(pres_res.llm_prompt_tokens, s6_rec_pt1 - s6_rec_pt0)
                s6_ct = max(pres_res.llm_completion_tokens, s6_rec_ct1 - s6_rec_ct0)
                total_prompt_tokens += s6_pt
                total_completion_tokens += s6_ct
                waterfall.append(
                    StageTelemetryEntry(
                        stage_name="stage6_handoff",
                        latency_ms=s6_ms,
                        prompt_tokens=s6_pt,
                        completion_tokens=s6_ct,
                    )
                )
                total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
                synced_envelope = pres_res.envelope.model_copy(
                    update={
                        "telemetry": pres_res.envelope.telemetry.model_copy(
                            update={
                                "total_latency_ms": total_ms,
                                "prompt_tokens": max(
                                    pres_res.envelope.telemetry.prompt_tokens, total_prompt_tokens
                                ),
                                "completion_tokens": max(
                                    pres_res.envelope.telemetry.completion_tokens,
                                    total_completion_tokens,
                                ),
                            }
                        )
                    }
                )
                return OrchestratorTurnResult(
                    trace_id=trace_id,
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    status=synced_envelope.status,
                    routing=directive.routing,
                    query_plan=None,
                    cohort_state=s2_res.cohort_state,
                    concept_sets=s2_res.active_concept_sets,
                    sql_receipts=(),
                    tabular_result=None,
                    stage_waterfall=tuple(waterfall),
                    dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
                    total_latency_ms=total_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    short_circuit_reason=s2_res.short_circuit_reason,
                    response_envelope=synced_envelope,
                    llm_telemetry=self._build_turn_llm_telemetry(
                        calls=_drain_all_calls(),
                        guardrail_fallback_count=guardrail_fallback_count,
                    ),
                )

            cohort_state = s2_res.cohort_state
            concept_sets = s2_res.active_concept_sets
            outcome_c4 = s2_res.outcome_concept_set
            effective_directive = directive
            effective_plan_query = request.user_query
            is_lossless_undo = s2_res.restored_snapshot_for_undo is not None
            restored_undo_sql: str | None = None
            if s2_res.restored_snapshot_for_undo is not None:
                target_snap = s2_res.restored_snapshot_for_undo
                for rcpt in target_snap.sql_receipts:
                    if rcpt.execution_succeeded and rcpt.sql_text.strip():
                        restored_undo_sql = rcpt.sql_text
                effective_routing = target_snap.routing.model_copy(
                    update={
                        "operation": ConversationalOperation.UNDO_STEP,
                        "requested_undo_version": target_snap.state_version,
                        "routing_rationale": (
                            f"Lossless DAG rollback to v{target_snap.state_version} "
                            f"(restored {target_snap.routing.analytical_tier.value})."
                        ),
                    }
                )
                effective_directive = TurnDirective(
                    routing=effective_routing,
                    complement_arm_indices=(
                        target_snap.query_plan.complement_arm_indices
                        if target_snap.query_plan is not None
                        else ()
                    ),
                    outcome_phrase=(
                        target_snap.outcome_concept_set.entity_span
                        if target_snap.outcome_concept_set is not None
                        else None
                    ),
                    prompt_tokens=directive.prompt_tokens,
                    completion_tokens=directive.completion_tokens,
                )
                if target_snap.user_query:
                    effective_plan_query = target_snap.user_query

            # ------------------------------------------------------------------
            # Stage 3: Scoped Schema & Dev Clinical SQL Exemplar Linker
            # ------------------------------------------------------------------
            s3_start = time.perf_counter()
            query_plan = build_query_plan(
                user_query=effective_plan_query,
                directive=effective_directive,
                cohort_state=cohort_state,
                concept_sets=concept_sets,
                outcome_concept_set=outcome_c4,
                config=self._config,
            )
            if (
                s2_res.restored_snapshot_for_undo is not None
                and s2_res.restored_snapshot_for_undo.query_plan is not None
            ):
                orig_plan = s2_res.restored_snapshot_for_undo.query_plan
                if not s2_res.restored_snapshot_for_undo.user_query or orig_plan.plan_mode in (
                    PlanMode.DEMOGRAPHIC_BREAKDOWN,
                    PlanMode.COHORT_LINE_LIST,
                ):
                    query_plan = query_plan.model_copy(
                        update={
                            "plan_mode": orig_plan.plan_mode,
                            "enforced_row_limit": orig_plan.enforced_row_limit,
                            "plan_notes": orig_plan.plan_notes,
                            "target_tables": orig_plan.target_tables,
                            "denominator_spine_table": orig_plan.denominator_spine_table,
                        }
                    )
            domains = tuple(
                dict.fromkeys(
                    item.domain_id
                    for cs in concept_sets
                    for item in cs.concepts
                    if not item.is_excluded
                )
            )
            schema_ctx = self._linker.link(
                schema_arm=self._config.ablation.schema_arm,
                domains=domains,
                plan_mode=query_plan.plan_mode,
            )
            s3_ms = round((time.perf_counter() - s3_start) * 1000.0, 3)
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage3_schema_linker",
                    latency_ms=s3_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            )

            # ------------------------------------------------------------------
            # Stage 4: PostgreSQL Dialect SQL Planner & Compiler
            # ------------------------------------------------------------------
            s4_start = time.perf_counter()
            s4_rec_pt0, s4_rec_ct0 = _recorded_token_totals()
            s4_prompt_tokens = 0
            s4_completion_tokens = 0
            gen_mode = self._config.ablation.sql_generation_mode
            if is_lossless_undo:
                if restored_undo_sql is not None:
                    initial_sql = restored_undo_sql
                else:
                    initial_sql = compile_deterministic_sql(
                        query_plan=query_plan,
                        cohort_state=cohort_state,
                        concept_sets=concept_sets,
                        outcome_concept_set=outcome_c4,
                        directive=effective_directive,
                        ablation=self._config.ablation,
                    )
            elif gen_mode == SQLGenerationMode.LLM_PRIMARY and self._llm_client is not None:
                try:
                    llm_sql = self._llm_client.generate_sql(
                        user_query=effective_plan_query,
                        cohort_state=cohort_state,
                        concept_sets=concept_sets,
                        query_plan=query_plan,
                        schema_context=schema_ctx.prompt_text,
                        exemplars=[ex.sql_text for ex in schema_ctx.exemplars],
                    )
                    initial_sql = llm_sql.sql_text
                    s4_prompt_tokens = llm_sql.prompt_tokens
                    s4_completion_tokens = llm_sql.completion_tokens
                except LocalLLMResponseError:
                    guardrail_fallback_count += 1
                    _mark_fallback("stage4_sql_planner")
                    initial_sql = "-- UNPARSEABLE_LLM_SQL_OUTPUT"
            else:
                initial_sql = compile_deterministic_sql(
                    query_plan=query_plan,
                    cohort_state=cohort_state,
                    concept_sets=concept_sets,
                    outcome_concept_set=outcome_c4,
                    directive=effective_directive,
                    ablation=self._config.ablation,
                )
            s4_ms = round((time.perf_counter() - s4_start) * 1000.0, 3)
            s4_rec_pt1, s4_rec_ct1 = _recorded_token_totals()
            s4_pt = max(s4_prompt_tokens, s4_rec_pt1 - s4_rec_pt0)
            s4_ct = max(s4_completion_tokens, s4_rec_ct1 - s4_rec_ct0)
            total_prompt_tokens += s4_pt
            total_completion_tokens += s4_ct
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage4_sql_planner",
                    latency_ms=s4_ms,
                    prompt_tokens=s4_pt,
                    completion_tokens=s4_ct,
                )
            )

            # ------------------------------------------------------------------
            # Stage 5: 4-Layer PostgreSQL Safety Gate & Bounded Max-3 Retries
            # ------------------------------------------------------------------
            s5_start = time.perf_counter()
            s5_rec_pt0, s5_rec_ct0 = _recorded_token_totals()
            s5_prompt_tokens = 0
            s5_completion_tokens = 0

            def _reflective_refiner(prev_sql: str, diag: AttemptDiagnostic) -> str | None:
                nonlocal s5_prompt_tokens, s5_completion_tokens, guardrail_fallback_count
                if (
                    not is_lossless_undo
                    and gen_mode != SQLGenerationMode.DETERMINISTIC_ONLY
                    and self._llm_client is not None
                ):
                    try:
                        resp = self._llm_client.refine_sql(
                            user_query=effective_plan_query,
                            failed_sql=prev_sql,
                            diagnostic=diag,
                            cohort_state=cohort_state,
                            concept_sets=concept_sets,
                            schema_context=schema_ctx.prompt_text,
                        )
                        s5_prompt_tokens += resp.prompt_tokens
                        s5_completion_tokens += resp.completion_tokens
                        candidate = resp.sql_text.strip()
                        if candidate and candidate != prev_sql.strip():
                            return resp.sql_text
                    except LocalLLMResponseError:
                        guardrail_fallback_count += 1
                        _mark_fallback("stage5_safety_gate")
                        if gen_mode == SQLGenerationMode.LLM_PRIMARY and (
                            not self._allow_deterministic_sql_rescue
                        ):
                            return f"-- UNPARSEABLE_LLM_REPAIR_ATTEMPT_{diag.attempt_number + 1}"
                if (
                    not is_lossless_undo
                    and gen_mode == SQLGenerationMode.LLM_PRIMARY
                    and not self._allow_deterministic_sql_rescue
                ):
                    return None
                repaired = refine_sql_deterministically(
                    prev_sql,
                    diag,
                    query_plan=query_plan,
                    cohort_state=cohort_state,
                    concept_sets=concept_sets,
                    outcome_concept_set=outcome_c4,
                    directive=effective_directive,
                    ablation=self._config.ablation,
                )
                if repaired and repaired.strip() and repaired.strip() != prev_sql.strip():
                    return repaired
                return None

            gate_outcome = self._safety_gate.execute_with_retries(
                initial_sql,
                enforced_row_limit=query_plan.enforced_row_limit,
                concept_sets=concept_sets,
                query_plan=query_plan,
                refiner=_reflective_refiner,
            )
            s5_ms = round((time.perf_counter() - s5_start) * 1000.0, 3)
            s5_rec_pt1, s5_rec_ct1 = _recorded_token_totals()
            s5_pt = max(s5_prompt_tokens, s5_rec_pt1 - s5_rec_pt0)
            s5_ct = max(s5_completion_tokens, s5_rec_ct1 - s5_rec_ct0)
            total_prompt_tokens += s5_pt
            total_completion_tokens += s5_ct
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=s5_ms,
                    prompt_tokens=s5_pt,
                    completion_tokens=s5_ct,
                )
            )

            # ------------------------------------------------------------------
            # Stage 5B: Deterministic Statistical Compute Tier (Tier 2 + Arm B only)
            # ------------------------------------------------------------------
            s5b_error: str | None = None
            statistical_results: tuple[StatisticalComputeResult, ...] = ()
            if (
                gate_outcome.succeeded
                and gate_outcome.tabular_result is not None
                and effective_directive.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
                and self._config.ablation.enable_statistical_compute
            ):
                s5b_start = time.perf_counter()
                try:
                    statistical_results = _dispatch_stage5b_analytics(
                        query_plan=query_plan,
                        cohort_state=cohort_state,
                        tabular_result=gate_outcome.tabular_result,
                        query_hash=gate_outcome.receipts[-1].query_hash,
                        sql_generation_mode=gen_mode,
                    )
                except ValueError as exc:
                    s5b_error = str(exc)
                    statistical_results = ()
                s5b_ms = round((time.perf_counter() - s5b_start) * 1000.0, 3)
                waterfall.append(
                    StageTelemetryEntry(
                        stage_name="stage5b_statistical_compute",
                        latency_ms=s5b_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                    )
                )

            # ------------------------------------------------------------------
            # Stage 6: Post-Execution C9 Tri-Modal Presentation & Snapshot Commit
            # ------------------------------------------------------------------
            s6_start = time.perf_counter()
            s6_rec_pt0, s6_rec_ct0 = _recorded_token_totals()
            dq_caveats = _select_relevant_dq_caveats(
                self._dq_summary, concept_sets, gate_outcome.receipts
            )

            if not gate_outcome.succeeded:
                base_status = ResponseStatus.EXECUTION_FAILED
                if (
                    gate_outcome.terminal_root_cause_bucket
                    == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                ):
                    has_runtime_timeout = any(
                        att.root_cause_bucket == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                        and (att.explain_result is None or att.explain_result.passed)
                        for att in gate_outcome.attempts
                    )
                    has_explain_rejection = any(
                        att.root_cause_bucket == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                        and att.explain_result is not None
                        and not att.explain_result.passed
                        for att in gate_outcome.attempts
                    )
                    if has_explain_rejection and not has_runtime_timeout:
                        fail_reason = "SQL blocked pre-execution by EXPLAIN cost/scan policy."
                    else:
                        fail_reason = "SQL aborted due to PostgreSQL statement timeout."
                elif gate_outcome.terminal_root_cause_bucket is not None:
                    fail_reason = (
                        "SQL safety or execution failed "
                        f"({gate_outcome.terminal_root_cause_bucket.value})."
                    )
                else:
                    fail_reason = "SQL safety or execution failed."
            elif s5b_error is not None:
                base_status = ResponseStatus.EXECUTION_FAILED
                fail_reason = f"Stage 5B statistical compute failed: {s5b_error}"
            else:
                has_sanity_warning = any(
                    r.cohort_sanity_status == CohortSanityStatus.WARNING
                    for r in gate_outcome.receipts
                )
                has_stat_guardrails = any(bool(stat.guardrails) for stat in statistical_results)
                base_status = (
                    ResponseStatus.SUCCESS_WITH_CAVEATS
                    if (dq_caveats or has_sanity_warning or has_stat_guardrails)
                    else ResponseStatus.SUCCESS
                )
                fail_reason = None

            tab_res = gate_outcome.tabular_result
            pres_res = assemble_trimodal_response(
                PresentationRequest(
                    response_id=f"resp-{trace_id}",
                    trace_id=trace_id,
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    user_query=request.user_query,
                    status=base_status,
                    column_names=tab_res.column_names if tab_res is not None else (),
                    rows=tab_res.rows if tab_res is not None else (),
                    truncated=tab_res.truncated if tab_res is not None else False,
                    enforced_row_limit=query_plan.enforced_row_limit,
                    concept_sets=concept_sets,
                    cohort_state=cohort_state,
                    sql_receipts=gate_outcome.receipts,
                    statistical_results=statistical_results,
                    dq_caveats=dq_caveats,
                    total_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    short_circuit_reason=fail_reason,
                    plan_mode_hint=query_plan.plan_mode.value,
                    config=(
                        PresentationConfig() if is_lossless_undo else self._presentation_config
                    ),
                ),
                llm_client=None if is_lossless_undo else self._presentation_llm_client,
            )
            if pres_res.used_deterministic_fallback:
                guardrail_fallback_count += 1
                _mark_fallback("stage6_handoff")

            final_status = pres_res.envelope.status
            if gate_outcome.succeeded and final_status in (
                ResponseStatus.SUCCESS,
                ResponseStatus.SUCCESS_WITH_CAVEATS,
            ):
                self._store.save_turn_snapshot(
                    request.session_id,
                    PriorTurnSnapshot(
                        state_version=cohort_state.state_version,
                        cohort_state=cohort_state,
                        concept_sets=concept_sets,
                        sql_receipts=gate_outcome.receipts,
                        query_plan=query_plan,
                        routing=effective_directive.routing,
                        outcome_concept_set=outcome_c4,
                        attempt_diagnostics=gate_outcome.attempts,
                        user_query=effective_plan_query,
                        tabular_result=gate_outcome.tabular_result,
                        statistical_results=statistical_results,
                        render_mode=pres_res.envelope.visual.render_mode,
                    ),
                )

            s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
            s6_rec_pt1, s6_rec_ct1 = _recorded_token_totals()
            s6_pt = max(pres_res.llm_prompt_tokens, s6_rec_pt1 - s6_rec_pt0)
            s6_ct = max(pres_res.llm_completion_tokens, s6_rec_ct1 - s6_rec_ct0)
            total_prompt_tokens += s6_pt
            total_completion_tokens += s6_ct
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=s6_ms,
                    prompt_tokens=s6_pt,
                    completion_tokens=s6_ct,
                )
            )
            total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
            synced_envelope = pres_res.envelope.model_copy(
                update={
                    "telemetry": pres_res.envelope.telemetry.model_copy(
                        update={
                            "total_latency_ms": total_ms,
                            "prompt_tokens": max(
                                pres_res.envelope.telemetry.prompt_tokens, total_prompt_tokens
                            ),
                            "completion_tokens": max(
                                pres_res.envelope.telemetry.completion_tokens,
                                total_completion_tokens,
                            ),
                        }
                    )
                }
            )

            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=final_status,
                routing=effective_directive.routing,
                query_plan=query_plan,
                cohort_state=cohort_state,
                concept_sets=concept_sets,
                sql_receipts=gate_outcome.receipts,
                tabular_result=gate_outcome.tabular_result,
                statistical_results=statistical_results,
                stage_waterfall=tuple(waterfall),
                dq_caveat_refs=synced_envelope.telemetry.dq_caveat_refs,
                total_latency_ms=total_ms,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                terminal_root_cause_bucket=gate_outcome.terminal_root_cause_bucket,
                attempt_diagnostics=gate_outcome.attempts,
                short_circuit_reason=fail_reason,
                response_envelope=synced_envelope,
                llm_telemetry=self._build_turn_llm_telemetry(
                    calls=_drain_all_calls(),
                    guardrail_fallback_count=guardrail_fallback_count,
                ),
            )
        except (LocalLLMUnavailableError, LocalLLMTimeoutError) as exc:
            drained = _drain_all_calls()
            return self._build_offline_failure_result(
                request=request,
                trace_id=trace_id,
                turn_start=turn_start,
                exc=exc,
                prior_state=prior_state,
                routing=directive.routing if directive is not None else None,
                waterfall=waterfall,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                drained_calls=drained,
                guardrail_fallback_count=guardrail_fallback_count,
            )
        finally:
            _drain_all_calls()


__all__ = [
    "ClinicalPrismOrchestrator",
    "DEFAULT_DQ_AUDIT_PATH",
    "load_dq_audit_summary",
]
