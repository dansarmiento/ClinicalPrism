"""Control Plane & 6-Stage Directed Orchestration Graph (Milestone M4)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from pathlib import Path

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
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatisticalComputeResult,
)
from engine.orchestrator.config import OrchestratorConfig, SQLGenerationMode
from engine.orchestrator.llm import OrchestratorLLMClient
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
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    PlanMode,
    TabularResultSet,
)
from engine.orchestrator.visit_grounder import ground_visit_phrase
from engine.presentation import (
    PresentationConfig,
    PresentationLLMClient,
    PresentationRequest,
    assemble_trimodal_response,
)
from engine.terminology import ConceptResolver, TerminologyConfig, load_environment_manifest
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
        self._router = IntentTierRouter(llm_client=llm_client)
        self._state_mgr = SessionCohortStateManager(self._store)
        self._linker = SchemaExemplarLinker(catalog or load_semantic_catalog())
        self._safety_gate = FourLayerSafetyGate(self._config, self._backend)
        self._dq_summary = load_dq_audit_summary(dq_audit_path)
        self._presentation_llm_client = presentation_llm_client
        self._presentation_config = presentation_config or PresentationConfig()

    def _get_resolver(self) -> ConceptResolver:
        if self._resolver is None:
            self._resolver = ConceptResolver(
                manifest=load_environment_manifest(),
                config=TerminologyConfig(
                    db=TerminologyDatabaseConfig(
                        host=self._config.db.host,
                        port=self._config.db.port,
                        dbname=self._config.db.dbname,
                    )
                ),
                local_files_only=self._local_files_only,
            )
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

    def run_turn(self, request: OrchestratorTurnRequest) -> OrchestratorTurnResult:
        """Execute Stages 1-6 for a single conversational turn with full telemetry."""
        turn_start = time.perf_counter()
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        waterfall: list[StageTelemetryEntry] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # ------------------------------------------------------------------
        # Stage 1: Intent & Analytical Tier Router
        # ------------------------------------------------------------------
        s1_start = time.perf_counter()
        prior_state = self._store.get_latest_state(request.session_id)
        locked_c4 = self._store.get_locked_concept_sets(request.session_id)
        directive: TurnDirective = self._router.route(
            request.user_query,
            prior_state=prior_state,
            locked_concept_sets=locked_c4,
            explicit_operation=request.explicit_operation,
            requested_undo_version=request.target_undo_version,
        )
        s1_ms = round((time.perf_counter() - s1_start) * 1000.0, 3)
        total_prompt_tokens += directive.prompt_tokens
        total_completion_tokens += directive.completion_tokens
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage1_router",
                latency_ms=s1_ms,
                prompt_tokens=directive.prompt_tokens,
                completion_tokens=directive.completion_tokens,
            )
        )

        # ------------------------------------------------------------------
        # Stage 2: Versioned C5 State Machine & Locked C4 Concept Merger
        # ------------------------------------------------------------------
        s2_start = time.perf_counter()

        def _resolve_phrase_cb(phrase: str, context_text: str | None) -> ConceptSetContract:
            visit_c4 = ground_visit_phrase(
                phrase,
                backend=self._backend,
                schema_arm=self._config.ablation.schema_arm,
            )
            if visit_c4 is not None:
                return visit_c4
            resolver = self._get_resolver()
            return resolver.resolve_phrase(
                phrase,
                context_text=context_text,
                cache_mode=request.cache_mode,
            ).contract

        s2_res = self._state_mgr.apply_turn(
            session_id=request.session_id,
            user_query=request.user_query,
            directive=directive,
            resolve_phrase=_resolve_phrase_cb,
        )
        s2_ms = round((time.perf_counter() - s2_start) * 1000.0, 3)
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage2_concept_and_state",
                latency_ms=s2_ms,
                prompt_tokens=0,
                completion_tokens=0,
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
                    config=self._presentation_config,
                ),
                llm_client=self._presentation_llm_client,
            )
            s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
            total_prompt_tokens += pres_res.llm_prompt_tokens
            total_completion_tokens += pres_res.llm_completion_tokens
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=s6_ms,
                    prompt_tokens=pres_res.llm_prompt_tokens,
                    completion_tokens=pres_res.llm_completion_tokens,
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
                    config=self._presentation_config,
                ),
                llm_client=self._presentation_llm_client,
            )
            s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
            total_prompt_tokens += pres_res.llm_prompt_tokens
            total_completion_tokens += pres_res.llm_completion_tokens
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=s6_ms,
                    prompt_tokens=pres_res.llm_prompt_tokens,
                    completion_tokens=pres_res.llm_completion_tokens,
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
            )

        # Hard Phase 3 Refusal Short-Circuit (AMBIGUOUS / ZERO_COHORT / ABSTAIN -> 0 SQL)
        if s2_res.short_circuit_status is not None or s2_res.cohort_state is None:
            sc_status = s2_res.short_circuit_status or ResponseStatus.EXECUTION_FAILED
            s6_start = time.perf_counter()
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
            s6_ms = round((time.perf_counter() - s6_start) * 1000.0, 3)
            total_prompt_tokens += pres_res.llm_prompt_tokens
            total_completion_tokens += pres_res.llm_completion_tokens
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=s6_ms,
                    prompt_tokens=pres_res.llm_prompt_tokens,
                    completion_tokens=pres_res.llm_completion_tokens,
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
            )

        cohort_state = s2_res.cohort_state
        concept_sets = s2_res.active_concept_sets
        outcome_c4 = s2_res.outcome_concept_set
        effective_directive = directive
        effective_plan_query = request.user_query
        if s2_res.restored_snapshot_for_undo is not None:
            target_snap = s2_res.restored_snapshot_for_undo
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
        s4_prompt_tokens = 0
        s4_completion_tokens = 0
        gen_mode = self._config.ablation.sql_generation_mode
        if gen_mode == SQLGenerationMode.LLM_PRIMARY and self._llm_client is not None:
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
        total_prompt_tokens += s4_prompt_tokens
        total_completion_tokens += s4_completion_tokens
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage4_sql_planner",
                latency_ms=s4_ms,
                prompt_tokens=s4_prompt_tokens,
                completion_tokens=s4_completion_tokens,
            )
        )

        # ------------------------------------------------------------------
        # Stage 5: 4-Layer PostgreSQL Safety Gate & Bounded Max-3 Retries
        # ------------------------------------------------------------------
        s5_start = time.perf_counter()
        s5_prompt_tokens = 0
        s5_completion_tokens = 0

        def _reflective_refiner(prev_sql: str, diag: AttemptDiagnostic) -> str | None:
            nonlocal s5_prompt_tokens, s5_completion_tokens
            if gen_mode != SQLGenerationMode.DETERMINISTIC_ONLY and self._llm_client is not None:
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
        total_prompt_tokens += s5_prompt_tokens
        total_completion_tokens += s5_completion_tokens
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage5_safety_gate",
                latency_ms=s5_ms,
                prompt_tokens=s5_prompt_tokens,
                completion_tokens=s5_completion_tokens,
            )
        )

        # ------------------------------------------------------------------
        # Stage 5B: Deterministic Statistical Compute Tier (Tier 2 + Arm B only)
        # ------------------------------------------------------------------
        statistical_results: tuple[StatisticalComputeResult, ...] = ()
        if (
            gate_outcome.succeeded
            and gate_outcome.tabular_result is not None
            and effective_directive.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
            and self._config.ablation.enable_statistical_compute
        ):
            s5b_start = time.perf_counter()
            statistical_results = _dispatch_stage5b_analytics(
                query_plan=query_plan,
                cohort_state=cohort_state,
                tabular_result=gate_outcome.tabular_result,
                query_hash=gate_outcome.receipts[-1].query_hash,
            )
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
        dq_caveats = _select_relevant_dq_caveats(
            self._dq_summary, concept_sets, gate_outcome.receipts
        )

        if not gate_outcome.succeeded:
            base_status = ResponseStatus.EXECUTION_FAILED
            fail_reason = (
                f"SQL safety or execution failed ({gate_outcome.terminal_root_cause_bucket.value})."
                if gate_outcome.terminal_root_cause_bucket is not None
                else "SQL safety or execution failed."
            )
        else:
            has_sanity_warning = any(
                r.cohort_sanity_status == CohortSanityStatus.WARNING for r in gate_outcome.receipts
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
                config=self._presentation_config,
            ),
            llm_client=self._presentation_llm_client,
        )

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
        total_prompt_tokens += pres_res.llm_prompt_tokens
        total_completion_tokens += pres_res.llm_completion_tokens
        waterfall.append(
            StageTelemetryEntry(
                stage_name="stage6_handoff",
                latency_ms=s6_ms,
                prompt_tokens=pres_res.llm_prompt_tokens,
                completion_tokens=pres_res.llm_completion_tokens,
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
            response_envelope=synced_envelope,
        )


__all__ = [
    "ClinicalPrismOrchestrator",
    "DEFAULT_DQ_AUDIT_PATH",
    "load_dq_audit_summary",
]
