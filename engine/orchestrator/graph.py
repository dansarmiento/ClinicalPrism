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
    DQStatus,
    OMOPDomain,
    ResponseStatus,
    SemanticMetadataCatalog,
    SessionCohortState,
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
from engine.terminology import ConceptResolver, TerminologyConfig, load_environment_manifest
from engine.terminology.config import MANIFESTS_DIR

DEFAULT_DQ_AUDIT_PATH = MANIFESTS_DIR / "dq_audit_summary.json"


def load_dq_audit_summary(path: Path | None = None) -> DQAuditSummary | None:
    """Load frozen C2 DQAuditSummary read-only when present on disk."""
    target = path or DEFAULT_DQ_AUDIT_PATH
    if not target.exists():
        return None
    return DQAuditSummary.model_validate_json(target.read_text(encoding="utf-8"))


def _select_relevant_dq_caveat_refs(
    dq_summary: DQAuditSummary | None,
    concept_sets: Sequence[ConceptSetContract],
) -> tuple[str, ...]:
    if dq_summary is None:
        return ()
    active_domains: set[OMOPDomain] = {
        item.domain_id for cs in concept_sets for item in cs.concepts if not item.is_excluded
    }
    if not active_domains:
        return ()
    refs: list[str] = []
    for cav in dq_summary.caveats:
        if cav.severity == DQStatus.WARN and cav.domain in active_domains:
            refs.append(cav.caveat_id)
    return tuple(dict.fromkeys(refs))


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

    def _get_resolver(self) -> ConceptResolver:
        if self._resolver is None:
            self._resolver = ConceptResolver(
                manifest=load_environment_manifest(),
                config=TerminologyConfig(),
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
            dq_refs = _select_relevant_dq_caveat_refs(self._dq_summary, prior_snap.concept_sets)
            s6_start = time.perf_counter()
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
            status = ResponseStatus.SUCCESS_WITH_CAVEATS if dq_refs else ResponseStatus.SUCCESS
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=status,
                routing=directive.routing,
                query_plan=prior_snap.query_plan,
                cohort_state=prior_snap.cohort_state,
                concept_sets=prior_snap.concept_sets,
                sql_receipts=prior_snap.sql_receipts,
                tabular_result=None,
                stage_waterfall=tuple(waterfall),
                dq_caveat_refs=dq_refs,
                total_latency_ms=total_ms,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                short_circuit_reason=(
                    "EXPLAIN_PRIOR read-only snapshot returned without SQL execution."
                ),
            )

        # Hard Phase 3 Refusal Short-Circuit (AMBIGUOUS / ZERO_COHORT / ABSTAIN -> 0 SQL)
        if s2_res.short_circuit_status is not None or s2_res.cohort_state is None:
            sc_status = s2_res.short_circuit_status or ResponseStatus.EXECUTION_FAILED
            waterfall.append(
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            )
            total_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=sc_status,
                routing=directive.routing,
                query_plan=None,
                cohort_state=s2_res.cohort_state,
                concept_sets=s2_res.active_concept_sets,
                sql_receipts=(),
                tabular_result=None,
                stage_waterfall=tuple(waterfall),
                dq_caveat_refs=(),
                total_latency_ms=total_ms,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                short_circuit_reason=s2_res.short_circuit_reason,
            )

        cohort_state = s2_res.cohort_state
        concept_sets = s2_res.active_concept_sets
        outcome_c4 = s2_res.outcome_concept_set

        # ------------------------------------------------------------------
        # Stage 3: Scoped Schema & Dev Clinical SQL Exemplar Linker
        # ------------------------------------------------------------------
        s3_start = time.perf_counter()
        query_plan = build_query_plan(
            user_query=request.user_query,
            directive=directive,
            cohort_state=cohort_state,
            concept_sets=concept_sets,
            outcome_concept_set=outcome_c4,
            config=self._config,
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
                user_query=request.user_query,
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
                directive=directive,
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
                    user_query=request.user_query,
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
                directive=directive,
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
            and directive.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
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
        # Stage 6: Post-Execution Handoff Contract & Snapshot Commit
        # ------------------------------------------------------------------
        s6_start = time.perf_counter()
        dq_refs = _select_relevant_dq_caveat_refs(self._dq_summary, concept_sets)

        if not gate_outcome.succeeded:
            status = ResponseStatus.EXECUTION_FAILED
        else:
            has_sanity_warning = any(
                r.cohort_sanity_status == CohortSanityStatus.WARNING for r in gate_outcome.receipts
            )
            has_stat_guardrails = any(bool(stat.guardrails) for stat in statistical_results)
            status = (
                ResponseStatus.SUCCESS_WITH_CAVEATS
                if (dq_refs or has_sanity_warning or has_stat_guardrails)
                else ResponseStatus.SUCCESS
            )
            self._store.save_turn_snapshot(
                request.session_id,
                PriorTurnSnapshot(
                    state_version=cohort_state.state_version,
                    cohort_state=cohort_state,
                    concept_sets=concept_sets,
                    sql_receipts=gate_outcome.receipts,
                    query_plan=query_plan,
                    routing=directive.routing,
                ),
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

        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=status,
            routing=directive.routing,
            query_plan=query_plan,
            cohort_state=cohort_state,
            concept_sets=concept_sets,
            sql_receipts=gate_outcome.receipts,
            tabular_result=gate_outcome.tabular_result,
            statistical_results=statistical_results,
            stage_waterfall=tuple(waterfall),
            dq_caveat_refs=dq_refs,
            total_latency_ms=total_ms,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            terminal_root_cause_bucket=gate_outcome.terminal_root_cause_bucket,
        )


__all__ = [
    "ClinicalPrismOrchestrator",
    "DEFAULT_DQ_AUDIT_PATH",
    "load_dq_audit_summary",
]
