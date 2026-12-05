"""Typed immutable models for Milestone M4 orchestration stages and Stage 6 handoff."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from engine.contracts import (
    SHA256_HEX_PATTERN,
    CacheMode,
    CohortSanityStatus,
    ConceptSetContract,
    DatabaseSchema,
    ExplainPlanSummary,
    ResponseStatus,
    SessionCohortState,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatisticalComputeResult,
    StrictContractModel,
    StrictFiniteFloat,
    TemporalGranularity,
    TriModalResponseEnvelope,
)

ScalarValue = str | int | float | bool | None


class ConversationalOperation(StrEnum):
    """Stage 1 classified conversational operation."""

    NEW_ANALYSIS = "NEW_ANALYSIS"
    REFINE_COHORT = "REFINE_COHORT"
    ADD_BREAKDOWN = "ADD_BREAKDOWN"
    COMPARE_ARMS = "COMPARE_ARMS"
    UNDO_STEP = "UNDO_STEP"
    EXPLAIN_PRIOR = "EXPLAIN_PRIOR"
    LINE_LIST = "LINE_LIST"
    CHART_REQUEST = "CHART_REQUEST"
    EXPORT_REQUEST = "EXPORT_REQUEST"


class AnalyticalTier(StrEnum):
    """Stage 1 analytical complexity tier."""

    TIER_1_DESCRIPTIVE = "TIER_1_DESCRIPTIVE"
    TIER_2_INFERENTIAL = "TIER_2_INFERENTIAL"


class PlanMode(StrEnum):
    """Stage 4 canonical analytical query plan family."""

    COHORT_PREVALENCE = "COHORT_PREVALENCE"
    COHORT_INCIDENCE = "COHORT_INCIDENCE"
    DEMOGRAPHIC_BREAKDOWN = "DEMOGRAPHIC_BREAKDOWN"
    TEMPORAL_TREND = "TEMPORAL_TREND"
    MEASUREMENT_SUMMARY = "MEASUREMENT_SUMMARY"
    READMISSION_RATE = "READMISSION_RATE"
    DRUG_PERSISTENCE = "DRUG_PERSISTENCE"
    PROCEDURE_SUMMARY = "PROCEDURE_SUMMARY"
    COMPARE_ARMS_EXTRACT = "COMPARE_ARMS_EXTRACT"
    CATEGORICAL_CONTINGENCY_EXTRACT = "CATEGORICAL_CONTINGENCY_EXTRACT"
    SURVIVAL_EXTRACT = "SURVIVAL_EXTRACT"
    TREATMENT_PATHWAY_EXTRACT = "TREATMENT_PATHWAY_EXTRACT"
    PATIENT_LEVEL_EXTRACT = "PATIENT_LEVEL_EXTRACT"
    COHORT_LINE_LIST = "COHORT_LINE_LIST"
    CUSTOM_LLM = "CUSTOM_LLM"


class IntentRoutingDecision(StrictContractModel):
    """Stage 1 output classifying operation and analytical tier."""

    operation: ConversationalOperation
    analytical_tier: AnalyticalTier
    confidence: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    routing_rationale: str = Field(min_length=1)
    requested_granularity: TemporalGranularity | None = None
    requested_undo_version: StrictInt | None = Field(default=None, ge=1)
    breakdown_dimensions: tuple[str, ...] = ()
    used_llm: StrictBool = False


class AnalyticalQueryPlan(StrictContractModel):
    """Stage 4 structured analytical query plan preceding SQL compilation."""

    plan_mode: PlanMode
    analytical_tier: AnalyticalTier
    target_tables: tuple[str, ...] = Field(min_length=1)
    denominator_spine_table: str | None = None
    active_unit_concept_id: StrictInt | None = Field(default=None, gt=0)
    procedure_depth_limit: StrictInt = Field(default=3, gt=0)
    enforced_row_limit: StrictInt = Field(gt=0)
    concept_set_ids: tuple[str, ...] = ()
    complement_arm_indices: tuple[StrictInt, ...] = ()
    plan_notes: tuple[str, ...] = ()
    is_unconstrained_single_cohort: StrictBool = True


class ASTValidationResult(StrictContractModel):
    """Layer 1 static sqlglot PostgreSQL AST policy gate result."""

    passed: StrictBool
    raw_sql: str = Field(min_length=1)
    sanitized_sql_for_c6: str = Field(min_length=1)
    query_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    referenced_schemas: tuple[DatabaseSchema, ...] = ()
    referenced_tables: tuple[str, ...] = ()
    blocked_schemas: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()
    security_violations: tuple[str, ...] = ()
    hygiene_violations: tuple[str, ...] = ()
    uses_concept_ancestor: StrictBool = False
    has_aggregation_or_limit: StrictBool = False
    filters_unit_concept_id: StrictBool = False
    stratifies_by_unit: StrictBool = False

    @model_validator(mode="after")
    def _validate_ast_invariants(self) -> ASTValidationResult:
        if not self.passed and not self.violations:
            raise ValueError("ASTValidationResult with passed=False requires non-empty violations.")
        if self.passed and self.violations:
            raise ValueError("ASTValidationResult with passed=True must have empty violations.")
        return self


class ExplainCheckResult(StrictContractModel):
    """Layer 3 zero-execution EXPLAIN (FORMAT JSON) cost and red-flag result."""

    passed: StrictBool
    summary: ExplainPlanSummary
    hard_rejections: tuple[str, ...] = ()
    advisory_warnings: tuple[str, ...] = ()
    raw_plan: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_explain_invariants(self) -> ExplainCheckResult:
        if not self.passed and not self.hard_rejections:
            raise ValueError(
                "ExplainCheckResult with passed=False requires non-empty hard_rejections."
            )
        if self.passed and self.hard_rejections:
            raise ValueError("ExplainCheckResult with passed=True must have empty hard_rejections.")
        return self


class SanityCheckResult(StrictContractModel):
    """Layer 4 post-execution semantic sanity check outcome."""

    status: CohortSanityStatus
    failure_bucket: SQLFailureBucket | None = None
    diagnostics: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_sanity_invariants(self) -> SanityCheckResult:
        if self.status == CohortSanityStatus.FAILED and self.failure_bucket is None:
            raise ValueError("SanityCheckResult with FAILED status requires failure_bucket.")
        if self.status != CohortSanityStatus.FAILED and self.failure_bucket is not None:
            raise ValueError("Non-FAILED SanityCheckResult must have failure_bucket=None.")
        return self


class TabularResultSet(StrictContractModel):
    """Zero-pandas immutable tabular result payload for Stage 6 M5A/M5B handoff."""

    column_names: tuple[str, ...] = ()
    column_pg_types: tuple[str, ...] = ()
    rows: tuple[tuple[ScalarValue, ...], ...] = ()
    row_count: StrictInt = Field(ge=0)
    enforced_row_limit: StrictInt = Field(gt=0)
    truncated: StrictBool = False
    non_finite_columns: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_shape(self) -> TabularResultSet:
        if len(self.rows) != self.row_count:
            raise ValueError("row_count must equal len(rows).")
        if self.column_pg_types and len(self.column_pg_types) != len(self.column_names):
            raise ValueError("column_pg_types length must match column_names length when provided.")
        width = len(self.column_names)
        for row in self.rows:
            if len(row) != width:
                raise ValueError(f"Every row must have width {width}, got {len(row)}.")
        return self

    def to_records(self, limit: int | None = None) -> tuple[dict[str, ScalarValue], ...]:
        """Materialize row dictionaries (for C9 preview_rows or M5A DataFrame ingestion)."""
        subset = self.rows[:limit] if limit is not None else self.rows
        return tuple(dict(zip(self.column_names, row, strict=True)) for row in subset)


class AttemptDiagnostic(StrictContractModel):
    """Per-attempt diagnostic trace combining C6 receipt with Stage 5 layer feedback."""

    attempt_number: StrictInt = Field(ge=1, le=3)
    receipt: SQLSafetyExecutionReceipt
    ast_result: ASTValidationResult | None = None
    explain_result: ExplainCheckResult | None = None
    sanity_result: SanityCheckResult | None = None
    root_cause_bucket: SQLFailureBucket | None = None
    refiner_feedback: str = ""


class SafetyGateOutcome(StrictContractModel):
    """Aggregate Stage 5 execution outcome across 1..3 bounded attempts."""

    succeeded: StrictBool
    tabular_result: TabularResultSet | None = None
    receipts: tuple[SQLSafetyExecutionReceipt, ...] = Field(min_length=1)
    attempts: tuple[AttemptDiagnostic, ...] = Field(min_length=1)
    terminal_root_cause_bucket: SQLFailureBucket | None = None

    @model_validator(mode="after")
    def _validate_outcome_consistency(self) -> SafetyGateOutcome:
        if len(self.receipts) != len(self.attempts):
            raise ValueError("receipts and attempts must have identical length.")
        if self.succeeded and self.tabular_result is None:
            raise ValueError("succeeded=True requires tabular_result.")
        if not self.succeeded and self.tabular_result is not None:
            raise ValueError("succeeded=False must have tabular_result=None.")
        return self


class OrchestratorTurnRequest(StrictContractModel):
    """Headless turn input contract for Stage 1-6 orchestration."""

    session_id: str = Field(min_length=1)
    user_query: str = Field(min_length=1)
    turn_index: StrictInt = Field(ge=0)
    cache_mode: CacheMode = CacheMode.WARM
    explicit_operation: ConversationalOperation | None = None
    target_undo_version: StrictInt | None = Field(default=None, ge=1)


class LLMHealthStatus(StrictContractModel):
    """Read-only health probe result for an external OpenAI-compatible local LLM endpoint."""

    status: Literal["ready", "offline", "unconfigured"]
    base_url: str = Field(min_length=1)
    configured_model_id: str = Field(min_length=1)
    advertised_model_id: str | None = None
    latency_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    error: str | None = None
    checked_at: str = Field(min_length=1)


class StageLLMCallRecord(StrictContractModel):
    """Per-call LLM execution telemetry recorded outside frozen C10 contracts."""

    stage_name: str = Field(min_length=1)
    method: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    thinking_enabled: StrictBool
    emitted_reasoning: StrictBool = False
    latency_ms: StrictFiniteFloat = Field(ge=0.0)
    prompt_tokens: StrictInt = Field(ge=0)
    completion_tokens: StrictInt = Field(ge=0)
    guardrail_fallback: StrictBool = False


class TurnLLMTelemetry(StrictContractModel):
    """Turn-level LLM execution, thinking-escalation, and guardrail-fallback summary."""

    execution_mode: Literal["agentic", "deterministic"]
    model_id: str | None = None
    fast_call_count: StrictInt = Field(default=0, ge=0)
    thinking_call_count: StrictInt = Field(default=0, ge=0)
    thinking_escalated: StrictBool = False
    guardrail_fallback_count: StrictInt = Field(default=0, ge=0)
    calls: tuple[StageLLMCallRecord, ...] = ()


class OrchestratorTurnResult(StrictContractModel):
    """Stage 6 post-execution handoff contract ready for M5A/M5B."""

    trace_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turn_index: StrictInt = Field(ge=0)
    status: ResponseStatus
    routing: IntentRoutingDecision
    query_plan: AnalyticalQueryPlan | None = None
    cohort_state: SessionCohortState | None = None
    concept_sets: tuple[ConceptSetContract, ...] = ()
    sql_receipts: tuple[SQLSafetyExecutionReceipt, ...] = ()
    tabular_result: TabularResultSet | None = None
    statistical_results: tuple[StatisticalComputeResult, ...] = ()
    stage_waterfall: tuple[StageTelemetryEntry, ...] = ()
    dq_caveat_refs: tuple[str, ...] = ()
    total_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    prompt_tokens: StrictInt = Field(ge=0)
    completion_tokens: StrictInt = Field(ge=0)
    terminal_root_cause_bucket: SQLFailureBucket | None = None
    short_circuit_reason: str | None = None
    attempt_diagnostics: tuple[AttemptDiagnostic, ...] = ()
    response_envelope: TriModalResponseEnvelope | None = None
    requested_export_format: Literal["xlsx", "csv"] | None = None
    llm_telemetry: TurnLLMTelemetry | None = None


__all__ = [
    "ASTValidationResult",
    "AnalyticalQueryPlan",
    "AnalyticalTier",
    "AttemptDiagnostic",
    "ConversationalOperation",
    "ExplainCheckResult",
    "IntentRoutingDecision",
    "LLMHealthStatus",
    "OrchestratorTurnRequest",
    "OrchestratorTurnResult",
    "PlanMode",
    "SafetyGateOutcome",
    "SanityCheckResult",
    "ScalarValue",
    "StageLLMCallRecord",
    "TabularResultSet",
    "TurnLLMTelemetry",
]
