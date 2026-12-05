"""Typed immutable models and configuration for Milestone M5B presentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, StrictBool, StrictInt

from engine.contracts import (
    ChartType,
    ConceptSetContract,
    DataFrameProfile,
    DQCaveat,
    ResponseStatus,
    SessionCohortState,
    SQLSafetyExecutionReceipt,
    StatisticalComputeResult,
    StatTestFamily,
    StrictContractModel,
    StrictFiniteFloat,
    TriModalResponseEnvelope,
    VisualRenderMode,
)

ScalarValue = str | int | float | bool | None


class NarrativeSynthesisMode(StrEnum):
    """Strategy controlling Block 1 narrative generation."""

    DETERMINISTIC_ONLY = "DETERMINISTIC_ONLY"
    LLM_WITH_AUDIT_FALLBACK = "LLM_WITH_AUDIT_FALLBACK"


class PresentationConfig(StrictContractModel):
    """Configuration thresholds governing profiling, chart routing, hygiene, and narrative."""

    max_preview_rows: StrictInt = Field(default=100, gt=0, le=1000)
    small_cell_threshold: StrictInt = Field(default=10, gt=0)
    top_n_categories: StrictInt = Field(default=10, gt=0)
    max_nominal_categories: StrictInt = Field(default=12, gt=0)
    horizontal_label_length_threshold: StrictInt = Field(default=18, gt=0)
    horizontal_distinct_threshold: StrictInt = Field(default=6, gt=0)
    label_truncate_length: StrictInt = Field(default=32, gt=4)
    wide_metric_threshold: StrictInt = Field(default=4, gt=0)
    narrative_mode: NarrativeSynthesisMode = NarrativeSynthesisMode.DETERMINISTIC_ONLY


@dataclass(frozen=True, slots=True)
class PresentationRequest:
    """Headless input payload for TriModalResponseEnvelope assembly.

    Uses a frozen dataclass rather than StrictContractModel so raw DB rows containing
    Decimal, date, datetime, or non-finite floats can be safely normalized by profiler.py.
    """

    response_id: str
    trace_id: str
    session_id: str
    turn_index: int
    user_query: str
    status: ResponseStatus
    column_names: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    truncated: bool = False
    enforced_row_limit: int = 5000
    concept_sets: tuple[ConceptSetContract, ...] = ()
    cohort_state: SessionCohortState | None = None
    sql_receipts: tuple[SQLSafetyExecutionReceipt, ...] = ()
    statistical_results: tuple[StatisticalComputeResult, ...] = ()
    dq_caveats: tuple[DQCaveat, ...] = ()
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    short_circuit_reason: str | None = None
    is_explain_prior: bool = False
    plan_mode_hint: str | None = None
    readonly_action_kind: Literal["explain", "chart_guidance", "export_confirm"] | None = None
    requested_export_format: Literal["xlsx", "csv"] | None = None
    config: PresentationConfig = field(default_factory=PresentationConfig)


class CategorySummary(StrictContractModel):
    """Deterministic top and bottom category summary for a categorical/metric pair."""

    category_column: str = Field(min_length=1)
    metric_column: str = Field(min_length=1)
    top_label: str = Field(min_length=1)
    top_value: StrictFiniteFloat
    bottom_label: str = Field(min_length=1)
    bottom_value: StrictFiniteFloat
    total_sum: StrictFiniteFloat | None = None


@dataclass(frozen=True, slots=True)
class ProfileAnalysis:
    """Extended pure-Python profiling output wrapping frozen C8 DataFrameProfile."""

    profile: DataFrameProfile
    normalized_rows: tuple[tuple[ScalarValue, ...], ...]
    column_names: tuple[str, ...]
    resolved_unit_label: str | None
    unit_labels_by_column: dict[str, str]
    missing_calendar_months: tuple[str, ...]
    temporal_values: tuple[str, ...]
    small_cell_row_indices: tuple[int, ...]
    small_cell_labels: tuple[str, ...]
    column_sums: dict[str, float]
    category_summaries: tuple[CategorySummary, ...]
    is_additive_metric: dict[str, bool]


@dataclass(frozen=True, slots=True)
class ChartRoutingDecision:
    """Deterministic Data-Shape-to-Chart routing outcome."""

    render_mode: VisualRenderMode
    chart_type: ChartType | None
    rationale: str
    x_field: str | None = None
    y_field: str | None = None
    y_fields: tuple[str, ...] = ()
    series_field: str | None = None
    orientation: str = "v"
    top_n_binned: bool = False
    other_bucket_sum: float | None = None
    other_bucket_count: int = 0
    source_stat_family: StatTestFamily | None = None
    caveat_messages: tuple[str, ...] = ()


class HygieneAuditReport(StrictContractModel):
    """Outcome of the Clinical Visual Hygiene & Data-to-Chart Fidelity Gate."""

    passed: StrictBool
    violations: tuple[str, ...] = ()
    checked_rules: tuple[str, ...] = ()


class NumericalAuditReport(StrictContractModel):
    """Outcome of the post-synthesis deterministic numerical consistency auditor."""

    passed: StrictBool
    extracted_tokens: tuple[str, ...] = ()
    ungrounded_tokens: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PresentationResult:
    """Full presentation engine output including C9 envelope and audit receipts."""

    envelope: TriModalResponseEnvelope
    profile_analysis: ProfileAnalysis | None
    routing_decision: ChartRoutingDecision
    hygiene_report: HygieneAuditReport | None
    numerical_audit: NumericalAuditReport
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    used_deterministic_fallback: bool = False


__all__ = [
    "CategorySummary",
    "ChartRoutingDecision",
    "HygieneAuditReport",
    "NarrativeSynthesisMode",
    "NumericalAuditReport",
    "PresentationConfig",
    "PresentationRequest",
    "PresentationResult",
    "ProfileAnalysis",
    "ScalarValue",
]
