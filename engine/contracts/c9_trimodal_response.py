"""C9 TriModalResponseEnvelope contract combining narrative, evidence, visual, and telemetry."""

from typing import Any

from pydantic import Field, StrictBool, StrictInt, model_validator

from engine.contracts.base import SHA256_HEX_PATTERN, StrictContractModel, StrictFiniteFloat
from engine.contracts.c4_concept_set import ConceptSetContract
from engine.contracts.c5_session_cohort import SessionCohortState
from engine.contracts.c6_sql_safety import SQLSafetyExecutionReceipt
from engine.contracts.c7_statistical_compute import StatisticalComputeResult
from engine.contracts.c8_dataframe_profile import DataFrameProfile
from engine.contracts.enums import ChartType, ResponseStatus, VisualRenderMode


class NarrativeBlock(StrictContractModel):
    """Block 1: Grounded clinical narrative, caveat banners, and numerical audit flag."""

    summary_markdown: str = Field(min_length=1)
    evidence_citations: tuple[str, ...] = ()
    caveat_banners: tuple[str, ...] = ()
    numerical_auditor_passed: StrictBool


class StructuredEvidenceBlock(StrictContractModel):
    """Block 2: Deterministic statistical results, DataFrame profile, and preview rows."""

    statistical_results: tuple[StatisticalComputeResult, ...] = ()
    dataframe_profile: DataFrameProfile | None = None
    preview_rows: tuple[dict[str, str | int | float | bool | None], ...] = ()


class ChartSpec(StrictContractModel):
    """Library-agnostic declarative chart specification (zero plotly import)."""

    chart_type: ChartType
    title: str = Field(min_length=1)
    x_field: str = Field(min_length=1)
    y_field: str = Field(min_length=1)
    series_field: str | None = None
    x_label: str = Field(min_length=1)
    y_label: str = Field(min_length=1)
    source_query_hash: str = Field(pattern=SHA256_HEX_PATTERN)


class VisualBlock(StrictContractModel):
    """Block 3: Declarative visual specification and optional downstream Plotly JSON payload."""

    render_mode: VisualRenderMode
    alt_text: str = Field(min_length=1)
    chart_spec: ChartSpec | None = None
    rendered_spec: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_chart_spec_presence(self) -> "VisualBlock":
        if self.render_mode == VisualRenderMode.PLOTLY_CHART and self.chart_spec is None:
            raise ValueError("chart_spec is required when render_mode == PLOTLY_CHART.")
        return self


class GlassBoxTelemetryBlock(StrictContractModel):
    """Block 4: Mandatory Glass-Box Telemetry linking C2, C4, C5, and C6 provenance."""

    trace_id: str = Field(min_length=1)
    total_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    prompt_tokens: StrictInt = Field(ge=0)
    completion_tokens: StrictInt = Field(ge=0)
    concept_sets: tuple[ConceptSetContract, ...] = ()
    cohort_state: SessionCohortState | None = None
    sql_receipts: tuple[SQLSafetyExecutionReceipt, ...] = ()
    dq_caveat_refs: tuple[str, ...] = ()


class TriModalResponseEnvelope(StrictContractModel):
    """Top-level response envelope emitted by engine/orchestrator."""

    response_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turn_index: StrictInt = Field(ge=0)
    status: ResponseStatus
    narrative: NarrativeBlock
    structured_evidence: StructuredEvidenceBlock
    visual: VisualBlock
    telemetry: GlassBoxTelemetryBlock

    @model_validator(mode="after")
    def _validate_status_and_telemetry(self) -> "TriModalResponseEnvelope":
        has_any_caveat = (
            bool(self.narrative.caveat_banners)
            or any(bool(stat.guardrails) for stat in self.structured_evidence.statistical_results)
            or bool(self.telemetry.dq_caveat_refs)
        )

        if self.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS):
            if not self.narrative.numerical_auditor_passed:
                raise ValueError(
                    "narrative.numerical_auditor_passed must be True when status is "
                    "SUCCESS or SUCCESS_WITH_CAVEATS."
                )
            if self.telemetry.cohort_state is None:
                raise ValueError(
                    "telemetry.cohort_state (C5) is required when status is "
                    "SUCCESS or SUCCESS_WITH_CAVEATS."
                )
            if not self.telemetry.sql_receipts:
                raise ValueError(
                    "telemetry.sql_receipts (C6) must be non-empty when status is "
                    "SUCCESS or SUCCESS_WITH_CAVEATS."
                )

        if self.status == ResponseStatus.SUCCESS and has_any_caveat:
            raise ValueError(
                "Plain SUCCESS is forbidden when caveats are present; use SUCCESS_WITH_CAVEATS."
            )

        if self.status == ResponseStatus.SUCCESS_WITH_CAVEATS and not has_any_caveat:
            raise ValueError(
                "SUCCESS_WITH_CAVEATS requires at least one caveat in "
                "narrative.caveat_banners, structured_evidence C7 guardrails, "
                "or telemetry.dq_caveat_refs."
            )
        return self
