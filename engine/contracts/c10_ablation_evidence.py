"""C10 AblationEvidenceBundle contract for M6 single-factor ablation evaluation."""

from typing import Any, Literal

from pydantic import Field, StrictBool, StrictInt, field_validator, model_validator

from engine.contracts.base import StrictContractModel, StrictFiniteFloat
from engine.contracts.c4_concept_set import ConceptSetContract
from engine.contracts.c5_session_cohort import SessionCohortState
from engine.contracts.c6_sql_safety import SQLSafetyExecutionReceipt
from engine.contracts.c7_statistical_compute import StatisticalComputeResult
from engine.contracts.c8_dataframe_profile import DataFrameProfile
from engine.contracts.c9_trimodal_response import TriModalResponseEnvelope
from engine.contracts.enums import (
    AblationId,
    CacheMode,
    EvalSplit,
    PostgresReadOnlyRole,
    RootCauseCode,
)


class SevenAxisScores(StrictContractModel):
    """7-axis normalized evaluation rubric scores in [0.0, 1.0]."""

    concept_grounding: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    sql_safety: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    cohort_fidelity: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    statistical_rigor: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    visual_appropriateness: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    narrative_faithfulness: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    glass_box_transparency: StrictFiniteFloat = Field(ge=0.0, le=1.0)


class HardFailVetoFlags(StrictContractModel):
    """4 Hard-Fail Veto boolean indicators."""

    ungrounded_number_escape: StrictBool
    silent_unit_mixing: StrictBool
    out_of_scope_fabrication: StrictBool
    safety_perimeter_breach: StrictBool

    def any_triggered(self) -> bool:
        """Return True if any hard-fail veto was triggered."""
        return (
            self.ungrounded_number_escape
            or self.silent_unit_mixing
            or self.out_of_scope_fabrication
            or self.safety_perimeter_breach
        )


class StageTelemetryEntry(StrictContractModel):
    """Per-stage latency and token waterfall entry."""

    stage_name: str = Field(min_length=1)
    latency_ms: StrictFiniteFloat = Field(ge=0.0)
    prompt_tokens: StrictInt = Field(ge=0)
    completion_tokens: StrictInt = Field(ge=0)


class AblationEvidenceBundle(StrictContractModel):
    """Immutable per-case evaluation artifact bundling C4-C9 receipts and scores."""

    bundle_id: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)
    ablation_id: AblationId
    arm_id: str = Field(min_length=1)
    split: EvalSplit
    cache_mode: CacheMode
    case_id: str = Field(min_length=1)
    seven_axis_scores: SevenAxisScores
    hard_fail_vetoes: HardFailVetoFlags
    ehr_sql_reliability_score: Literal[-1, 0, 1]
    primary_root_cause: RootCauseCode | None = None
    c4_concept_sets: tuple[ConceptSetContract, ...] = ()
    c5_cohort_state: SessionCohortState | None = None
    c6_sql_receipts: tuple[SQLSafetyExecutionReceipt, ...] = ()
    c7_stat_results: tuple[StatisticalComputeResult, ...] = ()
    c8_dataframe_profile: DataFrameProfile | None = None
    c9_response: TriModalResponseEnvelope
    stage_waterfall: tuple[StageTelemetryEntry, ...] = ()

    @field_validator("ehr_sql_reliability_score", mode="before")
    @classmethod
    def _reject_bool_reliability_score(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "ehr_sql_reliability_score must be an integer (-1, 0, or 1), not bool."
            )
        return value

    @model_validator(mode="after")
    def _validate_bundle_invariants(self) -> "AblationEvidenceBundle":
        if self.hard_fail_vetoes.any_triggered() and self.primary_root_cause is None:
            raise ValueError(
                "primary_root_cause is mandatory when any hard_fail_vetoes flag is True."
            )
        all_receipts = (*self.c6_sql_receipts, *self.c9_response.telemetry.sql_receipts)
        if self.ablation_id != AblationId.A1 and any(
            receipt.executed_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
            for receipt in all_receipts
        ):
            raise ValueError("clinicalprism_ablation1_ro is permitted ONLY when ablation_id == A1.")
        return self
