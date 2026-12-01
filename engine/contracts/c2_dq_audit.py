"""C2 DQAuditSummary contract capturing Kahn DQ checks, domain rates, and caveats."""

from datetime import datetime

from pydantic import Field, StrictInt, model_validator

from engine.contracts.base import StrictContractModel, StrictFiniteFloat
from engine.contracts.enums import DQStatus, KahnDQCategory, OMOPDomain


class KahnCheckResult(StrictContractModel):
    """Single Kahn framework data quality check outcome."""

    check_id: str = Field(min_length=1)
    category: KahnDQCategory
    description: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    status: DQStatus
    violated_row_count: StrictInt = Field(ge=0)
    total_row_count: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts(self) -> "KahnCheckResult":
        if self.violated_row_count > self.total_row_count:
            raise ValueError("violated_row_count cannot exceed total_row_count.")
        return self


class DomainUnmappedRate(StrictContractModel):
    """Explicit per-domain unmapped concept_id = 0 rate."""

    domain: OMOPDomain
    unmapped_concept_zero_count: StrictInt = Field(ge=0)
    total_row_count: StrictInt = Field(ge=0)
    unmapped_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_counts(self) -> "DomainUnmappedRate":
        if self.unmapped_concept_zero_count > self.total_row_count:
            raise ValueError("unmapped_concept_zero_count cannot exceed total_row_count.")
        return self


class DomainUnitCompletenessRate(StrictContractModel):
    """Explicit per-domain unit completeness rate."""

    domain: OMOPDomain
    unit_populated_count: StrictInt = Field(ge=0)
    total_row_count: StrictInt = Field(ge=0)
    completeness_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_counts(self) -> "DomainUnitCompletenessRate":
        if self.unit_populated_count > self.total_row_count:
            raise ValueError("unit_populated_count cannot exceed total_row_count.")
        return self


class DQCaveat(StrictContractModel):
    """Named data quality caveat referenced by C9 Block 4 telemetry."""

    caveat_id: str = Field(min_length=1)
    severity: DQStatus
    domain: OMOPDomain | None = None
    message: str = Field(min_length=1)


class DQAuditSummary(StrictContractModel):
    """Immutable data quality audit report emitted after OMOP/mart verification."""

    audit_id: str = Field(min_length=1)
    executed_at: datetime
    manifest_id: str = Field(min_length=1)
    overall_status: DQStatus
    kahn_checks: tuple[KahnCheckResult, ...] = ()
    domain_unmapped_rates: tuple[DomainUnmappedRate, ...] = ()
    domain_unit_completeness_rates: tuple[DomainUnitCompletenessRate, ...] = ()
    caveats: tuple[DQCaveat, ...] = ()

    @model_validator(mode="after")
    def _validate_overall_status(self) -> "DQAuditSummary":
        if self.overall_status == DQStatus.PASS and any(
            check.status == DQStatus.FAIL for check in self.kahn_checks
        ):
            raise ValueError("overall_status cannot be PASS when any Kahn check has status FAIL.")
        return self
