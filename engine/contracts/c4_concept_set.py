"""C4 ConceptSetContract enforcing Zero ID Invention and Zero Raw SQL."""

import re

from pydantic import Field, StrictBool, StrictInt, field_validator, model_validator

from engine.contracts.base import StrictContractModel, StrictFiniteFloat
from engine.contracts.enums import ConfidenceBand, OMOPDomain

_RAW_SQL_PATTERN = re.compile(
    r"(?:"
    r";|--|/\*"
    r"|\bSELECT\b.+\bFROM\b"
    r"|\bSELECT\s+[a-z_][a-z0-9_]*\s*\("
    r"|\bUNION\s+(?:ALL\s+)?SELECT\b"
    r"|\bUPDATE\b.+\bSET\b"
    r"|\b(?:GRANT|CREATE|COPY|DROP|DELETE|INSERT|ALTER|TRUNCATE)\s+"
    r"|\bWHERE\s+"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def _reject_raw_sql(value: str, field_name: str) -> str:
    if _RAW_SQL_PATTERN.search(value):
        raise ValueError(f"Raw SQL is forbidden inside ConceptSetContract.{field_name}.")
    return value


class GroundedConceptItem(StrictContractModel):
    """Single OMOP concept grounded against vocab.concept."""

    concept_id: StrictInt = Field(gt=0)
    vocabulary_id: str = Field(min_length=1)
    domain_id: OMOPDomain
    standard_concept: str | None = None
    concept_name: str = Field(min_length=1)
    include_descendants: StrictBool
    include_mapped: StrictBool
    is_excluded: StrictBool

    @field_validator("concept_name")
    @classmethod
    def _validate_concept_name_no_sql(cls, value: str) -> str:
        return _reject_raw_sql(value, "concepts.concept_name")


class RRFProvenanceRecord(StrictContractModel):
    """Reciprocal Rank Fusion retrieval provenance for a grounded concept."""

    concept_id: StrictInt = Field(gt=0)
    lexical_rank: StrictInt | None = Field(default=None, ge=1)
    vector_rank: StrictInt | None = Field(default=None, ge=1)
    rrf_score: StrictFiniteFloat = Field(ge=0.0)
    matched_synonym: str = Field(min_length=1)

    @field_validator("matched_synonym")
    @classmethod
    def _validate_no_raw_sql(cls, value: str) -> str:
        return _reject_raw_sql(value, "rrf_provenance.matched_synonym")


class ConceptSetContract(StrictContractModel):
    """Immutable terminology-grounded concept set emitted by engine/terminology."""

    concept_set_id: str = Field(min_length=1)
    entity_span: str = Field(min_length=1)
    confidence_band: ConfidenceBand
    concepts: tuple[GroundedConceptItem, ...] = ()
    resolved_descendant_count: StrictInt = Field(ge=0)
    matched_distinct_person_count: StrictInt = Field(ge=0)
    dominant_unit_concept_id: StrictInt | None = Field(default=None, gt=0)
    unit_homogeneity_flag: StrictBool
    excluded_concept_ids: tuple[StrictInt, ...] = ()
    rrf_provenance: tuple[RRFProvenanceRecord, ...] = ()

    @field_validator("entity_span")
    @classmethod
    def _validate_entity_span_no_sql(cls, value: str) -> str:
        return _reject_raw_sql(value, "entity_span")

    @field_validator("excluded_concept_ids")
    @classmethod
    def _validate_positive_excluded_ids(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        for cid in values:
            if cid <= 0:
                raise ValueError("Zero ID Invention violation: excluded_concept_ids must be > 0.")
        return values

    @model_validator(mode="after")
    def _validate_confidence_invariants(self) -> "ConceptSetContract":
        if self.confidence_band != ConfidenceBand.ABSTAIN and not self.concepts:
            raise ValueError(
                f"{self.confidence_band.value} confidence ConceptSetContract "
                "requires at least one concept."
            )
        if (
            self.confidence_band == ConfidenceBand.ZERO_COHORT
            and self.matched_distinct_person_count != 0
        ):
            raise ValueError(
                "ZERO_COHORT ConceptSetContract must have matched_distinct_person_count == 0."
            )
        return self
