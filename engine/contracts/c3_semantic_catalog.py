"""C3 SemanticMetadataCatalog contract enforcing the Dual-Key Mart rule."""

from datetime import datetime

from pydantic import Field, field_validator

from engine.contracts.base import StrictContractModel
from engine.contracts.enums import DatabaseSchema, OMOPDomain


class DualKeyColumnSpec(StrictContractModel):
    """Dual-Key Mart column pair: integer *_concept_id + human-readable *_name."""

    concept_id_column: str = Field(min_length=1)
    concept_name_column: str = Field(min_length=1)
    domain: OMOPDomain
    description: str = Field(min_length=1)

    @field_validator("concept_id_column")
    @classmethod
    def _validate_concept_id_suffix(cls, value: str) -> str:
        if not value.endswith("_concept_id"):
            raise ValueError(f"Dual-Key rule violation: '{value}' must end with '_concept_id'.")
        return value

    @field_validator("concept_name_column")
    @classmethod
    def _validate_concept_name_suffix(cls, value: str) -> str:
        if not value.endswith("_name"):
            raise ValueError(
                f"Dual-Key rule violation: '{value}' must end with '_name' (not source codes)."
            )
        return value


class MartTableMetadata(StrictContractModel):
    """Governed analytical mart or vocabulary table specification."""

    schema_name: DatabaseSchema
    table_name: str = Field(min_length=1)
    grain_statement: str = Field(min_length=1)
    dual_key_columns: tuple[DualKeyColumnSpec, ...] = ()
    anti_duplication_warnings: tuple[str, ...] = ()

    @field_validator("schema_name")
    @classmethod
    def _forbid_synthea_raw(cls, value: DatabaseSchema) -> DatabaseSchema:
        if value == DatabaseSchema.SYNTHEA_RAW:
            raise ValueError("synthea_raw tables are forbidden in SemanticMetadataCatalog.")
        return value


class CanonicalKPIDefinition(StrictContractModel):
    """Standardized KPI formula and denominator specification."""

    kpi_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    formula_description: str = Field(min_length=1)
    numerator_definition: str = Field(min_length=1)
    denominator_definition: str = Field(min_length=1)
    unit_label: str = Field(min_length=1)
    primary_table: str = Field(min_length=1)


class AllowedJoinEdge(StrictContractModel):
    """Explicitly permitted join relationship in the semantic catalog."""

    left_table: str = Field(min_length=1)
    right_table: str = Field(min_length=1)
    join_keys: tuple[str, ...] = Field(min_length=1)
    cardinality: str = Field(min_length=1)
    join_notes: str = ""


class SyntheaCoverageBoundary(StrictContractModel):
    """Known Synthea synthetic population coverage boundaries per OMOP domain."""

    domain: OMOPDomain
    coverage_summary: str = Field(min_length=1)
    known_gaps: tuple[str, ...] = ()


class SemanticMetadataCatalog(StrictContractModel):
    """Immutable semantic catalog governing schema-grounded SQL generation."""

    catalog_version: str = Field(min_length=1)
    generated_at: datetime
    tables: tuple[MartTableMetadata, ...] = Field(min_length=1)
    canonical_kpis: tuple[CanonicalKPIDefinition, ...] = ()
    allowed_join_graph: tuple[AllowedJoinEdge, ...] = ()
    synthea_coverage_boundaries: tuple[SyntheaCoverageBoundary, ...] = ()
