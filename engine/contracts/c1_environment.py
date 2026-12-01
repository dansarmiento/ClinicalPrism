"""C1 EnvironmentManifest contract capturing reproducible runtime and DB provenance."""

from datetime import datetime

from pydantic import Field, StrictInt, model_validator

from engine.contracts.base import SHA256_HEX_PATTERN, StrictContractModel
from engine.contracts.enums import DatabaseSchema, PostgresReadOnlyRole


class EnvironmentManifest(StrictContractModel):
    """Immutable manifest pinning runtime versions, Synthea seed, OMOP vocab, and DB perimeter."""

    manifest_id: str = Field(min_length=1)
    created_at: datetime
    git_sha: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    python_version: str = Field(min_length=1)
    postgres_major_version: StrictInt = Field(ge=14)
    dbt_version: str = Field(min_length=1)
    synthea_version: str = Field(min_length=1)
    synthea_seed: StrictInt = Field(ge=0)
    synthea_geography: str = Field(min_length=1)
    cohort_tier_size: StrictInt = Field(gt=0)
    omop_cdm_version: str = Field(default="5.4", min_length=1)
    omop_vocab_release: str = Field(min_length=1)
    postgres_index_inventory_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    llm_provider: str = Field(min_length=1)
    llm_model_id: str = Field(min_length=1)
    read_only_role: PostgresReadOnlyRole = PostgresReadOnlyRole.CLINICALPRISM_RO
    allowed_schemas: tuple[DatabaseSchema, ...] = Field(min_length=1)
    isolated_schemas: tuple[DatabaseSchema, ...] = Field(min_length=4)

    @model_validator(mode="after")
    def _validate_schema_isolation(self) -> "EnvironmentManifest":
        if DatabaseSchema.SYNTHEA_RAW in self.allowed_schemas:
            raise ValueError("synthea_raw MUST NEVER appear in allowed_schemas.")
        if (
            self.read_only_role == PostgresReadOnlyRole.CLINICALPRISM_RO
            and DatabaseSchema.OMOP_CDM in self.allowed_schemas
        ):
            raise ValueError(
                "omop_cdm is forbidden in allowed_schemas when read_only_role is clinicalprism_ro."
            )
        missing = set(DatabaseSchema) - set(self.isolated_schemas)
        if missing:
            missing_names = ", ".join(sorted(s.value for s in missing))
            raise ValueError(
                f"isolated_schemas must declare all 4 schemas; missing: {missing_names}"
            )
        return self
