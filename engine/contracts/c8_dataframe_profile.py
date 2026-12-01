"""C8 DataFrameProfile contract capturing pure-Python tabular metadata and digests."""

from pydantic import Field, StrictBool, StrictInt, model_validator

from engine.contracts.base import SHA256_HEX_PATTERN, StrictContractModel, StrictFiniteFloat
from engine.contracts.enums import ColumnSemanticRole


class ColumnProfile(StrictContractModel):
    """Profile metadata for a single query result column."""

    name: str = Field(min_length=1)
    semantic_role: ColumnSemanticRole
    null_count: StrictInt = Field(ge=0)
    null_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    distinct_count: StrictInt = Field(ge=0)
    max_label_length: StrictInt = Field(ge=0)
    unit_concept_id: StrictInt | None = Field(default=None, gt=0)


class NumericDigest(StrictContractModel):
    """Pre-computed deterministic numeric summary for a continuous or count column."""

    column_name: str = Field(min_length=1)
    min_value: StrictFiniteFloat | None = None
    max_value: StrictFiniteFloat | None = None
    delta: StrictFiniteFloat | None = None
    share_pct: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_min_max(self) -> "NumericDigest":
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.max_value < self.min_value
        ):
            raise ValueError("NumericDigest.max_value must be >= min_value.")
        return self


class DataFrameProfile(StrictContractModel):
    """Pure-Python tabular profile emitted by engine/analytics (zero pandas import)."""

    profile_id: str = Field(min_length=1)
    query_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    row_count: StrictInt = Field(ge=0)
    column_count: StrictInt = Field(ge=0)
    truncated: StrictBool
    columns: tuple[ColumnProfile, ...] = ()
    time_series_gap_flag: StrictBool
    unit_homogeneity_checked: StrictBool
    unit_homogeneous: StrictBool
    homogeneous_unit_concept_id: StrictInt | None = Field(default=None, gt=0)
    pre_computed_numeric_digest: tuple[NumericDigest, ...] = ()

    @model_validator(mode="after")
    def _validate_dimensions(self) -> "DataFrameProfile":
        if len(self.columns) != self.column_count:
            raise ValueError("len(columns) must equal column_count.")
        for col in self.columns:
            if col.null_count > self.row_count:
                raise ValueError(
                    f"Column '{col.name}' null_count ({col.null_count}) "
                    f"exceeds row_count ({self.row_count})."
                )
        return self
