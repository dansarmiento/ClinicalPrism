"""Immutable input/configuration contracts for engine/analytics (contracts-only internal deps)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, StrictInt, model_validator

from engine.contracts import SHA256_HEX_PATTERN, StrictContractModel, StrictFiniteFloat

ScalarValue = str | int | float | bool | None


class AnalyticsFamily(StrEnum):
    """Five whitelisted deterministic statistical computation families (Phase 4B / M5A)."""

    GROUP_COMPARISON = "GROUP_COMPARISON"
    CATEGORICAL_ASSOCIATION = "CATEGORICAL_ASSOCIATION"
    SURVIVAL_ANALYSIS = "SURVIVAL_ANALYSIS"
    TIME_SERIES_TREND_ANOMALY = "TIME_SERIES_TREND_ANOMALY"
    TREATMENT_PATHWAY = "TREATMENT_PATHWAY"


class AnalyticsComputeConfig(StrictContractModel):
    """Locked deterministic thresholds for clinical-epidemiology guardrails and tests."""

    small_cell_threshold: StrictInt = Field(default=10, ge=2)
    low_power_threshold: StrictInt = Field(default=30, ge=10)
    skewness_threshold: StrictFiniteFloat = Field(default=1.0, gt=0.0)
    kurtosis_threshold: StrictFiniteFloat = Field(default=3.0, gt=0.0)
    normality_alpha: StrictFiniteFloat = Field(default=0.05, gt=0.0, lt=1.0)
    levene_alpha: StrictFiniteFloat = Field(default=0.05, gt=0.0, lt=1.0)
    expected_cell_min: StrictFiniteFloat = Field(default=5.0, gt=0.0)
    mad_window: StrictInt = Field(default=6, ge=3)
    mad_min_periods: StrictInt = Field(default=3, ge=2)
    mad_z_threshold: StrictFiniteFloat = Field(default=3.0, gt=0.0)
    sankey_min_support: StrictInt = Field(default=10, ge=1)
    sankey_max_steps: StrictInt = Field(default=3, ge=2, le=6)
    kde_grid_points: StrictInt = Field(default=50, ge=10, le=200)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> AnalyticsComputeConfig:
        if self.low_power_threshold < self.small_cell_threshold:
            raise ValueError("low_power_threshold must be >= small_cell_threshold.")
        if self.mad_min_periods > self.mad_window:
            raise ValueError("mad_min_periods must be <= mad_window.")
        return self


class StatisticalComputeRequest(StrictContractModel):
    """Library-agnostic immutable tabular input payload for engine/analytics."""

    family: AnalyticsFamily
    query_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    column_names: tuple[str, ...] = ()
    rows: tuple[tuple[ScalarValue, ...], ...] = ()
    group_column: str | None = None
    value_column: str | None = None
    outcome_column: str | None = None
    count_column: str | None = None
    duration_column: str | None = None
    event_column: str | None = None
    time_column: str | None = None
    rate_column: str | None = None
    person_column: str | None = None
    step_column: str | None = None
    ingredient_column: str | None = None
    expected_groups: tuple[str, ...] = ()
    config: AnalyticsComputeConfig = Field(default_factory=AnalyticsComputeConfig)

    @model_validator(mode="after")
    def _validate_row_widths(self) -> StatisticalComputeRequest:
        width = len(self.column_names)
        for idx, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(
                    f"Row {idx} width {len(row)} does not match column_names width {width}."
                )
        return self


__all__ = [
    "AnalyticsComputeConfig",
    "AnalyticsFamily",
    "ScalarValue",
    "StatisticalComputeRequest",
]
