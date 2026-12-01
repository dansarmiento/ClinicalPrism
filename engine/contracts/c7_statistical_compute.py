"""C7 StatisticalComputeResult contract enforcing small-cell and CI guardrails."""

from pydantic import Field, StrictInt, field_validator, model_validator

from engine.contracts.base import SHA256_HEX_PATTERN, StrictContractModel, StrictFiniteFloat
from engine.contracts.enums import StatGuardrail, StatTestFamily


class GroupSummaryStats(StrictContractModel):
    """Per-group descriptive statistics."""

    group_label: str = Field(min_length=1)
    n: StrictInt = Field(ge=0)
    median: StrictFiniteFloat | None = None
    iqr: StrictFiniteFloat | None = None
    mean: StrictFiniteFloat | None = None
    sd: StrictFiniteFloat | None = None


class EffectSizeEstimate(StrictContractModel):
    """Named effect size estimate."""

    metric_name: str = Field(min_length=1)
    value: StrictFiniteFloat


class ConfidenceInterval95(StrictContractModel):
    """95% confidence interval bounds."""

    lower: StrictFiniteFloat
    upper: StrictFiniteFloat
    level: StrictFiniteFloat = 0.95

    @field_validator("level")
    @classmethod
    def _validate_level(cls, value: float) -> float:
        if value != 0.95:
            raise ValueError("ConfidenceInterval95.level must equal 0.95.")
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ConfidenceInterval95":
        if self.upper < self.lower:
            raise ValueError("ConfidenceInterval95.upper must be >= lower.")
        return self


class PlottingSeriesData(StrictContractModel):
    """Library-agnostic structured arrays for downstream plotting."""

    series_name: str = Field(min_length=1)
    x_values: tuple[str | StrictInt | StrictFiniteFloat, ...]
    y_values: tuple[StrictFiniteFloat | None, ...]
    lower_ci: tuple[StrictFiniteFloat | None, ...] = ()
    upper_ci: tuple[StrictFiniteFloat | None, ...] = ()

    @model_validator(mode="after")
    def _validate_array_lengths(self) -> "PlottingSeriesData":
        expected = len(self.x_values)
        if len(self.y_values) != expected:
            raise ValueError("x_values and y_values must have equal length.")
        if self.lower_ci and len(self.lower_ci) != expected:
            raise ValueError("lower_ci length must match x_values when provided.")
        if self.upper_ci and len(self.upper_ci) != expected:
            raise ValueError("upper_ci length must match x_values when provided.")
        return self


class StatisticalComputeResult(StrictContractModel):
    """Deterministic statistical computation output from engine/analytics."""

    compute_id: str = Field(min_length=1)
    query_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    test_family: StatTestFamily
    parametric_assumption_rationale: str = Field(min_length=1)
    group_summaries: tuple[GroupSummaryStats, ...] = Field(min_length=1)
    test_statistic: StrictFiniteFloat | None = None
    effect_size: EffectSizeEstimate | None = None
    ci_95: ConfidenceInterval95 | None = None
    raw_p_value: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    fdr_adjusted_p_value: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    plotting_arrays: tuple[PlottingSeriesData, ...] = ()
    guardrails: tuple[StatGuardrail, ...] = ()

    @model_validator(mode="after")
    def _validate_statistical_guardrails(self) -> "StatisticalComputeResult":
        if (
            any(group.n < 10 for group in self.group_summaries)
            and StatGuardrail.SMALL_CELL_BLOCKED not in self.guardrails
        ):
            raise ValueError(
                "SMALL_CELL_BLOCKED guardrail is mandatory whenever any group_summaries "
                "entry has n < 10."
            )

        if StatGuardrail.SMALL_CELL_BLOCKED in self.guardrails and (
            self.raw_p_value is not None or self.fdr_adjusted_p_value is not None
        ):
            raise ValueError(
                "raw_p_value and fdr_adjusted_p_value MUST be None "
                "when SMALL_CELL_BLOCKED is present."
            )

        if (self.raw_p_value is not None or self.fdr_adjusted_p_value is not None) and (
            self.test_statistic is None or self.effect_size is None or self.ci_95 is None
        ):
            raise ValueError(
                "test_statistic, effect_size, and ci_95 are mandatory "
                "whenever p-values are emitted."
            )
        return self
