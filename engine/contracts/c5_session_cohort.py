"""C5 SessionCohortState contract for versioned multi-turn cohort state."""

from datetime import date

from pydantic import Field, StrictInt, field_validator, model_validator

from engine.contracts.base import StrictContractModel
from engine.contracts.enums import TemporalGranularity


class DateWindow(StrictContractModel):
    """Optional inclusive observation date bounds."""

    start_date: date | None = None
    end_date: date | None = None

    @model_validator(mode="after")
    def _validate_window(self) -> "DateWindow":
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.end_date < self.start_date
        ):
            raise ValueError("end_date must be greater than or equal to start_date.")
        return self


class DemographicBounds(StrictContractModel):
    """Age and demographic concept restrictions."""

    min_age: StrictInt | None = Field(default=None, ge=0)
    max_age: StrictInt | None = Field(default=None, ge=0)
    allowed_gender_concept_ids: tuple[StrictInt, ...] = ()
    allowed_race_concept_ids: tuple[StrictInt, ...] = ()

    @field_validator("allowed_gender_concept_ids", "allowed_race_concept_ids")
    @classmethod
    def _validate_positive_ids(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        for cid in values:
            if cid <= 0:
                raise ValueError("Demographic concept IDs must be strictly positive (> 0).")
        return values

    @model_validator(mode="after")
    def _validate_age_bounds(self) -> "DemographicBounds":
        if self.min_age is not None and self.max_age is not None and self.max_age < self.min_age:
            raise ValueError("max_age must be greater than or equal to min_age.")
        return self


class BasePopulationSpec(StrictContractModel):
    """Base population definition including observation period, date bounds, and demographics."""

    observation_period_rule: str = Field(min_length=1)
    date_bounds: DateWindow
    demographics: DemographicBounds


class IndexEventAnchor(StrictContractModel):
    """Optional index event anchor for survival and longitudinal studies."""

    anchor_concept_set_id: str = Field(min_length=1)
    anchor_description: str = Field(min_length=1)
    lookback_days: StrictInt = Field(ge=0)
    followup_days: StrictInt = Field(ge=0)


class CohortFilterCriterion(StrictContractModel):
    """Inclusion or exclusion criterion referencing a grounded concept set."""

    criterion_id: str = Field(min_length=1)
    concept_set_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    min_occurrences: StrictInt = Field(default=1, ge=1)


class ComparisonArmSpec(StrictContractModel):
    """Named cohort comparison arm for statistical testing."""

    arm_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    concept_set_ids: tuple[str, ...] = Field(min_length=1)


class SessionCohortState(StrictContractModel):
    """Immutable monotonic versioned state across multi-turn cohort refinements."""

    session_id: str = Field(min_length=1)
    state_version: StrictInt = Field(ge=1)
    parent_version: StrictInt | None = None
    base_population: BasePopulationSpec
    index_event_anchor: IndexEventAnchor | None = None
    active_concept_set_ids: tuple[str, ...] = ()
    inclusion_criteria: tuple[CohortFilterCriterion, ...] = ()
    exclusion_criteria: tuple[CohortFilterCriterion, ...] = ()
    comparison_arms: tuple[ComparisonArmSpec, ...] = ()
    active_granularity: TemporalGranularity = TemporalGranularity.NONE
    active_unit_concept_id: StrictInt | None = Field(default=None, gt=0)
    turn_diff_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_version_chain(self) -> "SessionCohortState":
        if self.state_version == 1 and self.parent_version is not None:
            raise ValueError("Initial state_version == 1 must have parent_version == None.")
        if self.state_version > 1 and (
            self.parent_version is None or not (0 < self.parent_version < self.state_version)
        ):
            raise ValueError("state_version > 1 requires parent_version in (0, state_version).")
        return self
