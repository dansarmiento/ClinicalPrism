"""Canonical StrEnum definitions shared across ClinicalPrism contracts."""

from enum import StrEnum


class DatabaseSchema(StrEnum):
    """PostgreSQL 4-schema isolation boundary."""

    SYNTHEA_RAW = "synthea_raw"
    VOCAB = "vocab"
    OMOP_CDM = "omop_cdm"
    ANALYTICS_MART = "analytics_mart"


class PostgresReadOnlyRole(StrEnum):
    """Governed read-only database roles."""

    CLINICALPRISM_RO = "clinicalprism_ro"
    CLINICALPRISM_ABLATION1_RO = "clinicalprism_ablation1_ro"


class DQStatus(StrEnum):
    """Data quality audit check or overall gate outcome."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class KahnDQCategory(StrEnum):
    """Kahn data quality assessment framework categories."""

    COMPLETENESS = "COMPLETENESS"
    CONFORMANCE = "CONFORMANCE"
    PLAUSIBILITY = "PLAUSIBILITY"


class OMOPDomain(StrEnum):
    """Canonical OMOP CDM clinical domains."""

    CONDITION = "Condition"
    DRUG = "Drug"
    MEASUREMENT = "Measurement"
    PROCEDURE = "Procedure"
    OBSERVATION = "Observation"
    VISIT = "Visit"
    DEVICE = "Device"
    PERSON = "Person"


class ConfidenceBand(StrEnum):
    """Terminology grounding confidence outcome."""

    HIGH = "HIGH"
    AMBIGUOUS = "AMBIGUOUS"
    ZERO_COHORT = "ZERO_COHORT"
    ABSTAIN = "ABSTAIN"


class TemporalGranularity(StrEnum):
    """Cohort longitudinal aggregation granularity."""

    DAY = "DAY"
    WEEK = "WEEK"
    MONTH = "MONTH"
    QUARTER = "QUARTER"
    YEAR = "YEAR"
    NONE = "NONE"


class CohortSanityStatus(StrEnum):
    """Phase 3 post-execution cohort sanity check status."""

    PASSED = "PASSED"
    WARNING = "WARNING"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class SQLFailureBucket(StrEnum):
    """4-bucket SQL execution/validation failure taxonomy."""

    SYNTAX_OR_SCHEMA_ERROR = "SYNTAX_OR_SCHEMA_ERROR"
    COST_OR_TIMEOUT_REJECTION = "COST_OR_TIMEOUT_REJECTION"
    EMPTY_OR_NULL_ANOMALY = "EMPTY_OR_NULL_ANOMALY"
    UNRECOVERABLE_AFTER_MAX_RETRIES = "UNRECOVERABLE_AFTER_MAX_RETRIES"


class StatTestFamily(StrEnum):
    """Whitelisted deterministic statistical test families."""

    WELCH_T_TEST = "WELCH_T_TEST"
    MANN_WHITNEY_U = "MANN_WHITNEY_U"
    ANOVA = "ANOVA"
    KRUSKAL_WALLIS = "KRUSKAL_WALLIS"
    CHI_SQUARE = "CHI_SQUARE"
    FISHER_EXACT = "FISHER_EXACT"
    KAPLAN_MEIER_LOG_RANK = "KAPLAN_MEIER_LOG_RANK"
    MAD_ANOMALY = "MAD_ANOMALY"
    MANN_KENDALL = "MANN_KENDALL"
    SANKEY_PATHWAY = "SANKEY_PATHWAY"


class StatGuardrail(StrEnum):
    """Mandatory statistical guardrails and suppression flags."""

    SMALL_CELL_BLOCKED = "SMALL_CELL_BLOCKED"
    LOW_POWER = "LOW_POWER"
    OBSERVATIONAL_NON_CAUSAL = "OBSERVATIONAL_NON_CAUSAL"


class ColumnSemanticRole(StrEnum):
    """Semantic role classification for profiled DataFrame columns."""

    TEMPORAL = "temporal"
    ORDINAL_BAND = "ordinal_band"
    NOMINAL_CATEGORICAL = "nominal_categorical"
    CONTINUOUS_NUMERIC = "continuous_numeric"
    COUNT_OR_RATE = "count_or_rate"
    CI_OR_BOUND = "ci_or_bound"
    PATHWAY_FLOW = "pathway_flow"


class ResponseStatus(StrEnum):
    """Top-level canonical status for TriModalResponseEnvelope."""

    SUCCESS = "SUCCESS"
    SUCCESS_WITH_CAVEATS = "SUCCESS_WITH_CAVEATS"
    AMBIGUOUS_CLARIFICATION = "AMBIGUOUS_CLARIFICATION"
    ZERO_COHORT = "ZERO_COHORT"
    ABSTAIN_OUT_OF_SCOPE = "ABSTAIN_OUT_OF_SCOPE"
    EXECUTION_FAILED = "EXECUTION_FAILED"


class VisualRenderMode(StrEnum):
    """Block 3 visual rendering mode."""

    PLOTLY_CHART = "PLOTLY_CHART"
    KPI_CARD = "KPI_CARD"
    TABLE_ONLY = "TABLE_ONLY"
    EMPTY_STATE = "EMPTY_STATE"


class ChartType(StrEnum):
    """Library-agnostic declarative chart types."""

    BAR = "BAR"
    LINE = "LINE"
    SCATTER = "SCATTER"
    BOX = "BOX"
    VIOLIN = "VIOLIN"
    HEATMAP = "HEATMAP"
    KAPLAN_MEIER = "KAPLAN_MEIER"
    SANKEY = "SANKEY"
    FOREST = "FOREST"
    HISTOGRAM = "HISTOGRAM"


class AblationId(StrEnum):
    """M6 single-factor ablation identifiers."""

    A1 = "A1"
    A2 = "A2"
    A3 = "A3"
    A4 = "A4"
    A5 = "A5"


class EvalSplit(StrEnum):
    """Evaluation benchmark dataset splits."""

    DEV = "DEV"
    HOLDOUT = "HOLDOUT"


class CacheMode(StrEnum):
    """Evaluation execution cache mode."""

    COLD = "COLD"
    WARM = "WARM"


class RootCauseCode(StrEnum):
    """8-level root cause failure taxonomy for ablation evaluation."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"
    L6 = "L6"
    L7 = "L7"
    L8 = "L8"
