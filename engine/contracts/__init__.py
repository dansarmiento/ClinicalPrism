"""Public export surface for ClinicalPrism strict C1-C10 contracts and enums."""

from engine.contracts.base import (
    SEMVER_PATTERN,
    SHA256_HEX_PATTERN,
    StrictContractModel,
    StrictFiniteFloat,
)
from engine.contracts.c1_environment import EnvironmentManifest
from engine.contracts.c2_dq_audit import (
    DomainUnitCompletenessRate,
    DomainUnmappedRate,
    DQAuditSummary,
    DQCaveat,
    KahnCheckResult,
)
from engine.contracts.c3_semantic_catalog import (
    AllowedJoinEdge,
    CanonicalKPIDefinition,
    DualKeyColumnSpec,
    MartTableMetadata,
    SemanticMetadataCatalog,
    SyntheaCoverageBoundary,
)
from engine.contracts.c4_concept_set import (
    ConceptSetContract,
    GroundedConceptItem,
    RRFProvenanceRecord,
)
from engine.contracts.c5_session_cohort import (
    BasePopulationSpec,
    CohortFilterCriterion,
    ComparisonArmSpec,
    DateWindow,
    DemographicBounds,
    IndexEventAnchor,
    SessionCohortState,
)
from engine.contracts.c6_sql_safety import ExplainPlanSummary, SQLSafetyExecutionReceipt
from engine.contracts.c7_statistical_compute import (
    ConfidenceInterval95,
    EffectSizeEstimate,
    GroupSummaryStats,
    PlottingSeriesData,
    StatisticalComputeResult,
)
from engine.contracts.c8_dataframe_profile import (
    ColumnProfile,
    DataFrameProfile,
    NumericDigest,
)
from engine.contracts.c9_trimodal_response import (
    ChartSpec,
    GlassBoxTelemetryBlock,
    NarrativeBlock,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
)
from engine.contracts.c10_ablation_evidence import (
    AblationEvidenceBundle,
    HardFailVetoFlags,
    SevenAxisScores,
    StageTelemetryEntry,
)
from engine.contracts.enums import (
    AblationId,
    CacheMode,
    ChartType,
    CohortSanityStatus,
    ColumnSemanticRole,
    ConfidenceBand,
    DatabaseSchema,
    DQStatus,
    EvalSplit,
    KahnDQCategory,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RootCauseCode,
    SQLFailureBucket,
    StatGuardrail,
    StatTestFamily,
    TemporalGranularity,
    VisualRenderMode,
)

__all__ = [
    "SEMVER_PATTERN",
    "SHA256_HEX_PATTERN",
    "StrictContractModel",
    "StrictFiniteFloat",
    # Enums
    "AblationId",
    "CacheMode",
    "ChartType",
    "CohortSanityStatus",
    "ColumnSemanticRole",
    "ConfidenceBand",
    "DQStatus",
    "DatabaseSchema",
    "EvalSplit",
    "KahnDQCategory",
    "OMOPDomain",
    "PostgresReadOnlyRole",
    "ResponseStatus",
    "RootCauseCode",
    "SQLFailureBucket",
    "StatGuardrail",
    "StatTestFamily",
    "TemporalGranularity",
    "VisualRenderMode",
    # C1
    "EnvironmentManifest",
    # C2
    "DQCaveat",
    "DQAuditSummary",
    "DomainUnitCompletenessRate",
    "DomainUnmappedRate",
    "KahnCheckResult",
    # C3
    "AllowedJoinEdge",
    "CanonicalKPIDefinition",
    "DualKeyColumnSpec",
    "MartTableMetadata",
    "SemanticMetadataCatalog",
    "SyntheaCoverageBoundary",
    # C4
    "ConceptSetContract",
    "GroundedConceptItem",
    "RRFProvenanceRecord",
    # C5
    "BasePopulationSpec",
    "CohortFilterCriterion",
    "ComparisonArmSpec",
    "DateWindow",
    "DemographicBounds",
    "IndexEventAnchor",
    "SessionCohortState",
    # C6
    "ExplainPlanSummary",
    "SQLSafetyExecutionReceipt",
    # C7
    "ConfidenceInterval95",
    "EffectSizeEstimate",
    "GroupSummaryStats",
    "PlottingSeriesData",
    "StatisticalComputeResult",
    # C8
    "ColumnProfile",
    "DataFrameProfile",
    "NumericDigest",
    # C9
    "ChartSpec",
    "GlassBoxTelemetryBlock",
    "NarrativeBlock",
    "StructuredEvidenceBlock",
    "TriModalResponseEnvelope",
    "VisualBlock",
    # C10
    "AblationEvidenceBundle",
    "HardFailVetoFlags",
    "SevenAxisScores",
    "StageTelemetryEntry",
]
