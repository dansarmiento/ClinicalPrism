"""Milestone M5B: Tri-Modal Presentation & Grounding Engine (zero pandas/plotly/DB)."""

from engine.presentation.assembler import (
    LINE_LIST_GOVERNANCE_BANNER,
    LINE_LIST_SMALL_COHORT_BANNER,
    assemble_trimodal_response,
)
from engine.presentation.chart_router import describe_column, route_visual
from engine.presentation.hygiene_validator import validate_plotly_hygiene
from engine.presentation.llm import (
    LLMNarrativeResponse,
    PresentationLLMClient,
    ScriptedPresentationLLMClient,
)
from engine.presentation.narrator import (
    FALLBACK_AUDIT_CAVEAT,
    build_deterministic_narrative,
    synthesize_grounded_narrative,
)
from engine.presentation.numerical_auditor import (
    AllowedNumericLedger,
    audit_narrative_numbers,
    build_allowed_ledger,
)
from engine.presentation.plotly_builder import (
    BASE_PLOTLY_CONFIG,
    CONTINUOUS_COLORSCALES,
    OKABE_ITO_PALETTE,
    OKABE_ITO_RGBA_FILL,
    FidelityContext,
    build_plotly_visual,
)
from engine.presentation.profiler import (
    ORDINAL_AGE_BAND_ORDER,
    UCUM_UNIT_LABELS,
    is_identifier_column,
    profile_tabular_result,
    sanitize_scalar,
)
from engine.presentation.types import (
    CategorySummary,
    ChartRoutingDecision,
    HygieneAuditReport,
    NarrativeSynthesisMode,
    NumericalAuditReport,
    PresentationConfig,
    PresentationRequest,
    PresentationResult,
    ProfileAnalysis,
    ScalarValue,
)

__all__ = [
    "BASE_PLOTLY_CONFIG",
    "CONTINUOUS_COLORSCALES",
    "FALLBACK_AUDIT_CAVEAT",
    "LINE_LIST_GOVERNANCE_BANNER",
    "LINE_LIST_SMALL_COHORT_BANNER",
    "OKABE_ITO_PALETTE",
    "OKABE_ITO_RGBA_FILL",
    "ORDINAL_AGE_BAND_ORDER",
    "UCUM_UNIT_LABELS",
    "AllowedNumericLedger",
    "CategorySummary",
    "ChartRoutingDecision",
    "FidelityContext",
    "HygieneAuditReport",
    "LLMNarrativeResponse",
    "NarrativeSynthesisMode",
    "NumericalAuditReport",
    "PresentationConfig",
    "PresentationLLMClient",
    "PresentationRequest",
    "PresentationResult",
    "ProfileAnalysis",
    "ScalarValue",
    "ScriptedPresentationLLMClient",
    "assemble_trimodal_response",
    "audit_narrative_numbers",
    "build_allowed_ledger",
    "build_deterministic_narrative",
    "build_plotly_visual",
    "describe_column",
    "is_identifier_column",
    "profile_tabular_result",
    "route_visual",
    "sanitize_scalar",
    "synthesize_grounded_narrative",
    "validate_plotly_hygiene",
]
