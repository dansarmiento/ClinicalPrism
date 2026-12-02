"""Unified deterministic dispatcher across all 5 whitelisted M5A statistical families."""

from __future__ import annotations

from collections.abc import Callable

from engine.analytics.categorical import run_categorical_association
from engine.analytics.group_comparison import run_group_comparison
from engine.analytics.pathways import run_treatment_pathways
from engine.analytics.survival import run_survival_analysis
from engine.analytics.time_series import run_time_series_analysis
from engine.analytics.types import AnalyticsFamily, StatisticalComputeRequest
from engine.contracts import StatisticalComputeResult

_FAMILY_HANDLERS: dict[
    AnalyticsFamily,
    Callable[[StatisticalComputeRequest], tuple[StatisticalComputeResult, ...]],
] = {
    AnalyticsFamily.GROUP_COMPARISON: run_group_comparison,
    AnalyticsFamily.CATEGORICAL_ASSOCIATION: run_categorical_association,
    AnalyticsFamily.SURVIVAL_ANALYSIS: run_survival_analysis,
    AnalyticsFamily.TIME_SERIES_TREND_ANOMALY: run_time_series_analysis,
    AnalyticsFamily.TREATMENT_PATHWAY: run_treatment_pathways,
}


def compute_statistical_results(
    request: StatisticalComputeRequest,
) -> tuple[StatisticalComputeResult, ...]:
    """Dispatch a validated StatisticalComputeRequest to its whitelisted deterministic engine."""
    handler = _FAMILY_HANDLERS[request.family]
    return handler(request)


__all__ = ["compute_statistical_results"]
