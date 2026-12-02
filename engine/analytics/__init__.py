"""Deterministic statistical compute tier (Milestone M5A — numpy/scipy & contracts only)."""

from engine.analytics.categorical import run_categorical_association
from engine.analytics.dispatcher import compute_statistical_results
from engine.analytics.group_comparison import run_group_comparison
from engine.analytics.pathways import run_treatment_pathways
from engine.analytics.survival import run_survival_analysis
from engine.analytics.time_series import run_time_series_analysis
from engine.analytics.types import (
    AnalyticsComputeConfig,
    AnalyticsFamily,
    ScalarValue,
    StatisticalComputeRequest,
)

__all__ = [
    "AnalyticsComputeConfig",
    "AnalyticsFamily",
    "ScalarValue",
    "StatisticalComputeRequest",
    "compute_statistical_results",
    "run_categorical_association",
    "run_group_comparison",
    "run_survival_analysis",
    "run_time_series_analysis",
    "run_treatment_pathways",
]
