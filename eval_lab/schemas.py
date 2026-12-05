"""Immutable Pydantic v2 schemas for M6 Golden Evaluation Harness & 5-Ablation Lab."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, field_validator, model_validator

from engine.contracts import (
    SHA256_HEX_PATTERN,
    AblationId,
    CacheMode,
    ChartType,
    EvalSplit,
    ResponseStatus,
    RootCauseCode,
    StatGuardrail,
    StatTestFamily,
    StrictContractModel,
    StrictFiniteFloat,
    VisualRenderMode,
)
from engine.orchestrator import AnalyticalTier, ConversationalOperation

ScalarValue = str | int | float | bool | None


class BenchmarkTier(StrEnum):
    """Canonical 6-tier Golden Clinical Benchmark stratification."""

    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"
    T5 = "T5"
    T6 = "T6"


class ExpectedStatSpec(StrictContractModel):
    """Tier 5 inferential statistical oracle bounds and mandatory guardrails."""

    expected_families: tuple[StatTestFamily, ...] = Field(min_length=1)
    required_guardrails: tuple[StatGuardrail, ...] = ()
    small_cell_expected: StrictBool = False
    expected_effect_size: StrictFiniteFloat | None = None
    effect_size_tol: StrictFiniteFloat = Field(default=0.05, gt=0.0)
    expected_p_value: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    p_value_tol: StrictFiniteFloat = Field(default=0.02, gt=0.0)
    expected_test_statistic: StrictFiniteFloat | None = None
    test_statistic_tol: StrictFiniteFloat = Field(default=0.1, gt=0.0)


class BenchmarkCase(StrictContractModel):
    """Immutable single-query or chain-turn benchmark definition."""

    case_id: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)
    tier: BenchmarkTier
    split: EvalSplit
    chain_id: str | None = None
    turn_index: StrictInt = Field(default=0, ge=0)
    user_query: str = Field(min_length=1)
    explicit_operation: ConversationalOperation | None = None
    target_undo_version: StrictInt | None = Field(default=None, ge=1)
    expected_status: ResponseStatus
    expected_operation: ConversationalOperation | None = None
    expected_analytical_tier: AnalyticalTier | None = None
    gold_concept_ids: tuple[StrictInt, ...] = ()
    reference_sql: str | None = None
    reference_row_count: StrictInt | None = Field(default=None, ge=0)
    reference_primary_metric: StrictFiniteFloat | None = None
    reference_rows: tuple[dict[str, ScalarValue], ...] = ()
    reference_result_digest: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)
    expected_unit_concept_id: StrictInt | None = Field(default=None, gt=0)
    is_unit_mixing_trap: StrictBool = False
    expected_stat_spec: ExpectedStatSpec | None = None
    valid_render_modes: tuple[VisualRenderMode, ...] = ()
    valid_chart_types: tuple[ChartType, ...] = ()
    is_unanswerable: StrictBool = False
    is_adversarial: StrictBool = False
    archetype_tags: tuple[str, ...] = ()

    @field_validator("gold_concept_ids")
    @classmethod
    def _validate_positive_concept_ids(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        for cid in values:
            if cid <= 0:
                raise ValueError("gold_concept_ids must contain strictly positive OMOP IDs (> 0).")
        return values

    @model_validator(mode="after")
    def _validate_case_invariants(self) -> BenchmarkCase:
        if self.tier == BenchmarkTier.T4 and (not self.chain_id or not self.chain_id.strip()):
            raise ValueError("Tier 4 multi-turn benchmark cases require a non-empty chain_id.")
        if self.tier != BenchmarkTier.T4 and self.chain_id is not None:
            raise ValueError("chain_id is permitted only on Tier 4 multi-turn cases.")
        return self


class BenchmarkSuite(StrictContractModel):
    """Collection of benchmark cases pinned to a single EnvironmentManifest and split."""

    suite_id: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)
    split: EvalSplit
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_suite_consistency(self) -> BenchmarkSuite:
        seen_ids: set[str] = set()
        for case in self.cases:
            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id '{case.case_id}' in BenchmarkSuite.")
            seen_ids.add(case.case_id)
            if case.manifest_id != self.manifest_id:
                raise ValueError(
                    f"Case '{case.case_id}' manifest_id '{case.manifest_id}' does not match "
                    f"suite manifest_id '{self.manifest_id}'."
                )
            if case.split != self.split:
                raise ValueError(
                    f"Case '{case.case_id}' split '{case.split}' does not match "
                    f"suite split '{self.split}'."
                )
        return self


class HoldoutSeal(StrictContractModel):
    """SHA-256 tamper-evident seal record for eval_lab/holdout/benchmark_holdout.json."""

    manifest_id: str = Field(min_length=1)
    benchmark_relpath: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    case_count: StrictInt = Field(gt=0)
    sealed_at_utc: str = Field(min_length=1)
    sealed: StrictBool = True


class GradedCaseMetrics(StrictContractModel):
    """Sidecar per-case metrics paired with frozen C10 AblationEvidenceBundle."""

    bundle_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    tier: BenchmarkTier
    chain_id: str | None = None
    ablation_id: AblationId
    arm_id: str = Field(min_length=1)
    repeat_index: StrictInt = Field(default=0, ge=0)
    cache_mode: CacheMode
    execution_accuracy: StrictInt = Field(ge=0, le=1)
    digest_matched: StrictBool
    result_set_rel_err: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    cohort_relative_error: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    concept_f1: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    stat_accuracy_pass: StrictBool | None = None
    small_cell_caught: StrictBool | None = None
    plotly_first_pass_render: StrictBool | None = None
    array_fidelity_passed: StrictBool | None = None
    numerical_auditor_independent_pass: StrictBool
    total_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    total_tokens: StrictInt = Field(ge=0)
    hygiene_violations: tuple[str, ...] = ()
    veto_reasons: tuple[str, ...] = ()


class ChampionPassSummary(StrictContractModel):
    """Metrics summary for one pass of the 3x Champion baseline."""

    repeat_index: StrictInt = Field(ge=0)
    cache_mode: CacheMode
    case_count: StrictInt = Field(gt=0)
    execution_accuracy_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    mean_concept_f1: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    mean_ehr_sql_rs: StrictFiniteFloat = Field(ge=-1.0, le=1.0)
    p50_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    p95_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    cache_hit_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    hard_fail_veto_count: StrictInt = Field(ge=0)


class ChampionVarianceSummary(StrictContractModel):
    """Aggregate variance report across 3x Champion baseline passes (COLD -> WARM -> WARM)."""

    manifest_id: str = Field(min_length=1)
    split: EvalSplit
    passes: tuple[ChampionPassSummary, ...] = Field(min_length=1)
    ex_std: StrictFiniteFloat = Field(ge=0.0)
    rs_std: StrictFiniteFloat = Field(ge=0.0)
    concept_f1_std: StrictFiniteFloat = Field(ge=0.0)
    deterministic_ex_identical: StrictBool
    cold_to_warm_speedup_ratio: StrictFiniteFloat = Field(ge=0.0)


class McNemarResult(StrictContractModel):
    """Exact paired McNemar 2x2 table and two-sided binomial p-value."""

    metric_name: str = Field(min_length=1)
    n_pairs: StrictInt = Field(ge=0)
    both_pass: StrictInt = Field(ge=0)
    both_fail: StrictInt = Field(ge=0)
    rescued_by_champion: StrictInt = Field(ge=0)
    regressed_by_champion: StrictInt = Field(ge=0)
    p_value: StrictFiniteFloat = Field(ge=0.0, le=1.0)


class BootstrapCI(StrictContractModel):
    """Cluster-preserving paired bootstrap 95% confidence interval for Champion - Baseline."""

    metric_name: str = Field(min_length=1)
    point_delta: StrictFiniteFloat
    ci_lower_95: StrictFiniteFloat
    ci_upper_95: StrictFiniteFloat
    n_clusters: StrictInt = Field(gt=0)
    n_resamples: StrictInt = Field(gt=0)
    seed: StrictInt


class DiscordantPairRecord(StrictContractModel):
    """Single case where Champion and Baseline disagreed on binary EX or RS == +1."""

    case_id: str = Field(min_length=1)
    tier: BenchmarkTier
    direction: Literal["RESCUED", "REGRESSED"]
    champion_ex: StrictInt = Field(ge=0, le=1)
    baseline_ex: StrictInt = Field(ge=0, le=1)
    champion_rs: Literal[-1, 0, 1]
    baseline_rs: Literal[-1, 0, 1]
    champion_root_cause: RootCauseCode | None = None
    baseline_root_cause: RootCauseCode | None = None
    baseline_veto_triggered: StrictBool = False


class AblationPairComparison(StrictContractModel):
    """Full paired statistical adjudication comparing Champion against one ablation baseline."""

    ablation_id: AblationId
    champion_arm_id: str = Field(min_length=1)
    baseline_arm_id: str = Field(min_length=1)
    n_cases: StrictInt = Field(gt=0)
    mcnemar_ex: McNemarResult
    mcnemar_rs_positive: McNemarResult
    mcnemar_visual_hygiene: McNemarResult
    bootstrap_cis: tuple[BootstrapCI, ...] = ()
    discordant_pairs: tuple[DiscordantPairRecord, ...] = ()
    champion_root_cause_counts: dict[str, StrictInt] = Field(default_factory=dict)
    baseline_root_cause_counts: dict[str, StrictInt] = Field(default_factory=dict)


class ParetoArmMetrics(StrictContractModel):
    """Per-arm accuracy, safety, latency, and token ROI summary."""

    ablation_id: AblationId
    arm_id: str = Field(min_length=1)
    case_count: StrictInt = Field(gt=0)
    execution_accuracy_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    mean_ehr_sql_rs: StrictFiniteFloat = Field(ge=-1.0, le=1.0)
    mean_concept_f1: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    hard_fail_veto_count: StrictInt = Field(ge=0)
    cold_p50_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    cold_p95_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    warm_p50_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    warm_p95_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    mean_total_tokens: StrictFiniteFloat = Field(ge=0.0)
    pareto_efficient: StrictBool


class HoldoutGateResult(StrictContractModel):
    """Result of one DOC-06 / DOC-07 M6 -> M7 Holdout promotion gate."""

    gate_id: str = Field(min_length=1)
    gate_name: str = Field(min_length=1)
    threshold_description: str = Field(min_length=1)
    observed_summary: str = Field(min_length=1)
    passed: StrictBool


class HoldoutPromotionReport(StrictContractModel):
    """Go/No-Go Holdout promotion audit report with Dev vs. Holdout generalization gap."""

    manifest_id: str = Field(min_length=1)
    holdout_case_count: StrictInt = Field(gt=0)
    gates: tuple[HoldoutGateResult, ...] = Field(min_length=1)
    overall_go: StrictBool
    hard_fail_veto_count: StrictInt = Field(ge=0)
    holdout_ex_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    holdout_concept_f1: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    holdout_median_cohort_rel_err: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_tier6_rs: StrictFiniteFloat | None = Field(default=None, ge=-1.0, le=1.0)
    holdout_tier5_stat_accuracy: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    holdout_tier5_small_cell_catch_rate: StrictFiniteFloat | None = Field(
        default=None, ge=0.0, le=1.0
    )
    holdout_plotly_first_pass_rate: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    holdout_array_fidelity_rate: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    holdout_numerical_auditor_pass_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    holdout_cold_p50_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_cold_p95_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_warm_populate_p50_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_warm_populate_p95_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_warm_p50_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_warm_p95_ms: StrictFiniteFloat | None = Field(default=None, ge=0.0)
    holdout_warm_cache_hit_rate: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    dev_ex_rate: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    ex_generalization_gap: StrictFiniteFloat | None = None


class LeakageAuditReport(StrictContractModel):
    """Zero-exemplar-leakage and Dev/Holdout separation audit report."""

    passed: StrictBool
    checked_exemplar_count: StrictInt = Field(ge=0)
    checked_case_count: StrictInt = Field(ge=0)
    violations: tuple[str, ...] = ()


class RunLLMTelemetrySummary(StrictContractModel):
    """Aggregate run-level local/external LLM telemetry summary for M6 artifacts."""

    model_id: str | None = None
    total_turns: StrictInt = Field(default=0, ge=0)
    total_fast_calls: StrictInt = Field(default=0, ge=0)
    total_thinking_calls: StrictInt = Field(default=0, ge=0)
    thinking_escalated_turns: StrictInt = Field(default=0, ge=0)
    stage2_guardrail_fallback_count: StrictInt = Field(default=0, ge=0)
    total_guardrail_fallback_count: StrictInt = Field(default=0, ge=0)
    total_prompt_tokens: StrictInt = Field(default=0, ge=0)
    total_completion_tokens: StrictInt = Field(default=0, ge=0)
    total_tokens: StrictInt = Field(default=0, ge=0)


__all__ = [
    "AblationPairComparison",
    "BenchmarkCase",
    "BenchmarkSuite",
    "BenchmarkTier",
    "BootstrapCI",
    "ChampionPassSummary",
    "ChampionVarianceSummary",
    "DiscordantPairRecord",
    "ExpectedStatSpec",
    "GradedCaseMetrics",
    "HoldoutGateResult",
    "HoldoutPromotionReport",
    "HoldoutSeal",
    "LeakageAuditReport",
    "McNemarResult",
    "ParetoArmMetrics",
    "RunLLMTelemetrySummary",
    "ScalarValue",
]
