"""Typed immutable view models and deterministic UI derivation helpers for desktop_ui."""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field, StrictBool, StrictInt

from engine.contracts import (
    AblationId,
    CacheMode,
    ConfidenceBand,
    DQCaveat,
    EvalSplit,
    PostgresReadOnlyRole,
    ResponseStatus,
    RootCauseCode,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatGuardrail,
    StrictContractModel,
    StrictFiniteFloat,
    TemporalGranularity,
    TriModalResponseEnvelope,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AttemptDiagnostic,
    ConversationalOperation,
    IntentRoutingDecision,
    LLMHealthStatus,
    PlanMode,
    TurnLLMTelemetry,
)


class FollowUpChip(StrictContractModel):
    """Context-aware clinical follow-up prompt suggestion chip."""

    label: str = Field(min_length=1)
    query: str = Field(min_length=1)


class TimelineNode(StrictContractModel):
    """Single turn node in the decoupled TurnLedger + C5 SessionCohortState DAG timeline."""

    turn_seq: StrictInt = Field(ge=1)
    c5_state_version: StrictInt | None = Field(default=None, ge=1)
    parent_c5_version: StrictInt | None = Field(default=None, ge=1)
    advances_c5_state: StrictBool = False
    is_branch_from: StrictInt | None = Field(default=None, ge=1)
    is_active_head: StrictBool
    is_active_c5_head: StrictBool = False
    can_rollback: StrictBool
    turn_index: StrictInt = Field(ge=0)
    user_query: str = Field(min_length=1)
    status: ResponseStatus
    turn_diff_summary: str = Field(min_length=1)
    inclusion_count: StrictInt = Field(ge=0)
    exclusion_count: StrictInt = Field(ge=0)
    arm_count: StrictInt = Field(ge=0)
    created_at: str = Field(min_length=1)


class SQLRetryDiff(StrictContractModel):
    """Unified diff between consecutive SQL safety-gate retry attempts."""

    from_attempt: StrictInt = Field(ge=1, le=3)
    to_attempt: StrictInt = Field(ge=1, le=3)
    unified_diff: str


class ExplainOperatorNode(StrictContractModel):
    """Flattened PostgreSQL EXPLAIN (FORMAT JSON) plan operator tree node."""

    attempt_number: StrictInt = Field(ge=1, le=3)
    node_type: str = Field(min_length=1)
    relation_name: str | None = None
    total_cost: StrictFiniteFloat | None = None
    plan_rows: StrictInt | None = Field(default=None, ge=0)
    depth: StrictInt = Field(ge=0)


class Tier2Payload(StrictContractModel):
    """Tier 2 Clinical Verification Drawer payload."""

    logic_summary: str = Field(min_length=1)
    routing: IntentRoutingDecision | None = None
    query_plan: AnalyticalQueryPlan | None = None
    timeline: tuple[TimelineNode, ...] = ()


class Tier3Payload(StrictContractModel):
    """Tier 3 Engineering & Ablation Inspector payload."""

    stage_waterfall: tuple[StageTelemetryEntry, ...] = ()
    sql_retry_diffs: tuple[SQLRetryDiff, ...] = ()
    explain_operators: tuple[ExplainOperatorNode, ...] = ()
    attempt_diagnostics: tuple[AttemptDiagnostic, ...] = ()
    dq_caveat_details: tuple[DQCaveat, ...] = ()
    has_full_csv: StrictBool = False
    full_row_count: StrictInt = Field(default=0, ge=0)
    preview_row_count: StrictInt = Field(default=0, ge=0)
    llm_telemetry: TurnLLMTelemetry | None = None


class StarterPrompt(StrictContractModel):
    """Plain-English clinical starter card shown only on an empty Tier 1 canvas."""

    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    query: str = Field(min_length=1)


class PresentedCaveat(StrictContractModel):
    """Deterministic Tier 1 presentation model for non-suppressible safety and DQ caveats."""

    kind: Literal["guardrail", "dq_caveat", "clinical_notice"]
    severity: Literal["critical", "warning", "info"]
    title: str = Field(min_length=1)
    plain_english: str = Field(min_length=1)
    raw_id: str | None = None
    raw_message: str = Field(min_length=1)
    inspect_target: Literal["tier3_dq", "tier2_stats", "tier2_logic"] | None = None


class TurnViewPayload(StrictContractModel):
    """Complete progressive-disclosure payload returned to the browser SPA."""

    session_id: str = Field(min_length=1)
    turn_seq: StrictInt = Field(ge=1)
    c5_state_version: StrictInt | None = Field(default=None, ge=1)
    parent_c5_version: StrictInt | None = Field(default=None, ge=1)
    advances_c5_state: StrictBool = False
    turn_index: StrictInt = Field(ge=0)
    user_query: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    is_historical_view: StrictBool = False
    c9: TriModalResponseEnvelope
    presented_caveats: tuple[PresentedCaveat, ...] = ()
    follow_up_chips: tuple[FollowUpChip, ...] = ()
    tier2: Tier2Payload
    tier3: Tier3Payload
    requested_export_format: Literal["xlsx", "csv"] | None = None
    short_circuit_reason: str | None = None


class SessionSummary(StrictContractModel):
    """Summary entry for the session picker."""

    session_id: str = Field(min_length=1)
    latest_turn_seq: StrictInt = Field(ge=1)
    latest_c5_version: StrictInt | None = Field(default=None, ge=1)
    turn_count: StrictInt = Field(ge=1)
    updated_at: str = Field(min_length=1)
    latest_query: str = Field(min_length=1)


class DemoPreset(StrictContractModel):
    """Quick-launch scenario chip across all 6 clinical benchmark tiers."""

    tier: str = Field(min_length=1)
    label: str = Field(min_length=1)
    query: str = Field(min_length=1)


class HealthPayload(StrictContractModel):
    """Server health and capability payload."""

    status: str = Field(min_length=1)
    mode: Literal["live", "demo"]
    manifest_id: str = Field(min_length=1)
    plotly_local_available: StrictBool
    starter_prompts: tuple[StarterPrompt, ...] = ()
    demo_presets: tuple[DemoPreset, ...] = ()
    llm: LLMHealthStatus | None = None
    default_execution_mode: Literal["agentic", "deterministic"] = "deterministic"


class M6RunDescriptor(StrictContractModel):
    """Metadata descriptor for an auto-discovered M6 run or frozen receipt snapshot."""

    run_id: str = Field(min_length=1)
    source: Literal["disk", "frozen_receipt_snapshot"]
    has_adjudication: StrictBool = False
    has_variance: StrictBool = False
    has_holdout_report: StrictBool = False
    c10_files: tuple[str, ...] = ()


class M6C10CaseSummary(StrictContractModel):
    """Read-only summary of a single validated C10 AblationEvidenceBundle."""

    bundle_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    ablation_id: AblationId
    arm_id: str = Field(min_length=1)
    split: EvalSplit
    cache_mode: CacheMode
    ehr_sql_reliability_score: StrictInt
    primary_root_cause: RootCauseCode | None = None
    any_hard_fail_veto: StrictBool
    total_latency_ms: StrictFiniteFloat = Field(ge=0.0)
    render_mode: VisualRenderMode
    status: ResponseStatus
    concept_grounding: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    sql_safety: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    cohort_fidelity: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    statistical_rigor: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    visual_appropriateness: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    narrative_faithfulness: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    glass_box_transparency: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    executed_role: PostgresReadOnlyRole | None = None


class M6RunPayload(StrictContractModel):
    """Tier 3 read-only M6 C10 & ablation evidence payload (zero eval_lab import)."""

    run_id: str = Field(min_length=1)
    source: Literal["disk", "frozen_receipt_snapshot"]
    badge: str = Field(min_length=1)
    manifest_id: str = Field(min_length=1)
    champion_variance: dict[str, Any] | None = None
    ablation_adjudication: dict[str, Any] | None = None
    holdout_promotion_report: dict[str, Any] | None = None
    c10_bundles: tuple[M6C10CaseSummary, ...] = ()


def compute_sql_retry_diffs(
    receipts: Sequence[SQLSafetyExecutionReceipt],
) -> tuple[SQLRetryDiff, ...]:
    """Compute unified SQL diffs across consecutive C6 attempt receipts."""
    if len(receipts) < 2:
        return ()
    ordered = sorted(receipts, key=lambda r: r.attempt_number)
    diffs: list[SQLRetryDiff] = []
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        diff_lines = difflib.unified_diff(
            prev.sql_text.splitlines(),
            curr.sql_text.splitlines(),
            fromfile=f"attempt_{prev.attempt_number}.sql",
            tofile=f"attempt_{curr.attempt_number}.sql",
            lineterm="",
        )
        diffs.append(
            SQLRetryDiff(
                from_attempt=prev.attempt_number,
                to_attempt=curr.attempt_number,
                unified_diff="\n".join(diff_lines) or "(No lexical SQL delta)",
            )
        )
    return tuple(diffs)


def _walk_pg_plan(
    node: dict[str, Any],
    *,
    attempt_number: int,
    depth: int,
    out: list[ExplainOperatorNode],
) -> None:
    node_type = str(node.get("Node Type") or "Unknown")
    relation = node.get("Relation Name")
    total_cost_raw = node.get("Total Cost")
    plan_rows_raw = node.get("Plan Rows")
    total_cost = float(total_cost_raw) if isinstance(total_cost_raw, (int, float)) else None
    plan_rows = int(plan_rows_raw) if isinstance(plan_rows_raw, (int, float)) else None
    out.append(
        ExplainOperatorNode(
            attempt_number=attempt_number,
            node_type=node_type,
            relation_name=str(relation) if relation is not None else None,
            total_cost=total_cost,
            plan_rows=max(0, plan_rows) if plan_rows is not None else None,
            depth=depth,
        )
    )
    children = node.get("Plans")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                _walk_pg_plan(child, attempt_number=attempt_number, depth=depth + 1, out=out)


def extract_explain_operators(
    attempts: Sequence[AttemptDiagnostic],
) -> tuple[ExplainOperatorNode, ...]:
    """Extract flattened PostgreSQL EXPLAIN operator nodes from AttemptDiagnostic records."""
    nodes: list[ExplainOperatorNode] = []
    for diag in attempts:
        if diag.explain_result is None or not diag.explain_result.raw_plan:
            continue
        raw = diag.explain_result.raw_plan
        root = raw.get("Plan") if isinstance(raw.get("Plan"), dict) else raw
        if isinstance(root, dict) and ("Node Type" in root or "Plans" in root):
            _walk_pg_plan(root, attempt_number=diag.attempt_number, depth=0, out=nodes)
    return tuple(nodes)


def build_logic_summary(
    routing: IntentRoutingDecision | None,
    query_plan: AnalyticalQueryPlan | None,
    envelope: TriModalResponseEnvelope,
) -> str:
    """Assemble a concise plain-English analytical step summary for Tier 2."""
    parts: list[str] = []
    if routing is not None:
        parts.append(
            f"Classified as {routing.operation.value} ({routing.analytical_tier.value}) — "
            f"{routing.routing_rationale}"
        )
    else:
        parts.append(f"Turn executed with status {envelope.status.value}.")

    if query_plan is not None:
        tables = ", ".join(query_plan.target_tables)
        parts.append(
            f"Compiled {query_plan.plan_mode.value} plan targeting [{tables}] "
            f"(enforced row limit {query_plan.enforced_row_limit:,})."
        )
        if query_plan.plan_notes:
            parts.append("Plan notes: " + "; ".join(query_plan.plan_notes))

    cohort = envelope.telemetry.cohort_state
    if cohort is not None:
        parts.append(f"Cohort state v{cohort.state_version}: {cohort.turn_diff_summary}.")

    if envelope.structured_evidence.statistical_results:
        families = ", ".join(
            s.test_family.value for s in envelope.structured_evidence.statistical_results
        )
        parts.append(f"Deterministic statistical tier executed: {families}.")

    return " ".join(parts)


def derive_follow_up_chips(
    envelope: TriModalResponseEnvelope,
    *,
    query_plan: AnalyticalQueryPlan | None = None,
    routing: IntentRoutingDecision | None = None,
) -> tuple[FollowUpChip, ...]:
    """Derive 2-4 shape-aware clinical follow-up chips strictly from C9/routing/plan state."""
    status = envelope.status
    cohort = envelope.telemetry.cohort_state
    csets = envelope.telemetry.concept_sets
    stats = envelope.structured_evidence.statistical_results

    if status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE:
        return (
            FollowUpChip(
                label="Explore Type 2 diabetes cohort",
                query="How many patients have Type 2 diabetes?",
            ),
            FollowUpChip(
                label="Check HbA1c measurement trends",
                query="Show monthly HbA1c measurement trends for Type 2 diabetes patients.",
            ),
        )

    if status == ResponseStatus.ZERO_COHORT:
        return (
            FollowUpChip(
                label="Broaden to Type 2 diabetes",
                query="How many patients have Type 2 diabetes?",
            ),
            FollowUpChip(
                label="Explain prior cohort",
                query="Explain the last verified query and concept mapping.",
            ),
        )

    starter_exploration = (
        FollowUpChip(
            label="Explore Type 2 diabetes cohort",
            query="How many patients have Type 2 diabetes?",
        ),
        FollowUpChip(
            label="Check hypertension by clinic",
            query="Show essential hypertension patients broken down by clinic",
        ),
        FollowUpChip(
            label="Show monthly diabetes trends",
            query="Show the monthly trend of type 2 diabetes mellitus since 2020",
        ),
        FollowUpChip(
            label="Compare metformin vs lisinopril",
            query="Compare HbA1c between patients taking metformin vs lisinopril",
        ),
    )

    if status == ResponseStatus.AMBIGUOUS_CLARIFICATION:
        if csets and csets[0].confidence_band == ConfidenceBand.AMBIGUOUS:
            span = csets[0].entity_span
            return (
                FollowUpChip(
                    label=f"Specify diagnosis for {span}",
                    query=f"Show patients with diagnosed {span} condition.",
                ),
                FollowUpChip(
                    label=f"Specify lab measurement for {span}",
                    query=f"Show numeric {span} laboratory measurement trends.",
                ),
            )
        return starter_exploration

    if cohort is None:
        return starter_exploration

    plan_mode = query_plan.plan_mode if query_plan is not None else None
    op = routing.operation if routing is not None else None
    active_dims = {
        d.casefold() for d in (routing.breakdown_dimensions if routing is not None else ())
    }
    preview_rows = envelope.structured_evidence.preview_rows
    active_cols: set[str] = set(preview_rows[0].keys()) if preview_rows else set()
    df_profile = envelope.structured_evidence.dataframe_profile
    if df_profile is not None:
        active_cols.update(c.name for c in df_profile.columns)
    active_cols_cf = {c.casefold() for c in active_cols}

    is_temporal = (
        plan_mode == PlanMode.TEMPORAL_TREND
        or cohort.active_granularity != TemporalGranularity.NONE
        or bool(active_cols_cf & {"year_month", "period_start", "year", "quarter"})
    )
    is_sex = bool(active_dims & {"gender", "gender_name", "sex"}) or bool(
        active_cols_cf & {"gender_name", "sex"}
    )
    is_age = bool(active_dims & {"age_band"}) or ("age_band" in active_cols_cf)
    is_clinic = bool(active_dims & {"care_site", "care_site_name", "clinic"}) or (
        "care_site_name" in active_cols_cf
    )

    # Shape 1: COHORT_LINE_LIST
    if plan_mode == PlanMode.COHORT_LINE_LIST:
        if op == ConversationalOperation.EXPORT_REQUEST:
            return (
                FollowUpChip(
                    label="Show volume over time",
                    query="Show volume over time for this cohort",
                ),
                FollowUpChip(
                    label="Break down by clinic",
                    query="Break down the current cohort by clinic",
                ),
                FollowUpChip(
                    label="Break down by age band",
                    query="Break down the current cohort by age band",
                ),
                FollowUpChip(
                    label="Break down by sex",
                    query="Break down the current cohort by sex",
                ),
            )
        return (
            FollowUpChip(
                label="Export line list to Excel",
                query="Export this table to Excel",
            ),
            FollowUpChip(
                label="Show volume over time",
                query="Show volume over time for this cohort",
            ),
            FollowUpChip(
                label="Break down by clinic",
                query="Break down the current cohort by clinic",
            ),
            FollowUpChip(
                label="Break down by age band",
                query="Break down the current cohort by age band",
            ),
        )

    # Shape 2: COMPARE_ARMS / CATEGORICAL_CONTINGENCY
    if cohort.comparison_arms or plan_mode in (
        PlanMode.COMPARE_ARMS_EXTRACT,
        PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT,
    ):
        if any(StatGuardrail.SMALL_CELL_BLOCKED in s.guardrails for s in stats):
            return (
                FollowUpChip(
                    label="Broaden cohort to clear small-cell block",
                    query=(
                        "Compare HbA1c between Type 2 diabetes patients taking metformin vs insulin"
                    ),
                ),
                FollowUpChip(
                    label="Patient list for chart review",
                    query="Give me a patient-level line list for chart review",
                ),
                FollowUpChip(
                    label="Export table to Excel",
                    query="Export this table to Excel",
                ),
                FollowUpChip(
                    label="Explain prior query provenance",
                    query="Explain the prior query and concept mapping.",
                ),
            )
        return (
            FollowUpChip(
                label="Patient list for chart review",
                query="Give me a patient-level line list for chart review",
            ),
            FollowUpChip(
                label="Break down by clinic",
                query="Break down the current cohort by clinic",
            ),
            FollowUpChip(
                label="Export table to Excel",
                query="Export this table to Excel",
            ),
            FollowUpChip(
                label="Explain prior query provenance",
                query="Explain the prior query and concept mapping.",
            ),
        )

    # Shape 3: 1-row KPI / KPI Chart Guidance
    if envelope.visual.render_mode == VisualRenderMode.KPI_CARD:
        if op == ConversationalOperation.CHART_REQUEST:
            return (
                FollowUpChip(
                    label="Show volume over time",
                    query="Show volume over time for this cohort",
                ),
                FollowUpChip(
                    label="Break down by age band",
                    query="Break down the current cohort by age band",
                ),
                FollowUpChip(
                    label="Break down by sex",
                    query="Break down the current cohort by sex",
                ),
                FollowUpChip(
                    label="Break down by clinic",
                    query="Break down the current cohort by clinic",
                ),
            )
        return (
            FollowUpChip(
                label="Show volume over time",
                query="Show volume over time for this cohort",
            ),
            FollowUpChip(
                label="Break down by age band",
                query="Break down the current cohort by age band",
            ),
            FollowUpChip(
                label="Break down by clinic",
                query="Break down the current cohort by clinic",
            ),
            FollowUpChip(
                label="Patient list for chart review",
                query="Give me a patient-level line list for chart review",
            ),
        )

    # Shape 4: Breakdown / Temporal Trend / Chart (suppress already-active dimensions)
    if (
        plan_mode in (PlanMode.DEMOGRAPHIC_BREAKDOWN, PlanMode.TEMPORAL_TREND)
        or envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    ):
        pivots: list[FollowUpChip] = []
        if not is_temporal:
            pivots.append(
                FollowUpChip(
                    label="Show volume over time",
                    query="Show volume over time for this cohort",
                )
            )
        if not is_age:
            pivots.append(
                FollowUpChip(
                    label="Break down by age band",
                    query="Break down the current cohort by age band",
                )
            )
        if not is_clinic:
            pivots.append(
                FollowUpChip(
                    label="Break down by clinic",
                    query="Break down the current cohort by clinic",
                )
            )
        if not is_sex:
            pivots.append(
                FollowUpChip(
                    label="Break down by sex",
                    query="Break down the current cohort by sex",
                )
            )
        selected = [
            *pivots[:3],
            FollowUpChip(
                label="Patient list for chart review",
                query="Give me a patient-level line list for chart review",
            ),
        ]
        return tuple(selected[:4])

    # Fallback (e.g., EXPLAIN_PRIOR or other active-cohort TABLE_ONLY/EMPTY_STATE turns)
    return (
        FollowUpChip(
            label="Show volume over time",
            query="Show volume over time for this cohort",
        ),
        FollowUpChip(
            label="Break down by clinic",
            query="Break down the current cohort by clinic",
        ),
        FollowUpChip(
            label="Patient list for chart review",
            query="Give me a patient-level line list for chart review",
        ),
        FollowUpChip(
            label="Export table to Excel",
            query="Export this table to Excel",
        ),
    )


__all__ = [
    "DemoPreset",
    "ExplainOperatorNode",
    "FollowUpChip",
    "HealthPayload",
    "M6C10CaseSummary",
    "M6RunDescriptor",
    "M6RunPayload",
    "PresentedCaveat",
    "SQLRetryDiff",
    "SessionSummary",
    "StarterPrompt",
    "Tier2Payload",
    "Tier3Payload",
    "TimelineNode",
    "TurnViewPayload",
    "build_logic_summary",
    "compute_sql_retry_diffs",
    "derive_follow_up_chips",
    "extract_explain_operators",
]
