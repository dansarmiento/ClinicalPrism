"""Subsystem 5: Unified C9 TriModalResponseEnvelope Assembler."""

from __future__ import annotations

import dataclasses
import math

from engine.contracts import (
    CohortSanityStatus,
    GlassBoxTelemetryBlock,
    ResponseStatus,
    StatGuardrail,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from engine.presentation.chart_router import route_visual
from engine.presentation.hygiene_validator import validate_plotly_hygiene
from engine.presentation.llm import PresentationLLMClient
from engine.presentation.narrator import synthesize_grounded_narrative
from engine.presentation.plotly_builder import FidelityContext, build_plotly_visual
from engine.presentation.profiler import profile_tabular_result
from engine.presentation.types import (
    ChartRoutingDecision,
    HygieneAuditReport,
    PresentationRequest,
    PresentationResult,
    ProfileAnalysis,
    ScalarValue,
)

_GUARDRAIL_BANNERS: dict[StatGuardrail, str] = {
    StatGuardrail.OBSERVATIONAL_NON_CAUSAL: (
        "Observational analysis only; associations do not establish causal treatment effects."
    ),
    StatGuardrail.LOW_POWER: (
        "Low statistical power warning: at least one group has sample size 10 <= n < 30."
    ),
    StatGuardrail.SMALL_CELL_BLOCKED: (
        "Small-cell privacy guardrail active (n < 10): inferential p-values are suppressed."
    ),
}

LINE_LIST_GOVERNANCE_BANNER = (
    "Patient-level chart-review line list (synthetic Synthea cohort): verify institutional "
    "IRB and PHI/HIPAA governance approvals before exporting or sharing real EHR patient "
    "identifiers."
)
LINE_LIST_SMALL_COHORT_BANNER = (
    "Small-cohort patient-level list (n < 10): exercise heightened privacy and IRB review "
    "before exporting."
)


def _collect_caveats(
    request: PresentationRequest,
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    hygiene_report: HygieneAuditReport | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    banners: list[str] = []
    dq_refs = tuple(dict.fromkeys(c.caveat_id for c in request.dq_caveats))

    for cav in request.dq_caveats:
        banners.append(f"[{cav.caveat_id}] {cav.message}")

    for stat in request.statistical_results:
        for guard in stat.guardrails:
            msg = _GUARDRAIL_BANNERS.get(guard)
            if msg:
                banners.append(msg)

    if any(r.cohort_sanity_status == CohortSanityStatus.WARNING for r in request.sql_receipts):
        banners.append(
            "Cohort sanity check issued a WARNING (e.g., extreme retention or age dispersion)."
        )

    if analysis is not None:
        if analysis.profile.truncated:
            banners.append(
                f"Result set truncated at enforced row limit ({request.enforced_row_limit:,} rows)."
            )
        if analysis.small_cell_labels and request.plan_mode_hint != "COHORT_LINE_LIST":
            banners.append(
                f"Small-cell counts (n < {request.config.small_cell_threshold}) detected in "
                f"{len(analysis.small_cell_labels)} category row(s); interpret with caution."
            )

    if (
        request.plan_mode_hint == "COHORT_LINE_LIST"
        and not request.is_explain_prior
        and request.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        and analysis is not None
        and analysis.profile.row_count > 0
    ):
        banners.append(LINE_LIST_GOVERNANCE_BANNER)
        if analysis.profile.row_count < request.config.small_cell_threshold:
            banners.append(LINE_LIST_SMALL_COHORT_BANNER)

    banners.extend(decision.caveat_messages)

    if hygiene_report is not None and not hygiene_report.passed:
        banners.append("Chart degraded to TABLE_ONLY after failing Clinical Visual Hygiene Gate.")

    return (tuple(dict.fromkeys(banners)), dq_refs)


def _collect_citations(
    request: PresentationRequest,
    analysis: ProfileAnalysis | None,
) -> tuple[str, ...]:
    citations: list[str] = []
    for stat in request.statistical_results:
        citations.append(stat.compute_id)
    for rcpt in request.sql_receipts:
        citations.append(rcpt.receipt_id)
    for cs in request.concept_sets:
        citations.append(cs.concept_set_id)
    if analysis is not None:
        citations.append(analysis.profile.profile_id)
    return tuple(dict.fromkeys(citations))


def _build_preview_rows(
    analysis: ProfileAnalysis | None,
    max_preview_rows: int,
) -> tuple[dict[str, ScalarValue], ...]:
    if analysis is None or not analysis.column_names or not analysis.normalized_rows:
        return ()
    subset = analysis.normalized_rows[:max_preview_rows]
    return tuple(dict(zip(analysis.column_names, row, strict=True)) for row in subset)


def assemble_trimodal_response(
    request: PresentationRequest,
    *,
    llm_client: PresentationLLMClient | None = None,
) -> PresentationResult:
    """Assemble and validate a complete C9 TriModalResponseEnvelope across Subsystems 1-5."""
    eff_req = request

    # Guard C9._validate_status_and_telemetry: SUCCESS* requires C5 cohort_state & non-empty C6
    if eff_req.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS) and (
        eff_req.cohort_state is None or not eff_req.sql_receipts
    ):
        eff_req = dataclasses.replace(
            eff_req,
            status=ResponseStatus.EXECUTION_FAILED,
            short_circuit_reason=(
                eff_req.short_circuit_reason
                or "Missing required C5 cohort_state or C6 sql_receipts provenance."
            ),
        )

    # Subsystem 1: Deterministic DataFrame Profiler (zero pandas)
    analysis: ProfileAnalysis | None = None
    if (
        eff_req.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        and eff_req.column_names
        and not (eff_req.is_explain_prior and not eff_req.rows)
    ):
        q_hash = eff_req.sql_receipts[-1].query_hash if eff_req.sql_receipts else ("0" * 64)
        analysis = profile_tabular_result(
            query_hash=q_hash,
            column_names=eff_req.column_names,
            rows=eff_req.rows,
            truncated=eff_req.truncated,
            concept_sets=eff_req.concept_sets,
            cohort_state=eff_req.cohort_state,
            config=eff_req.config,
        )

    # Subsystem 2: Deterministic Data-Shape-to-Chart Routing
    decision = route_visual(analysis, eff_req)

    # Subsystem 3: Declarative Plotly Builder + Clinical Visual Hygiene Gate
    visual, fidelity_ctx = build_plotly_visual(analysis, decision, eff_req)
    hygiene_report: HygieneAuditReport | None = None
    if isinstance(fidelity_ctx, FidelityContext):
        hygiene_report = validate_plotly_hygiene(
            visual,
            authorized_values=fidelity_ctx.authorized_values,
            expected_unit=fidelity_ctx.expected_unit,
            has_small_cells=fidelity_ctx.has_small_cells,
            has_long_labels=fidelity_ctx.has_long_labels,
            time_series_gap_flag=fidelity_ctx.time_series_gap_flag,
            small_cell_blocked=fidelity_ctx.small_cell_blocked,
            max_label_len=fidelity_ctx.max_label_len,
        )
        if not hygiene_report.passed:
            visual = VisualBlock(
                render_mode=VisualRenderMode.TABLE_ONLY,
                alt_text=(
                    "Tabular view rendered after chart failed Clinical Visual Hygiene Gate: "
                    + "; ".join(hygiene_report.violations[:3])
                ),
                chart_spec=None,
                rendered_spec=None,
            )

    # Collect caveats & citations
    caveat_banners, dq_caveat_refs = _collect_caveats(eff_req, analysis, decision, hygiene_report)
    evidence_citations = _collect_citations(eff_req, analysis)

    # Subsystem 4: 3-Beat Grounded Text Synthesizer + Post-Synthesis Numerical Auditor
    narrative, num_audit, llm_pt, llm_ct, used_fallback = synthesize_grounded_narrative(
        eff_req,
        analysis=analysis,
        decision=decision,
        caveat_banners=caveat_banners,
        evidence_citations=evidence_citations,
        llm_client=llm_client,
    )

    # Defense-in-depth against C9._validate_status_and_telemetry
    final_status = eff_req.status
    if final_status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS):
        if not narrative.numerical_auditor_passed:
            final_status = ResponseStatus.EXECUTION_FAILED
            visual = VisualBlock(
                render_mode=VisualRenderMode.EMPTY_STATE,
                alt_text="Empty visual state due to numerical audit failure.",
                chart_spec=None,
                rendered_spec=None,
            )
        else:
            has_any_caveat = (
                bool(narrative.caveat_banners)
                or any(bool(s.guardrails) for s in eff_req.statistical_results)
                or bool(dq_caveat_refs)
            )
            final_status = (
                ResponseStatus.SUCCESS_WITH_CAVEATS if has_any_caveat else ResponseStatus.SUCCESS
            )

    preview_rows = (
        ()
        if final_status == ResponseStatus.EXECUTION_FAILED
        else _build_preview_rows(analysis, eff_req.config.max_preview_rows)
    )
    stat_results = (
        () if final_status == ResponseStatus.EXECUTION_FAILED else eff_req.statistical_results
    )

    latency = (
        float(eff_req.total_latency_ms)
        if math.isfinite(float(eff_req.total_latency_ms)) and eff_req.total_latency_ms >= 0.0
        else 0.0
    )

    envelope = TriModalResponseEnvelope(
        response_id=eff_req.response_id,
        session_id=eff_req.session_id,
        turn_index=eff_req.turn_index,
        status=final_status,
        narrative=narrative,
        structured_evidence=StructuredEvidenceBlock(
            statistical_results=stat_results,
            dataframe_profile=analysis.profile if analysis is not None else None,
            preview_rows=preview_rows,
        ),
        visual=visual,
        telemetry=GlassBoxTelemetryBlock(
            trace_id=eff_req.trace_id,
            total_latency_ms=latency,
            prompt_tokens=max(0, eff_req.prompt_tokens + llm_pt),
            completion_tokens=max(0, eff_req.completion_tokens + llm_ct),
            concept_sets=eff_req.concept_sets,
            cohort_state=eff_req.cohort_state,
            sql_receipts=eff_req.sql_receipts,
            dq_caveat_refs=dq_caveat_refs,
        ),
    )

    return PresentationResult(
        envelope=envelope,
        profile_analysis=analysis,
        routing_decision=decision,
        hygiene_report=hygiene_report,
        numerical_audit=num_audit,
        llm_prompt_tokens=llm_pt,
        llm_completion_tokens=llm_ct,
        used_deterministic_fallback=used_fallback,
    )


__all__ = [
    "LINE_LIST_GOVERNANCE_BANNER",
    "LINE_LIST_SMALL_COHORT_BANNER",
    "assemble_trimodal_response",
]
