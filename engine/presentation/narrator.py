"""Subsystem 4a: Strict 3-Beat Grounded Text Synthesizer with Bounded LLM Repair."""

from __future__ import annotations

from collections.abc import Sequence

from engine.contracts import (
    NarrativeBlock,
    ResponseStatus,
    SQLFailureBucket,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    VisualRenderMode,
)
from engine.presentation.llm import PresentationLLMClient
from engine.presentation.numerical_auditor import (
    audit_narrative_numbers,
    build_allowed_ledger,
)
from engine.presentation.types import (
    ChartRoutingDecision,
    NarrativeSynthesisMode,
    NumericalAuditReport,
    PresentationRequest,
    ProfileAnalysis,
)

FALLBACK_AUDIT_CAVEAT = (
    "Narrative reverted to deterministic grounded summary after numerical consistency "
    "audit detected ungrounded values."
)


def _format_kpi_kv(analysis: ProfileAnalysis) -> str:
    row = analysis.normalized_rows[0]
    kv = [
        f"{col.replace('_', ' ')}="
        + (
            _fmt_num(float(val))
            if isinstance(val, (int, float)) and not isinstance(val, bool)
            else str(val)
        )
        for col, val in zip(analysis.column_names, row, strict=True)
        if val is not None
    ]
    return "; ".join(kv)


def _fmt_num(val: float) -> str:
    if val == 0.0:
        return "0"
    if val.is_integer():
        return f"{int(val):,}"
    if abs(val) < 1e-3:
        return f"{val:.2e}"
    if abs(val) < 1.0:
        return f"{val:.4f}"
    return f"{val:,.2f}"


def _format_scope_phrase(request: PresentationRequest) -> str:
    spans = [cs.entity_span for cs in request.concept_sets if cs.entity_span]
    if spans:
        return ", ".join(dict.fromkeys(spans))
    if request.cohort_state is not None and request.cohort_state.inclusion_criteria:
        return ", ".join(c.label for c in request.cohort_state.inclusion_criteria)
    return "the active cohort"


def _format_followup_suggestions(request: PresentationRequest) -> list[str]:
    if request.status == ResponseStatus.AMBIGUOUS_CLARIFICATION:
        return [
            "Reply with the exact clinical term or OMOP concept to disambiguate the cohort.",
            "Optionally specify a date range or age restriction to narrow the population.",
        ]
    if request.status == ResponseStatus.ZERO_COHORT:
        return [
            "Broaden the clinical criteria or remove restrictive inclusion/exclusion filters.",
            "Try an alternative clinical synonym or check active concepts in the dataset.",
        ]
    if request.status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE:
        return [
            "Ask a clinical cohort, prevalence, lab, survival, or treatment pathway question.",
            "Specify a patient population, condition, drug exposure, or measurement.",
        ]
    if request.status == ResponseStatus.EXECUTION_FAILED:
        return [
            "Rephrase the analytical question with explicit cohort or outcome criteria.",
            "Break a complex multi-step query into a single cohort definition and refinement.",
        ]
    if request.statistical_results:
        return [
            "Stratify this comparison by age band or gender to inspect subgroup consistency.",
            "Inspect longitudinal treatment pathways or time-to-event survival for these arms.",
        ]
    return [
        "Stratify these results by age band or gender, or compare treatment arms.",
        "Ask for a statistical comparison or longitudinal trend analysis on this cohort.",
    ]


def _build_short_circuit_narrative(
    request: PresentationRequest,
    caveat_banners: Sequence[str],
) -> str:
    scope = _format_scope_phrase(request)
    followups = _format_followup_suggestions(request)

    if request.status == ResponseStatus.AMBIGUOUS_CLARIFICATION:
        if not request.concept_sets and request.short_circuit_reason:
            beat1 = f"**Direct Answer:** {request.short_circuit_reason}"
            beat2 = (
                "**Details & Caveats:** No SQL query or export was executed because an active "
                "verified cohort result is required first."
            )
        else:
            candidates = [
                f"{item.concept_name} (concept_id {item.concept_id})"
                for cs in request.concept_sets
                for item in cs.concepts[:3]
                if not item.is_excluded
            ]
            cand_text = " Candidate concepts: " + "; ".join(candidates) + "." if candidates else ""
            beat1 = (
                f"**Direct Answer:** Terminology grounding for '{scope}' was ambiguous and "
                "requires clarification before executing SQL."
            )
            beat2 = (
                f"**Details & Caveats:** Multiple candidate clinical meanings matched '{scope}'."
                f"{cand_text}"
            )
    elif request.status == ResponseStatus.ZERO_COHORT:
        beat1 = (
            f"**Direct Answer:** The requested cohort criteria ({scope}) matched 0 patients "
            "in the current OMOP dataset."
        )
        beat2 = (
            "**Details & Caveats:** No SQL query was executed because terminology grounding "
            "returned 0 matching persons."
        )
    elif request.status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE:
        beat1 = (
            "**Direct Answer:** This request is outside the supported clinical OMOP cohort "
            "analytics scope."
        )
        beat2 = (
            "**Details & Caveats:** Only clinical cohort, epidemiological, and OMOP "
            "analytics queries are supported."
        )
    else:
        # EXECUTION_FAILED
        bucket_note = ""
        if request.sql_receipts and request.sql_receipts[-1].failure_bucket is not None:
            bucket = request.sql_receipts[-1].failure_bucket
            reason_text = request.short_circuit_reason or ""
            if (
                bucket == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                and "explain" in reason_text.casefold()
                and "timeout" not in reason_text.casefold()
            ):
                bucket_label = "EXPLAIN_COST_POLICY_REJECTION"
            else:
                bucket_label = bucket.value
            bucket_note = f" Failure category: {bucket_label}."
        beat1 = (
            "**Direct Answer:** Query execution failed safety or runtime verification, so no "
            "analytical values are reported."
        )
        beat2 = (
            "**Details & Caveats:** Bounded execution or session-state prerequisites did not "
            "succeed." + bucket_note
        )

    if caveat_banners:
        beat2 += " See attached caveat banner(s) for active data-quality or guardrail notices."
    beat3 = "**Suggested Follow-Ups:**\n" + "\n".join(f"- {s}" for s in followups)
    return f"{beat1}\n\n{beat2}\n\n{beat3}"


def _build_explain_prior_narrative(
    request: PresentationRequest,
    caveat_banners: Sequence[str],
) -> str:
    state = request.cohort_state
    assert state is not None
    scope = _format_scope_phrase(request)
    receipt_count = len(request.sql_receipts)
    tables = tuple(
        dict.fromkeys(tbl for rcpt in request.sql_receipts for tbl in rcpt.referenced_tables)
    )
    table_str = ", ".join(tables) if tables else "governed analytics marts"
    beat1 = (
        f"**Direct Answer:** Prior cohort state v{state.state_version} covers {scope} "
        f"with {receipt_count} verified SQL receipt(s) against {table_str}."
    )
    beat2 = (
        f"**Key Provenance & Caveats:** Active criteria include "
        f"{len(state.inclusion_criteria)} inclusion, {len(state.exclusion_criteria)} exclusion, "
        f"and {len(state.comparison_arms)} comparison arm(s)."
    )
    if caveat_banners:
        beat2 += " See attached caveat banner(s) for domain data-quality notices."
    beat3 = (
        "**Suggested Follow-Ups:**\n"
        "- Refine this cohort with an additional inclusion/exclusion criterion or date window.\n"
        "- Run a statistical comparison or longitudinal trend on this cohort."
    )
    return f"{beat1}\n\n{beat2}\n\n{beat3}"


def _describe_stat_result(stat: StatisticalComputeResult) -> str:
    small_blocked = StatGuardrail.SMALL_CELL_BLOCKED in stat.guardrails
    arm_parts = []
    for g in stat.group_summaries:
        if g.median is not None and g.iqr is not None:
            arm_parts.append(
                f"{g.group_label} (n={g.n:,}, median={_fmt_num(g.median)}, IQR={_fmt_num(g.iqr)})"
            )
        elif g.mean is not None:
            sd_str = f", SD={_fmt_num(g.sd)}" if g.sd is not None else ""
            arm_parts.append(f"{g.group_label} (n={g.n:,}, mean={_fmt_num(g.mean)}{sd_str})")
        else:
            arm_parts.append(f"{g.group_label} (n={g.n:,})")
    arms_str = "; ".join(arm_parts)

    eff_str = ""
    if stat.effect_size is not None and stat.ci_95 is not None:
        eff_str = (
            f" Effect {stat.effect_size.metric_name}={_fmt_num(stat.effect_size.value)} "
            f"(95% CI [{_fmt_num(stat.ci_95.lower)}, {_fmt_num(stat.ci_95.upper)}])."
        )
    elif stat.effect_size is not None:
        eff_str = f" Effect {stat.effect_size.metric_name}={_fmt_num(stat.effect_size.value)}."

    if small_blocked:
        p_str = " Inferential p-values are suppressed due to small-cell guardrail (n < 10)."
    else:
        p_val = (
            stat.fdr_adjusted_p_value if stat.fdr_adjusted_p_value is not None else stat.raw_p_value
        )
        if p_val is not None:
            p_lbl = "FDR-adjusted p" if stat.fdr_adjusted_p_value is not None else "p"
            p_str = f" {p_lbl} < 0.0001." if p_val < 0.0001 else f" {p_lbl} = {_fmt_num(p_val)}."
        else:
            p_str = ""

    return f"{stat.test_family.value}: {arms_str}.{eff_str}{p_str}".strip()


def build_deterministic_narrative(
    request: PresentationRequest,
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    caveat_banners: Sequence[str],
) -> str:
    """Build strict 3-beat grounded clinical narrative strictly from verified artifacts."""
    if request.status in (
        ResponseStatus.AMBIGUOUS_CLARIFICATION,
        ResponseStatus.ZERO_COHORT,
        ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        ResponseStatus.EXECUTION_FAILED,
    ):
        return _build_short_circuit_narrative(request, caveat_banners)

    if request.is_explain_prior and (analysis is None or analysis.profile.row_count == 0):
        return _build_explain_prior_narrative(request, caveat_banners)

    scope = _format_scope_phrase(request)
    unit_sfx = (
        f" ({analysis.resolved_unit_label})"
        if analysis is not None and analysis.resolved_unit_label
        else ""
    )

    if request.readonly_action_kind == "export_confirm" and analysis is not None:
        fmt_label = "CSV" if request.requested_export_format == "csv" else "Excel (.xlsx)"
        beat1 = (
            f"**Direct Answer:** Prepared {fmt_label} export for {scope}{unit_sfx} covering "
            f"{analysis.profile.row_count:,} verified row(s) across "
            f"{analysis.profile.column_count} columns."
        )
        beat2 = (
            "**Key Findings & Caveats:** Active cohort criteria and locked concept sets remain "
            "unchanged; use the table toolbar to download or re-export at any time."
        )
        if caveat_banners:
            beat2 += " See attached caveat banner(s) for active governance or data-quality notices."
        followups = _format_followup_suggestions(request)
        beat3 = "**Suggested Follow-Ups:**\n" + "\n".join(f"- {s}" for s in followups)
        return f"{beat1}\n\n{beat2}\n\n{beat3}"

    if request.readonly_action_kind == "chart_guidance" and analysis is not None:
        if analysis.profile.row_count == 1:
            kv_str = _format_kpi_kv(analysis)
            beat1 = (
                f"**Direct Answer:** The active result for {scope}{unit_sfx} is a single summary "
                f"metric ({kv_str}), displayed as a KPI card rather than a single-bar chart."
            )
            beat2 = (
                "**Key Findings & Caveats:** To visualize this cohort, pivot to a longitudinal "
                "trend over time or stratify by age band, sex, or care site."
            )
        elif decision.render_mode == VisualRenderMode.TABLE_ONLY:
            beat1 = (
                f"**Direct Answer:** The active {analysis.profile.row_count:,}-row table for "
                f"{scope}{unit_sfx} cannot be plotted directly as a single chart."
            )
            beat2 = (
                "**Key Findings & Caveats:** Select a temporal trend or demographic/clinic "
                "breakdown to generate an interactive chart over this cohort."
            )
        else:
            beat1 = (
                f"**Direct Answer:** An interactive chart for {scope}{unit_sfx} across "
                f"{analysis.profile.row_count:,} rows is already displayed above."
            )
            beat2 = (
                "**Key Findings & Caveats:** Use the chart toolbar to download PNG or SVG, or "
                "stratify by another dimension."
            )
        if caveat_banners:
            beat2 += " See attached caveat banner(s) for active guidance or data-quality notices."
        followups = _format_followup_suggestions(request)
        beat3 = "**Suggested Follow-Ups:**\n" + "\n".join(f"- {s}" for s in followups)
        return f"{beat1}\n\n{beat2}\n\n{beat3}"

    if (
        request.plan_mode_hint == "COHORT_LINE_LIST"
        and analysis is not None
        and analysis.profile.row_count >= 1
    ):
        trunc_sfx = (
            f" (truncated at the {request.enforced_row_limit:,}-row limit)"
            if analysis.profile.truncated
            else ""
        )
        beat1 = (
            f"**Direct Answer:** Compiled patient-level chart-review line list for "
            f"{scope}{unit_sfx}: {analysis.profile.row_count:,} patient row(s) across "
            f"{analysis.profile.column_count} columns{trunc_sfx}."
        )
        beat2 = (
            "**Key Findings & Caveats:** Deduplicated to one row per patient ordered by "
            "person_id for chart review; searchable preview and full verified Excel/CSV export "
            "are available. See attached caveat banner(s) for governance, privacy, or truncation "
            "notices."
        )
        followups = _format_followup_suggestions(request)
        beat3 = "**Suggested Follow-Ups:**\n" + "\n".join(f"- {s}" for s in followups)
        return f"{beat1}\n\n{beat2}\n\n{beat3}"

    # Beat 1: Direct Answer
    if request.statistical_results:
        primary_stat = request.statistical_results[0]
        total_n = sum(g.n for g in primary_stat.group_summaries)
        beat1 = (
            f"**Direct Answer:** Completed {primary_stat.test_family.value} analysis for "
            f"{scope}{unit_sfx} across {len(primary_stat.group_summaries)} group(s) "
            f"(total n={total_n:,})."
        )
        if primary_stat.test_family == StatTestFamily.SANKEY_PATHWAY and primary_stat.effect_size:
            beat1 = (
                f"**Direct Answer:** Consolidated longitudinal treatment pathways for {scope} "
                f"across {total_n:,} unique patients; top pathway share is "
                f"{_fmt_num(primary_stat.effect_size.value * 100.0)}%."
            )
    elif analysis is not None and analysis.profile.row_count == 0:
        beat1 = f"**Direct Answer:** The query for {scope} returned 0 rows."
    elif analysis is not None and analysis.profile.row_count == 1:
        beat1 = (
            f"**Direct Answer:** For {scope}{unit_sfx}, the query returned 1 summary row: "
            + _format_kpi_kv(analysis)
            + "."
        )
    elif analysis is not None and analysis.category_summaries:
        ordered_csums = sorted(
            analysis.category_summaries,
            key=lambda cs: 0 if cs.metric_column == decision.y_field else 1,
        )
        csum = ordered_csums[0]
        col_u = analysis.unit_labels_by_column.get(csum.metric_column)
        u_str = f" {col_u}" if col_u else ""
        beat1 = (
            f"**Direct Answer:** Across {analysis.profile.row_count:,} returned rows for "
            f"{scope}{unit_sfx}, the highest {csum.metric_column.replace('_', ' ')} was "
            f"{csum.top_label} ({_fmt_num(csum.top_value)}{u_str})."
        )
    elif analysis is not None:
        beat1 = (
            f"**Direct Answer:** Returned {analysis.profile.row_count:,} rows across "
            f"{analysis.profile.column_count} columns for {scope}{unit_sfx}."
        )
    else:
        beat1 = f"**Direct Answer:** Completed query execution for {scope}."

    # Beat 2: Key Drivers, Effect Sizes + 95% CI, Digest & Caveats
    driver_parts: list[str] = []
    if request.statistical_results:
        for stat in request.statistical_results:
            driver_parts.append(_describe_stat_result(stat))
    elif analysis is not None:
        ordered_csums = sorted(
            analysis.category_summaries,
            key=lambda cs: 0 if cs.metric_column == decision.y_field else 1,
        )
        for csum in ordered_csums[:1]:
            driver_parts.append(
                f"Top category: {csum.top_label} ({_fmt_num(csum.top_value)}); "
                f"lowest category: {csum.bottom_label} ({_fmt_num(csum.bottom_value)})."
            )
        ordered_digests = sorted(
            analysis.profile.pre_computed_numeric_digest,
            key=lambda dig: 0 if dig.column_name == decision.y_field else 1,
        )
        if analysis.profile.row_count > 1:
            for dig in ordered_digests[:2]:
                if dig.min_value is not None and dig.max_value is not None:
                    rng = (
                        f"{dig.column_name.replace('_', ' ')} spans "
                        f"{_fmt_num(dig.min_value)} to {_fmt_num(dig.max_value)}"
                    )
                    if dig.delta is not None:
                        rng += f" (delta={_fmt_num(dig.delta)})"
                    if dig.share_pct is not None:
                        rng += f", max share={_fmt_num(dig.share_pct)}%"
                    driver_parts.append(rng + ".")
        elif not driver_parts and not caveat_banners:
            driver_parts.append("Single-row cohort summary metric displayed as KPI card.")

    if decision.top_n_binned and decision.other_bucket_sum is not None:
        driver_parts.append(
            f"Top-{request.config.top_n_categories} categories displayed; remaining "
            f"{decision.other_bucket_count} categories sum to "
            f"{_fmt_num(decision.other_bucket_sum)}."
        )

    if caveat_banners:
        driver_parts.append(
            "See attached caveat banner(s) for active data-quality, observational, "
            "or formatting notices."
        )

    if not driver_parts:
        driver_parts.append(f"Visual mode: {decision.render_mode.value}.")

    beat2 = "**Key Findings & Caveats:** " + " ".join(driver_parts)

    # Beat 3: 1-2 Context-Aware Follow-Up Suggestions
    followups = _format_followup_suggestions(request)
    beat3 = "**Suggested Follow-Ups:**\n" + "\n".join(f"- {s}" for s in followups)
    return f"{beat1}\n\n{beat2}\n\n{beat3}"


def synthesize_grounded_narrative(
    request: PresentationRequest,
    *,
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision,
    caveat_banners: Sequence[str],
    evidence_citations: Sequence[str],
    llm_client: PresentationLLMClient | None = None,
) -> tuple[NarrativeBlock, NumericalAuditReport, int, int, bool]:
    """Synthesize and deterministically audit Block 1 narrative with bounded repair."""
    ledger = build_allowed_ledger(
        analysis=analysis,
        decision=decision,
        statistical_results=request.statistical_results,
        concept_sets=request.concept_sets,
        cohort_state=request.cohort_state,
        sql_receipts=request.sql_receipts,
        user_query=request.user_query,
        plan_mode_hint=request.plan_mode_hint,
        config=request.config,
    )

    prompt_tokens = 0
    completion_tokens = 0
    used_fallback = False
    final_banners = list(dict.fromkeys(caveat_banners))

    det_text = build_deterministic_narrative(request, analysis, decision, final_banners)

    if (
        request.config.narrative_mode == NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
        and llm_client is not None
    ):
        try:
            llm_resp = llm_client.synthesize_narrative(
                user_query=request.user_query,
                structured_context=det_text,
                caveat_banners=final_banners,
            )
            prompt_tokens += llm_resp.prompt_tokens
            completion_tokens += llm_resp.completion_tokens
            candidate = llm_resp.summary_markdown.strip()
            audit = audit_narrative_numbers(candidate, ledger)

            if not audit.passed:
                repair_resp = llm_client.repair_narrative(
                    user_query=request.user_query,
                    failed_narrative=candidate,
                    ungrounded_tokens=audit.ungrounded_tokens,
                    violations=audit.violations,
                    allowed_ledger_summary=ledger.summary_text(),
                )
                prompt_tokens += repair_resp.prompt_tokens
                completion_tokens += repair_resp.completion_tokens
                repaired = repair_resp.summary_markdown.strip()
                repaired_audit = audit_narrative_numbers(repaired, ledger)
                if repaired_audit.passed and repaired:
                    return (
                        NarrativeBlock(
                            summary_markdown=repaired,
                            evidence_citations=tuple(evidence_citations),
                            caveat_banners=tuple(final_banners),
                            numerical_auditor_passed=True,
                        ),
                        repaired_audit,
                        prompt_tokens,
                        completion_tokens,
                        False,
                    )
                used_fallback = True
            elif candidate:
                return (
                    NarrativeBlock(
                        summary_markdown=candidate,
                        evidence_citations=tuple(evidence_citations),
                        caveat_banners=tuple(final_banners),
                        numerical_auditor_passed=True,
                    ),
                    audit,
                    prompt_tokens,
                    completion_tokens,
                    False,
                )
            else:
                used_fallback = True
        except Exception as exc:
            if getattr(exc, "is_transport_error", False):
                raise
            used_fallback = True

    if used_fallback:
        if FALLBACK_AUDIT_CAVEAT not in final_banners:
            final_banners.append(FALLBACK_AUDIT_CAVEAT)
        det_text = build_deterministic_narrative(request, analysis, decision, final_banners)

    det_audit = audit_narrative_numbers(det_text, ledger)
    return (
        NarrativeBlock(
            summary_markdown=det_text,
            evidence_citations=tuple(evidence_citations),
            caveat_banners=tuple(final_banners),
            numerical_auditor_passed=det_audit.passed,
        ),
        det_audit,
        prompt_tokens,
        completion_tokens,
        used_fallback,
    )


__all__ = [
    "FALLBACK_AUDIT_CAVEAT",
    "build_deterministic_narrative",
    "synthesize_grounded_narrative",
]
