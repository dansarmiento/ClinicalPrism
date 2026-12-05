"""Deterministic presentation-layer framing for C7 guardrails and C2 Kahn DQ caveats."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from desktop_ui.models import PresentedCaveat
from engine.contracts import DQCaveat, StatGuardrail, TriModalResponseEnvelope

_BRACKET_CAVEAT_RE = re.compile(r"^\[([A-Za-z0-9_.-]+)\]\s*(.+)$", re.DOTALL)

# Deterministic registry covering all 13 manifests/dq_audit_summary.json C2 caveats.
# Messages remain clinically factual without inventing counts; raw row counts and
# check IDs remain 1-click inspectable in Tier 3 -> Data Quality (C2).
C2_PLAIN_ENGLISH_REGISTRY: dict[
    str,
    tuple[Literal["critical", "warning", "info"], str, str],
] = {
    "cdt_dental_procedures_excluded": (
        "info",
        "Dental Procedure Scope",
        "Out-of-scope dental procedure codes (CDT) are excluded from this clinical dataset.",
    ),
    "careplans_excluded_from_omop": (
        "info",
        "Care-Plan Scope",
        "Synthetic care-plan records are excluded because they do not map to standard OMOP "
        "clinical tables.",
    ),
    "synthea_daly_qaly_qols_unmapped": (
        "info",
        "Observation Mapping Scope",
        "Synthetic quality-of-life index rows (DALY, QALY, QOLS) and unmapped observation codes "
        "are excluded from clinical observation queries.",
    ),
    "episode_and_note_routed_to_observation": (
        "info",
        "Episode & Note Routing",
        "A small number of episode and clinical note records are stored within clinical "
        "observations for completeness.",
    ),
    "device_unmapped_snomed_objects": (
        "info",
        "Device Mapping Scope",
        "Some unmapped physical-object device records are excluded from standardized device "
        "counts.",
    ),
    "measurement_zero_unmapped_domain_routing": (
        "info",
        "Measurement Domain Routing",
        "Unmapped observation codes without a measurement domain are stored under observations "
        "rather than lab measurements.",
    ),
    "measurement_reference_range_sparsity": (
        "warning",
        "Reference Ranges Unavailable",
        "Laboratory normal reference ranges (low/high bounds) are not supplied in this dataset, "
        "so abnormal range flags default to unknown.",
    ),
    "warn_completeness_condition_unmapped_rate": (
        "warning",
        "Partial Diagnosis Code Mapping",
        "A small share of source diagnosis records could not be mapped to standard clinical "
        "concepts and are excluded from condition counts.",
    ),
    "warn_completeness_device_unmapped_rate": (
        "warning",
        "Partial Device Code Mapping",
        "A small share of source device records could not be mapped to standard clinical "
        "concepts and are excluded from device counts.",
    ),
    "warn_completeness_measurement_unit_populated": (
        "warning",
        "Incomplete Measurement Units",
        "Some numeric measurement rows lack standardized units; unit-specific summaries rely on "
        "records with populated units.",
    ),
    "warn_completeness_observation_unmapped_rate": (
        "warning",
        "Partial Observation Code Mapping",
        "Some source observation rows (including synthetic quality-of-life indices) lack "
        "standard clinical concept mappings and are excluded.",
    ),
    "warn_plausibility_events_after_death_date": (
        "warning",
        "Post-Mortality Timestamp Artifact",
        "A small share of source clinical events are dated after a recorded death date; "
        "interpret longitudinal timelines with this source-data artifact in mind.",
    ),
    "warn_plausibility_events_outside_observation_period": (
        "warning",
        "Observation Period Boundary Note",
        "A small share of source clinical events fall outside recorded observation windows; "
        "active cohort queries enforce observation-period rules.",
    ),
}

_GUARDRAIL_PRESENTATION: dict[
    StatGuardrail,
    tuple[Literal["critical", "warning", "info"], str, str],
] = {
    StatGuardrail.SMALL_CELL_BLOCKED: (
        "critical",
        "Small-Cell Privacy Hold (n < 10)",
        "At least one subgroup has fewer than 10 patients. Inferential p-values are suppressed "
        "to protect patient privacy.",
    ),
    StatGuardrail.LOW_POWER: (
        "warning",
        "Low Statistical Power (10 <= n < 30)",
        "At least one subgroup has between 10 and 29 patients; statistical comparisons may be "
        "underpowered.",
    ),
    StatGuardrail.OBSERVATIONAL_NON_CAUSAL: (
        "info",
        "Observational Analysis Scope",
        "Results reflect observational associations in retrospective clinical data and do not "
        "establish causal treatment effects.",
    ),
}

_GUARDRAIL_ORDER: tuple[StatGuardrail, ...] = (
    StatGuardrail.SMALL_CELL_BLOCKED,
    StatGuardrail.LOW_POWER,
    StatGuardrail.OBSERVATIONAL_NON_CAUSAL,
)

# Normalized substrings emitted by engine/presentation/assembler.py for C7 guardrails
# so we do not show duplicate guardrail text when already presented from structured_evidence.
_GUARDRAIL_BANNER_MATCHERS: dict[StatGuardrail, tuple[str, ...]] = {
    StatGuardrail.SMALL_CELL_BLOCKED: (
        "small-cell privacy guardrail active",
        "small_cell_blocked",
    ),
    StatGuardrail.LOW_POWER: ("low statistical power warning",),
    StatGuardrail.OBSERVATIONAL_NON_CAUSAL: (
        "observational analysis only; associations do not establish causal",
    ),
}


def _humanize_caveat_id(caveat_id: str) -> str:
    tokens = [tok for tok in re.split(r"[_\-.]+", caveat_id.strip()) if tok]
    if tokens and tokens[0].casefold() == "warn":
        tokens = tokens[1:]
    if not tokens:
        return "Data Quality Note"
    acronyms = {"cdt", "omop", "ucum", "daly", "qaly", "qols", "snomed", "loinc", "dq"}
    rendered = [tok.upper() if tok.casefold() in acronyms else tok.capitalize() for tok in tokens]
    return " ".join(rendered)


def map_c2_caveat(caveat_id: str, raw_message: str) -> PresentedCaveat:
    """Deterministically map a C2 DQ caveat ID to a calm plain-English Tier 1 presentation model."""
    cleaned_id = caveat_id.strip()
    cleaned_raw = raw_message.strip() or cleaned_id
    known = C2_PLAIN_ENGLISH_REGISTRY.get(cleaned_id)
    if known is not None:
        severity, title, plain = known
        return PresentedCaveat(
            kind="dq_caveat",
            severity=severity,
            title=title,
            plain_english=plain,
            raw_id=cleaned_id,
            raw_message=cleaned_raw,
            inspect_target="tier3_dq",
        )
    return PresentedCaveat(
        kind="dq_caveat",
        severity="warning",
        title=_humanize_caveat_id(cleaned_id),
        plain_english=cleaned_raw,
        raw_id=cleaned_id,
        raw_message=cleaned_raw,
        inspect_target="tier3_dq",
    )


def _banner_matches_emitted_guardrail(
    banner: str,
    emitted_guardrails: set[StatGuardrail],
) -> bool:
    lower = banner.casefold()
    for guard in emitted_guardrails:
        if any(needle in lower for needle in _GUARDRAIL_BANNER_MATCHERS.get(guard, ())):
            return True
    return False


def build_presented_caveats(
    envelope: TriModalResponseEnvelope,
    dq_details: Sequence[DQCaveat] = (),
) -> tuple[PresentedCaveat, ...]:
    """Assemble ordered, non-suppressible Tier 1 caveats without dropping any C7 or C2 notice."""
    presented: list[PresentedCaveat] = []
    emitted_guardrails: set[StatGuardrail] = set()
    emitted_dq_ids: set[str] = set()
    dq_by_id: dict[str, DQCaveat] = {c.caveat_id: c for c in dq_details}

    # 1. C7 statistical guardrails first in severity order (critical -> warning -> info)
    active_guardrails: set[StatGuardrail] = set()
    for stat in envelope.structured_evidence.statistical_results:
        active_guardrails.update(stat.guardrails)

    for guard in _GUARDRAIL_ORDER:
        if guard in active_guardrails:
            severity, title, plain = _GUARDRAIL_PRESENTATION[guard]
            presented.append(
                PresentedCaveat(
                    kind="guardrail",
                    severity=severity,
                    title=title,
                    plain_english=plain,
                    raw_id=guard.value,
                    raw_message=plain,
                    inspect_target="tier2_stats",
                )
            )
            emitted_guardrails.add(guard)

    # 2. Parse every C9.narrative.caveat_banners entry (never dropping any banner)
    seen_notices: set[str] = set()
    emitted_truncation = False
    for raw_banner in envelope.narrative.caveat_banners:
        banner = raw_banner.strip()
        if not banner:
            continue

        # Check bracketed [caveat_id] BEFORE guardrail dedup so custom DQ banners are never skipped.
        match = _BRACKET_CAVEAT_RE.match(banner)
        if match:
            cid, msg = match.group(1), match.group(2).strip()
            if cid in emitted_dq_ids:
                continue
            dq_obj = dq_by_id.get(cid)
            raw_msg = dq_obj.message if dq_obj is not None else msg
            presented.append(map_c2_caveat(cid, raw_msg))
            emitted_dq_ids.add(cid)
            continue

        if _banner_matches_emitted_guardrail(banner, emitted_guardrails):
            continue

        lower = banner.casefold()
        if lower in seen_notices:
            continue
        seen_notices.add(lower)

        if "small-cohort patient-level list" in lower:
            presented.append(
                PresentedCaveat(
                    kind="guardrail",
                    severity="critical",
                    title="Small-Cohort Patient List Privacy Hold (n < 10)",
                    plain_english=banner,
                    raw_id="LINE_LIST_SMALL_COHORT",
                    raw_message=banner,
                    inspect_target="tier2_logic",
                )
            )
        elif "patient-level chart-review line list" in lower or ("irb" in lower and "phi" in lower):
            presented.append(
                PresentedCaveat(
                    kind="guardrail",
                    severity="warning",
                    title="Chart-Review Governance Notice (Synthetic Cohort)",
                    plain_english=banner,
                    raw_id="LINE_LIST_GOVERNANCE",
                    raw_message=banner,
                    inspect_target="tier2_logic",
                )
            )
        elif "truncated at enforced row limit" in lower or (
            "truncated at" in lower and "row limit" in lower
        ):
            emitted_truncation = True
            presented.append(
                PresentedCaveat(
                    kind="clinical_notice",
                    severity="warning",
                    title="Row-Limit Truncation Applied",
                    plain_english=banner,
                    raw_id="ROW_LIMIT_TRUNCATED",
                    raw_message=banner,
                    inspect_target="tier2_logic",
                )
            )
        else:
            is_critical = "small-cell" in lower or "small_cell_blocked" in lower
            presented.append(
                PresentedCaveat(
                    kind="guardrail" if is_critical else "clinical_notice",
                    severity="critical" if is_critical else "warning",
                    title="Small-Cell Privacy Notice" if is_critical else "Analytical Notice",
                    plain_english=banner,
                    raw_id="SMALL_CELL_BLOCKED" if is_critical else None,
                    raw_message=banner,
                    inspect_target="tier2_stats" if is_critical else "tier2_logic",
                )
            )

    df_profile = envelope.structured_evidence.dataframe_profile
    if df_profile is not None and df_profile.truncated and not emitted_truncation:
        trunc_msg = (
            f"Result set truncated at enforced row limit ({df_profile.row_count:,} rows returned)."
        )
        presented.append(
            PresentedCaveat(
                kind="clinical_notice",
                severity="warning",
                title="Row-Limit Truncation Applied",
                plain_english=trunc_msg,
                raw_id="ROW_LIMIT_TRUNCATED",
                raw_message=trunc_msg,
                inspect_target="tier2_logic",
            )
        )

    # 3. Ensure any C2 dq_caveat_refs attached in telemetry that were not in banners are surfaced
    for cid in envelope.telemetry.dq_caveat_refs:
        if cid in emitted_dq_ids:
            continue
        dq_obj = dq_by_id.get(cid)
        raw_msg = dq_obj.message if dq_obj is not None else cid
        presented.append(map_c2_caveat(cid, raw_msg))
        emitted_dq_ids.add(cid)

    return tuple(presented)


__all__ = [
    "C2_PLAIN_ENGLISH_REGISTRY",
    "build_presented_caveats",
    "map_c2_caveat",
]
