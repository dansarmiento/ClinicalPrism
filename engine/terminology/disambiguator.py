"""Stage 4: Bounded Top-15 disambiguator, strict LLM guardrails, panels, and refusal gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from engine.contracts import ConfidenceBand, OMOPDomain
from engine.terminology.config import CLINICAL_OMOP_DOMAIN_VALUES, ResolutionMode
from engine.terminology.db import CandidateRow, TerminologyRepository
from engine.terminology.extractor import ExtractedEntity
from engine.terminology.retriever import (
    _DISCRIMINATING_QUALIFIERS,
    _WORD_RE,
    FusedCandidate,
    HybridTerminologyRetriever,
    RetrievalBundle,
)

# Mirrors C4's raw-SQL rejection pattern to fail closed before C4 construction.
_RAW_SQL_RE = re.compile(
    r"(?:"
    r";|--|/\*"
    r"|\bSELECT\b.+\bFROM\b"
    r"|\bSELECT\s+[a-z_][a-z0-9_]*\s*\("
    r"|\bUNION\s+(?:ALL\s+)?SELECT\b"
    r"|\bUPDATE\b.+\bSET\b"
    r"|\b(?:GRANT|CREATE|COPY|DROP|DELETE|INSERT|ALTER|TRUNCATE)\s+"
    r"|\bWHERE\s+"
    r")",
    re.IGNORECASE | re.DOTALL,
)

# Curated composite clinical panels strictly resolved against live PostgreSQL rows.
COMPOSITE_PANEL_COMPONENT_NAMES: dict[str, tuple[OMOPDomain, tuple[str, ...]]] = {
    "blood_pressure": (
        OMOPDomain.MEASUREMENT,
        (
            "Systolic blood pressure",
            "Diastolic blood pressure",
        ),
    ),
    "lipid_panel": (
        OMOPDomain.MEASUREMENT,
        (
            "Cholesterol [Mass/volume] in Serum or Plasma",
            "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
            "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
            "Triglyceride [Mass/volume] in Serum or Plasma",
        ),
    ),
}

_CROSS_DOMAIN_TIE_MARGIN = 0.0003
_TIER2_MIN_LEX_SCORE = 0.48
_TIER2_MIN_COS_WITH_LEX = 0.65
_TIER2_HIGH_COS_FLOOR = 0.85


class TerminologyGuardrailError(ValueError):
    """Raised when an injected LLM client violates Zero ID Invention, SQL, or semantic rules."""


@dataclass(frozen=True, slots=True)
class LLMDisambiguationDecision:
    """Structured selection returned by a pluggable TerminologyLLMClient."""

    confidence_band: ConfidenceBand
    selected_concept_ids: tuple[int, ...]
    rationale: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class TerminologyLLMClient(Protocol):
    """Pluggable candidate-constrained LLM interface for M4/M6 disambiguation."""

    @property
    def model_id(self) -> str: ...

    def select_candidates(
        self,
        *,
        entity_span: str,
        context_text: str,
        inferred_domain: OMOPDomain | None,
        candidates: tuple[FusedCandidate, ...],
    ) -> LLMDisambiguationDecision: ...


@dataclass(frozen=True, slots=True)
class DisambiguationOutcome:
    """Verified PostgreSQL candidate selection emitted by Stage 4."""

    confidence_band: ConfidenceBand
    selected_candidates: tuple[FusedCandidate, ...]
    provenance_candidates: tuple[FusedCandidate, ...]
    is_composite_panel: bool = False
    tier_used: int = 1
    llm_selected: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_guardrail_fallback: bool = False


def _validate_llm_decision(
    decision: LLMDisambiguationDecision,
    bounded_candidates: tuple[FusedCandidate, ...],
) -> tuple[FusedCandidate, ...]:
    """Enforce Zero ID Invention, Zero Raw SQL, and H-6 semantic guardrails on LLM output."""
    if decision.rationale and _RAW_SQL_RE.search(decision.rationale):
        raise TerminologyGuardrailError(
            "Raw SQL detected in TerminologyLLMClient.select_candidates rationale."
        )

    if decision.confidence_band == ConfidenceBand.ABSTAIN:
        if decision.selected_concept_ids:
            raise TerminologyGuardrailError(
                "Semantic violation: ABSTAIN LLM decision must have empty selected_concept_ids."
            )
        return ()

    by_id = {c.row.concept_id: c for c in bounded_candidates}
    selected: list[FusedCandidate] = []
    seen: set[int] = set()

    for raw_cid in decision.selected_concept_ids:
        if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid <= 0:
            raise TerminologyGuardrailError(
                f"Zero ID Invention violation: invalid concept_id {raw_cid!r} from LLM client."
            )
        if raw_cid not in by_id:
            raise TerminologyGuardrailError(
                f"Zero ID Invention violation: concept_id {raw_cid} is not in the bounded "
                f"PostgreSQL candidate set ({sorted(by_id)})."
            )
        if raw_cid not in seen:
            seen.add(raw_cid)
            selected.append(by_id[raw_cid])

    if not selected:
        raise TerminologyGuardrailError(
            f"LLM client emitted {decision.confidence_band.value} with empty selected_concept_ids."
        )

    # H-6 semantic checks
    if decision.confidence_band == ConfidenceBand.AMBIGUOUS and len(selected) < 2:
        raise TerminologyGuardrailError(
            "Semantic violation: AMBIGUOUS LLM decision requires at least 2 distinct candidates."
        )

    for cand in selected:
        if cand.row.domain_id not in CLINICAL_OMOP_DOMAIN_VALUES:
            raise TerminologyGuardrailError(
                f"Semantic violation: non-clinical domain {cand.row.domain_id!r} selected by LLM."
            )
        if cand.row.standard_concept != "S" and not (
            cand.row.domain_id == OMOPDomain.DRUG.value and cand.row.vocabulary_id == "ATC"
        ):
            raise TerminologyGuardrailError(
                f"Semantic violation: non-standard concept {cand.row.concept_id} "
                f"({cand.row.standard_concept!r}) in non-Drug domain {cand.row.domain_id!r}."
            )

    if decision.confidence_band == ConfidenceBand.HIGH:
        domains = {c.row.domain_id for c in selected}
        if len(domains) > 1:
            raise TerminologyGuardrailError(
                "Semantic violation: HIGH LLM decision spans mixed OMOP domains: "
                f"{sorted(domains)}."
            )

    if decision.confidence_band == ConfidenceBand.ZERO_COHORT:
        populated = [
            c.row.concept_id
            for c in selected
            if c.row.descendant_person_count > 0 or c.row.direct_person_count > 0
        ]
        if populated:
            raise TerminologyGuardrailError(
                f"Semantic violation: ZERO_COHORT LLM decision selected populated concept(s) "
                f"{populated}."
            )

    return tuple(selected)


def _is_eligible_clinical_candidate(cand: FusedCandidate) -> bool:
    if cand.row.domain_id not in CLINICAL_OMOP_DOMAIN_VALUES:
        return False
    if cand.row.concept_class_id == "Answer":
        return False
    return cand.row.standard_concept == "S" or (
        cand.row.domain_id == OMOPDomain.DRUG.value
        and cand.row.vocabulary_id == "ATC"
        and cand.row.standard_concept == "C"
    )


def _passes_tier2_clinical_grounding(candidate: FusedCandidate) -> bool:
    """Verify a Tier 2 Athena concept truly matches the clinical query (HIGH/ZERO vs ABSTAIN)."""
    if not _is_eligible_clinical_candidate(candidate):
        return False
    if candidate.exact_match:
        return True
    if (
        candidate.lexical_score >= _TIER2_MIN_LEX_SCORE
        and candidate.cosine_similarity >= _TIER2_MIN_COS_WITH_LEX
    ):
        return True
    return candidate.cosine_similarity >= _TIER2_HIGH_COS_FLOOR


def _resolve_composite_panel(
    panel_key: str,
    repository: TerminologyRepository,
) -> tuple[FusedCandidate, ...]:
    spec = COMPOSITE_PANEL_COMPONENT_NAMES.get(panel_key)
    if spec is None:
        return ()
    domain, component_names = spec
    rows = repository.fetch_active_concepts_by_exact_names(component_names, domain=domain)
    by_lower = {r.concept_name.casefold(): r for r in rows}

    ordered_rows: list[CandidateRow] = []
    for name in component_names:
        matched = by_lower.get(name.casefold())
        if matched is not None:
            ordered_rows.append(matched)

    if len(ordered_rows) < 2:
        return ()

    return tuple(
        FusedCandidate(
            row=row,
            lexical_rank=rank,
            vector_rank=rank,
            lexical_score=1.0,
            cosine_similarity=1.0,
            frequency_prior=0.0,
            rrf_score=round(1.0 / (60 + rank), 8),
            matched_synonym=row.concept_name,
            exact_match=True,
            tier=1,
        )
        for rank, row in enumerate(ordered_rows, start=1)
    )


def _resolve_homonym_candidates(
    entity: ExtractedEntity,
    retriever: HybridTerminologyRetriever,
    repository: TerminologyRepository,
) -> tuple[FusedCandidate, ...]:
    """Gather 2-5 competing verified PostgreSQL 'S' concepts for an unresolved clinical homonym."""
    collected: list[FusedCandidate] = []
    seen_ids: set[int] = set()

    for term, dom in entity.homonym_expansions:
        exact_rows = repository.fetch_active_concepts_by_exact_names([term], domain=dom)
        chosen: FusedCandidate | None = None
        if exact_rows:
            row = exact_rows[0]
            chosen = FusedCandidate(
                row=row,
                lexical_rank=1,
                vector_rank=1,
                lexical_score=1.0,
                cosine_similarity=1.0,
                frequency_prior=0.0,
                rrf_score=round(1.0 / 61, 8),
                matched_synonym=row.concept_name,
                exact_match=True,
                tier=1,
            )
        else:
            bundle = retriever.retrieve(
                term,
                domain=dom,
                allow_tier2_fallback=True,
                max_candidates=5,
            )
            for cand in bundle.active_candidates:
                if cand.row.standard_concept == "S":
                    chosen = cand
                    break

        if chosen is not None and chosen.row.concept_id not in seen_ids:
            seen_ids.add(chosen.row.concept_id)
            collected.append(chosen)

    return tuple(collected[:5])


def _prefer_populated_measurement_leaf(
    top: FusedCandidate,
    bounded: tuple[FusedCandidate, ...],
) -> tuple[ConfidenceBand, tuple[FusedCandidate, ...]]:
    """C-4: Replace 0-direct-row abstract Measurement parents with populated LOINC leaf(s)."""
    if top.row.domain_id != OMOPDomain.MEASUREMENT.value or top.row.direct_person_count > 0:
        return ConfidenceBand.HIGH, (top,)

    populated_leaves = [
        c
        for c in bounded
        if c.row.domain_id == OMOPDomain.MEASUREMENT.value
        and c.row.standard_concept == "S"
        and c.row.direct_person_count > 0
        and c.row.concept_class_id != "Answer"
    ]
    if not populated_leaves:
        return ConfidenceBand.HIGH, (top,)

    # Prefer populated leaves already retrieved near the top; if multiple populated leaves tie
    # closely (e.g., HDL vs LDL vs Total Cholesterol), emit AMBIGUOUS (>=2) or pick clear top leaf.
    best_leaf = populated_leaves[0]
    tied_leaves = [
        c
        for c in populated_leaves[:5]
        if (best_leaf.rrf_score - c.rrf_score) <= 0.0012
        and (c.lexical_score >= 0.45 or c.cosine_similarity >= 0.60)
    ]
    # If the top populated leaf has a shorter canonical name matching the query cleanly (e.g. Total
    # Cholesterol "Cholesterol [Mass/volume] in Serum or Plasma" vs "Cholesterol in LDL ..."),
    # pick the unambiguous non-qualified leaf when lexical score leads cleanly.
    if len(tied_leaves) >= 2 and (best_leaf.rrf_score - tied_leaves[1].rrf_score) <= 0.0005:
        return ConfidenceBand.AMBIGUOUS, tuple(tied_leaves[:5])
    return ConfidenceBand.HIGH, (best_leaf,)


class ClinicalDisambiguator:
    """Bounded Top-15 clinical disambiguator & epistemic refusal gate."""

    def __init__(
        self,
        repository: TerminologyRepository,
        retriever: HybridTerminologyRetriever,
        *,
        llm_client: TerminologyLLMClient | None = None,
        max_candidates: int = 15,
        fallback_on_llm_error: bool = False,
    ) -> None:
        self._repo = repository
        self._retriever = retriever
        self._llm_client = llm_client
        self._max_candidates = max_candidates
        self._fallback_on_llm_error = fallback_on_llm_error

    @property
    def llm_mode(self) -> str:
        return self._llm_client.model_id if self._llm_client is not None else "deterministic"

    def disambiguate(
        self,
        entity: ExtractedEntity,
        bundle: RetrievalBundle,
        *,
        resolution_mode: ResolutionMode = ResolutionMode.CHAMPION,
    ) -> DisambiguationOutcome:
        """Select verified PostgreSQL candidate(s); Stage 5 finalizes live count & ZERO_COHORT."""
        if entity.is_out_of_scope or not entity.raw_span:
            return DisambiguationOutcome(
                confidence_band=ConfidenceBand.ABSTAIN,
                selected_candidates=(),
                provenance_candidates=(),
                tier_used=bundle.tier_used,
            )

        # H-7: Pure Arm B (HYBRID_TOP1_NO_ROLLUP) bypasses multi-concept panels, ATC shortcuts,
        # and AMBIGUOUS homonym branches — strictly selecting Top-1 standard 'S' candidate.
        if resolution_mode == ResolutionMode.HYBRID_TOP1_NO_ROLLUP:
            eligible_s = [
                c
                for c in bundle.active_candidates[: self._max_candidates]
                if _is_eligible_clinical_candidate(c) and c.row.standard_concept == "S"
            ]
            if not eligible_s:
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.ABSTAIN,
                    selected_candidates=(),
                    provenance_candidates=(),
                    tier_used=bundle.tier_used,
                )
            if bundle.tier_used == 2 and not _passes_tier2_clinical_grounding(eligible_s[0]):
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.ABSTAIN,
                    selected_candidates=(),
                    provenance_candidates=(),
                    tier_used=2,
                )
            return DisambiguationOutcome(
                confidence_band=ConfidenceBand.HIGH,
                selected_candidates=(eligible_s[0],),
                provenance_candidates=(eligible_s[0],),
                tier_used=bundle.tier_used,
            )

        # 1. H-3: Multi-ATC true anticoagulant shortcut (B01AA/AB/AE/AF)
        if entity.atc_class_codes:
            atc_rows = self._repo.fetch_atc_concepts_by_codes(entity.atc_class_codes)
            if atc_rows:
                atc_cands = tuple(
                    FusedCandidate(
                        row=r,
                        lexical_rank=idx,
                        vector_rank=idx,
                        lexical_score=1.0,
                        cosine_similarity=1.0,
                        frequency_prior=0.0,
                        rrf_score=round(1.0 / (60 + idx), 8),
                        matched_synonym=f"ATC {r.concept_name}",
                        exact_match=True,
                        tier=1,
                    )
                    for idx, r in enumerate(atc_rows, start=1)
                )
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.HIGH,
                    selected_candidates=atc_cands,
                    provenance_candidates=atc_cands,
                    tier_used=1,
                )

        # 2. Unresolved clinical homonyms (e.g., bare "MS", bare "PE") -> AMBIGUOUS (>=2 options)
        if entity.is_homonym_ambiguous:
            homonym_cands = _resolve_homonym_candidates(entity, self._retriever, self._repo)
            if len(homonym_cands) >= 2:
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.AMBIGUOUS,
                    selected_candidates=homonym_cands,
                    provenance_candidates=homonym_cands,
                    tier_used=1,
                )
            if len(homonym_cands) == 1:
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.HIGH,
                    selected_candidates=homonym_cands,
                    provenance_candidates=homonym_cands,
                    tier_used=homonym_cands[0].tier,
                )
            return DisambiguationOutcome(
                confidence_band=ConfidenceBand.ABSTAIN,
                selected_candidates=(),
                provenance_candidates=(),
                tier_used=2,
            )

        # 3. Composite clinical panels (e.g., Blood Pressure, Lipid Panel)
        if entity.composite_panel_key is not None:
            panel_cands = _resolve_composite_panel(entity.composite_panel_key, self._repo)
            if panel_cands:
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.HIGH,
                    selected_candidates=panel_cands,
                    provenance_candidates=panel_cands,
                    is_composite_panel=True,
                    tier_used=1,
                )

        bounded = tuple(
            c
            for c in bundle.active_candidates[: self._max_candidates]
            if _is_eligible_clinical_candidate(c)
        )
        if not bounded:
            return DisambiguationOutcome(
                confidence_band=ConfidenceBand.ABSTAIN,
                selected_candidates=(),
                provenance_candidates=(),
                tier_used=bundle.tier_used,
            )

        # 4. Optional pluggable LLM disambiguator (strict Zero ID Invention + H-6 guardrails)
        llm_pt = 0
        llm_ct = 0
        llm_guardrail_fallback = False
        if self._llm_client is not None:
            decision: LLMDisambiguationDecision | None = None
            try:
                decision = self._llm_client.select_candidates(
                    entity_span=entity.raw_span,
                    context_text=entity.context_text,
                    inferred_domain=entity.inferred_domain,
                    candidates=bounded,
                )
                llm_pt = max(0, int(decision.prompt_tokens))
                llm_ct = max(0, int(decision.completion_tokens))
                selected = _validate_llm_decision(decision, bounded)
            except (TerminologyGuardrailError, ValueError):
                if not self._fallback_on_llm_error:
                    raise
                if decision is not None:
                    llm_pt = max(0, int(decision.prompt_tokens))
                    llm_ct = max(0, int(decision.completion_tokens))
                llm_guardrail_fallback = True
            else:
                if decision.confidence_band == ConfidenceBand.ABSTAIN:
                    return DisambiguationOutcome(
                        confidence_band=ConfidenceBand.ABSTAIN,
                        selected_candidates=(),
                        provenance_candidates=(),
                        tier_used=bundle.tier_used,
                        llm_selected=True,
                        prompt_tokens=llm_pt,
                        completion_tokens=llm_ct,
                    )
                return DisambiguationOutcome(
                    confidence_band=decision.confidence_band,
                    selected_candidates=selected,
                    provenance_candidates=selected,
                    tier_used=bundle.tier_used,
                    llm_selected=True,
                    prompt_tokens=llm_pt,
                    completion_tokens=llm_ct,
                )

        # 5. Tier 2 Epistemic Gate: C-1 & M-2 — emit provisional HIGH if clinically grounded
        # (Stage 5 verifies live cohort count to finalize HIGH >0 vs ZERO_COHORT ==0).
        if bundle.tier_used == 2:
            grounded_t2 = [c for c in bounded if _passes_tier2_clinical_grounding(c)]
            if not grounded_t2:
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.ABSTAIN,
                    selected_candidates=(),
                    provenance_candidates=(),
                    tier_used=2,
                    prompt_tokens=llm_pt,
                    completion_tokens=llm_ct,
                    llm_guardrail_fallback=llm_guardrail_fallback,
                )
            # Filter to candidates preserving any discriminating qualifiers (e.g., "1", "2",
            # "gestational") if at least one Tier 2 candidate satisfies them.
            q_quals = set(_WORD_RE.findall(entity.canonical_query.casefold())) & (
                _DISCRIMINATING_QUALIFIERS
            )
            if q_quals:
                qual_matches = [
                    c
                    for c in grounded_t2
                    if q_quals.issubset(
                        set(
                            _WORD_RE.findall(f"{c.row.concept_name} {c.matched_synonym}".casefold())
                        )
                    )
                ]
                if qual_matches:
                    grounded_t2 = qual_matches
            top_t2 = grounded_t2[0]
            chosen = top_t2
            for cand in grounded_t2[:5]:
                if (
                    cand.row.standard_concept == "S"
                    and (top_t2.rrf_score - cand.rrf_score) <= 0.001
                ):
                    chosen = cand
                    break
            return DisambiguationOutcome(
                confidence_band=ConfidenceBand.HIGH,
                selected_candidates=(chosen,),
                provenance_candidates=(chosen,),
                tier_used=2,
                prompt_tokens=llm_pt,
                completion_tokens=llm_ct,
                llm_guardrail_fallback=llm_guardrail_fallback,
            )

        # 6. Tier 1 Cross-Domain Collision Check (M-6 tightened margin)
        top1 = bounded[0]
        if entity.inferred_domain is None and not top1.exact_match and len(bounded) >= 2:
            competing = [
                cand
                for cand in bounded[1:5]
                if cand.row.domain_id != top1.row.domain_id
                and (top1.rrf_score - cand.rrf_score) <= _CROSS_DOMAIN_TIE_MARGIN
                and cand.row.standard_concept == "S"
                and (cand.lexical_score >= 0.75 or cand.cosine_similarity >= 0.78)
            ]
            if (
                competing
                and top1.row.standard_concept == "S"
                and (top1.lexical_score >= 0.75 or top1.cosine_similarity >= 0.78)
            ):
                ambiguous_set = (top1, *competing)[:5]
                return DisambiguationOutcome(
                    confidence_band=ConfidenceBand.AMBIGUOUS,
                    selected_candidates=ambiguous_set,
                    provenance_candidates=ambiguous_set,
                    tier_used=1,
                    prompt_tokens=llm_pt,
                    completion_tokens=llm_ct,
                    llm_guardrail_fallback=llm_guardrail_fallback,
                )

        # 7. C-4 Populated Measurement Leaf Preference (never 0-patient HIGH abstract Measurement)
        if top1.row.domain_id == OMOPDomain.MEASUREMENT.value:
            band, selected_meas = _prefer_populated_measurement_leaf(top1, bounded)
            return DisambiguationOutcome(
                confidence_band=band,
                selected_candidates=selected_meas,
                provenance_candidates=selected_meas,
                tier_used=1,
                prompt_tokens=llm_pt,
                completion_tokens=llm_ct,
                llm_guardrail_fallback=llm_guardrail_fallback,
            )

        return DisambiguationOutcome(
            confidence_band=ConfidenceBand.HIGH,
            selected_candidates=(top1,),
            provenance_candidates=(top1,),
            tier_used=1,
            prompt_tokens=llm_pt,
            completion_tokens=llm_ct,
            llm_guardrail_fallback=llm_guardrail_fallback,
        )
