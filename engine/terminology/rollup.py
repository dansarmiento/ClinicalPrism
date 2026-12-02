"""Stage 5: Domain-aware vocab.concept_ancestor rollup, exclusions, and LOINC unit check."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from engine.contracts import (
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    RRFProvenanceRecord,
)
from engine.terminology.config import ResolutionMode, TerminologyConfig
from engine.terminology.db import CandidateRow, TerminologyRepository
from engine.terminology.disambiguator import DisambiguationOutcome, TerminologyGuardrailError
from engine.terminology.extractor import ExtractedEntity
from engine.terminology.retriever import FusedCandidate

# M-1: Surgical diabetes exclusions — strictly gestational and neonatal diabetes ONLY.
# Explicitly does NOT exclude pre-existing T1DM/T2DM complicating pregnancy (43531008, 43531010).
_CONDITION_EXCLUSION_RULES: dict[str, tuple[re.Pattern[str], tuple[str, ...]]] = {
    "diabetes mellitus": (
        re.compile(r"\b(gestation\w*|neonat\w*)\b", re.IGNORECASE),
        (
            "%gestational%",
            "%neonatal%",
        ),
    ),
    "hypertensive disorder": (
        re.compile(
            r"\b(gestation\w*|pregnan\w*|obstetric|maternal|pulmonary|ocular|portal)\b",
            re.IGNORECASE,
        ),
        (
            "Hypertension in the obstetric context",
            "Pregnancy-induced hypertension",
            "Pulmonary hypertension%",
            "Ocular hypertension%",
        ),
    ),
}

_DOMAIN_NAME_TO_ENUM: dict[str, OMOPDomain] = {d.value: d for d in OMOPDomain}


def _to_omop_domain(domain_str: str) -> OMOPDomain:
    """Fail closed on unknown or non-clinical OMOP domain strings (C-3)."""
    if domain_str in _DOMAIN_NAME_TO_ENUM:
        return _DOMAIN_NAME_TO_ENUM[domain_str]
    raise ValueError(f"Unsupported/non-clinical OMOP domain_id: {domain_str!r}")


def _sanitize_metadata_synonym(text: str, fallback: str) -> str:
    """Sanitize benign OHDSI separators (e.g. ATC 'lisinopril; oral') for C4 SQL-pattern safety."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        cleaned = " ".join(fallback.split()).strip()
    cleaned = cleaned.replace(";", ",").replace("--", "-").replace("/*", "/").replace("*/", "/")
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned[:240] if cleaned else "verified concept"


def _build_concept_set_id(
    entity_span: str,
    resolution_mode: ResolutionMode,
    confidence_band: ConfidenceBand,
    concept_ids: Sequence[int],
) -> str:
    payload = (
        f"{resolution_mode.value}|{confidence_band.value}|"
        f"{entity_span.casefold()}|{','.join(str(c) for c in sorted(concept_ids))}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"cs-{resolution_mode.value.lower()}-{digest}"


def _make_provenance_record(
    cand: FusedCandidate,
    *,
    matched_synonym_override: str | None = None,
) -> RRFProvenanceRecord:
    raw_syn = matched_synonym_override or cand.matched_synonym or cand.row.concept_name
    safe_syn = _sanitize_metadata_synonym(raw_syn, cand.row.concept_name)
    return RRFProvenanceRecord(
        concept_id=cand.row.concept_id,
        lexical_rank=cand.lexical_rank,
        vector_rank=cand.vector_rank,
        rrf_score=round(max(0.0, float(cand.rrf_score)), 8),
        matched_synonym=safe_syn,
    )


def _evaluate_measurement_units(
    repository: TerminologyRepository,
    measurement_concept_ids: Sequence[int],
    confidence_band: ConfidenceBand,
) -> tuple[int | None, bool]:
    """Verify live unit homogeneity on analytics_mart.mart_measurements via clinicalprism_ro."""
    if confidence_band in {ConfidenceBand.ZERO_COHORT, ConfidenceBand.ABSTAIN}:
        return (None, True)
    stats = repository.fetch_measurement_unit_stats(measurement_concept_ids)
    if not stats:
        return (None, True)

    non_null = [(s.unit_concept_id, s.row_count) for s in stats if s.unit_concept_id is not None]
    null_rows = sum(s.row_count for s in stats if s.unit_concept_id is None)
    dominant_unit = non_null[0][0] if non_null else None
    is_homogeneous = len(non_null) == 1 and null_rows == 0
    return (dominant_unit, is_homogeneous)


class ConceptRollupEngine:
    """Domain-aware vocab.concept_ancestor rollup & C4 ConceptSetContract assembler."""

    def __init__(
        self,
        repository: TerminologyRepository,
        config: TerminologyConfig | None = None,
    ) -> None:
        self._repo = repository
        self._cfg = config or TerminologyConfig()

    def _abstain_contract(
        self,
        entity_span: str,
        resolution_mode: ResolutionMode,
    ) -> ConceptSetContract:
        return ConceptSetContract(
            concept_set_id=_build_concept_set_id(
                entity_span, resolution_mode, ConfidenceBand.ABSTAIN, ()
            ),
            entity_span=entity_span,
            confidence_band=ConfidenceBand.ABSTAIN,
            concepts=(),
            resolved_descendant_count=0,
            matched_distinct_person_count=0,
            dominant_unit_concept_id=None,
            unit_homogeneity_flag=True,
            excluded_concept_ids=(),
            rrf_provenance=(),
        )

    def build_contract(
        self,
        entity: ExtractedEntity,
        outcome: DisambiguationOutcome,
        *,
        resolution_mode: ResolutionMode = ResolutionMode.CHAMPION,
    ) -> ConceptSetContract:
        """Assemble and strictly validate a SQL-free C4 ConceptSetContract."""
        entity_span = entity.raw_span or "empty"

        # 1. ABSTAIN -> empty concepts, 0 counts, vacuously homogeneous
        if outcome.confidence_band == ConfidenceBand.ABSTAIN or not outcome.selected_candidates:
            return self._abstain_contract(entity_span, resolution_mode)

        # 2. AMBIGUOUS -> >= 2 competing verified 'S' candidates, include_descendants=False (H-5)
        if outcome.confidence_band == ConfidenceBand.AMBIGUOUS:
            items: list[GroundedConceptItem] = []
            provenance: list[RRFProvenanceRecord] = []
            live_stats = self._repo.fetch_active_concept_stats_by_ids(
                [c.row.concept_id for c in outcome.selected_candidates]
            )
            option_counts: list[int] = []

            for cand in outcome.selected_candidates:
                if cand.row.standard_concept != "S":
                    continue
                domain = _to_omop_domain(cand.row.domain_id)
                direct_cnt, desc_cnt = live_stats.get(
                    cand.row.concept_id,
                    (cand.row.direct_person_count, cand.row.descendant_person_count),
                )
                option_count = desc_cnt if desc_cnt > 0 else direct_cnt
                option_counts.append(option_count)

                items.append(
                    GroundedConceptItem(
                        concept_id=cand.row.concept_id,
                        vocabulary_id=cand.row.vocabulary_id,
                        domain_id=domain,
                        standard_concept=cand.row.standard_concept,
                        concept_name=_sanitize_metadata_synonym(
                            cand.row.concept_name, f"concept {cand.row.concept_id}"
                        ),
                        include_descendants=False,
                        include_mapped=False,
                        is_excluded=False,
                    )
                )
                base_label = _sanitize_metadata_synonym(
                    cand.matched_synonym or cand.row.concept_name, cand.row.concept_name
                )
                provenance.append(
                    _make_provenance_record(
                        cand,
                        matched_synonym_override=f"{base_label} [cohort_persons={option_count}]",
                    )
                )

            if len(items) < 2:
                return self._abstain_contract(entity_span, resolution_mode)

            # H-5: Consistent pre-clarification leading-candidate count (never a finalized total)
            leading_count = option_counts[0]
            return ConceptSetContract(
                concept_set_id=_build_concept_set_id(
                    entity_span,
                    resolution_mode,
                    ConfidenceBand.AMBIGUOUS,
                    [i.concept_id for i in items],
                ),
                entity_span=entity_span,
                confidence_band=ConfidenceBand.AMBIGUOUS,
                concepts=tuple(items),
                resolved_descendant_count=0,
                matched_distinct_person_count=leading_count,
                dominant_unit_concept_id=None,
                unit_homogeneity_flag=True,
                excluded_concept_ids=(),
                rrf_provenance=tuple(provenance),
            )

        # 3. Arm B (HYBRID_TOP1_NO_ROLLUP) -> strictly single 'S' anchor, no rollup, direct count
        if resolution_mode == ResolutionMode.HYBRID_TOP1_NO_ROLLUP:
            return self._build_arm_b_contract(entity_span, outcome)

        # 4. Arm C (CHAMPION) -> full domain-aware rollup, live cohort verification, unit check
        return self._build_champion_contract(entity, outcome)

    def _build_arm_b_contract(
        self,
        entity_span: str,
        outcome: DisambiguationOutcome,
    ) -> ConceptSetContract:
        top = outcome.selected_candidates[0]
        anchor_row = top.row

        # H-7: Pure Arm B never performs ATC 'C' -> 'S' ingredient rollup shortcuts.
        if anchor_row.standard_concept != "S":
            return self._abstain_contract(entity_span, ResolutionMode.HYBRID_TOP1_NO_ROLLUP)

        domain = _to_omop_domain(anchor_row.domain_id)
        item = GroundedConceptItem(
            concept_id=anchor_row.concept_id,
            vocabulary_id=anchor_row.vocabulary_id,
            domain_id=domain,
            standard_concept=anchor_row.standard_concept,
            concept_name=_sanitize_metadata_synonym(
                anchor_row.concept_name, f"concept {anchor_row.concept_id}"
            ),
            include_descendants=False,
            include_mapped=False,
            is_excluded=False,
        )

        # Verify live direct_person_count in mart_active_concepts (no rollup in Arm B)
        live_stats = self._repo.fetch_active_concept_stats_by_ids([anchor_row.concept_id])
        person_count = (
            live_stats[anchor_row.concept_id][0]
            if anchor_row.concept_id in live_stats
            else anchor_row.direct_person_count
        )
        if person_count == 0:
            person_count = self._repo.fetch_exact_distinct_person_count(
                domain,
                [anchor_row.concept_id],
            )
        final_band = (
            ConfidenceBand.ZERO_COHORT
            if outcome.confidence_band == ConfidenceBand.ZERO_COHORT
            else outcome.confidence_band
        )

        dominant_unit: int | None = None
        unit_homogeneous = True
        if domain == OMOPDomain.MEASUREMENT:
            dominant_unit, unit_homogeneous = _evaluate_measurement_units(
                self._repo,
                [anchor_row.concept_id],
                ConfidenceBand.ZERO_COHORT if person_count == 0 else ConfidenceBand.HIGH,
            )

        return ConceptSetContract(
            concept_set_id=_build_concept_set_id(
                entity_span,
                ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
                final_band,
                [item.concept_id],
            ),
            entity_span=entity_span,
            confidence_band=final_band,
            concepts=(item,),
            resolved_descendant_count=0,
            matched_distinct_person_count=person_count,
            dominant_unit_concept_id=dominant_unit,
            unit_homogeneity_flag=unit_homogeneous,
            excluded_concept_ids=(),
            rrf_provenance=(_make_provenance_record(top),),
        )

    def _build_champion_contract(
        self,
        entity: ExtractedEntity,
        outcome: DisambiguationOutcome,
    ) -> ConceptSetContract:
        entity_span = entity.raw_span
        primary = outcome.selected_candidates[0]
        primary_domain = _to_omop_domain(primary.row.domain_id)

        # --- Case A: Drug ATC 'C' Class(es) -> expand to strictly standard 'S' RxNorm Ingredients
        if primary_domain == OMOPDomain.DRUG and primary.row.standard_concept == "C":
            atc_ids = [
                c.row.concept_id
                for c in outcome.selected_candidates
                if c.row.domain_id == OMOPDomain.DRUG.value and c.row.standard_concept == "C"
            ]
            ingredients = self._repo.fetch_atc_rxnorm_ingredients(atc_ids, active_only=True)
            if not ingredients:
                ingredients = self._repo.fetch_atc_rxnorm_ingredients(atc_ids, active_only=False)
            if not ingredients:
                return self._abstain_contract(entity_span, ResolutionMode.CHAMPION)

            dedup_ingredients: list[CandidateRow] = []
            seen_ing: set[int] = set()
            for ing in ingredients:
                if ing.concept_id not in seen_ing and ing.standard_concept == "S":
                    seen_ing.add(ing.concept_id)
                    dedup_ingredients.append(ing)

            if not dedup_ingredients:
                return self._abstain_contract(entity_span, ResolutionMode.CHAMPION)

            anchor_items = tuple(
                GroundedConceptItem(
                    concept_id=ing.concept_id,
                    vocabulary_id=ing.vocabulary_id,
                    domain_id=OMOPDomain.DRUG,
                    standard_concept=ing.standard_concept,
                    concept_name=_sanitize_metadata_synonym(
                        ing.concept_name, f"ingredient {ing.concept_id}"
                    ),
                    include_descendants=True,
                    include_mapped=False,
                    is_excluded=False,
                )
                for ing in dedup_ingredients
            )
            ingredient_ids = [ing.concept_id for ing in dedup_ingredients]
            descendants = self._repo.fetch_standard_descendant_ids(ingredient_ids)
            descendant_count = len(set(descendants) - set(ingredient_ids))

            # C-1: Always verify live cohort count before assigning HIGH vs ZERO_COHORT
            person_count = self._repo.fetch_exact_distinct_person_count(
                OMOPDomain.DRUG,
                ingredient_ids,
                use_drug_ancestor_join=True,
            )
            if (
                outcome.llm_selected
                and outcome.confidence_band == ConfidenceBand.ZERO_COHORT
                and person_count > 0
            ):
                raise TerminologyGuardrailError(
                    f"Semantic violation: LLM emitted ZERO_COHORT for {ingredient_ids} "
                    f"which matches {person_count} live patients."
                )
            final_band = ConfidenceBand.HIGH if person_count > 0 else ConfidenceBand.ZERO_COHORT

            atc_prov = tuple(
                _make_provenance_record(
                    c,
                    matched_synonym_override=(
                        f"ATC Class: {c.row.concept_name} -> "
                        f"{len(dedup_ingredients)} RxNorm Ingredients"
                    ),
                )
                for c in outcome.provenance_candidates
            )
            return ConceptSetContract(
                concept_set_id=_build_concept_set_id(
                    entity_span, ResolutionMode.CHAMPION, final_band, ingredient_ids
                ),
                entity_span=entity_span,
                confidence_band=final_band,
                concepts=anchor_items,
                resolved_descendant_count=descendant_count,
                matched_distinct_person_count=person_count,
                dominant_unit_concept_id=None,
                unit_homogeneity_flag=True,
                excluded_concept_ids=(),
                rrf_provenance=atc_prov,
            )

        # --- Case B: Measurement (LOINC leaf or composite panel, include_descendants=False) ---
        if primary_domain == OMOPDomain.MEASUREMENT:
            meas_items = tuple(
                GroundedConceptItem(
                    concept_id=cand.row.concept_id,
                    vocabulary_id=cand.row.vocabulary_id,
                    domain_id=OMOPDomain.MEASUREMENT,
                    standard_concept=cand.row.standard_concept,
                    concept_name=_sanitize_metadata_synonym(
                        cand.row.concept_name, f"measurement {cand.row.concept_id}"
                    ),
                    include_descendants=False,
                    include_mapped=False,
                    is_excluded=False,
                )
                for cand in outcome.selected_candidates
                if cand.row.standard_concept == "S"
            )
            if not meas_items:
                return self._abstain_contract(entity_span, ResolutionMode.CHAMPION)
            meas_ids = [item.concept_id for item in meas_items]

            # C-1 & C-4: Always verify live cohort count in analytics_mart.mart_measurements
            person_count = self._repo.fetch_exact_distinct_person_count(
                OMOPDomain.MEASUREMENT,
                meas_ids,
            )
            if (
                outcome.llm_selected
                and outcome.confidence_band == ConfidenceBand.ZERO_COHORT
                and person_count > 0
            ):
                raise TerminologyGuardrailError(
                    f"Semantic violation: LLM emitted ZERO_COHORT for measurement {meas_ids} "
                    f"which matches {person_count} live patients."
                )
            final_band = ConfidenceBand.HIGH if person_count > 0 else ConfidenceBand.ZERO_COHORT
            dominant_unit, unit_homogeneous = _evaluate_measurement_units(
                self._repo,
                meas_ids,
                final_band,
            )
            provenance = tuple(_make_provenance_record(c) for c in outcome.provenance_candidates)
            return ConceptSetContract(
                concept_set_id=_build_concept_set_id(
                    entity_span, ResolutionMode.CHAMPION, final_band, meas_ids
                ),
                entity_span=entity_span,
                confidence_band=final_band,
                concepts=meas_items,
                resolved_descendant_count=0,
                matched_distinct_person_count=person_count,
                dominant_unit_concept_id=dominant_unit,
                unit_homogeneity_flag=unit_homogeneous,
                excluded_concept_ids=(),
                rrf_provenance=provenance,
            )

        # --- Case C: Condition (SNOMED + surgical exclusions), Drug ('S'), Procedure (min<=3) ---
        anchor_rows: list[CandidateRow] = [
            c.row for c in outcome.selected_candidates if c.row.standard_concept == "S"
        ]
        if not anchor_rows:
            return self._abstain_contract(entity_span, ResolutionMode.CHAMPION)
        anchor_ids = [r.concept_id for r in anchor_rows]

        # H-4: Canonical DOC-03 §3 Procedure depth rule: min_levels_of_separation <= 3
        min_levels_limit = (
            self._cfg.procedure_min_levels_limit if primary_domain == OMOPDomain.PROCEDURE else None
        )
        include_descendants = primary_domain in {
            OMOPDomain.CONDITION,
            OMOPDomain.DRUG,
            OMOPDomain.PROCEDURE,
            OMOPDomain.OBSERVATION,
        }

        included_descendants: tuple[int, ...] = (
            self._repo.fetch_standard_descendant_ids(
                anchor_ids,
                min_levels_limit=min_levels_limit,
            )
            if include_descendants
            else tuple(anchor_ids)
        )
        effective_included = set(included_descendants) | set(anchor_ids)

        # M-1: Targeted clinical exclusions for broad SNOMED parent conditions
        exclusion_items: list[GroundedConceptItem] = []
        excluded_ids_set: set[int] = set()
        if primary_domain == OMOPDomain.CONDITION:
            for anchor in anchor_rows:
                rule = _CONDITION_EXCLUSION_RULES.get(anchor.concept_name.casefold())
                if rule is None:
                    continue
                suppress_re, name_patterns = rule
                if suppress_re.search(entity.context_text):
                    continue
                exc_rows = self._repo.fetch_exclusion_candidates(anchor.concept_id, name_patterns)
                if not exc_rows:
                    continue
                exc_anchor_ids = [r.concept_id for r in exc_rows]
                exc_desc = self._repo.fetch_standard_descendant_ids(exc_anchor_ids)
                excluded_ids_set.update(exc_anchor_ids)
                excluded_ids_set.update(exc_desc)
                for er in exc_rows:
                    exclusion_items.append(
                        GroundedConceptItem(
                            concept_id=er.concept_id,
                            vocabulary_id=er.vocabulary_id,
                            domain_id=_to_omop_domain(er.domain_id),
                            standard_concept=er.standard_concept,
                            concept_name=_sanitize_metadata_synonym(
                                er.concept_name, f"excluded {er.concept_id}"
                            ),
                            include_descendants=True,
                            include_mapped=False,
                            is_excluded=True,
                        )
                    )

        excluded_sorted = tuple(sorted(excluded_ids_set))
        net_included = effective_included - excluded_ids_set
        descendant_count = max(0, len(net_included - set(anchor_ids)))

        # C-1: Live cohort count verification ALWAYS governs HIGH (>0) vs ZERO_COHORT (==0)
        if primary_domain == OMOPDomain.DRUG and include_descendants:
            person_count = self._repo.fetch_exact_distinct_person_count(
                OMOPDomain.DRUG,
                anchor_ids,
                excluded_concept_ids=excluded_sorted,
                use_drug_ancestor_join=True,
            )
        else:
            person_count = self._repo.fetch_exact_distinct_person_count(
                primary_domain,
                sorted(net_included),
                excluded_concept_ids=excluded_sorted,
            )

        if (
            outcome.llm_selected
            and outcome.confidence_band == ConfidenceBand.ZERO_COHORT
            and person_count > 0
        ):
            raise TerminologyGuardrailError(
                f"Semantic violation: LLM emitted ZERO_COHORT for {anchor_ids} "
                f"which matches {person_count} live patients."
            )

        final_band = ConfidenceBand.HIGH if person_count > 0 else ConfidenceBand.ZERO_COHORT
        if final_band == ConfidenceBand.ZERO_COHORT:
            # Clear non-meaningful exclusions on 0-cohort conditions
            exclusion_items = []
            excluded_sorted = ()

        included_items = [
            GroundedConceptItem(
                concept_id=r.concept_id,
                vocabulary_id=r.vocabulary_id,
                domain_id=_to_omop_domain(r.domain_id),
                standard_concept=r.standard_concept,
                concept_name=_sanitize_metadata_synonym(r.concept_name, f"concept {r.concept_id}"),
                include_descendants=include_descendants,
                include_mapped=False,
                is_excluded=False,
            )
            for r in anchor_rows
        ]
        all_items = tuple([*included_items, *exclusion_items])
        provenance = tuple(_make_provenance_record(c) for c in outcome.provenance_candidates)

        return ConceptSetContract(
            concept_set_id=_build_concept_set_id(
                entity_span, ResolutionMode.CHAMPION, final_band, anchor_ids
            ),
            entity_span=entity_span,
            confidence_band=final_band,
            concepts=all_items,
            resolved_descendant_count=descendant_count,
            matched_distinct_person_count=person_count,
            dominant_unit_concept_id=None,
            unit_homogeneity_flag=True,
            excluded_concept_ids=excluded_sorted,
            rrf_provenance=provenance,
        )
