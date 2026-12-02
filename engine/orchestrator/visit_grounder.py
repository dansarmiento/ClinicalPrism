"""Read-only OMOP Visit-domain concept grounder inside engine/orchestrator (M4)."""

from __future__ import annotations

import hashlib
import re

from engine.contracts import (
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    RRFProvenanceRecord,
)
from engine.orchestrator.config import SchemaTargetArm
from engine.orchestrator.safety_gate import ExecutionBackend

# Maps natural-language encounter phrases to candidate standard OMOP Visit concept_ids.
# Every emitted concept_id and matched_distinct_person_count is verified live against
# vocab.concept and analytics_mart.mart_encounters / omop_cdm.visit_occurrence.
_VISIT_PHRASE_PATTERNS: tuple[tuple[re.Pattern[str], tuple[int, ...]], ...] = (
    (
        re.compile(
            r"\b(?:emergency(?:\s+(?:room|department))?|er|ed)\s*"
            r"(?:visits?|encounters?|admissions?|presentations?)\b",
            re.IGNORECASE,
        ),
        (9203, 262),
    ),
    (
        re.compile(
            r"\b(?:inpatient\s+(?:visits?|encounters?|stays?|admissions?)|"
            r"hospitalizations?|hospital\s+admissions?)\b",
            re.IGNORECASE,
        ),
        (9201, 262),
    ),
    (
        re.compile(
            r"\b(?:outpatient|ambulatory|clinic|office)\s+(?:visits?|encounters?)\b",
            re.IGNORECASE,
        ),
        (9202,),
    ),
    (
        re.compile(
            r"\burgent\s+care\s*(?:visits?|encounters?|facility)?\b",
            re.IGNORECASE,
        ),
        (8782,),
    ),
    (
        re.compile(
            r"\b(?:telehealth|telemedicine|virtual)\s*(?:visits?|encounters?)?\b",
            re.IGNORECASE,
        ),
        (722455,),
    ),
    (
        re.compile(
            r"\bhome\s+(?:health\s+)?(?:visits?|encounters?)\b",
            re.IGNORECASE,
        ),
        (581476,),
    ),
    (
        re.compile(r"\bhospice\s*(?:visits?|encounters?|care)?\b", re.IGNORECASE),
        (8546,),
    ),
    (
        re.compile(
            r"\b(?:skilled\s+nursing(?:\s+facility)?|snf)\s*(?:visits?|encounters?|stays?)?\b",
            re.IGNORECASE,
        ),
        (8863,),
    ),
)


def match_visit_candidate_ids(phrase: str) -> tuple[int, ...] | None:
    """Return candidate OMOP Visit concept_ids if phrase denotes a clinical encounter type."""
    text = phrase.strip()
    if not text:
        return None
    for pattern, candidate_ids in _VISIT_PHRASE_PATTERNS:
        if pattern.search(text):
            return candidate_ids
    return None


def ground_visit_phrase(
    phrase: str,
    *,
    backend: ExecutionBackend,
    schema_arm: SchemaTargetArm = SchemaTargetArm.ARM_B_ANALYTICS_MART,
) -> ConceptSetContract | None:
    """Ground a Visit-domain phrase live against vocab.concept + mart_encounters (read-only).

    Returns None when the phrase is not a Visit encounter span, or when a mock backend
    cannot serve live vocab.concept metadata (allowing unit-test resolver stubs to handle it).
    """
    candidate_ids = match_visit_candidate_ids(phrase)
    if candidate_ids is None:
        return None

    ids_sql = ", ".join(str(cid) for cid in candidate_ids)
    vocab_sql = (
        "SELECT c.concept_id, c.concept_name, c.vocabulary_id "
        "FROM vocab.concept AS c "
        f"WHERE c.concept_id IN ({ids_sql}) "
        "AND c.domain_id = 'Visit' "
        "AND c.standard_concept = 'S' "
        "AND c.invalid_reason IS NULL "
        "ORDER BY c.concept_id"
    )
    try:
        vocab_res = backend.execute_readonly(vocab_sql, row_limit=20)
    except Exception:
        return None

    expected_cols = ("concept_id", "concept_name", "vocabulary_id")
    if tuple(c.casefold() for c in vocab_res.column_names) != expected_cols:
        return None
    if vocab_res.row_count == 0:
        return None

    grounded_items: list[GroundedConceptItem] = []
    provenance: list[RRFProvenanceRecord] = []
    verified_ids: list[int] = []
    for rank, row in enumerate(vocab_res.rows, start=1):
        cid_raw, cname_raw, vocab_raw = row
        if not isinstance(cid_raw, int) or cid_raw <= 0:
            continue
        cname = str(cname_raw or "").strip()
        vocab_id = str(vocab_raw or "").strip()
        if not cname or not vocab_id:
            continue
        verified_ids.append(cid_raw)
        grounded_items.append(
            GroundedConceptItem(
                concept_id=cid_raw,
                vocabulary_id=vocab_id,
                domain_id=OMOPDomain.VISIT,
                standard_concept="S",
                concept_name=cname,
                include_descendants=False,
                include_mapped=False,
                is_excluded=False,
            )
        )
        provenance.append(
            RRFProvenanceRecord(
                concept_id=cid_raw,
                lexical_rank=rank,
                vector_rank=None,
                rrf_score=round(1.0 / (60.0 + rank), 6),
                matched_synonym=cname,
            )
        )

    if not grounded_items:
        return None

    enc_tbl = (
        "omop_cdm.visit_occurrence"
        if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
        else "analytics_mart.mart_encounters"
    )
    verified_ids_sql = ", ".join(str(cid) for cid in verified_ids)
    count_sql = (
        "SELECT COUNT(DISTINCT enc.person_id) AS person_count "
        f"FROM {enc_tbl} AS enc "
        f"WHERE enc.visit_concept_id IN ({verified_ids_sql})"
    )
    try:
        count_res = backend.execute_readonly(count_sql, row_limit=5)
    except Exception:
        return None

    if count_res.row_count == 0 or not count_res.rows[0]:
        return None
    raw_cnt = count_res.rows[0][0]
    matched_persons = int(raw_cnt) if isinstance(raw_cnt, (int, float)) else 0

    span_clean = phrase.strip()
    digest = hashlib.sha256(
        f"visit:{span_clean.casefold()}:{verified_ids_sql}".encode()
    ).hexdigest()[:12]
    band = ConfidenceBand.HIGH if matched_persons > 0 else ConfidenceBand.ZERO_COHORT
    return ConceptSetContract(
        concept_set_id=f"c4-visit-{digest}",
        entity_span=span_clean,
        confidence_band=band,
        concepts=tuple(grounded_items),
        resolved_descendant_count=0,
        matched_distinct_person_count=matched_persons,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=tuple(provenance),
    )


__all__ = [
    "ground_visit_phrase",
    "match_visit_candidate_ids",
]
