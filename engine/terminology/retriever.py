"""Stage 2: Two-tier Hybrid Lexical + pgvector Weighted RRF Retriever with Tier 2 fallback."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from engine.contracts import OMOPDomain
from engine.terminology.config import RRFConfig
from engine.terminology.db import CandidateRow, TerminologyRepository
from engine.terminology.embeddings import EmbeddingBackend

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {"of", "in", "by", "or", "and", "the", "to", "for", "with", "on", "at", "a", "an", "per"}
)
# Clinical qualifiers that must be present in a Tier 1 hit rather than silently matching a sibling
_DISCRIMINATING_QUALIFIERS: frozenset[str] = frozenset(
    {
        "1",
        "2",
        "gestational",
        "neonatal",
        "congenital",
        "pediatric",
        "juvenile",
        "pregnancy",
        "pulmonary",
        "maternal",
    }
)


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Single verified PostgreSQL concept fused across lexical and semantic retrieval branches."""

    row: CandidateRow
    lexical_rank: int | None
    vector_rank: int | None
    lexical_score: float
    cosine_similarity: float
    frequency_prior: float
    rrf_score: float
    matched_synonym: str
    exact_match: bool
    tier: int


@dataclass(frozen=True, slots=True)
class RetrievalBundle:
    """Complete two-tier retrieval result ready for Stage 4 disambiguation."""

    query_text: str
    domain_filter: OMOPDomain | None
    tier_used: int
    tier1_candidates: tuple[FusedCandidate, ...]
    tier2_candidates: tuple[FusedCandidate, ...]
    active_candidates: tuple[FusedCandidate, ...]


def compute_frequency_prior(
    descendant_person_count: int,
    cfg: RRFConfig,
    *,
    cohort_size: int | None = None,
) -> float:
    """Compute log-scaled descendant_person_count tie-breaker strictly capped at cfg.prior_cap."""
    if descendant_person_count <= 0 or cfg.prior_cap <= 0.0:
        return 0.0
    effective_cohort = max(1, cohort_size if cohort_size is not None else cfg.cohort_size)
    denom = math.log1p(effective_cohort)
    ratio = math.log1p(descendant_person_count) / denom
    return min(cfg.prior_cap, cfg.prior_cap * ratio)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _is_exact_name_or_synonym_match(query_text: str, row: CandidateRow) -> bool:
    q_norm = " ".join(query_text.split()).casefold()
    if not q_norm:
        return False
    if " ".join(row.concept_name.split()).casefold() == q_norm:
        return True
    if row.concept_synonym_names:
        for syn in row.concept_synonym_names.split(" | "):
            if " ".join(syn.split()).casefold() == q_norm:
                return True
    return False


def _token_overlap_ratio(query_text: str, candidate_text: str) -> float:
    q_tokens = {t for t in _WORD_RE.findall(query_text.casefold()) if t not in _STOPWORDS}
    if not q_tokens:
        return 0.0
    c_tokens = {t for t in _WORD_RE.findall(candidate_text.casefold()) if t not in _STOPWORDS}
    if not c_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def _clean_matched_synonym(row: CandidateRow, matched_text: str, query_text: str) -> str:
    candidate = " ".join(matched_text.split()).strip()
    if not candidate:
        return row.concept_name
    if " | " in candidate:
        parts = [p.strip() for p in candidate.split(" | ") if p.strip()]
        q_low = " ".join(query_text.split()).casefold()
        for p in parts:
            if p.casefold() == q_low:
                return p[:240]
        # Prefer shortest English-like synonym containing overlapping query tokens
        q_toks = set(_WORD_RE.findall(q_low))
        parts.sort(
            key=lambda p: (
                -len(q_toks & set(_WORD_RE.findall(p.casefold()))),
                len(p),
                p.casefold(),
            )
        )
        if parts:
            return parts[0][:240]
    return candidate[:240]


def fuse_weighted_rrf(
    query_text: str,
    lexical_rows: Sequence[CandidateRow],
    semantic_rows: Sequence[CandidateRow],
    cfg: RRFConfig,
    *,
    tier: int = 1,
    cohort_size: int | None = None,
) -> tuple[FusedCandidate, ...]:
    """Fuse lexical and semantic rankings strictly via Weighted RRF + capped frequency prior."""
    lex_by_id: dict[int, tuple[int, CandidateRow]] = {}
    for rank, row in enumerate(lexical_rows, start=1):
        if row.concept_id not in lex_by_id:
            lex_by_id[row.concept_id] = (rank, row)

    sem_by_id: dict[int, tuple[int, CandidateRow]] = {}
    for rank, row in enumerate(semantic_rows, start=1):
        if row.concept_id not in sem_by_id:
            sem_by_id[row.concept_id] = (rank, row)

    all_ids = sorted(set(lex_by_id) | set(sem_by_id))
    fused: list[FusedCandidate] = []

    for cid in all_ids:
        lex_entry = lex_by_id.get(cid)
        sem_entry = sem_by_id.get(cid)

        lex_rank = lex_entry[0] if lex_entry is not None else None
        sem_rank = sem_entry[0] if sem_entry is not None else None
        row = lex_entry[1] if lex_entry is not None else sem_entry[1]  # type: ignore[index]

        lex_score = float(lex_entry[1].score) if lex_entry is not None else 0.0
        cos_sim = float(sem_entry[1].score) if sem_entry is not None else 0.0

        lex_term = (cfg.w_lex / (cfg.rrf_k + lex_rank)) if lex_rank is not None else 0.0
        sem_term = (cfg.w_sem / (cfg.rrf_k + sem_rank)) if sem_rank is not None else 0.0
        prior = (
            compute_frequency_prior(row.descendant_person_count, cfg, cohort_size=cohort_size)
            if tier == 1
            else 0.0
        )
        rrf_score = lex_term + sem_term + prior

        exact_match = _is_exact_name_or_synonym_match(query_text, row)
        raw_matched = lex_entry[1].matched_text if lex_entry is not None else row.concept_name
        matched_syn = _clean_matched_synonym(row, raw_matched, query_text)

        fused.append(
            FusedCandidate(
                row=row,
                lexical_rank=lex_rank,
                vector_rank=sem_rank,
                lexical_score=lex_score,
                cosine_similarity=cos_sim,
                frequency_prior=prior,
                rrf_score=rrf_score,
                matched_synonym=matched_syn,
                exact_match=exact_match,
                tier=tier,
            )
        )

    # C-3 / M-5: Pure Weighted RRF ordering (zero sort-override bypassing RRF)
    fused.sort(
        key=lambda c: (
            -round(c.rrf_score, 12),
            -c.row.descendant_person_count,
            c.row.concept_id,
        )
    )
    return tuple(fused)


def _passes_tier1_grounding_floor(
    query_text: str,
    candidates: Sequence[FusedCandidate],
    cfg: RRFConfig,
) -> bool:
    if not candidates:
        return False

    q_tokens = set(_WORD_RE.findall(query_text.casefold()))
    required_qualifiers = q_tokens & _DISCRIMINATING_QUALIFIERS
    if required_qualifiers:
        top_text = (
            f"{candidates[0].row.concept_name} {candidates[0].row.concept_synonym_names}".casefold()
        )
        top_tokens = set(_WORD_RE.findall(top_text))
        if not required_qualifiers.issubset(top_tokens):
            return False

    top = candidates[0]
    if top.exact_match:
        return True
    if top.lexical_score >= 0.70:
        return True
    if top.lexical_score >= cfg.tier1_lex_floor and top.cosine_similarity >= 0.65:
        return True

    overlap = max(
        _token_overlap_ratio(query_text, top.row.concept_name),
        _token_overlap_ratio(query_text, top.row.concept_synonym_names),
    )
    if top.cosine_similarity >= cfg.tier1_cos_floor and (
        overlap >= 0.50 or top.lexical_score >= 0.30
    ):
        return True
    return top.cosine_similarity >= cfg.tier1_pure_sem_floor


class HybridTerminologyRetriever:
    """Two-tier PostgreSQL hybrid lexical + pgvector retriever with SapBERT Tier 2 rerank."""

    def __init__(
        self,
        repository: TerminologyRepository,
        embedder: EmbeddingBackend,
        rrf_config: RRFConfig | None = None,
    ) -> None:
        self._repo = repository
        self._embedder = embedder
        self._cfg = rrf_config or RRFConfig()

    def retrieve(
        self,
        query_text: str,
        *,
        domain: OMOPDomain | None = None,
        allow_tier2_fallback: bool = True,
        max_candidates: int = 15,
    ) -> RetrievalBundle:
        """Run Tier 1 Weighted RRF and escalate to Tier 2 Athena fallback if Tier 1 misses."""
        cleaned = " ".join(query_text.split()).strip()
        if not cleaned:
            return RetrievalBundle(
                query_text="",
                domain_filter=domain,
                tier_used=1,
                tier1_candidates=(),
                tier2_candidates=(),
                active_candidates=(),
            )

        cohort_size = self._repo.fetch_cohort_size()
        query_vec = self._embedder.embed_texts([cleaned])[0]

        lexical_rows = self._repo.query_tier1_lexical(
            cleaned,
            domain=domain,
            top_k=self._cfg.top_k_lexical,
            trigram_threshold=self._cfg.trigram_threshold_tier1,
            word_similarity_threshold=self._cfg.word_similarity_threshold_tier1,
        )
        semantic_rows = self._repo.query_tier1_semantic(
            query_vec,
            domain=domain,
            top_k=self._cfg.top_k_semantic,
            overfetch=self._cfg.hnsw_overfetch,
            ef_search=self._cfg.hnsw_ef_search,
        )

        tier1_fused = fuse_weighted_rrf(
            cleaned,
            lexical_rows,
            semantic_rows,
            self._cfg,
            tier=1,
            cohort_size=cohort_size,
        )

        if _passes_tier1_grounding_floor(cleaned, tier1_fused, self._cfg):
            bounded = tier1_fused[:max_candidates]
            return RetrievalBundle(
                query_text=cleaned,
                domain_filter=domain,
                tier_used=1,
                tier1_candidates=bounded,
                tier2_candidates=(),
                active_candidates=bounded,
            )

        if not allow_tier2_fallback:
            bounded = tier1_fused[:max_candidates]
            return RetrievalBundle(
                query_text=cleaned,
                domain_filter=domain,
                tier_used=1,
                tier1_candidates=bounded,
                tier2_candidates=(),
                active_candidates=bounded,
            )

        # Tier 2 Diagnostic Fallback: scoped active clinical Athena vocab.concept + synonym
        tier2_lex = self._repo.query_tier2_athena(
            cleaned,
            domain=domain,
            top_k=25,
            trigram_threshold=self._cfg.trigram_threshold_tier2,
        )
        if not tier2_lex and domain is not None:
            tier2_lex = self._repo.query_tier2_athena(
                cleaned,
                domain=None,
                top_k=25,
                trigram_threshold=self._cfg.trigram_threshold_tier2,
            )

        if not tier2_lex:
            return RetrievalBundle(
                query_text=cleaned,
                domain_filter=domain,
                tier_used=2,
                tier1_candidates=tier1_fused[:max_candidates],
                tier2_candidates=(),
                active_candidates=(),
            )

        # On-the-fly SapBERT cosine rerank against clean canonical names (+ synonym text if hit)
        name_texts = [row.concept_name for row in tier2_lex]
        name_vecs = self._embedder.embed_texts(name_texts)

        syn_indices = [
            idx
            for idx, row in enumerate(tier2_lex)
            if row.matched_text and row.matched_text.casefold() != row.concept_name.casefold()
        ]
        syn_vecs_by_idx: dict[int, tuple[float, ...]] = {}
        if syn_indices:
            syn_vecs = self._embedder.embed_texts(
                [tier2_lex[idx].matched_text for idx in syn_indices]
            )
            syn_vecs_by_idx = dict(zip(syn_indices, syn_vecs, strict=True))

        tier2_sem_scored: list[CandidateRow] = []
        for idx, (row, n_vec) in enumerate(zip(tier2_lex, name_vecs, strict=True)):
            cos = _cosine_similarity(query_vec, n_vec)
            if idx in syn_vecs_by_idx:
                cos = max(cos, _cosine_similarity(query_vec, syn_vecs_by_idx[idx]))
            tier2_sem_scored.append(
                CandidateRow(
                    concept_id=row.concept_id,
                    concept_name=row.concept_name,
                    domain_id=row.domain_id,
                    vocabulary_id=row.vocabulary_id,
                    concept_class_id=row.concept_class_id,
                    standard_concept=row.standard_concept,
                    concept_synonym_names=row.concept_synonym_names,
                    direct_person_count=0,
                    descendant_person_count=0,
                    is_direct_cohort_concept=False,
                    score=cos,
                    matched_text=row.matched_text,
                )
            )
        tier2_sem_scored.sort(key=lambda r: (-r.score, r.concept_id))

        tier2_fused = fuse_weighted_rrf(
            cleaned,
            tier2_lex,
            tier2_sem_scored,
            self._cfg,
            tier=2,
            cohort_size=cohort_size,
        )
        bounded_t2 = tier2_fused[:max_candidates]
        return RetrievalBundle(
            query_text=cleaned,
            domain_filter=domain,
            tier_used=2,
            tier1_candidates=tier1_fused[:max_candidates],
            tier2_candidates=bounded_t2,
            active_candidates=bounded_t2,
        )
