"""Strictly static, parameterized read-only PostgreSQL 18 query layer (clinicalprism_ro)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import psycopg

from engine.contracts import OMOPDomain, PostgresReadOnlyRole
from engine.terminology.config import TerminologyConfig, require_role_password
from engine.terminology.embeddings import (
    EmbeddingBackend,
    SapBERTEmbedder,
    format_pgvector_literal,
)

# Static whitelisted domain predicates for partial HNSW index matching (never bind $1 on domain_id).
_HNSW_DOMAIN_WHERE_SQL: dict[OMOPDomain | None, str] = {
    OMOPDomain.CONDITION: "WHERE domain_id = 'Condition' AND concept_class_id <> 'Answer'",
    OMOPDomain.DRUG: "WHERE domain_id = 'Drug' AND concept_class_id <> 'Answer'",
    OMOPDomain.MEASUREMENT: "WHERE domain_id = 'Measurement' AND concept_class_id <> 'Answer'",
    OMOPDomain.PROCEDURE: "WHERE domain_id = 'Procedure' AND concept_class_id <> 'Answer'",
    OMOPDomain.OBSERVATION: "WHERE domain_id = 'Observation' AND concept_class_id <> 'Answer'",
    OMOPDomain.VISIT: (
        "WHERE domain_id NOT IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') "
        "AND concept_class_id <> 'Answer'"
    ),
    OMOPDomain.DEVICE: (
        "WHERE domain_id NOT IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') "
        "AND concept_class_id <> 'Answer'"
    ),
    OMOPDomain.PERSON: (
        "WHERE domain_id NOT IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') "
        "AND concept_class_id <> 'Answer'"
    ),
    None: (
        "WHERE domain_id IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') "
        "AND concept_class_id <> 'Answer'"
    ),
}

_MINOR_DOMAINS: frozenset[OMOPDomain] = frozenset(
    {OMOPDomain.VISIT, OMOPDomain.DEVICE, OMOPDomain.PERSON}
)

_HNSW_DOMAIN_POST_FILTER_SQL: dict[OMOPDomain, str] = {
    OMOPDomain.VISIT: "WHERE domain_id = 'Visit'",
    OMOPDomain.DEVICE: "WHERE domain_id = 'Device'",
    OMOPDomain.PERSON: "WHERE domain_id = 'Person'",
}

_CLINICAL_DOMAINS_IN_SQL = "('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation')"

_TIER1_LEXICAL_DOMAIN_PREDICATE_SQL: dict[OMOPDomain | None, str] = {
    OMOPDomain.CONDITION: "AND mac.domain_id = 'Condition'",
    OMOPDomain.DRUG: "AND mac.domain_id = 'Drug'",
    OMOPDomain.MEASUREMENT: "AND mac.domain_id = 'Measurement'",
    OMOPDomain.PROCEDURE: "AND mac.domain_id = 'Procedure'",
    OMOPDomain.OBSERVATION: "AND mac.domain_id = 'Observation'",
    OMOPDomain.VISIT: "AND mac.domain_id = 'Visit'",
    OMOPDomain.DEVICE: "AND mac.domain_id = 'Device'",
    OMOPDomain.PERSON: "AND mac.domain_id = 'Person'",
    None: f"AND mac.domain_id IN {_CLINICAL_DOMAINS_IN_SQL}",
}

_TIER2_DOMAIN_PREDICATE_SQL: dict[OMOPDomain | None, str] = {
    OMOPDomain.CONDITION: "AND c.domain_id = 'Condition'",
    OMOPDomain.DRUG: "AND c.domain_id = 'Drug'",
    OMOPDomain.MEASUREMENT: "AND c.domain_id = 'Measurement'",
    OMOPDomain.PROCEDURE: "AND c.domain_id = 'Procedure'",
    OMOPDomain.OBSERVATION: "AND c.domain_id = 'Observation'",
    OMOPDomain.VISIT: "AND c.domain_id = 'Visit'",
    OMOPDomain.DEVICE: "AND c.domain_id = 'Device'",
    OMOPDomain.PERSON: "AND c.domain_id = 'Person'",
    None: f"AND c.domain_id IN {_CLINICAL_DOMAINS_IN_SQL}",
}

# Static whitelisted mart table + concept column mapping for exact COUNT(DISTINCT person_id).
_DOMAIN_MART_CONCEPT_COLUMN: dict[OMOPDomain, tuple[str, str]] = {
    OMOPDomain.CONDITION: ("analytics_mart.mart_conditions", "condition_concept_id"),
    OMOPDomain.DRUG: ("analytics_mart.mart_drug_exposures", "drug_concept_id"),
    OMOPDomain.MEASUREMENT: ("analytics_mart.mart_measurements", "measurement_concept_id"),
    OMOPDomain.PROCEDURE: ("analytics_mart.mart_procedures", "procedure_concept_id"),
    OMOPDomain.OBSERVATION: ("analytics_mart.mart_observations", "observation_concept_id"),
    OMOPDomain.VISIT: ("analytics_mart.mart_encounters", "visit_concept_id"),
}


@dataclass(frozen=True, slots=True)
class CandidateRow:
    """Verified PostgreSQL vocabulary candidate returned by Tier 1 or Tier 2 retrieval."""

    concept_id: int
    concept_name: str
    domain_id: str
    vocabulary_id: str
    concept_class_id: str
    standard_concept: str
    concept_synonym_names: str
    direct_person_count: int
    descendant_person_count: int
    is_direct_cohort_concept: bool
    score: float
    matched_text: str


@dataclass(frozen=True, slots=True)
class MeasurementUnitStat:
    """Row count per UCUM unit_concept_id for numeric rows in analytics_mart.mart_measurements."""

    unit_concept_id: int | None
    row_count: int


@dataclass(frozen=True, slots=True)
class M3ExplainCheckResult:
    """Single live EXPLAIN (ANALYZE, FORMAT JSON) proof under clinicalprism_ro."""

    check_name: str
    executed_role: str
    query_sample: str
    execution_time_ms: float
    planning_time_ms: float
    actual_rows: int
    node_types: tuple[str, ...]
    index_names: tuple[str, ...]
    seq_scan_relations: tuple[str, ...]
    expected_indexes: tuple[str, ...]
    has_index_scan: bool
    has_forbidden_seq_scan: bool
    matched_expected_indexes: bool
    within_timeout_budget: bool


@runtime_checkable
class TerminologyRepository(Protocol):
    """Read-only vocabulary & active-mart query interface (PG18 or offline fake)."""

    def fetch_cohort_size(self) -> int: ...

    def fetch_embeddings_fingerprint(self) -> str: ...

    def query_tier1_lexical(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        trigram_threshold: float = 0.25,
        word_similarity_threshold: float = 0.55,
    ) -> list[CandidateRow]: ...

    def query_tier1_semantic(
        self,
        query_vector: Sequence[float],
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        overfetch: int = 45,
        ef_search: int = 64,
    ) -> list[CandidateRow]: ...

    def query_tier2_athena(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 25,
        trigram_threshold: float = 0.35,
    ) -> list[CandidateRow]: ...

    def fetch_standard_descendant_ids(
        self,
        ancestor_ids: Sequence[int],
        *,
        min_levels_limit: int | None = None,
    ) -> tuple[int, ...]: ...

    def fetch_atc_rxnorm_ingredients(
        self,
        atc_concept_ids: Sequence[int],
        *,
        active_only: bool = True,
    ) -> list[CandidateRow]: ...

    def fetch_atc_concepts_by_codes(
        self,
        atc_codes: Sequence[str],
    ) -> list[CandidateRow]: ...

    def fetch_exclusion_candidates(
        self,
        ancestor_concept_id: int,
        name_patterns: Sequence[str],
    ) -> list[CandidateRow]: ...

    def fetch_exact_distinct_person_count(
        self,
        domain: OMOPDomain,
        included_concept_ids: Sequence[int],
        *,
        excluded_concept_ids: Sequence[int] = (),
        use_drug_ancestor_join: bool = False,
    ) -> int: ...

    def fetch_measurement_unit_stats(
        self,
        measurement_concept_ids: Sequence[int],
    ) -> tuple[MeasurementUnitStat, ...]: ...

    def fetch_active_concepts_by_exact_names(
        self,
        concept_names: Sequence[str],
        *,
        domain: OMOPDomain | None = None,
    ) -> list[CandidateRow]: ...

    def fetch_active_concept_stats_by_ids(
        self,
        concept_ids: Sequence[int],
    ) -> dict[int, tuple[int, int]]: ...


def connect_readonly(config: TerminologyConfig) -> psycopg.Connection:
    """Open a verified read-only PostgreSQL 18 session strictly as clinicalprism_ro."""
    if config.db.ro_role != PostgresReadOnlyRole.CLINICALPRISM_RO.value:
        raise ValueError(
            f"Terminology queries must execute under clinicalprism_ro, got {config.db.ro_role!r}."
        )
    password = require_role_password(config.db.ro_role)
    conn = psycopg.connect(
        config.db.conninfo(
            user=config.db.ro_role,
            password=password,
            dbname=config.db.dbname,
        )
    )
    with conn.cursor() as cur:
        cur.execute("SELECT CURRENT_USER, current_setting('default_transaction_read_only')")
        current_user, ro_setting = cur.fetchone()
        if str(current_user) != PostgresReadOnlyRole.CLINICALPRISM_RO.value:
            conn.close()
            raise RuntimeError(f"Expected role clinicalprism_ro, connected as {current_user!r}.")
        if str(ro_setting).lower() != "on":
            conn.close()
            raise RuntimeError(f"Expected default_transaction_read_only=on, got {ro_setting!r}.")
    return conn


def build_hnsw_semantic_sql(domain: OMOPDomain | None) -> str:
    """Return static SQL matching the exact domain-partial HNSW index without $1 traps."""
    where_clause = _HNSW_DOMAIN_WHERE_SQL[domain]
    outer_where = _HNSW_DOMAIN_POST_FILTER_SQL[domain] if domain in _MINOR_DOMAINS else ""
    return f"""
    WITH knn AS MATERIALIZED (
        SELECT
            concept_id,
            concept_name,
            domain_id,
            vocabulary_id,
            concept_class_id,
            standard_concept,
            concept_synonym_names,
            direct_person_count,
            descendant_person_count,
            is_direct_cohort_concept,
            (embedding OPERATOR(vocab.<=>) %s::vocab.vector) AS cosine_distance
        FROM vocab.concept_embeddings
        {where_clause}
        ORDER BY embedding OPERATOR(vocab.<=>) %s::vocab.vector
        LIMIT %s
    )
    SELECT
        concept_id,
        concept_name,
        domain_id,
        vocabulary_id,
        concept_class_id,
        standard_concept,
        concept_synonym_names,
        direct_person_count,
        descendant_person_count,
        is_direct_cohort_concept,
        (1.0 - cosine_distance)::double precision AS cosine_similarity
    FROM knn
    {outer_where}
    ORDER BY (cosine_distance + 0.0) ASC, concept_id ASC
    LIMIT %s
    """


def query_tier1_semantic_hnsw(
    conn: psycopg.Connection,
    query_vector: Sequence[float],
    *,
    domain: OMOPDomain | None = None,
    top_k: int = 30,
    overfetch: int = 45,
    ef_search: int = 64,
    expected_dim: int = 768,
) -> list[CandidateRow]:
    """Query vocab.concept_embeddings via domain-partial HNSW with deterministic re-sorting."""
    vec_literal = format_pgvector_literal(query_vector, expected_dim=expected_dim)
    sql = build_hnsw_semantic_sql(domain)
    effective_overfetch = max(overfetch, top_k)

    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        cur.execute(sql, (vec_literal, vec_literal, effective_overfetch, top_k))
        rows = cur.fetchall()
    conn.rollback()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=float(r[10]),
            matched_text=str(r[1]),
        )
        for r in rows
    ]


def build_tier1_lexical_sql(domain: OMOPDomain | None) -> str:
    """Return static unioned Tier 1 lexical SQL using GIN % and <% word_similarity."""
    domain_filter = _TIER1_LEXICAL_DOMAIN_PREDICATE_SQL[domain]
    include_atc = domain in {None, OMOPDomain.DRUG}
    atc_union = (
        """
        UNION ALL

        SELECT
            ce.concept_id,
            ce.concept_name,
            ce.domain_id,
            ce.vocabulary_id,
            ce.concept_class_id,
            ce.standard_concept,
            ce.concept_synonym_names,
            ce.direct_person_count,
            ce.descendant_person_count,
            ce.is_direct_cohort_concept,
            GREATEST(
                CASE
                    WHEN LOWER(ce.concept_name) = LOWER(%s) THEN 1.0::double precision
                    ELSE 0.0
                END,
                (0.90::double precision * vocab.similarity(ce.concept_name, %s)::double precision)
            ) AS lex_score,
            ce.concept_name AS matched_text
        FROM vocab.concept_embeddings AS ce
        WHERE ce.standard_concept = 'C'
          AND ce.concept_name OPERATOR(vocab.%%) %s

        UNION ALL

        SELECT
            ce.concept_id,
            ce.concept_name,
            ce.domain_id,
            ce.vocabulary_id,
            ce.concept_class_id,
            ce.standard_concept,
            ce.concept_synonym_names,
            ce.direct_person_count,
            ce.descendant_person_count,
            ce.is_direct_cohort_concept,
            GREATEST(
                CASE
                    WHEN STRPOS(
                        ' | ' || LOWER(ce.concept_synonym_names) || ' | ',
                        ' | ' || LOWER(%s) || ' | '
                    ) > 0 THEN 0.98::double precision
                    ELSE 0.0::double precision
                END,
                (
                    0.85::double precision
                    * vocab.word_similarity(%s, ce.concept_synonym_names)::double precision
                )
            ) AS lex_score,
            ce.concept_synonym_names AS matched_text
        FROM vocab.concept_embeddings AS ce
        WHERE ce.standard_concept = 'C'
          AND %s OPERATOR(vocab.<%%) ce.concept_synonym_names
        """
        if include_atc
        else ""
    )

    return f"""
    WITH raw_hits AS (
        SELECT
            mac.concept_id,
            mac.concept_name,
            mac.domain_id,
            mac.vocabulary_id,
            mac.concept_class_id,
            c.standard_concept,
            mac.concept_synonym_names,
            mac.direct_person_count,
            mac.descendant_person_count,
            mac.is_direct_cohort_concept,
            GREATEST(
                CASE
                    WHEN LOWER(mac.concept_name) = LOWER(%s) THEN 1.0::double precision
                    ELSE 0.0
                END,
                (0.90::double precision * vocab.similarity(mac.concept_name, %s)::double precision)
            ) AS lex_score,
            mac.concept_name AS matched_text
        FROM analytics_mart.mart_active_concepts AS mac
        JOIN vocab.concept AS c
          ON c.concept_id = mac.concept_id
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        WHERE mac.concept_name OPERATOR(vocab.%%) %s
          AND mac.concept_class_id <> 'Answer'
          {domain_filter}

        UNION ALL

        SELECT
            mac.concept_id,
            mac.concept_name,
            mac.domain_id,
            mac.vocabulary_id,
            mac.concept_class_id,
            c.standard_concept,
            mac.concept_synonym_names,
            mac.direct_person_count,
            mac.descendant_person_count,
            mac.is_direct_cohort_concept,
            GREATEST(
                CASE
                    WHEN STRPOS(
                        ' | ' || LOWER(mac.concept_synonym_names) || ' | ',
                        ' | ' || LOWER(%s) || ' | '
                    ) > 0 THEN 0.98::double precision
                    ELSE 0.0::double precision
                END,
                (
                    0.85::double precision
                    * vocab.word_similarity(%s, mac.concept_synonym_names)::double precision
                )
            ) AS lex_score,
            mac.concept_synonym_names AS matched_text
        FROM analytics_mart.mart_active_concepts AS mac
        JOIN vocab.concept AS c
          ON c.concept_id = mac.concept_id
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        WHERE %s OPERATOR(vocab.<%%) mac.concept_synonym_names
          AND mac.concept_class_id <> 'Answer'
          {domain_filter}
        {atc_union}
    ),
    dedup AS (
        SELECT DISTINCT ON (concept_id)
            concept_id,
            concept_name,
            domain_id,
            vocabulary_id,
            concept_class_id,
            standard_concept,
            concept_synonym_names,
            direct_person_count,
            descendant_person_count,
            is_direct_cohort_concept,
            lex_score,
            matched_text
        FROM raw_hits
        ORDER BY concept_id, lex_score DESC, matched_text ASC
    )
    SELECT *
    FROM dedup
    ORDER BY lex_score DESC, descendant_person_count DESC, concept_id ASC
    LIMIT %s
    """


def query_tier1_lexical_trgm(
    conn: psycopg.Connection,
    phrase: str,
    *,
    domain: OMOPDomain | None = None,
    top_k: int = 30,
    trigram_threshold: float = 0.25,
    word_similarity_threshold: float = 0.55,
) -> list[CandidateRow]:
    """Query Tier 1 active standard concepts + ATC 'C' classes via GIN % and <% indexes."""
    sql = build_tier1_lexical_sql(domain)
    include_atc = domain in {None, OMOPDomain.DRUG}
    params: list[Any] = [phrase, phrase, phrase, phrase, phrase, phrase]
    if include_atc:
        params.extend([phrase, phrase, phrase, phrase, phrase, phrase])
    params.append(top_k)

    with conn.cursor() as cur:
        cur.execute(f"SET LOCAL pg_trgm.similarity_threshold = {float(trigram_threshold):.4f}")
        cur.execute(
            f"SET LOCAL pg_trgm.word_similarity_threshold = {float(word_similarity_threshold):.4f}"
        )
        cur.execute(sql, params)
        rows = cur.fetchall()
    conn.rollback()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=float(r[10]),
            matched_text=str(r[11]),
        )
        for r in rows
    ]


def build_tier2_fallback_sql(domain: OMOPDomain | None) -> str:
    """Return static Tier 2 Athena SQL scoped strictly to valid clinical 'S' or Drug ATC 'C'."""
    domain_filter = _TIER2_DOMAIN_PREDICATE_SQL[domain]
    return f"""
    WITH name_hits AS (
        SELECT
            c.concept_id,
            c.concept_name,
            c.domain_id,
            c.vocabulary_id,
            c.concept_class_id,
            c.standard_concept,
            GREATEST(
                CASE WHEN LOWER(c.concept_name) = LOWER(%s) THEN 1.0::double precision ELSE 0.0 END,
                (0.90::double precision * vocab.similarity(c.concept_name, %s)::double precision)
            ) AS lex_score,
            c.concept_name AS matched_text
        FROM vocab.concept AS c
        WHERE c.concept_name OPERATOR(vocab.%%) %s
          AND (
              c.standard_concept = 'S'
              OR (c.standard_concept = 'C' AND c.vocabulary_id = 'ATC' AND c.domain_id = 'Drug')
          )
          AND c.invalid_reason IS NULL
          AND c.concept_class_id <> 'Answer'
          {domain_filter}
        ORDER BY lex_score DESC, c.concept_id ASC
        LIMIT %s
    ),
    syn_hits AS (
        SELECT
            c.concept_id,
            c.concept_name,
            c.domain_id,
            c.vocabulary_id,
            c.concept_class_id,
            c.standard_concept,
            GREATEST(
                CASE
                    WHEN LOWER(cs.concept_synonym_name) = LOWER(%s) THEN 0.98::double precision
                    ELSE 0.0
                END,
                (
                    0.85::double precision
                    * vocab.similarity(cs.concept_synonym_name, %s)::double precision
                )
            ) AS lex_score,
            cs.concept_synonym_name AS matched_text
        FROM vocab.concept_synonym AS cs
        JOIN vocab.concept AS c
          ON c.concept_id = cs.concept_id
         AND (
             c.standard_concept = 'S'
             OR (c.standard_concept = 'C' AND c.vocabulary_id = 'ATC' AND c.domain_id = 'Drug')
         )
         AND c.invalid_reason IS NULL
         AND c.concept_class_id <> 'Answer'
         {domain_filter}
        WHERE cs.concept_synonym_name OPERATOR(vocab.%%) %s
        ORDER BY lex_score DESC, c.concept_id ASC
        LIMIT %s
    ),
    combined AS (
        SELECT * FROM name_hits
        UNION ALL
        SELECT * FROM syn_hits
    ),
    dedup AS (
        SELECT DISTINCT ON (concept_id)
            concept_id,
            concept_name,
            domain_id,
            vocabulary_id,
            concept_class_id,
            standard_concept,
            lex_score,
            matched_text
        FROM combined
        ORDER BY concept_id, lex_score DESC, matched_text ASC
    )
    SELECT *
    FROM dedup
    ORDER BY lex_score DESC, concept_id ASC
    LIMIT %s
    """


def query_tier2_athena_trgm(
    conn: psycopg.Connection,
    phrase: str,
    *,
    domain: OMOPDomain | None = None,
    top_k: int = 25,
    trigram_threshold: float = 0.35,
) -> list[CandidateRow]:
    """Query scoped active clinical Athena vocab.concept & vocab.concept_synonym via M1 GIN."""
    sql = build_tier2_fallback_sql(domain)
    params = (phrase, phrase, phrase, top_k, phrase, phrase, phrase, top_k, top_k)

    with conn.cursor() as cur:
        cur.execute(f"SET LOCAL pg_trgm.similarity_threshold = {float(trigram_threshold):.4f}")
        cur.execute(sql, params)
        rows = cur.fetchall()
    conn.rollback()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names="",
            direct_person_count=0,
            descendant_person_count=0,
            is_direct_cohort_concept=False,
            score=float(r[6]),
            matched_text=str(r[7]),
        )
        for r in rows
    ]


def fetch_standard_descendant_ids(
    conn: psycopg.Connection,
    ancestor_ids: Sequence[int],
    *,
    min_levels_limit: int | None = None,
) -> tuple[int, ...]:
    """Return deduplicated active standard ('S') descendant concept_ids via concept_ancestor."""
    clean_ids = sorted({int(cid) for cid in ancestor_ids if int(cid) > 0})
    if not clean_ids:
        return ()

    if min_levels_limit is None:
        sql = """
        SELECT DISTINCT ca.descendant_concept_id
        FROM vocab.concept_ancestor AS ca
        JOIN vocab.concept AS c
          ON c.concept_id = ca.descendant_concept_id
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        WHERE ca.ancestor_concept_id = ANY(%s)
        ORDER BY ca.descendant_concept_id ASC
        """
        params: tuple[Any, ...] = (clean_ids,)
    else:
        sql = """
        SELECT DISTINCT ca.descendant_concept_id
        FROM vocab.concept_ancestor AS ca
        JOIN vocab.concept AS c
          ON c.concept_id = ca.descendant_concept_id
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        WHERE ca.ancestor_concept_id = ANY(%s)
          AND ca.min_levels_of_separation <= %s
        ORDER BY ca.descendant_concept_id ASC
        """
        params = (clean_ids, int(min_levels_limit))

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return tuple(int(r[0]) for r in cur.fetchall())


def fetch_atc_rxnorm_ingredients(
    conn: psycopg.Connection,
    atc_concept_ids: Sequence[int],
    *,
    active_only: bool = True,
) -> list[CandidateRow]:
    """Expand ATC 'C' concept(s) via vocab.concept_ancestor into standard 'S' RxNorm Ingredients."""
    clean_ids = sorted({int(cid) for cid in atc_concept_ids if int(cid) > 0})
    if not clean_ids:
        return []

    if active_only:
        sql = """
        SELECT DISTINCT
            c.concept_id,
            c.concept_name,
            c.domain_id,
            c.vocabulary_id,
            c.concept_class_id,
            c.standard_concept,
            mac.concept_synonym_names,
            mac.direct_person_count,
            mac.descendant_person_count,
            mac.is_direct_cohort_concept
        FROM vocab.concept_ancestor AS ca
        JOIN vocab.concept AS c
          ON c.concept_id = ca.descendant_concept_id
         AND c.vocabulary_id = 'RxNorm'
         AND c.concept_class_id = 'Ingredient'
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        JOIN analytics_mart.mart_active_concepts AS mac
          ON mac.concept_id = c.concept_id
        WHERE ca.ancestor_concept_id = ANY(%s)
        ORDER BY mac.descendant_person_count DESC, c.concept_id ASC
        """
    else:
        sql = """
        SELECT DISTINCT
            c.concept_id,
            c.concept_name,
            c.domain_id,
            c.vocabulary_id,
            c.concept_class_id,
            c.standard_concept,
            COALESCE(mac.concept_synonym_names, '') AS concept_synonym_names,
            COALESCE(mac.direct_person_count, 0)::bigint AS direct_person_count,
            COALESCE(mac.descendant_person_count, 0)::bigint AS descendant_person_count,
            COALESCE(mac.is_direct_cohort_concept, FALSE) AS is_direct_cohort_concept
        FROM vocab.concept_ancestor AS ca
        JOIN vocab.concept AS c
          ON c.concept_id = ca.descendant_concept_id
         AND c.vocabulary_id = 'RxNorm'
         AND c.concept_class_id = 'Ingredient'
         AND c.standard_concept = 'S'
         AND c.invalid_reason IS NULL
        LEFT JOIN analytics_mart.mart_active_concepts AS mac
          ON mac.concept_id = c.concept_id
        WHERE ca.ancestor_concept_id = ANY(%s)
        ORDER BY descendant_person_count DESC, c.concept_id ASC
        """

    with conn.cursor() as cur:
        cur.execute(sql, (clean_ids,))
        rows = cur.fetchall()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=1.0,
            matched_text=str(r[1]),
        )
        for r in rows
    ]


def fetch_atc_concepts_by_codes(
    conn: psycopg.Connection,
    atc_codes: Sequence[str],
) -> list[CandidateRow]:
    """Resolve exact active ATC Drug class rows by ATC code (e.g., B01AA/B01AB/B01AE/B01AF)."""
    clean_codes = sorted({str(code).strip().upper() for code in atc_codes if str(code).strip()})
    if not clean_codes:
        return []

    sql = """
    SELECT
        c.concept_id,
        c.concept_name,
        c.domain_id,
        c.vocabulary_id,
        c.concept_class_id,
        c.standard_concept,
        COALESCE(ce.concept_synonym_names, '') AS concept_synonym_names,
        0::bigint AS direct_person_count,
        COALESCE(ce.descendant_person_count, 0)::bigint AS descendant_person_count,
        FALSE AS is_direct_cohort_concept
    FROM vocab.concept AS c
    LEFT JOIN vocab.concept_embeddings AS ce
      ON ce.concept_id = c.concept_id
    WHERE c.vocabulary_id = 'ATC'
      AND c.concept_code = ANY(%s)
      AND c.standard_concept = 'C'
      AND c.invalid_reason IS NULL
    ORDER BY descendant_person_count DESC, c.concept_id ASC
    """
    with conn.cursor() as cur:
        cur.execute(sql, (clean_codes,))
        rows = cur.fetchall()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=1.0,
            matched_text=str(r[1]),
        )
        for r in rows
    ]


def fetch_exclusion_candidates(
    conn: psycopg.Connection,
    ancestor_concept_id: int,
    name_patterns: Sequence[str],
) -> list[CandidateRow]:
    """Find verified standard ('S') descendant exclusion concepts under an ancestor."""
    patterns = [str(p) for p in name_patterns if str(p).strip()]
    if ancestor_concept_id <= 0 or not patterns:
        return []

    sql = """
    SELECT DISTINCT
        c.concept_id,
        c.concept_name,
        c.domain_id,
        c.vocabulary_id,
        c.concept_class_id,
        c.standard_concept,
        COALESCE(mac.concept_synonym_names, '') AS concept_synonym_names,
        COALESCE(mac.direct_person_count, 0)::bigint AS direct_person_count,
        COALESCE(mac.descendant_person_count, 0)::bigint AS descendant_person_count,
        COALESCE(mac.is_direct_cohort_concept, FALSE) AS is_direct_cohort_concept,
        ca.min_levels_of_separation
    FROM vocab.concept_ancestor AS ca
    JOIN vocab.concept AS c
      ON c.concept_id = ca.descendant_concept_id
     AND c.standard_concept = 'S'
     AND c.invalid_reason IS NULL
    LEFT JOIN analytics_mart.mart_active_concepts AS mac
      ON mac.concept_id = c.concept_id
    WHERE ca.ancestor_concept_id = %s
      AND ca.descendant_concept_id <> %s
      AND c.concept_name ILIKE ANY(%s)
    ORDER BY ca.min_levels_of_separation ASC, descendant_person_count DESC, c.concept_id ASC
    """
    with conn.cursor() as cur:
        cur.execute(sql, (int(ancestor_concept_id), int(ancestor_concept_id), patterns))
        rows = cur.fetchall()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=1.0,
            matched_text=str(r[1]),
        )
        for r in rows
    ]


def fetch_exact_distinct_person_count(
    conn: psycopg.Connection,
    domain: OMOPDomain,
    included_concept_ids: Sequence[int],
    *,
    excluded_concept_ids: Sequence[int] = (),
    use_drug_ancestor_join: bool = False,
) -> int:
    """Compute exact deduplicated COUNT(DISTINCT person_id) via analytics_mart."""
    inc_ids = sorted({int(cid) for cid in included_concept_ids if int(cid) > 0})
    exc_ids = sorted({int(cid) for cid in excluded_concept_ids if int(cid) > 0})
    if not inc_ids:
        return 0

    if domain == OMOPDomain.DRUG and use_drug_ancestor_join:
        # Joins vocab.concept_ancestor.descendant_concept_id = mart_drug_exposures.drug_concept_id
        # so multi-ingredient combination drugs are always counted accurately.
        if exc_ids:
            sql = """
            SELECT COUNT(DISTINCT mde.person_id)::bigint
            FROM analytics_mart.mart_drug_exposures AS mde
            JOIN vocab.concept_ancestor AS ca
              ON ca.descendant_concept_id = mde.drug_concept_id
            WHERE ca.ancestor_concept_id = ANY(%s)
              AND NOT (mde.drug_concept_id = ANY(%s))
            """
            params: tuple[Any, ...] = (inc_ids, exc_ids)
        else:
            sql = """
            SELECT COUNT(DISTINCT mde.person_id)::bigint
            FROM analytics_mart.mart_drug_exposures AS mde
            JOIN vocab.concept_ancestor AS ca
              ON ca.descendant_concept_id = mde.drug_concept_id
            WHERE ca.ancestor_concept_id = ANY(%s)
            """
            params = (inc_ids,)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return int(cur.fetchone()[0])

    if domain not in _DOMAIN_MART_CONCEPT_COLUMN:
        return 0

    table_fqn, col_name = _DOMAIN_MART_CONCEPT_COLUMN[domain]
    if exc_ids:
        sql = f"""
        SELECT COUNT(DISTINCT person_id)::bigint
        FROM {table_fqn}
        WHERE {col_name} = ANY(%s)
          AND NOT ({col_name} = ANY(%s))
        """
        params = (inc_ids, exc_ids)
    else:
        sql = f"""
        SELECT COUNT(DISTINCT person_id)::bigint
        FROM {table_fqn}
        WHERE {col_name} = ANY(%s)
        """
        params = (inc_ids,)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return int(cur.fetchone()[0])


def fetch_measurement_unit_stats(
    conn: psycopg.Connection,
    measurement_concept_ids: Sequence[int],
) -> tuple[MeasurementUnitStat, ...]:
    """Return unit_concept_id row counts across numeric analytics_mart.mart_measurements rows."""
    clean_ids = sorted({int(cid) for cid in measurement_concept_ids if int(cid) > 0})
    if not clean_ids:
        return ()

    sql = """
    SELECT unit_concept_id, COUNT(*)::bigint AS row_count
    FROM analytics_mart.mart_measurements
    WHERE measurement_concept_id = ANY(%s)
      AND value_as_number IS NOT NULL
    GROUP BY unit_concept_id
    ORDER BY row_count DESC, unit_concept_id ASC NULLS LAST
    """
    with conn.cursor() as cur:
        cur.execute(sql, (clean_ids,))
        return tuple(
            MeasurementUnitStat(
                unit_concept_id=(int(r[0]) if r[0] is not None else None),
                row_count=int(r[1]),
            )
            for r in cur.fetchall()
        )


def fetch_active_concepts_by_exact_names(
    conn: psycopg.Connection,
    concept_names: Sequence[str],
    *,
    domain: OMOPDomain | None = None,
) -> list[CandidateRow]:
    """Fetch verified active standard concepts matching exact lowercase concept_name values."""
    lowered = sorted({name.strip().lower() for name in concept_names if name.strip()})
    if not lowered:
        return []

    domain_filter = _TIER1_LEXICAL_DOMAIN_PREDICATE_SQL[domain]
    sql = f"""
    SELECT
        mac.concept_id,
        mac.concept_name,
        mac.domain_id,
        mac.vocabulary_id,
        mac.concept_class_id,
        c.standard_concept,
        mac.concept_synonym_names,
        mac.direct_person_count,
        mac.descendant_person_count,
        mac.is_direct_cohort_concept
    FROM analytics_mart.mart_active_concepts AS mac
    JOIN vocab.concept AS c
      ON c.concept_id = mac.concept_id
     AND c.standard_concept = 'S'
     AND c.invalid_reason IS NULL
    WHERE LOWER(mac.concept_name) = ANY(%s)
      AND mac.concept_class_id <> 'Answer'
      {domain_filter}
    ORDER BY mac.descendant_person_count DESC, mac.concept_id ASC
    """
    with conn.cursor() as cur:
        cur.execute(sql, (lowered,))
        rows = cur.fetchall()

    return [
        CandidateRow(
            concept_id=int(r[0]),
            concept_name=str(r[1]),
            domain_id=str(r[2]),
            vocabulary_id=str(r[3]),
            concept_class_id=str(r[4]),
            standard_concept=str(r[5]),
            concept_synonym_names=str(r[6]),
            direct_person_count=int(r[7]),
            descendant_person_count=int(r[8]),
            is_direct_cohort_concept=bool(r[9]),
            score=1.0,
            matched_text=str(r[1]),
        )
        for r in rows
    ]


def fetch_active_concept_stats_by_ids(
    conn: psycopg.Connection,
    concept_ids: Sequence[int],
) -> dict[int, tuple[int, int]]:
    """Lookup (direct_person_count, descendant_person_count) in mart_active_concepts."""
    clean_ids = sorted({int(cid) for cid in concept_ids if int(cid) > 0})
    if not clean_ids:
        return {}
    sql = """
    SELECT concept_id, direct_person_count, descendant_person_count
    FROM analytics_mart.mart_active_concepts
    WHERE concept_id = ANY(%s)
    """
    with conn.cursor() as cur:
        cur.execute(sql, (clean_ids,))
        return {int(r[0]): (int(r[1]), int(r[2])) for r in cur.fetchall()}


class PostgresTerminologyRepository:
    """Live PG18 read-only repository caching Keychain conninfo and reusing one RO session."""

    def __init__(self, config: TerminologyConfig | None = None) -> None:
        self._config = config or TerminologyConfig()
        self._ro_conninfo: str | None = None
        self._conn: psycopg.Connection | None = None
        self._cohort_size: int | None = None
        self._embeddings_fingerprint: str | None = None

    def _get_conn(self) -> psycopg.Connection:
        if self._conn is not None and not self._conn.closed:
            return self._conn

        if self._ro_conninfo is None:
            if self._config.db.ro_role != PostgresReadOnlyRole.CLINICALPRISM_RO.value:
                raise ValueError(
                    "Terminology queries must execute under clinicalprism_ro, "
                    f"got {self._config.db.ro_role!r}."
                )
            password = require_role_password(self._config.db.ro_role)
            self._ro_conninfo = self._config.db.conninfo(
                user=self._config.db.ro_role,
                password=password,
                dbname=self._config.db.dbname,
            )

        conn = psycopg.connect(self._ro_conninfo)
        with conn.cursor() as cur:
            cur.execute("SELECT CURRENT_USER, current_setting('default_transaction_read_only')")
            current_user, ro_setting = cur.fetchone()
            if str(current_user) != PostgresReadOnlyRole.CLINICALPRISM_RO.value:
                conn.close()
                raise RuntimeError(
                    f"Expected role clinicalprism_ro, connected as {current_user!r}."
                )
            if str(ro_setting).lower() != "on":
                conn.close()
                raise RuntimeError(
                    f"Expected default_transaction_read_only=on, got {ro_setting!r}."
                )
        self._conn = conn
        return conn

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None

    def __enter__(self) -> PostgresTerminologyRepository:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def fetch_cohort_size(self) -> int:
        if self._cohort_size is None:
            conn = self._get_conn()
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*)::bigint FROM analytics_mart.mart_patient_summary")
                self._cohort_size = int(cur.fetchone()[0])
            conn.rollback()
        return self._cohort_size

    def fetch_embeddings_fingerprint(self) -> str:
        if self._embeddings_fingerprint is None:
            conn = self._get_conn()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)::bigint, COALESCE(MAX(built_at)::text, '')
                    FROM vocab.concept_embeddings
                    """
                )
                cnt, max_built_at = cur.fetchone()
                self._embeddings_fingerprint = f"{int(cnt)}:{max_built_at}"
            conn.rollback()
        return self._embeddings_fingerprint

    def query_tier1_lexical(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        trigram_threshold: float = 0.25,
        word_similarity_threshold: float = 0.55,
    ) -> list[CandidateRow]:
        return query_tier1_lexical_trgm(
            self._get_conn(),
            phrase,
            domain=domain,
            top_k=top_k,
            trigram_threshold=trigram_threshold,
            word_similarity_threshold=word_similarity_threshold,
        )

    def query_tier1_semantic(
        self,
        query_vector: Sequence[float],
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        overfetch: int = 45,
        ef_search: int = 64,
    ) -> list[CandidateRow]:
        return query_tier1_semantic_hnsw(
            self._get_conn(),
            query_vector,
            domain=domain,
            top_k=top_k,
            overfetch=overfetch,
            ef_search=ef_search,
            expected_dim=self._config.embedding_dim,
        )

    def query_tier2_athena(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 25,
        trigram_threshold: float = 0.35,
    ) -> list[CandidateRow]:
        return query_tier2_athena_trgm(
            self._get_conn(),
            phrase,
            domain=domain,
            top_k=top_k,
            trigram_threshold=trigram_threshold,
        )

    def fetch_standard_descendant_ids(
        self,
        ancestor_ids: Sequence[int],
        *,
        min_levels_limit: int | None = None,
    ) -> tuple[int, ...]:
        return fetch_standard_descendant_ids(
            self._get_conn(),
            ancestor_ids,
            min_levels_limit=min_levels_limit,
        )

    def fetch_atc_rxnorm_ingredients(
        self,
        atc_concept_ids: Sequence[int],
        *,
        active_only: bool = True,
    ) -> list[CandidateRow]:
        return fetch_atc_rxnorm_ingredients(
            self._get_conn(),
            atc_concept_ids,
            active_only=active_only,
        )

    def fetch_atc_concepts_by_codes(
        self,
        atc_codes: Sequence[str],
    ) -> list[CandidateRow]:
        return fetch_atc_concepts_by_codes(self._get_conn(), atc_codes)

    def fetch_exclusion_candidates(
        self,
        ancestor_concept_id: int,
        name_patterns: Sequence[str],
    ) -> list[CandidateRow]:
        return fetch_exclusion_candidates(
            self._get_conn(),
            ancestor_concept_id,
            name_patterns,
        )

    def fetch_exact_distinct_person_count(
        self,
        domain: OMOPDomain,
        included_concept_ids: Sequence[int],
        *,
        excluded_concept_ids: Sequence[int] = (),
        use_drug_ancestor_join: bool = False,
    ) -> int:
        return fetch_exact_distinct_person_count(
            self._get_conn(),
            domain,
            included_concept_ids,
            excluded_concept_ids=excluded_concept_ids,
            use_drug_ancestor_join=use_drug_ancestor_join,
        )

    def fetch_measurement_unit_stats(
        self,
        measurement_concept_ids: Sequence[int],
    ) -> tuple[MeasurementUnitStat, ...]:
        return fetch_measurement_unit_stats(self._get_conn(), measurement_concept_ids)

    def fetch_active_concepts_by_exact_names(
        self,
        concept_names: Sequence[str],
        *,
        domain: OMOPDomain | None = None,
    ) -> list[CandidateRow]:
        return fetch_active_concepts_by_exact_names(
            self._get_conn(),
            concept_names,
            domain=domain,
        )

    def fetch_active_concept_stats_by_ids(
        self,
        concept_ids: Sequence[int],
    ) -> dict[int, tuple[int, int]]:
        return fetch_active_concept_stats_by_ids(self._get_conn(), concept_ids)


def _collect_plan_nodes(
    plan: dict[str, Any],
    node_types: list[str],
    index_names: list[str],
    seq_scan_relations: list[str],
) -> None:
    node_type = str(plan.get("Node Type", ""))
    if node_type:
        node_types.append(node_type)
    if "Index Name" in plan and plan["Index Name"]:
        index_names.append(str(plan["Index Name"]))
    if node_type == "Seq Scan":
        rel = str(plan.get("Relation Name", "unknown"))
        seq_scan_relations.append(rel)
    for child in plan.get("Plans", []):
        _collect_plan_nodes(child, node_types, index_names, seq_scan_relations)


def _execute_explain_check(
    conn: psycopg.Connection,
    *,
    check_name: str,
    query_sample: str,
    setup_sqls: Sequence[str],
    sql: str,
    params: Sequence[Any],
    expected_indexes: tuple[str, ...],
    timeout_budget_ms: float = 5000.0,
) -> M3ExplainCheckResult:
    with conn.cursor() as cur:
        for stmt in setup_sqls:
            cur.execute(stmt)
        cur.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}", params)
        raw_plan = cur.fetchone()[0]
    conn.rollback()

    payload = raw_plan[0] if isinstance(raw_plan, list) else json.loads(raw_plan)[0]
    plan = payload["Plan"]
    node_types: list[str] = []
    index_names: list[str] = []
    seq_scan_relations: list[str] = []
    _collect_plan_nodes(plan, node_types, index_names, seq_scan_relations)

    exec_ms = float(payload.get("Execution Time", 0.0))
    plan_ms = float(payload.get("Planning Time", 0.0))
    actual_rows = int(plan.get("Actual Rows", 0))

    has_index_scan = any("Index" in nt for nt in node_types)
    has_forbidden_seq_scan = bool(seq_scan_relations)
    matched_expected = set(expected_indexes).issubset(set(index_names))

    return M3ExplainCheckResult(
        check_name=check_name,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO.value,
        query_sample=query_sample,
        execution_time_ms=round(exec_ms, 3),
        planning_time_ms=round(plan_ms, 3),
        actual_rows=actual_rows,
        node_types=tuple(node_types),
        index_names=tuple(index_names),
        seq_scan_relations=tuple(seq_scan_relations),
        expected_indexes=expected_indexes,
        has_index_scan=has_index_scan,
        has_forbidden_seq_scan=has_forbidden_seq_scan,
        matched_expected_indexes=matched_expected,
        within_timeout_budget=exec_ms < timeout_budget_ms,
    )


def run_m3_explain_checks(
    config: TerminologyConfig | None = None,
    *,
    embedder: EmbeddingBackend | None = None,
    output_path: Path | None = None,
    local_files_only: bool = True,
) -> tuple[M3ExplainCheckResult, ...]:
    """Run live EXPLAIN (ANALYZE, FORMAT JSON) on ACTUAL production SQL builders (zero hints)."""
    cfg = config or TerminologyConfig()
    backend: EmbeddingBackend = embedder or SapBERTEmbedder(
        model_id=cfg.model_id,
        model_revision=cfg.model_revision,
        max_token_length=cfg.max_token_length,
        batch_size=cfg.batch_size,
        local_files_only=local_files_only,
    )

    hnsw_probes: tuple[tuple[str, str, OMOPDomain | None, str], ...] = (
        (
            "hnsw_condition_partial",
            "type 2 diabetes mellitus",
            OMOPDomain.CONDITION,
            "idx_concept_embeddings_hnsw_condition",
        ),
        (
            "hnsw_drug_partial",
            "HMG CoA reductase inhibitors",
            OMOPDomain.DRUG,
            "idx_concept_embeddings_hnsw_drug",
        ),
        (
            "hnsw_measurement_partial",
            "hemoglobin A1c",
            OMOPDomain.MEASUREMENT,
            "idx_concept_embeddings_hnsw_measurement",
        ),
        (
            "hnsw_procedure_partial",
            "colonoscopy",
            OMOPDomain.PROCEDURE,
            "idx_concept_embeddings_hnsw_procedure",
        ),
        (
            "hnsw_observation_partial",
            "tobacco smoking status",
            OMOPDomain.OBSERVATION,
            "idx_concept_embeddings_hnsw_observation",
        ),
        (
            "hnsw_all_clinical",
            "essential hypertension",
            None,
            "idx_concept_embeddings_hnsw_all",
        ),
    )

    probe_vectors = backend.embed_texts([probe[1] for probe in hnsw_probes])
    results: list[M3ExplainCheckResult] = []

    with connect_readonly(cfg) as conn:
        for (check_name, query_text, domain, expected_idx), vec in zip(
            hnsw_probes, probe_vectors, strict=True
        ):
            vec_literal = format_pgvector_literal(vec, expected_dim=cfg.embedding_dim)
            sql = build_hnsw_semantic_sql(domain)
            results.append(
                _execute_explain_check(
                    conn,
                    check_name=check_name,
                    query_sample=query_text,
                    setup_sqls=(
                        "SET LOCAL hnsw.iterative_scan = relaxed_order",
                        f"SET LOCAL hnsw.ef_search = {int(cfg.rrf.hnsw_ef_search)}",
                    ),
                    sql=sql,
                    params=(
                        vec_literal,
                        vec_literal,
                        cfg.rrf.hnsw_overfetch,
                        cfg.rrf.top_k_semantic,
                    ),
                    expected_indexes=(expected_idx,),
                )
            )

        # Production SQL proof: Tier 1 Condition lexical (mart_active_concepts name + synonym <%)
        cond_lex_query = "heart attack"
        results.append(
            _execute_explain_check(
                conn,
                check_name="tier1_lexical_condition_production",
                query_sample=cond_lex_query,
                setup_sqls=(
                    f"SET LOCAL pg_trgm.similarity_threshold = "
                    f"{cfg.rrf.trigram_threshold_tier1:.4f}",
                    f"SET LOCAL pg_trgm.word_similarity_threshold = "
                    f"{cfg.rrf.word_similarity_threshold_tier1:.4f}",
                ),
                sql=build_tier1_lexical_sql(OMOPDomain.CONDITION),
                params=(
                    cond_lex_query,
                    cond_lex_query,
                    cond_lex_query,
                    cond_lex_query,
                    cond_lex_query,
                    cond_lex_query,
                    cfg.rrf.top_k_lexical,
                ),
                expected_indexes=(
                    "idx_mart_active_concepts_name_trgm",
                    "idx_mart_active_concepts_synonym_trgm",
                ),
            )
        )

        # Production SQL proof: Tier 1 Drug lexical (mart_active_concepts + ATC 'C' name & synonym)
        drug_lex_query = "HMG CoA reductase inhibitors"
        results.append(
            _execute_explain_check(
                conn,
                check_name="tier1_lexical_drug_production",
                query_sample=drug_lex_query,
                setup_sqls=(
                    f"SET LOCAL pg_trgm.similarity_threshold = "
                    f"{cfg.rrf.trigram_threshold_tier1:.4f}",
                    f"SET LOCAL pg_trgm.word_similarity_threshold = "
                    f"{cfg.rrf.word_similarity_threshold_tier1:.4f}",
                ),
                sql=build_tier1_lexical_sql(OMOPDomain.DRUG),
                params=(
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    drug_lex_query,
                    cfg.rrf.top_k_lexical,
                ),
                expected_indexes=(
                    "idx_mart_active_concepts_name_trgm",
                    "idx_mart_active_concepts_synonym_trgm",
                    "idx_concept_embeddings_atc_name_trgm",
                    "idx_concept_embeddings_atc_synonym_trgm",
                ),
            )
        )

        # Production SQL proof: Tier 2 Athena ZERO_COHORT (vocab.concept + vocab.concept_synonym)
        t2_zero_query = "Ebola virus disease"
        results.append(
            _execute_explain_check(
                conn,
                check_name="tier2_athena_zero_cohort_production",
                query_sample=t2_zero_query,
                setup_sqls=(
                    f"SET LOCAL pg_trgm.similarity_threshold = "
                    f"{cfg.rrf.trigram_threshold_tier2:.4f}",
                ),
                sql=build_tier2_fallback_sql(None),
                params=(
                    t2_zero_query,
                    t2_zero_query,
                    t2_zero_query,
                    25,
                    t2_zero_query,
                    t2_zero_query,
                    t2_zero_query,
                    25,
                    25,
                ),
                expected_indexes=("idx_concept_name_trgm", "idx_concept_synonym_name_trgm"),
            )
        )

        # Production SQL proof: Tier 2 Athena ABSTAIN (out-of-scope query must not Seq Scan)
        t2_abstain_query = "best pizza in Boston"
        results.append(
            _execute_explain_check(
                conn,
                check_name="tier2_athena_abstain_production",
                query_sample=t2_abstain_query,
                setup_sqls=(
                    f"SET LOCAL pg_trgm.similarity_threshold = "
                    f"{cfg.rrf.trigram_threshold_tier2:.4f}",
                ),
                sql=build_tier2_fallback_sql(None),
                params=(
                    t2_abstain_query,
                    t2_abstain_query,
                    t2_abstain_query,
                    25,
                    t2_abstain_query,
                    t2_abstain_query,
                    t2_abstain_query,
                    25,
                    25,
                ),
                expected_indexes=("idx_concept_name_trgm", "idx_concept_synonym_name_trgm"),
            )
        )

    all_passed = all(
        r.has_index_scan
        and not r.has_forbidden_seq_scan
        and r.matched_expected_indexes
        and r.within_timeout_budget
        for r in results
    )

    if output_path is not None:
        artifact = {
            "generated_at": datetime.now(UTC).isoformat(),
            "executed_role": PostgresReadOnlyRole.CLINICALPRISM_RO.value,
            "planner_hints_used": False,
            "production_sql_verified": True,
            "model_id": backend.model_id,
            "model_revision": backend.model_revision,
            "pooling_method": backend.pooling_method,
            "embedding_dim": backend.dimension,
            "all_checks_passed": all_passed,
            "checks": [asdict(r) for r in results],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    return tuple(results)
