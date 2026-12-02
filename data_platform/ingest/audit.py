"""M1 baseline unmapped-code audit, Checkpoint #5 dictionary baseline & EXPLAIN checks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from data_platform.ingest.config import DatabaseConfig, require_role_password


@dataclass(frozen=True, slots=True)
class DomainAuditSpec:
    """Per-domain Synthea-to-OMOP vocabulary routing specification."""

    domain_table: str
    vocab_sql_expr: str
    target_vocabularies: tuple[str, ...]


DOMAIN_AUDIT_SPECS: tuple[DomainAuditSpec, ...] = (
    DomainAuditSpec(
        domain_table="conditions",
        vocab_sql_expr=(
            'CASE raw."SYSTEM" '
            "WHEN 'SNOMED-CT' THEN 'SNOMED' "
            "WHEN 'ICD10' THEN 'ICD10CM' "
            "ELSE COALESCE(raw.\"SYSTEM\", 'UNKNOWN') END"
        ),
        target_vocabularies=("SNOMED", "ICD10CM"),
    ),
    DomainAuditSpec(
        domain_table="medications",
        vocab_sql_expr="'RxNorm'",
        target_vocabularies=("RxNorm",),
    ),
    DomainAuditSpec(
        domain_table="observations",
        vocab_sql_expr="'LOINC'",
        target_vocabularies=("LOINC",),
    ),
    DomainAuditSpec(
        domain_table="procedures",
        vocab_sql_expr=(
            'CASE raw."SYSTEM" '
            "WHEN 'SNOMED-CT' THEN 'SNOMED' "
            "WHEN 'CDT' THEN 'CDT' "
            "ELSE COALESCE(raw.\"SYSTEM\", 'UNKNOWN') END"
        ),
        target_vocabularies=("SNOMED", "CDT"),
    ),
    DomainAuditSpec(
        domain_table="immunizations",
        vocab_sql_expr="'CVX'",
        target_vocabularies=("CVX",),
    ),
    DomainAuditSpec(
        domain_table="allergies",
        vocab_sql_expr=(
            "CASE "
            "WHEN raw.\"SYSTEM\" IS NULL OR raw.\"SYSTEM\" = 'Unknown' THEN 'SNOMED|RxNorm' "
            "WHEN raw.\"SYSTEM\" = 'SNOMED-CT' THEN 'SNOMED' "
            "WHEN raw.\"SYSTEM\" = 'RxNorm' THEN 'RxNorm' "
            'ELSE raw."SYSTEM" END'
        ),
        target_vocabularies=("SNOMED", "RxNorm"),
    ),
    DomainAuditSpec(
        domain_table="devices",
        vocab_sql_expr="'SNOMED'",
        target_vocabularies=("SNOMED",),
    ),
    DomainAuditSpec(
        domain_table="careplans",
        vocab_sql_expr="'SNOMED'",
        target_vocabularies=("SNOMED",),
    ),
)

DOMAIN_SPEC_BY_TABLE: dict[str, DomainAuditSpec] = {
    spec.domain_table: spec for spec in DOMAIN_AUDIT_SPECS
}

EXPECTED_LAYER2_COMPOSITE_INDEXES: tuple[tuple[str, str, str], ...] = (
    (
        "measurement",
        "idx_measurement_concept_date_person",
        "(measurement_concept_id, measurement_date, person_id)",
    ),
    (
        "condition_occurrence",
        "idx_condition_concept_date_person",
        "(condition_concept_id, condition_start_date, person_id)",
    ),
    (
        "drug_exposure",
        "idx_drug_concept_date_person",
        "(drug_concept_id, drug_exposure_start_date, person_id)",
    ),
    (
        "observation",
        "idx_observation_concept_date_person",
        "(observation_concept_id, observation_date, person_id)",
    ),
    (
        "procedure_occurrence",
        "idx_procedure_concept_date_person",
        "(procedure_concept_id, procedure_date, person_id)",
    ),
    (
        "visit_occurrence",
        "idx_visit_concept_date_person",
        "(visit_concept_id, visit_start_date, person_id)",
    ),
)

EXPECTED_VOCAB_EXPLAIN_INDEXES: dict[str, str] = {
    "vocab_concept_pg_trgm_gin": "idx_concept_name_trgm",
    "vocab_concept_synonym_pg_trgm_gin": "idx_concept_synonym_name_trgm",
    "vocab_concept_ancestor_btree": "idx_concept_ancestor_anc_sep_desc",
}

ALLOWED_INDEX_NODE_TYPES: frozenset[str] = frozenset(
    {
        "Index Scan",
        "Index Only Scan",
        "Bitmap Index Scan",
        "Bitmap Heap Scan",
    }
)


@dataclass(frozen=True, slots=True)
class DomainUnmappedBaseline:
    """Vocabulary-aware, fanout-safe baseline unmapped rate for one Synthea domain."""

    domain_table: str
    target_vocabularies: tuple[str, ...]
    total_rows: int
    in_scope_rows: int
    out_of_scope_vocab_rows: int
    in_scope_unmapped_rows: int
    in_scope_unmapped_rate: float
    distinct_codes: int
    distinct_in_scope_unmapped_codes: int
    distinct_out_of_scope_codes: int
    distinct_mapped_standard_concepts: int
    out_of_scope_vocabularies: tuple[dict[str, Any], ...]
    top_in_scope_unmapped_codes: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class ActiveDictionaryBaseline:
    """DOC-01 Checkpoint #5 baseline for M2 `mart_active_concepts` dictionary reduction."""

    cohort_active_standard_concepts: int
    total_vocab_concepts: int
    total_active_standard_vocab_concepts: int
    search_space_reduction_vs_all_vocab_pct: float
    search_space_reduction_vs_standard_vocab_pct: float


@dataclass(frozen=True, slots=True)
class ExplainScanCheck:
    """Live EXPLAIN (ANALYZE, FORMAT JSON) check result on a populated `vocab` table."""

    check_name: str
    executed_as_role: str
    node_types: tuple[str, ...]
    index_names: tuple[str, ...]
    expected_index_name: str
    matched_expected_index: bool
    has_seq_scan: bool
    has_index_scan: bool
    execution_time_ms: float
    ancestor_concept_id: int | None = None
    descendant_count: int | None = None


def compute_active_dictionary_baseline(
    cohort_active_standard_concepts: int,
    total_vocab_concepts: int,
    total_active_standard_vocab_concepts: int,
) -> ActiveDictionaryBaseline:
    """Compute DOC-01 Checkpoint #5 active dictionary search-space reduction metrics."""
    if total_vocab_concepts <= 0 or total_active_standard_vocab_concepts <= 0:
        raise ValueError("Vocabulary concept counts must be strictly positive.")
    reduction_all = (1.0 - (cohort_active_standard_concepts / total_vocab_concepts)) * 100.0
    reduction_std = (
        1.0 - (cohort_active_standard_concepts / total_active_standard_vocab_concepts)
    ) * 100.0
    return ActiveDictionaryBaseline(
        cohort_active_standard_concepts=cohort_active_standard_concepts,
        total_vocab_concepts=total_vocab_concepts,
        total_active_standard_vocab_concepts=total_active_standard_vocab_concepts,
        search_space_reduction_vs_all_vocab_pct=round(reduction_all, 4),
        search_space_reduction_vs_standard_vocab_pct=round(reduction_std, 4),
    )


def _domain_code_targets_cte(spec: DomainAuditSpec) -> str:
    """Build fanout-safe CTE aggregating raw rows BEFORE joining vocab and `'Maps to'`."""
    return f"""
        WITH raw_agg AS (
            SELECT
                ({spec.vocab_sql_expr})::text AS source_vocab,
                raw."CODE"::text AS source_code,
                COALESCE(MAX(raw."DESCRIPTION"), '') AS sample_description,
                COUNT(*)::bigint AS row_count
            FROM synthea_raw."{spec.domain_table}" AS raw
            GROUP BY 1, 2
        ),
        loaded_vocabs AS (
            SELECT DISTINCT vocabulary_id
            FROM vocab.concept
        ),
        code_targets AS (
            SELECT
                r.source_vocab,
                r.source_code,
                r.sample_description,
                r.row_count,
                EXISTS (
                    SELECT 1
                    FROM loaded_vocabs AS lv
                    WHERE lv.vocabulary_id = ANY(string_to_array(r.source_vocab, '|'))
                ) AS is_in_scope,
                COALESCE(
                    ARRAY_AGG(DISTINCT tgt.target_concept_id)
                        FILTER (WHERE tgt.target_concept_id > 0),
                    ARRAY[]::integer[]
                ) AS mapped_concept_ids
            FROM raw_agg AS r
            LEFT JOIN LATERAL (
                SELECT
                    CASE
                        WHEN c_std.concept_id IS NOT NULL THEN c_std.concept_id
                        WHEN c_src.standard_concept = 'S'
                             AND c_src.invalid_reason IS NULL
                            THEN c_src.concept_id
                        ELSE NULL
                    END AS target_concept_id
                FROM vocab.concept AS c_src
                LEFT JOIN vocab.concept_relationship AS cr
                    ON cr.concept_id_1 = c_src.concept_id
                   AND cr.relationship_id = 'Maps to'
                   AND cr.invalid_reason IS NULL
                LEFT JOIN vocab.concept AS c_std
                    ON c_std.concept_id = cr.concept_id_2
                   AND c_std.standard_concept = 'S'
                   AND c_std.invalid_reason IS NULL
                WHERE c_src.vocabulary_id = ANY(string_to_array(r.source_vocab, '|'))
                  AND c_src.concept_code = r.source_code
            ) AS tgt ON TRUE
            GROUP BY r.source_vocab, r.source_code, r.sample_description, r.row_count
        )
    """


def build_domain_unmapped_audit_sql(spec: DomainAuditSpec) -> str:
    """Build fanout-safe, vocabulary-aware SQL quantifying in-scope vs out-of-scope counts."""
    return (
        _domain_code_targets_cte(spec)
        + """
        SELECT
            COALESCE(SUM(row_count), 0)::bigint AS total_rows,
            COALESCE(SUM(row_count) FILTER (WHERE is_in_scope), 0)::bigint AS in_scope_rows,
            COALESCE(SUM(row_count) FILTER (WHERE NOT is_in_scope), 0)::bigint
                AS out_of_scope_vocab_rows,
            COALESCE(
                SUM(row_count) FILTER (
                    WHERE is_in_scope AND cardinality(mapped_concept_ids) = 0
                ),
                0
            )::bigint AS in_scope_unmapped_rows,
            COUNT(*)::bigint AS distinct_codes,
            COUNT(*) FILTER (
                WHERE is_in_scope AND cardinality(mapped_concept_ids) = 0
            )::bigint AS distinct_in_scope_unmapped_codes,
            COUNT(*) FILTER (WHERE NOT is_in_scope)::bigint AS distinct_out_of_scope_codes,
            (
                SELECT COUNT(DISTINCT cid)::bigint
                FROM code_targets AS ct
                CROSS JOIN LATERAL UNNEST(ct.mapped_concept_ids) AS cid
            ) AS distinct_mapped_standard_concepts
        FROM code_targets
        """
    )


def build_top_unmapped_codes_sql(spec: DomainAuditSpec, limit: int = 10) -> str:
    """Build SQL returning the top in-scope unmapped (`concept_id = 0`) source codes."""
    return (
        _domain_code_targets_cte(spec)
        + f"""
        SELECT source_vocab, source_code, sample_description, row_count
        FROM code_targets
        WHERE is_in_scope
          AND cardinality(mapped_concept_ids) = 0
        ORDER BY row_count DESC, source_code ASC
        LIMIT {int(limit)}
        """
    )


def build_out_of_scope_summary_sql(spec: DomainAuditSpec) -> str:
    """Build SQL summarizing out-of-scope vocabularies encountered in a domain."""
    return (
        _domain_code_targets_cte(spec)
        + """
        SELECT
            source_vocab,
            COUNT(*)::bigint AS distinct_codes,
            COALESCE(SUM(row_count), 0)::bigint AS row_count
        FROM code_targets
        WHERE NOT is_in_scope
        GROUP BY source_vocab
        ORDER BY row_count DESC, source_vocab ASC
        """
    )


def build_active_dictionary_baseline_sql() -> str:
    """Measure distinct Synthea active standard concepts vs. total scoped `vocab.concept`."""
    domain_union_parts = [
        f"""
        SELECT
            ({spec.vocab_sql_expr})::text AS source_vocab,
            raw."CODE"::text AS source_code
        FROM synthea_raw."{spec.domain_table}" AS raw
        GROUP BY 1, 2
        """
        for spec in DOMAIN_AUDIT_SPECS
    ]
    union_sql = "\n        UNION\n".join(domain_union_parts)
    return f"""
        WITH distinct_source_codes AS (
            {union_sql}
        ),
        cohort_mapped AS (
            SELECT DISTINCT
                CASE
                    WHEN c_std.concept_id IS NOT NULL THEN c_std.concept_id
                    WHEN c_src.standard_concept = 'S'
                         AND c_src.invalid_reason IS NULL
                        THEN c_src.concept_id
                    ELSE NULL
                END AS standard_concept_id
            FROM distinct_source_codes AS d
            JOIN vocab.concept AS c_src
              ON c_src.vocabulary_id = ANY(string_to_array(d.source_vocab, '|'))
             AND c_src.concept_code = d.source_code
            LEFT JOIN vocab.concept_relationship AS cr
              ON cr.concept_id_1 = c_src.concept_id
             AND cr.relationship_id = 'Maps to'
             AND cr.invalid_reason IS NULL
            LEFT JOIN vocab.concept AS c_std
              ON c_std.concept_id = cr.concept_id_2
             AND c_std.standard_concept = 'S'
             AND c_std.invalid_reason IS NULL
        )
        SELECT
            (SELECT COUNT(*) FROM cohort_mapped WHERE standard_concept_id > 0)::bigint,
            (SELECT COUNT(*) FROM vocab.concept)::bigint,
            (
                SELECT COUNT(*)
                FROM vocab.concept
                WHERE standard_concept = 'S' AND invalid_reason IS NULL
            )::bigint
    """


def extract_plan_node_types(plan_node: dict[str, Any]) -> tuple[str, ...]:
    """Recursively extract all PostgreSQL EXPLAIN plan node types from a JSON plan tree."""
    nodes: list[str] = []
    node_type = plan_node.get("Node Type")
    if isinstance(node_type, str):
        nodes.append(node_type)
    for child in plan_node.get("Plans", ()):
        if isinstance(child, dict):
            nodes.extend(extract_plan_node_types(child))
    return tuple(nodes)


def extract_plan_index_names(plan_node: dict[str, Any]) -> tuple[str, ...]:
    """Recursively extract all PostgreSQL `Index Name` entries from a JSON plan tree."""
    indexes: list[str] = []
    index_name = plan_node.get("Index Name")
    if isinstance(index_name, str):
        indexes.append(index_name)
    for child in plan_node.get("Plans", ()):
        if isinstance(child, dict):
            indexes.extend(extract_plan_index_names(child))
    return tuple(indexes)


def _resolve_sample_ancestor_id(cur: psycopg.Cursor[Any]) -> tuple[int, int]:
    """Resolve a broad SNOMED clinical ancestor (`>= 100` descendants; prefer 73211009)."""
    cur.execute(
        """
        SELECT c.concept_id, COUNT(ca.descendant_concept_id)::bigint AS descendant_count
        FROM vocab.concept AS c
        JOIN vocab.concept_ancestor AS ca ON ca.ancestor_concept_id = c.concept_id
        WHERE c.vocabulary_id = 'SNOMED'
          AND c.concept_code = '73211009'
          AND c.standard_concept = 'S'
          AND c.invalid_reason IS NULL
        GROUP BY c.concept_id
        HAVING COUNT(ca.descendant_concept_id) >= 100
        LIMIT 1
        """
    )
    row = cur.fetchone()
    if row is not None:
        return int(row[0]), int(row[1])

    cur.execute(
        """
        SELECT c.concept_id, COUNT(ca.descendant_concept_id)::bigint AS descendant_count
        FROM vocab.concept AS c
        JOIN vocab.concept_ancestor AS ca ON ca.ancestor_concept_id = c.concept_id
        WHERE c.vocabulary_id = 'SNOMED'
          AND c.standard_concept = 'S'
          AND c.invalid_reason IS NULL
        GROUP BY c.concept_id
        HAVING COUNT(ca.descendant_concept_id) >= 100
        ORDER BY COUNT(ca.descendant_concept_id) DESC, c.concept_id ASC
        LIMIT 1
        """
    )
    fallback = cur.fetchone()
    if fallback is None:
        raise RuntimeError("No active SNOMED ancestor with >= 100 descendants found.")
    return int(fallback[0]), int(fallback[1])


def run_explain_analyze_checks(db_config: DatabaseConfig) -> list[ExplainScanCheck]:
    """Execute live EXPLAIN (ANALYZE, FORMAT JSON) checks under `clinicalprism_ro` on `vocab`."""
    ro_password = require_role_password(db_config.ro_role)

    checks: list[ExplainScanCheck] = []
    with (
        psycopg.connect(
            db_config.conninfo(
                user=db_config.ro_role,
                password=ro_password,
                dbname=db_config.dbname,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        ancestor_id, descendant_count = _resolve_sample_ancestor_id(cur)
        queries: tuple[tuple[str, str, int | None, int | None], ...] = (
            (
                "vocab_concept_pg_trgm_gin",
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT concept_id, concept_name
                FROM vocab.concept
                WHERE concept_name % 'type 2 diabetes mellitus'
                ORDER BY similarity(concept_name, 'type 2 diabetes mellitus') DESC
                LIMIT 20
                """,
                None,
                None,
            ),
            (
                "vocab_concept_synonym_pg_trgm_gin",
                """
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT concept_id, concept_synonym_name
                FROM vocab.concept_synonym
                WHERE concept_synonym_name % 'essential hypertension'
                LIMIT 20
                """,
                None,
                None,
            ),
            (
                "vocab_concept_ancestor_btree",
                f"""
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT descendant_concept_id, min_levels_of_separation
                FROM vocab.concept_ancestor
                WHERE ancestor_concept_id = {int(ancestor_id)}
                """,
                ancestor_id,
                descendant_count,
            ),
        )
        for check_name, explain_sql, probe_ancestor_id, probe_descendant_count in queries:
            cur.execute(explain_sql)
            payload = cur.fetchone()[0]
            top_plan = payload[0]["Plan"]
            exec_ms = float(payload[0].get("Execution Time", 0.0))
            node_types = extract_plan_node_types(top_plan)
            index_names = extract_plan_index_names(top_plan)
            expected_index = EXPECTED_VOCAB_EXPLAIN_INDEXES[check_name]
            has_seq = "Seq Scan" in node_types
            has_idx = any(n in ALLOWED_INDEX_NODE_TYPES for n in node_types)
            checks.append(
                ExplainScanCheck(
                    check_name=check_name,
                    executed_as_role=db_config.ro_role,
                    node_types=node_types,
                    index_names=index_names,
                    expected_index_name=expected_index,
                    matched_expected_index=expected_index in index_names,
                    has_seq_scan=has_seq,
                    has_index_scan=has_idx,
                    execution_time_ms=round(exec_ms, 3),
                    ancestor_concept_id=probe_ancestor_id,
                    descendant_count=probe_descendant_count,
                )
            )
    return checks


def compute_m1_baseline_audit(db_config: DatabaseConfig) -> dict[str, Any]:
    """Compute baseline unmapped-code audit, Checkpoint #5 metrics, EXPLAIN & omop_cdm checks."""
    admin_password = require_role_password(db_config.admin_role)
    domain_baselines: list[DomainUnmappedBaseline] = []

    with (
        psycopg.connect(
            db_config.conninfo(
                user=db_config.admin_role,
                password=admin_password,
                dbname=db_config.dbname,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        for spec in DOMAIN_AUDIT_SPECS:
            cur.execute(build_domain_unmapped_audit_sql(spec))
            (
                total_rows,
                in_scope_rows,
                out_of_scope_rows,
                in_scope_unmapped_rows,
                distinct_codes,
                distinct_in_scope_unmapped,
                distinct_out_of_scope,
                distinct_std,
            ) = (int(v) for v in cur.fetchone())

            cur.execute(build_out_of_scope_summary_sql(spec))
            out_of_scope_vocabs = tuple(
                {
                    "vocabulary_id": row[0],
                    "distinct_codes": int(row[1]),
                    "row_count": int(row[2]),
                }
                for row in cur.fetchall()
            )

            cur.execute(build_top_unmapped_codes_sql(spec, limit=10))
            top_unmapped = tuple(
                {
                    "vocabulary_id": row[0],
                    "code": row[1],
                    "description": row[2],
                    "row_count": int(row[3]),
                }
                for row in cur.fetchall()
            )
            rate = round(
                (in_scope_unmapped_rows / in_scope_rows) if in_scope_rows > 0 else 0.0,
                6,
            )
            domain_baselines.append(
                DomainUnmappedBaseline(
                    domain_table=spec.domain_table,
                    target_vocabularies=spec.target_vocabularies,
                    total_rows=total_rows,
                    in_scope_rows=in_scope_rows,
                    out_of_scope_vocab_rows=out_of_scope_rows,
                    in_scope_unmapped_rows=in_scope_unmapped_rows,
                    in_scope_unmapped_rate=rate,
                    distinct_codes=distinct_codes,
                    distinct_in_scope_unmapped_codes=distinct_in_scope_unmapped,
                    distinct_out_of_scope_codes=distinct_out_of_scope,
                    distinct_mapped_standard_concepts=distinct_std,
                    out_of_scope_vocabularies=out_of_scope_vocabs,
                    top_in_scope_unmapped_codes=top_unmapped,
                )
            )

        cur.execute(build_active_dictionary_baseline_sql())
        cohort_std, total_vocab, total_std_vocab = (int(v) for v in cur.fetchone())
        active_dict_baseline = compute_active_dictionary_baseline(
            cohort_active_standard_concepts=cohort_std,
            total_vocab_concepts=total_vocab,
            total_active_standard_vocab_concepts=total_std_vocab,
        )

        cur.execute(
            """
            SELECT tablename, indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'omop_cdm'
              AND indexname = ANY(%s)
            ORDER BY tablename, indexname
            """,
            ([idx for _, idx, _ in EXPECTED_LAYER2_COMPOSITE_INDEXES],),
        )
        found_layer2 = {row[1]: {"tablename": row[0], "indexdef": row[2]} for row in cur.fetchall()}

    explain_checks = run_explain_analyze_checks(db_config)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "database": db_config.dbname,
        "domain_unmapped_baselines": [asdict(item) for item in domain_baselines],
        "active_dictionary_baseline": asdict(active_dict_baseline),
        "vocab_explain_analyze_checks": [asdict(item) for item in explain_checks],
        "omop_cdm_layer2_indexes_verified_in_pg_indexes": found_layer2,
        "deferred_to_m2_note": (
            "omop_cdm is intentionally initialized empty in M1; populated "
            "vocab.concept_ancestor -> omop_cdm.measurement EXPLAIN ANALYZE verification "
            "executes in M2 after dbt materializes omop_cdm."
        ),
    }


def run_m1_baseline_audit(
    db_config: DatabaseConfig,
    output_path: Path,
) -> dict[str, Any]:
    """Compute M1 baseline audit and persist JSON report to `output_path`."""
    report = compute_m1_baseline_audit(db_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
