"""Live PostgreSQL EXPLAIN (ANALYZE, FORMAT JSON) proofs for M2 populated indexes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from data_platform.dbt_omop.config import DbtDatabaseConfig, require_role_password

ALLOWED_INDEX_NODE_TYPES: frozenset[str] = frozenset(
    {
        "Index Scan",
        "Index Only Scan",
        "Bitmap Index Scan",
        "Bitmap Heap Scan",
    }
)


@dataclass(frozen=True, slots=True)
class M2ExplainCheckResult:
    """Single EXPLAIN (ANALYZE, FORMAT JSON) verification outcome."""

    check_name: str
    executed_as_role: str
    node_types: tuple[str, ...]
    index_names: tuple[str, ...]
    expected_indexes: tuple[str, ...]
    matched_expected_indexes: bool
    seq_scan_relations: tuple[str, ...]
    forbidden_seq_scan_relations: tuple[str, ...]
    has_forbidden_seq_scan: bool
    has_index_scan: bool
    execution_time_ms: float
    row_count_returned: int
    ancestor_concept_id: int | None = None
    matched_descendant_count: int | None = None


def _extract_plan_node_types(plan_node: dict[str, Any]) -> tuple[str, ...]:
    nodes: list[str] = []
    node_type = plan_node.get("Node Type")
    if isinstance(node_type, str):
        nodes.append(node_type)
    for child in plan_node.get("Plans", ()):
        if isinstance(child, dict):
            nodes.extend(_extract_plan_node_types(child))
    return tuple(nodes)


def _extract_plan_index_names(plan_node: dict[str, Any]) -> tuple[str, ...]:
    indexes: list[str] = []
    index_name = plan_node.get("Index Name")
    if isinstance(index_name, str):
        indexes.append(index_name)
    for child in plan_node.get("Plans", ()):
        if isinstance(child, dict):
            indexes.extend(_extract_plan_index_names(child))
    return tuple(indexes)


def _extract_seq_scan_relations(plan_node: dict[str, Any]) -> tuple[str, ...]:
    relations: list[str] = []
    if plan_node.get("Node Type") == "Seq Scan":
        rel = plan_node.get("Relation Name")
        if isinstance(rel, str):
            relations.append(rel)
    for child in plan_node.get("Plans", ()):
        if isinstance(child, dict):
            relations.extend(_extract_seq_scan_relations(child))
    return tuple(relations)


def _run_explain_query(
    *,
    db_config: DbtDatabaseConfig,
    role: str,
    check_name: str,
    sql_body: str,
    params: tuple[Any, ...],
    expected_indexes: tuple[str, ...],
    forbidden_seq_scan_relations: tuple[str, ...],
    ancestor_concept_id: int | None = None,
    matched_descendant_count: int | None = None,
) -> M2ExplainCheckResult:
    password = require_role_password(role)
    with (
        psycopg.connect(
            db_config.conninfo(user=role, password=password, dbname=db_config.dbname)
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql_body}", params)
        plan_doc = cur.fetchone()[0]

    top = plan_doc[0] if isinstance(plan_doc, list) else plan_doc
    plan = top["Plan"]
    node_types = _extract_plan_node_types(plan)
    index_names = _extract_plan_index_names(plan)
    seq_relations = _extract_seq_scan_relations(plan)
    exec_ms = float(top.get("Execution Time", 0.0))
    actual_rows = int(plan.get("Actual Rows", 0))

    return M2ExplainCheckResult(
        check_name=check_name,
        executed_as_role=role,
        node_types=node_types,
        index_names=index_names,
        expected_indexes=expected_indexes,
        matched_expected_indexes=all(idx in index_names for idx in expected_indexes),
        seq_scan_relations=seq_relations,
        forbidden_seq_scan_relations=forbidden_seq_scan_relations,
        has_forbidden_seq_scan=any(rel in seq_relations for rel in forbidden_seq_scan_relations),
        has_index_scan=any(nt in ALLOWED_INDEX_NODE_TYPES for nt in node_types),
        execution_time_ms=exec_ms,
        row_count_returned=actual_rows,
        ancestor_concept_id=ancestor_concept_id,
        matched_descendant_count=matched_descendant_count,
    )


def _pick_multi_descendant_measurement_ancestor(
    db_config: DbtDatabaseConfig,
) -> tuple[int, int, int]:
    """Pick a Measurement ancestor with >= 2 populated cohort descendants in measurement."""
    ro_pw = require_role_password(db_config.ro_role)
    with (
        psycopg.connect(
            db_config.conninfo(
                user=db_config.ro_role,
                password=ro_pw,
                dbname=db_config.dbname,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
            SELECT
                mac.concept_id AS ancestor_concept_id,
                COUNT(DISTINCT dc.concept_id)::integer AS cohort_desc_count,
                (
                    ARRAY_AGG(dc.concept_id ORDER BY dc.direct_record_count DESC, dc.concept_id ASC)
                )[1]::integer AS sample_measurement_concept_id
            FROM analytics_mart.mart_active_concepts AS mac
            JOIN vocab.concept_ancestor AS ca
              ON ca.ancestor_concept_id = mac.concept_id
            JOIN analytics_mart.mart_active_concepts AS dc
              ON dc.concept_id = ca.descendant_concept_id
             AND dc.domain_id = 'Measurement'
             AND dc.is_direct_cohort_concept
            WHERE mac.domain_id = 'Measurement'
              AND mac.descendant_record_count BETWEEN 5000 AND 200000
            GROUP BY mac.concept_id, mac.descendant_record_count
            HAVING COUNT(DISTINCT dc.concept_id) >= 2
            ORDER BY mac.descendant_record_count ASC, mac.concept_id ASC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(
                "No multi-descendant Measurement ancestor (>= 2 cohort descendants) found."
            )
        return int(row[0]), int(row[1]), int(row[2])


def run_m2_explain_checks(
    db_config: DbtDatabaseConfig,
    output_path: Path | None = None,
) -> tuple[M2ExplainCheckResult, ...]:
    """Run all 4 M2 EXPLAIN (ANALYZE, FORMAT JSON) index-scan proofs."""
    ancestor_id, matched_desc_count, measurement_cid = _pick_multi_descendant_measurement_ancestor(
        db_config
    )
    if matched_desc_count < 2:
        raise RuntimeError(
            f"Expected matched_descendant_count >= 2 for Check 1, got {matched_desc_count}"
        )

    checks = (
        _run_explain_query(
            db_config=db_config,
            role=db_config.ablation1_ro_role,
            check_name="vocab_concept_ancestor_to_omop_measurement",
            sql_body="""
                SELECT m.person_id, m.measurement_date, m.value_as_number
                FROM omop_cdm.measurement AS m
                WHERE m.measurement_concept_id = ANY(ARRAY(
                    SELECT ca.descendant_concept_id
                    FROM vocab.concept_ancestor AS ca
                    WHERE ca.ancestor_concept_id = %s
                      AND ca.min_levels_of_separation >= 0
                ))
                  AND m.measurement_date BETWEEN DATE '2025-01-01' AND DATE '2026-12-01'
            """,
            params=(ancestor_id,),
            expected_indexes=(
                "idx_concept_ancestor_anc_sep_desc",
                "idx_measurement_concept_date_person",
            ),
            forbidden_seq_scan_relations=("measurement", "concept_ancestor"),
            ancestor_concept_id=ancestor_id,
            matched_descendant_count=matched_desc_count,
        ),
        _run_explain_query(
            db_config=db_config,
            role=db_config.ro_role,
            check_name="mart_measurements_concept_date_person",
            sql_body="""
                SELECT person_id, measurement_date, value_as_number
                FROM analytics_mart.mart_measurements
                WHERE measurement_concept_id = %s
                  AND measurement_date BETWEEN DATE '2025-01-01' AND DATE '2026-12-01'
            """,
            params=(measurement_cid,),
            expected_indexes=("idx_mart_measurements_concept_date_person",),
            forbidden_seq_scan_relations=("mart_measurements",),
        ),
        _run_explain_query(
            db_config=db_config,
            role=db_config.ro_role,
            check_name="mart_active_concepts_name_pg_trgm",
            sql_body="""
                SELECT concept_id, concept_name
                FROM analytics_mart.mart_active_concepts
                WHERE concept_name %% 'amoxicillin clavulanate'
                ORDER BY similarity(concept_name, 'amoxicillin clavulanate') DESC
                LIMIT 20
            """,
            params=(),
            expected_indexes=("idx_mart_active_concepts_name_trgm",),
            forbidden_seq_scan_relations=("mart_active_concepts",),
        ),
        _run_explain_query(
            db_config=db_config,
            role=db_config.ro_role,
            check_name="mart_active_concepts_synonym_pg_trgm",
            sql_body="""
                SELECT concept_id, concept_name
                FROM analytics_mart.mart_active_concepts
                WHERE concept_synonym_names %% 'diabetes mellitus type 2'
                ORDER BY similarity(concept_synonym_names, 'diabetes mellitus type 2') DESC
                LIMIT 20
            """,
            params=(),
            expected_indexes=("idx_mart_active_concepts_synonym_trgm",),
            forbidden_seq_scan_relations=("mart_active_concepts",),
        ),
    )

    if output_path is not None:
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "database": db_config.dbname,
            "checks": [asdict(c) for c in checks],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return checks
