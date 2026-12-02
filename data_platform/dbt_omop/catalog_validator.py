"""C3 SemanticMetadataCatalog YAML loader and live PostgreSQL schema-parity validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import psycopg
import yaml

from data_platform.dbt_omop.config import DbtDatabaseConfig, require_role_password
from engine.contracts import DatabaseSchema, SemanticMetadataCatalog


@dataclass(frozen=True, slots=True)
class CatalogParityResult:
    """Result of validating C3 SemanticMetadataCatalog against live PG18 metadata."""

    catalog_version: str
    table_count: int
    analytics_mart_table_count: int
    vocab_table_count: int
    verified_dual_key_pairs: int
    verified_join_edges: int


def load_semantic_catalog(catalog_path: Path) -> SemanticMetadataCatalog:
    """Load YAML catalog and strictly validate against C3 SemanticMetadataCatalog."""
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {catalog_path}")
    return SemanticMetadataCatalog.model_validate(raw)


def _expected_name_candidates(concept_id_col: str) -> tuple[str, ...]:
    stem = concept_id_col[: -len("_concept_id")]
    return (f"{stem}_name", f"{stem}_concept_name")


def validate_catalog_live_parity(
    db_config: DbtDatabaseConfig,
    catalog_path: Path,
) -> CatalogParityResult:
    """Verify 100% live PG18 schema, Dual-Key coverage, column types, KPI tables, and joins."""
    catalog = load_semantic_catalog(catalog_path)

    for tbl in catalog.tables:
        if tbl.schema_name in {DatabaseSchema.OMOP_CDM, DatabaseSchema.SYNTHEA_RAW}:
            raise ValueError(
                f"Forbidden schema '{tbl.schema_name.value}' in C3 SemanticMetadataCatalog."
            )

    ro_password = require_role_password(db_config.ro_role)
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
        cur.execute(
            """
            SELECT table_schema, table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema IN ('analytics_mart', 'vocab')
            """
        )
        col_types_by_table: dict[str, dict[str, str]] = {}
        for schema_name, table_name, col_name, data_type in cur.fetchall():
            fqn = f"{schema_name}.{table_name}"
            col_types_by_table.setdefault(fqn, {})[str(col_name)] = str(data_type)

        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'analytics_mart'
              AND table_type = 'BASE TABLE'
            """
        )
        live_mart_tables = {f"analytics_mart.{row[0]}" for row in cur.fetchall()}

    declared_mart_tables = {
        f"{t.schema_name.value}.{t.table_name}"
        for t in catalog.tables
        if t.schema_name == DatabaseSchema.ANALYTICS_MART
    }
    if declared_mart_tables != live_mart_tables:
        missing = sorted(live_mart_tables - declared_mart_tables)
        extra = sorted(declared_mart_tables - live_mart_tables)
        raise ValueError(f"C3 analytics_mart table mismatch: missing={missing}, extra={extra}")

    dual_key_pairs = 0
    mart_count = 0
    vocab_count = 0
    for tbl in catalog.tables:
        fqn = f"{tbl.schema_name.value}.{tbl.table_name}"
        if fqn not in col_types_by_table:
            raise ValueError(f"C3 table '{fqn}' does not exist in live PostgreSQL.")
        col_types = col_types_by_table[fqn]
        if tbl.schema_name == DatabaseSchema.ANALYTICS_MART:
            mart_count += 1
        elif tbl.schema_name == DatabaseSchema.VOCAB:
            vocab_count += 1

        declared_pairs = {
            (dk.concept_id_column, dk.concept_name_column) for dk in tbl.dual_key_columns
        }
        for dk in tbl.dual_key_columns:
            if dk.concept_id_column not in col_types:
                raise ValueError(f"Missing Dual-Key ID column {fqn}.{dk.concept_id_column}")
            if dk.concept_name_column not in col_types:
                raise ValueError(f"Missing Dual-Key name column {fqn}.{dk.concept_name_column}")
            id_dtype = col_types[dk.concept_id_column]
            name_dtype = col_types[dk.concept_name_column]
            if id_dtype not in {"integer", "bigint", "smallint"}:
                raise ValueError(
                    f"Dual-Key ID column {fqn}.{dk.concept_id_column} "
                    f"has non-integer type '{id_dtype}'"
                )
            if name_dtype not in {"text", "character varying"}:
                raise ValueError(
                    f"Dual-Key name column {fqn}.{dk.concept_name_column} "
                    f"has non-text type '{name_dtype}'"
                )
            dual_key_pairs += 1

        # Verify every live *_concept_id column with a paired *_name column is declared in C3
        if tbl.schema_name == DatabaseSchema.ANALYTICS_MART:
            for col_name in sorted(col_types):
                if col_name.endswith("_concept_id"):
                    for cand in _expected_name_candidates(col_name):
                        if cand in col_types and (col_name, cand) not in declared_pairs:
                            raise ValueError(
                                f"Undeclared live Dual-Key pair {fqn}.({col_name}, {cand}) in C3."
                            )

    for kpi in catalog.canonical_kpis:
        if kpi.primary_table not in col_types_by_table:
            raise ValueError(
                f"KPI '{kpi.kpi_id}' primary_table '{kpi.primary_table}' missing in live DB."
            )

    for edge in catalog.allowed_join_graph:
        if edge.left_table not in col_types_by_table:
            raise ValueError(f"AllowedJoinEdge left_table '{edge.left_table}' missing in live DB.")
        if edge.right_table not in col_types_by_table:
            raise ValueError(
                f"AllowedJoinEdge right_table '{edge.right_table}' missing in live DB."
            )
        left_cols = col_types_by_table[edge.left_table]
        right_cols = col_types_by_table[edge.right_table]
        for key in edge.join_keys:
            if "=" in key:
                left_k, right_k = (part.strip() for part in key.split("=", maxsplit=1))
            else:
                left_k = right_k = key.strip()
            if left_k not in left_cols:
                raise ValueError(f"Missing join column {edge.left_table}.{left_k}")
            if right_k not in right_cols:
                raise ValueError(f"Missing join column {edge.right_table}.{right_k}")

    return CatalogParityResult(
        catalog_version=catalog.catalog_version,
        table_count=len(catalog.tables),
        analytics_mart_table_count=mart_count,
        vocab_table_count=vocab_count,
        verified_dual_key_pairs=dual_key_pairs,
        verified_join_edges=len(catalog.allowed_join_graph),
    )
