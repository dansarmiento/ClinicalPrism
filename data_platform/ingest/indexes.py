"""Post-load 4-layer indexing, autocommit VACUUM ANALYZE, and index inventory hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import psycopg
from psycopg import sql

from data_platform.ingest.config import SQL_DIR, DatabaseConfig, require_role_password

ISOLATED_SCHEMAS: tuple[str, ...] = (
    "synthea_raw",
    "vocab",
    "omop_cdm",
    "analytics_mart",
)


@dataclass(frozen=True, slots=True)
class IndexBuildSummary:
    """Summary of post-load 4-layer indexing and VACUUM ANALYZE."""

    index_count: int
    index_inventory_hash: str
    vacuumed_tables: tuple[str, ...]


def compute_index_inventory_hash(
    index_rows: list[tuple[str, str, str, str]] | tuple[tuple[str, str, str, str], ...],
) -> str:
    """Compute a deterministic SHA-256 digest over sorted pg_indexes rows."""
    sorted_rows = sorted(
        (str(schema), str(table), str(index_name), str(index_def))
        for schema, table, index_name, index_def in index_rows
    )
    canonical_payload = json.dumps(sorted_rows, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def vacuum_analyze_tables(
    conn: psycopg.Connection,
    schema_tables: list[tuple[str, str]] | tuple[tuple[str, str], ...],
) -> tuple[str, ...]:
    """Run VACUUM ANALYZE on each (schema, table) using a mandatory autocommit connection."""
    if not conn.autocommit:
        raise RuntimeError(
            "VACUUM ANALYZE requires autocommit=True and cannot execute inside a transaction."
        )
    vacuumed: list[str] = []
    with conn.cursor() as cur:
        for schema_name, table_name in schema_tables:
            cur.execute(
                sql.SQL("VACUUM ANALYZE {}.{}").format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name),
                )
            )
            vacuumed.append(f"{schema_name}.{table_name}")
    return tuple(vacuumed)


def fetch_index_inventory(db_config: DatabaseConfig) -> list[tuple[str, str, str, str]]:
    """Query pg_indexes across all 4 isolated ClinicalPrism schemas."""
    admin_password = require_role_password(db_config.admin_role)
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
        cur.execute(
            """
            SELECT schemaname, tablename, indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = ANY(%s)
            ORDER BY schemaname, tablename, indexname
            """,
            (list(ISOLATED_SCHEMAS),),
        )
        return [(row[0], row[1], row[2], row[3]) for row in cur.fetchall()]


def apply_post_load_indexes(db_config: DatabaseConfig) -> IndexBuildSummary:
    """Apply 04_post_load_indexes.sql and run autocommit VACUUM ANALYZE across populated tables."""
    admin_password = require_role_password(db_config.admin_role)
    index_sql = (SQL_DIR / "04_post_load_indexes.sql").read_text(encoding="utf-8")

    # 1. Apply PKs and 4-layer indexes inside a normal transaction
    with psycopg.connect(
        db_config.conninfo(
            user=db_config.admin_role,
            password=admin_password,
            dbname=db_config.dbname,
        ),
        autocommit=False,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL maintenance_work_mem = '512MB'")
            cur.execute(index_sql)
        conn.commit()

    # 2. Discover tables across vocab, synthea_raw, omop_cdm and VACUUM ANALYZE in autocommit=True
    with psycopg.connect(
        db_config.conninfo(
            user=db_config.admin_role,
            password=admin_password,
            dbname=db_config.dbname,
        ),
        autocommit=True,
    ) as vacuum_conn:
        with vacuum_conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema, table_name
                FROM information_schema.tables
                WHERE table_schema IN ('vocab', 'synthea_raw', 'omop_cdm')
                  AND table_type = 'BASE TABLE'
                ORDER BY table_schema, table_name
                """
            )
            targets = [(row[0], row[1]) for row in cur.fetchall()]
        vacuumed = vacuum_analyze_tables(vacuum_conn, targets)

    inventory = fetch_index_inventory(db_config)
    return IndexBuildSummary(
        index_count=len(inventory),
        index_inventory_hash=compute_index_inventory_hash(inventory),
        vacuumed_tables=vacuumed,
    )
