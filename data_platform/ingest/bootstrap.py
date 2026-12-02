"""PostgreSQL 18 cluster/database bootstrap enforcing 4-schema isolation and Law 3 roles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql

from data_platform.ingest.config import (
    ALL_MANAGED_ROLES,
    MANIFESTS_DIR,
    SQL_DIR,
    DatabaseConfig,
    ensure_role_password,
    require_role_password,
)


@dataclass(frozen=True, slots=True)
class BootstrapSummary:
    """Structured summary of live PostgreSQL 18 bootstrap verification."""

    server_version: str
    server_major_version: int
    database: str
    extensions: dict[str, str]
    schema_owners: dict[str, str]
    default_acl_count: int
    table_counts_by_schema: dict[str, int]


def _execute_sql_script(conn: psycopg.Connection, script_path: Path) -> None:
    """Execute a multi-statement SQL script cleanly inside the given connection."""
    sql_text = script_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql_text)


def bootstrap_database(
    db_config: DatabaseConfig,
    *,
    rotate_passwords: bool = False,
) -> BootstrapSummary:
    """Initialize `clinicalprism` DB, Law 3 roles, extensions in `vocab`, and M1 DDL."""
    role_passwords = {
        role: ensure_role_password(role, rotate=rotate_passwords) for role in ALL_MANAGED_ROLES
    }

    # 1. Superuser maintenance connection: create non-superuser admin owner and database
    with (
        psycopg.connect(
            db_config.conninfo(user=db_config.superuser, dbname="postgres"),
            autocommit=True,
        ) as su_maint_conn,
        su_maint_conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s",
            (db_config.admin_role,),
        )
        if cur.fetchone() is None:
            cur.execute(
                sql.SQL(
                    "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT"
                ).format(sql.Identifier(db_config.admin_role))
            )
        else:
            cur.execute(
                sql.SQL("ALTER ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT").format(
                    sql.Identifier(db_config.admin_role)
                )
            )

        cur.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (db_config.dbname,),
        )
        if cur.fetchone() is None:
            cur.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ENCODING 'UTF8'").format(
                    sql.Identifier(db_config.dbname),
                    sql.Identifier(db_config.admin_role),
                )
            )

    # 2. Superuser target DB connection: apply verbatim role spec, companion defaults & passwords
    role_spec_path = MANIFESTS_DIR / "postgres_readonly_role.sql"
    admin_privs_path = SQL_DIR / "00_bootstrap_admin_privileges.sql"
    with psycopg.connect(
        db_config.conninfo(user=db_config.superuser, dbname=db_config.dbname),
        autocommit=False,
    ) as su_db_conn:
        _execute_sql_script(su_db_conn, role_spec_path)
        _execute_sql_script(su_db_conn, admin_privs_path)
        with su_db_conn.cursor() as cur:
            for role, password in role_passwords.items():
                cur.execute(
                    sql.SQL("ALTER ROLE {} WITH PASSWORD {}").format(
                        sql.Identifier(role),
                        sql.Literal(password),
                    )
                )
        su_db_conn.commit()

    # 3. Dedicated admin owner connection: create synthea_raw, vocab, and omop_cdm tables
    ddl_scripts = (
        SQL_DIR / "01_synthea_raw_ddl.sql",
        SQL_DIR / "02_omop_vocab_ddl.sql",
        SQL_DIR / "03_omop_cdm_ddl.sql",
    )
    with psycopg.connect(
        db_config.conninfo(
            user=db_config.admin_role,
            password=role_passwords[db_config.admin_role],
            dbname=db_config.dbname,
        ),
        autocommit=False,
    ) as admin_conn:
        for script_path in ddl_scripts:
            _execute_sql_script(admin_conn, script_path)
        admin_conn.commit()

    return verify_bootstrap_state(db_config)


def verify_bootstrap_state(db_config: DatabaseConfig) -> BootstrapSummary:
    """Inspect live PostgreSQL 18 extensions, schema owners, default ACLs, and table counts."""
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
        cur.execute("SHOW server_version")
        server_version = str(cur.fetchone()[0])

        cur.execute("SHOW server_version_num")
        server_version_num = int(cur.fetchone()[0])
        server_major_version = server_version_num // 10000

        cur.execute(
            """
            SELECT e.extname, n.nspname
            FROM pg_extension e
            JOIN pg_namespace n ON n.oid = e.extnamespace
            WHERE e.extname IN ('pg_trgm', 'vector')
            ORDER BY e.extname
            """
        )
        extensions = {row[0]: row[1] for row in cur.fetchall()}

        cur.execute(
            """
            SELECT n.nspname, pg_get_userbyid(n.nspowner)
            FROM pg_namespace n
            WHERE n.nspname IN ('synthea_raw', 'vocab', 'omop_cdm', 'analytics_mart')
            ORDER BY n.nspname
            """
        )
        schema_owners = {row[0]: row[1] for row in cur.fetchall()}

        cur.execute(
            """
            SELECT COUNT(*)
            FROM pg_default_acl d
            JOIN pg_roles r ON r.oid = d.defaclrole
            JOIN pg_namespace n ON n.oid = d.defaclnamespace
            WHERE r.rolname = %s
              AND n.nspname IN ('vocab', 'omop_cdm', 'analytics_mart')
            """,
            (db_config.admin_role,),
        )
        default_acl_count = int(cur.fetchone()[0])

        cur.execute(
            """
            SELECT table_schema, COUNT(*)
            FROM information_schema.tables
            WHERE table_schema IN ('synthea_raw', 'vocab', 'omop_cdm', 'analytics_mart')
              AND table_type = 'BASE TABLE'
            GROUP BY table_schema
            ORDER BY table_schema
            """
        )
        counts = {row[0]: int(row[1]) for row in cur.fetchall()}
        for schema_name in ("synthea_raw", "vocab", "omop_cdm", "analytics_mart"):
            counts.setdefault(schema_name, 0)

    return BootstrapSummary(
        server_version=server_version,
        server_major_version=server_major_version,
        database=db_config.dbname,
        extensions=extensions,
        schema_owners=schema_owners,
        default_acl_count=default_acl_count,
        table_counts_by_schema=counts,
    )
