"""Subprocess runner for `dbt build` and autocommit VACUUM ANALYZE."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql

from data_platform.dbt_omop.config import (
    DBT_PROJECT_DIR,
    DbtDatabaseConfig,
    require_role_password,
)


@dataclass(frozen=True, slots=True)
class DbtBuildSummary:
    """Summary of a `dbt build` invocation parsed from target/run_results.json."""

    returncode: int
    total_nodes: int
    pass_count: int
    warn_count: int
    error_count: int
    run_results_path: Path


def run_dbt_build(
    db_config: DbtDatabaseConfig,
    *,
    select: str | None = None,
    project_dir: Path = DBT_PROJECT_DIR,
) -> DbtBuildSummary:
    """Execute `dbt build` with Keychain-injected password via env_var()."""
    admin_password = require_role_password(db_config.admin_role)
    env = os.environ.copy()
    env["CLINICALPRISM_PG_HOST"] = db_config.host
    env["CLINICALPRISM_PG_PORT"] = str(db_config.port)
    env["CLINICALPRISM_PG_DBNAME"] = db_config.dbname
    env["CLINICALPRISM_ADMIN_USER"] = db_config.admin_role
    env["CLINICALPRISM_ADMIN_PASSWORD"] = admin_password

    cmd = [
        sys.executable,
        "-m",
        "dbt.cli.main",
        "build",
        "--project-dir",
        str(project_dir),
        "--profiles-dir",
        str(project_dir),
    ]
    if select:
        cmd.extend(["--select", select])

    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"`dbt build` failed with exit code {result.returncode}.")

    run_results_path = project_dir / "target" / "run_results.json"
    if not run_results_path.exists():
        raise FileNotFoundError(f"Expected dbt run_results.json at {run_results_path}")

    payload = json.loads(run_results_path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    pass_count = sum(1 for r in results if r.get("status") in {"success", "pass"})
    warn_count = sum(1 for r in results if r.get("status") == "warn")
    error_count = sum(1 for r in results if r.get("status") in {"error", "fail"})
    if error_count > 0:
        raise RuntimeError(f"`dbt build` recorded {error_count} error/fail results.")

    return DbtBuildSummary(
        returncode=result.returncode,
        total_nodes=len(results),
        pass_count=pass_count,
        warn_count=warn_count,
        error_count=error_count,
        run_results_path=run_results_path,
    )


def vacuum_analyze_m2_schemas(db_config: DbtDatabaseConfig) -> tuple[str, ...]:
    """Run autocommit=True VACUUM ANALYZE across all omop_cdm and analytics_mart tables."""
    admin_password = require_role_password(db_config.admin_role)
    vacuumed: list[str] = []
    with psycopg.connect(
        db_config.conninfo(
            user=db_config.admin_role,
            password=admin_password,
            dbname=db_config.dbname,
        ),
        autocommit=True,
    ) as conn:
        if not conn.autocommit:
            raise RuntimeError("VACUUM ANALYZE requires autocommit=True.")
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema, table_name
                FROM information_schema.tables
                WHERE table_schema IN ('omop_cdm', 'analytics_mart')
                  AND table_type = 'BASE TABLE'
                ORDER BY table_schema, table_name
                """
            )
            targets = [(row[0], row[1]) for row in cur.fetchall()]
            for schema_name, table_name in targets:
                cur.execute(
                    sql.SQL("VACUUM ANALYZE {}.{}").format(
                        sql.Identifier(schema_name),
                        sql.Identifier(table_name),
                    )
                )
                vacuumed.append(f"{schema_name}.{table_name}")
    return tuple(vacuumed)
