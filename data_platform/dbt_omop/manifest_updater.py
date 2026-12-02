"""C1 EnvironmentManifest updater for Milestone M2 (zero dependency on data_platform.ingest)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from data_platform.dbt_omop.config import (
    ISOLATED_SCHEMAS,
    REPO_ROOT,
    DbtDatabaseConfig,
    require_role_password,
)
from engine.contracts import DatabaseSchema, EnvironmentManifest, PostgresReadOnlyRole


def compute_index_inventory_hash(
    index_rows: list[tuple[str, str, str, str]] | tuple[tuple[str, str, str, str], ...],
) -> str:
    """Compute canonical SHA-256 digest over sorted pg_indexes rows across all 4 schemas."""
    sorted_rows = sorted(
        (str(schema), str(table), str(index_name), str(index_def))
        for schema, table, index_name, index_def in index_rows
    )
    canonical_payload = json.dumps(sorted_rows, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def fetch_index_inventory(db_config: DbtDatabaseConfig) -> list[tuple[str, str, str, str]]:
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


def is_git_worktree_dirty(repo_root: Path = REPO_ROOT) -> bool:
    """Return True if git worktree has uncommitted or untracked changes."""
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Unable to verify git worktree cleanliness (`git status --porcelain` failed): "
            f"{result.stderr.strip()}"
        )
    return bool(result.stdout.strip())


def resolve_git_sha(repo_root: Path = REPO_ROOT) -> str:
    """Resolve current git commit SHA, failing loudly if git metadata is unavailable."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Unable to resolve git HEAD SHA (`git rev-parse HEAD` failed): {result.stderr.strip()}"
        )
    sha = result.stdout.strip()
    if len(sha) < 7:
        raise RuntimeError(f"Resolved invalid git SHA '{sha}' from `git rev-parse HEAD`.")
    return sha


def resolve_dbt_version() -> str:
    """Return the installed dbt-core semantic version string."""
    return importlib.metadata.version("dbt-core")


def build_m2_environment_manifest(
    *,
    previous: EnvironmentManifest,
    postgres_major_version: int,
    omop_vocab_release: str,
    postgres_index_inventory_hash: str,
    dbt_version: str | None = None,
    git_sha: str | None = None,
    python_version: str | None = None,
    manifest_id: str | None = None,
    created_at: datetime | None = None,
) -> EnvironmentManifest:
    """Construct and strictly validate an updated M2 C1 EnvironmentManifest."""
    return EnvironmentManifest(
        manifest_id=manifest_id or f"env-manifest-m2-{uuid.uuid4().hex[:12]}",
        created_at=created_at or datetime.now(UTC),
        git_sha=git_sha or resolve_git_sha(),
        python_version=python_version or platform.python_version(),
        postgres_major_version=postgres_major_version,
        dbt_version=dbt_version or resolve_dbt_version(),
        synthea_version=previous.synthea_version,
        synthea_seed=previous.synthea_seed,
        synthea_geography=previous.synthea_geography,
        cohort_tier_size=previous.cohort_tier_size,
        omop_cdm_version=previous.omop_cdm_version,
        omop_vocab_release=omop_vocab_release,
        postgres_index_inventory_hash=postgres_index_inventory_hash,
        llm_provider=previous.llm_provider,
        llm_model_id=previous.llm_model_id,
        read_only_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        allowed_schemas=(DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB),
        isolated_schemas=(
            DatabaseSchema.SYNTHEA_RAW,
            DatabaseSchema.VOCAB,
            DatabaseSchema.OMOP_CDM,
            DatabaseSchema.ANALYTICS_MART,
        ),
    )


def update_environment_manifest(
    db_config: DbtDatabaseConfig,
    manifest_path: Path,
    *,
    allow_dirty: bool = False,
) -> EnvironmentManifest:
    """Query live PG18 + dbt version and emit updated validated C1 manifest JSON."""
    if not allow_dirty and is_git_worktree_dirty():
        raise RuntimeError(
            "Refusing to emit C1 EnvironmentManifest from a dirty git worktree. "
            "Commit M2 changes first or pass --allow-dirty for a pre-commit manifest."
        )

    previous = EnvironmentManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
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
        cur.execute("SHOW server_version_num")
        pg_major = int(cur.fetchone()[0]) // 10000
        cur.execute(
            "SELECT vocabulary_version FROM vocab.vocabulary WHERE vocabulary_id = 'None' LIMIT 1"
        )
        row = cur.fetchone()
        vocab_release = str(row[0]).strip() if row and row[0] else previous.omop_vocab_release

    index_hash = compute_index_inventory_hash(fetch_index_inventory(db_config))
    updated = build_m2_environment_manifest(
        previous=previous,
        postgres_major_version=pg_major,
        omop_vocab_release=vocab_release,
        postgres_index_inventory_hash=index_hash,
    )
    manifest_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return updated
