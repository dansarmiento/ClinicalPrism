"""Frozen C1 EnvironmentManifest builder and JSON emitter for Milestone M1."""

from __future__ import annotations

import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from data_platform.ingest.config import (
    REPO_ROOT,
    DatabaseConfig,
    SyntheaConfig,
    require_role_password,
)
from data_platform.ingest.indexes import compute_index_inventory_hash, fetch_index_inventory
from engine.contracts import DatabaseSchema, EnvironmentManifest, PostgresReadOnlyRole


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
    """Resolve current git commit SHA (falling back to 40-char zero sentinel if unavailable)."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        sha = result.stdout.strip()
        if len(sha) >= 7:
            return sha
    return "0" * 40


def build_environment_manifest(
    *,
    postgres_major_version: int,
    omop_vocab_release: str,
    postgres_index_inventory_hash: str,
    cohort_tier_size: int,
    synthea_config: SyntheaConfig | None = None,
    git_sha: str | None = None,
    python_version: str | None = None,
    manifest_id: str | None = None,
    created_at: datetime | None = None,
) -> EnvironmentManifest:
    """Construct and strictly validate a frozen C1 EnvironmentManifest instance."""
    syn = synthea_config or SyntheaConfig()
    return EnvironmentManifest(
        manifest_id=manifest_id or f"env-manifest-m1-{uuid.uuid4().hex[:12]}",
        created_at=created_at or datetime.now(UTC),
        git_sha=git_sha or resolve_git_sha(),
        python_version=python_version or platform.python_version(),
        postgres_major_version=postgres_major_version,
        dbt_version="unconfigured",
        synthea_version=syn.version,
        synthea_seed=syn.seed,
        synthea_geography=syn.geography,
        cohort_tier_size=cohort_tier_size,
        omop_cdm_version="5.4",
        omop_vocab_release=omop_vocab_release,
        postgres_index_inventory_hash=postgres_index_inventory_hash,
        llm_provider="unconfigured",
        llm_model_id="unconfigured",
        read_only_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        allowed_schemas=(DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB),
        isolated_schemas=(
            DatabaseSchema.SYNTHEA_RAW,
            DatabaseSchema.VOCAB,
            DatabaseSchema.OMOP_CDM,
            DatabaseSchema.ANALYTICS_MART,
        ),
    )


def emit_environment_manifest(
    db_config: DatabaseConfig,
    output_path: Path,
    *,
    cohort_tier_size: int = 10000,
    synthea_config: SyntheaConfig | None = None,
    allow_dirty: bool = False,
) -> EnvironmentManifest:
    """Query live PostgreSQL 18 metadata and emit a validated frozen C1 JSON manifest."""
    if not allow_dirty and is_git_worktree_dirty():
        raise RuntimeError(
            "Refusing to emit C1 EnvironmentManifest from a dirty git worktree. "
            "Commit M1 changes first or pass --allow-dirty for a pre-commit manifest."
        )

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
            """
            SELECT vocabulary_version
            FROM vocab.vocabulary
            WHERE vocabulary_id = 'None'
            LIMIT 1
            """
        )
        row = cur.fetchone()
        vocab_release = str(row[0]).strip() if row and row[0] else "unknown"

    index_hash = compute_index_inventory_hash(fetch_index_inventory(db_config))
    manifest = build_environment_manifest(
        postgres_major_version=pg_major,
        omop_vocab_release=vocab_release,
        postgres_index_inventory_hash=index_hash,
        cohort_tier_size=cohort_tier_size,
        synthea_config=synthea_config,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest
