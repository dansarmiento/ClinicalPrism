"""Configuration, credentials, and retrieval parameters for engine/terminology."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from psycopg.conninfo import make_conninfo

from engine.contracts import OMOPDomain, PostgresReadOnlyRole

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS_DIR = REPO_ROOT / "manifests"
DEFAULT_CACHE_PATH = REPO_ROOT / ".cache" / "terminology_phrase_cache.sqlite3"

KEYCHAIN_SERVICE = "clinicalprism-postgres"
ADMIN_ROLE = "clinicalprism_admin"
DEFAULT_DB_NAME = "clinicalprism"

SAPBERT_MODEL_ID = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SAPBERT_MODEL_REVISION = "090663c3ae57bf35ffe4d0d468a2a88d03051a4d"
SAPBERT_EMBEDDING_DIM = 768
SAPBERT_POOLING_METHOD = "cls_last_hidden_state"
SAPBERT_MAX_TOKEN_LENGTH = 128

# Bump whenever retrieval, disambiguation, exclusion, or rollup rules change (invalidates cache).
PIPELINE_RULES_VERSION = "m3-rules-2026-12-02-r2"

# Clinical OMOP domains eligible for terminology grounding (excludes Note/Meas Value/Metadata/etc.).
CLINICAL_OMOP_DOMAINS: tuple[OMOPDomain, ...] = (
    OMOPDomain.CONDITION,
    OMOPDomain.DRUG,
    OMOPDomain.MEASUREMENT,
    OMOPDomain.PROCEDURE,
    OMOPDomain.OBSERVATION,
)
CLINICAL_OMOP_DOMAIN_VALUES: tuple[str, ...] = tuple(d.value for d in CLINICAL_OMOP_DOMAINS)

ROLE_ENV_VARS: dict[str, str] = {
    ADMIN_ROLE: "CLINICALPRISM_ADMIN_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_RO.value: "CLINICALPRISM_RO_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value: "CLINICALPRISM_ABLATION1_RO_PASSWORD",
}


class ResolutionMode(StrEnum):
    """M3 resolution mode supporting M6 Ablation #2 arm switching."""

    CHAMPION = "CHAMPION"
    HYBRID_TOP1_NO_ROLLUP = "HYBRID_TOP1_NO_ROLLUP"


@dataclass(frozen=True, slots=True)
class TerminologyDatabaseConfig:
    """PostgreSQL connection settings without embedded plaintext credentials."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = DEFAULT_DB_NAME
    admin_role: str = ADMIN_ROLE
    ro_role: str = PostgresReadOnlyRole.CLINICALPRISM_RO.value

    def conninfo(self, user: str, password: str | None = None, dbname: str | None = None) -> str:
        """Build a libpq connection string safely via psycopg.conninfo.make_conninfo."""
        kwargs: dict[str, str | int] = {
            "host": self.host,
            "port": self.port,
            "dbname": dbname or self.dbname,
            "user": user,
        }
        if password is not None:
            kwargs["password"] = password
        return make_conninfo(**kwargs)


@dataclass(frozen=True, slots=True)
class RRFConfig:
    """Locked M3 Weighted RRF, capped frequency prior, and HNSW/trigram scan parameters."""

    w_lex: float = 0.60
    w_sem: float = 0.40
    rrf_k: int = 60
    prior_cap: float = 0.0003
    cohort_size: int = 11_804
    top_k_lexical: int = 30
    top_k_semantic: int = 30
    hnsw_overfetch: int = 45
    hnsw_ef_search: int = 64
    trigram_threshold_tier1: float = 0.25
    word_similarity_threshold_tier1: float = 0.55
    trigram_threshold_tier2: float = 0.35
    tier1_lex_floor: float = 0.45
    tier1_cos_floor: float = 0.72
    tier1_pure_sem_floor: float = 0.80


@dataclass(frozen=True, slots=True)
class TerminologyConfig:
    """Top-level configuration bundle for Milestone M3 terminology resolution."""

    db: TerminologyDatabaseConfig = TerminologyDatabaseConfig()
    rrf: RRFConfig = RRFConfig()
    model_id: str = SAPBERT_MODEL_ID
    model_revision: str = SAPBERT_MODEL_REVISION
    embedding_dim: int = SAPBERT_EMBEDDING_DIM
    pooling_method: str = SAPBERT_POOLING_METHOD
    max_token_length: int = SAPBERT_MAX_TOKEN_LENGTH
    batch_size: int = 64
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    # DOC-03 §3 canonical Procedure depth rule: min_levels_of_separation <= 3
    procedure_min_levels_limit: int = 3
    pipeline_rules_version: str = PIPELINE_RULES_VERSION
    cache_path: Path | None = DEFAULT_CACHE_PATH


def get_role_password(role: str, keychain_service: str = KEYCHAIN_SERVICE) -> str | None:
    """Retrieve a role password from runtime environment or macOS Keychain."""
    env_var = ROLE_ENV_VARS.get(role)
    if env_var:
        env_value = os.environ.get(env_var)
        if env_value:
            return env_value

    result = subprocess.run(
        [
            "security",
            "find-generic-password",
            "-s",
            keychain_service,
            "-a",
            role,
            "-w",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        password = result.stdout.strip()
        return password or None
    return None


def require_role_password(role: str, keychain_service: str = KEYCHAIN_SERVICE) -> str:
    """Retrieve a role password strictly read-only, failing loudly if missing."""
    password = get_role_password(role, keychain_service=keychain_service)
    if password is None:
        raise RuntimeError(
            f"Password for role '{role}' not found in env var or macOS Keychain "
            f"(service='{keychain_service}')."
        )
    return password
