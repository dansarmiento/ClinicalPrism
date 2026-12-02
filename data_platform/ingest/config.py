"""Configuration and macOS Keychain secret management for ClinicalPrism ingestion."""

from __future__ import annotations

import getpass
import os
import secrets
import subprocess
from dataclasses import dataclass
from pathlib import Path

from psycopg.conninfo import make_conninfo

from engine.contracts import PostgresReadOnlyRole

REPO_ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = Path(__file__).resolve().parent / "sql"
MANIFESTS_DIR = REPO_ROOT / "manifests"
RAW_DATA_DIR = REPO_ROOT / "data_platform" / "raw_data"

KEYCHAIN_SERVICE = "clinicalprism-postgres"
ADMIN_ROLE = "clinicalprism_admin"
DEFAULT_DB_NAME = "clinicalprism"

ALL_MANAGED_ROLES: tuple[str, ...] = (
    ADMIN_ROLE,
    PostgresReadOnlyRole.CLINICALPRISM_RO.value,
    PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value,
)

ROLE_ENV_VARS: dict[str, str] = {
    ADMIN_ROLE: "CLINICALPRISM_ADMIN_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_RO.value: "CLINICALPRISM_RO_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value: "CLINICALPRISM_ABLATION1_RO_PASSWORD",
}

DEFAULT_SYNTHEA_URL = (
    "https://github.com/synthetichealth/synthea/releases/download/"
    "v3.3.0/synthea-with-dependencies.jar"
)
DEFAULT_JAVA_BIN = Path("/opt/homebrew/opt/openjdk@17/bin/java")


@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    """PostgreSQL connection settings without embedded plaintext credentials."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = DEFAULT_DB_NAME
    superuser: str = getpass.getuser()
    admin_role: str = ADMIN_ROLE
    ro_role: str = PostgresReadOnlyRole.CLINICALPRISM_RO.value
    ablation1_ro_role: str = PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value
    psql_bin: str = "/opt/homebrew/opt/postgresql@18/bin/psql"

    def conninfo(self, user: str, password: str | None = None, dbname: str | None = None) -> str:
        """Build a libpq connection string safely via psycopg.conninfo.make_conninfo."""
        target_db = dbname or self.dbname
        kwargs: dict[str, str | int] = {
            "host": self.host,
            "port": self.port,
            "dbname": target_db,
            "user": user,
        }
        if password is not None:
            kwargs["password"] = password
        return make_conninfo(**kwargs)


@dataclass(frozen=True, slots=True)
class SyntheaConfig:
    """Pinned Synthea v3.3.0 generation parameters."""

    version: str = "3.3.0"
    seed: int = 42
    clinician_seed: int = 42
    reference_date: str = "20261201"
    geography: str = "Massachusetts"
    jar_url: str = DEFAULT_SYNTHEA_URL
    jar_path: Path = RAW_DATA_DIR / "tools" / "synthea-with-dependencies-3.3.0.jar"
    expected_jar_sha256: str = "8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445"
    base_dir: Path = RAW_DATA_DIR / "synthea"
    java_bin: Path = DEFAULT_JAVA_BIN
    max_heap: str = "4g"


@dataclass(frozen=True, slots=True)
class AthenaConfig:
    """Scoped OHDSI Athena vocabulary validation settings."""

    raw_dir: Path = RAW_DATA_DIR / "athena"
    required_vocabularies: tuple[str, ...] = (
        "SNOMED",
        "RxNorm",
        "LOINC",
        "CVX",
        "UCUM",
        "RxNorm Extension",
        "ATC",
    )
    forbidden_vocabularies: tuple[str, ...] = ("CPT4", "MedDRA")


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
            f"(service='{keychain_service}'). Run `clinicalprism-ingest bootstrap` first."
        )
    return password


def ensure_role_password(
    role: str,
    keychain_service: str = KEYCHAIN_SERVICE,
    *,
    rotate: bool = False,
) -> str:
    """Return an existing role password or generate and store a new one in macOS Keychain."""
    env_var = ROLE_ENV_VARS.get(role)
    if rotate and env_var and os.environ.get(env_var):
        raise ValueError(
            f"Cannot rotate password for role '{role}' while environment override "
            f"'{env_var}' is set."
        )

    if not rotate:
        existing = get_role_password(role, keychain_service=keychain_service)
        if existing is not None:
            return existing

    if env_var and os.environ.get(env_var):
        return os.environ[env_var]

    generated = secrets.token_urlsafe(32)
    result = subprocess.run(
        [
            "security",
            "add-generic-password",
            "-U",
            "-s",
            keychain_service,
            "-a",
            role,
            "-w",
            generated,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to store Keychain password for role '{role}': {result.stderr.strip()}"
        )
    return generated
