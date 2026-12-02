"""Configuration and macOS Keychain lookup for Milestone M2 dbt_omop execution."""

from __future__ import annotations

import getpass
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from psycopg.conninfo import make_conninfo

from engine.contracts import PostgresReadOnlyRole

REPO_ROOT = Path(__file__).resolve().parents[2]
DBT_PROJECT_DIR = Path(__file__).resolve().parent
MANIFESTS_DIR = REPO_ROOT / "manifests"

KEYCHAIN_SERVICE = "clinicalprism-postgres"
ADMIN_ROLE = "clinicalprism_admin"
DEFAULT_DB_NAME = "clinicalprism"

ISOLATED_SCHEMAS: tuple[str, ...] = (
    "synthea_raw",
    "vocab",
    "omop_cdm",
    "analytics_mart",
)

ROLE_ENV_VARS: dict[str, str] = {
    ADMIN_ROLE: "CLINICALPRISM_ADMIN_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_RO.value: "CLINICALPRISM_RO_PASSWORD",
    PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value: "CLINICALPRISM_ABLATION1_RO_PASSWORD",
}


@dataclass(frozen=True, slots=True)
class DbtDatabaseConfig:
    """PostgreSQL connection settings without embedded plaintext credentials."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = DEFAULT_DB_NAME
    superuser: str = getpass.getuser()
    admin_role: str = ADMIN_ROLE
    ro_role: str = PostgresReadOnlyRole.CLINICALPRISM_RO.value
    ablation1_ro_role: str = PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value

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
