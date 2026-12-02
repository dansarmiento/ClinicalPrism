"""Configuration, schema allowlists, and ablation switches for engine/orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from psycopg.conninfo import make_conninfo

from engine.contracts import PostgresReadOnlyRole
from engine.terminology.config import (
    DEFAULT_DB_NAME,
    KEYCHAIN_SERVICE,
    MANIFESTS_DIR,
    ROLE_ENV_VARS,
    get_role_password,
    require_role_password,
)

M4_CALIBRATION_MANIFEST_PATH = MANIFESTS_DIR / "m4_explain_calibration.json"

# Exact 11 analytics_mart tables matching C3 manifests/semantic_metadata_catalog.yaml.
ANALYTICS_MART_ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "mart_patient_summary",
        "mart_encounters",
        "mart_conditions",
        "mart_measurements",
        "mart_drug_exposures",
        "mart_procedures",
        "mart_observations",
        "mart_person_time_monthly",
        "mart_clinical_eras",
        "mart_active_concepts",
        "dq_audit_summary",
    }
)

# Strict 4-table C3 parity for vocab.* (rejects concept_embeddings & unreferenced tables).
VOCAB_ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "concept",
        "concept_ancestor",
        "concept_relationship",
        "concept_synonym",
    }
)

# Exact 17 populated OMOP CDM v5.4 tables (permitted ONLY under Ablation #1 Arm A).
OMOP_CDM_ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "care_site",
        "cdm_source",
        "condition_era",
        "condition_occurrence",
        "death",
        "device_exposure",
        "drug_era",
        "drug_exposure",
        "location",
        "measurement",
        "observation",
        "observation_period",
        "payer_plan_period",
        "person",
        "procedure_occurrence",
        "provider",
        "visit_occurrence",
    }
)

LARGE_EVENT_MART_TABLES: frozenset[str] = frozenset(
    {
        "analytics_mart.mart_measurements",
        "analytics_mart.mart_conditions",
        "analytics_mart.mart_drug_exposures",
        "analytics_mart.mart_encounters",
        "analytics_mart.mart_procedures",
        "analytics_mart.mart_observations",
        "analytics_mart.mart_clinical_eras",
        "omop_cdm.measurement",
        "omop_cdm.condition_occurrence",
        "omop_cdm.drug_exposure",
        "omop_cdm.visit_occurrence",
        "omop_cdm.procedure_occurrence",
        "omop_cdm.observation",
        "omop_cdm.condition_era",
        "omop_cdm.drug_era",
        "omop_cdm.device_exposure",
    }
)

SMALL_SUMMARY_MART_TABLES: frozenset[str] = frozenset(
    {
        "analytics_mart.mart_patient_summary",
        "analytics_mart.mart_person_time_monthly",
        "analytics_mart.mart_active_concepts",
        "analytics_mart.dq_audit_summary",
        "omop_cdm.person",
        "omop_cdm.observation_period",
        "omop_cdm.death",
        "omop_cdm.care_site",
        "omop_cdm.location",
        "omop_cdm.provider",
        "omop_cdm.cdm_source",
    }
)

ALWAYS_BLOCKED_SEQ_SCAN_TABLES: frozenset[str] = frozenset(
    {
        "vocab.concept",
        "vocab.concept_ancestor",
        "vocab.concept_relationship",
        "vocab.concept_synonym",
    }
)


class SchemaTargetArm(StrEnum):
    """M6 Ablation #1 schema target switch (governed marts vs. raw OMOP CDM)."""

    ARM_B_ANALYTICS_MART = "ARM_B_ANALYTICS_MART"
    ARM_A_RAW_OMOP_CDM = "ARM_A_RAW_OMOP_CDM"


class SafetyGateArm(StrEnum):
    """M6 Ablation #3 safety gate & reflective retry switch."""

    ARM_C_FULL_4_LAYER_REFLECTIVE = "ARM_C_FULL_4_LAYER_REFLECTIVE"
    ARM_B_SYNTAX_RUNTIME_RETRY_ONLY = "ARM_B_SYNTAX_RUNTIME_RETRY_ONLY"
    ARM_A_SINGLE_SHOT = "ARM_A_SINGLE_SHOT"


class SQLGenerationMode(StrEnum):
    """Stage 4 SQL generation strategy switch."""

    DETERMINISTIC_FIRST = "DETERMINISTIC_FIRST"
    LLM_PRIMARY = "LLM_PRIMARY"
    DETERMINISTIC_ONLY = "DETERMINISTIC_ONLY"


class StatisticalComputeArm(StrEnum):
    """M6 Ablation #5 switch: pure SQL aggregates vs. SQL extract + Python statistical compute."""

    ARM_B_SQL_PLUS_PYTHON_STATS = "ARM_B_SQL_PLUS_PYTHON_STATS"
    ARM_A_PURE_SQL_ONLY = "ARM_A_PURE_SQL_ONLY"


@dataclass(frozen=True, slots=True)
class OrchestratorDatabaseConfig:
    """PostgreSQL 18 connection and read-only session guardrail settings."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = DEFAULT_DB_NAME
    keychain_service: str = KEYCHAIN_SERVICE
    expected_statement_timeout: str = "15s"
    expected_lock_timeout: str = "5s"
    expected_work_mem: str = "32MB"

    def expected_search_path(self, role: PostgresReadOnlyRole) -> str:
        """Return the exact expected PostgreSQL search_path for a read-only role."""
        if role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO:
            return "analytics_mart, omop_cdm, vocab"
        return "analytics_mart, vocab"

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
class ExplainCostGateConfig:
    """Layer 3 EXPLAIN (FORMAT JSON) cost and plan red-flag thresholds."""

    max_total_cost: float = 320_000.0
    max_nested_loop_rows: int = 100_000
    max_estimated_plan_rows: int = 100_000
    concept_seq_scan_row_floor: int = 5_000

    def __post_init__(self) -> None:
        if self.max_total_cost <= 0.0:
            raise ValueError("max_total_cost must be positive.")
        if self.max_nested_loop_rows <= 0:
            raise ValueError("max_nested_loop_rows must be positive.")
        if self.max_estimated_plan_rows <= 0:
            raise ValueError("max_estimated_plan_rows must be positive.")
        if self.concept_seq_scan_row_floor < 0:
            raise ValueError("concept_seq_scan_row_floor must be non-negative.")


def load_calibrated_explain_config(path: Path | None = None) -> ExplainCostGateConfig:
    """Load calibrated EXPLAIN thresholds from manifests/m4_explain_calibration.json if present."""
    manifest_path = path or M4_CALIBRATION_MANIFEST_PATH
    if not manifest_path.exists():
        return ExplainCostGateConfig()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    thresholds = payload.get("calibrated_thresholds") or {}
    defaults = ExplainCostGateConfig()
    return ExplainCostGateConfig(
        max_total_cost=float(thresholds.get("max_total_cost", defaults.max_total_cost)),
        max_nested_loop_rows=int(
            thresholds.get("max_nested_loop_rows", defaults.max_nested_loop_rows)
        ),
        max_estimated_plan_rows=int(
            thresholds.get("max_estimated_plan_rows", defaults.max_estimated_plan_rows)
        ),
        concept_seq_scan_row_floor=int(
            thresholds.get("concept_seq_scan_row_floor", defaults.concept_seq_scan_row_floor)
        ),
    )


@dataclass(frozen=True, slots=True)
class OrchestratorAblationConfig:
    """Switchboard governing M6 Ablation #1, Ablation #3, Ablation #5, and SQL generation mode."""

    schema_arm: SchemaTargetArm = SchemaTargetArm.ARM_B_ANALYTICS_MART
    safety_arm: SafetyGateArm = SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE
    statistical_arm: StatisticalComputeArm = StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS
    sql_generation_mode: SQLGenerationMode = SQLGenerationMode.DETERMINISTIC_FIRST
    executed_role: PostgresReadOnlyRole | None = None

    def __post_init__(self) -> None:
        expected_role = (
            PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
            if self.schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else PostgresReadOnlyRole.CLINICALPRISM_RO
        )
        if self.executed_role is None:
            object.__setattr__(self, "executed_role", expected_role)
        elif self.executed_role != expected_role:
            raise ValueError(
                f"Role {self.executed_role.value!r} is incompatible with schema_arm "
                f"{self.schema_arm.value!r}; expected {expected_role.value!r}."
            )

    @property
    def effective_role(self) -> PostgresReadOnlyRole:
        """Resolved read-only PostgreSQL role for the active schema arm."""
        assert self.executed_role is not None
        return self.executed_role

    @property
    def max_attempts(self) -> int:
        """Maximum Layer 1-4 execution/retry attempts permitted by Ablation #3 arm."""
        return 1 if self.safety_arm == SafetyGateArm.ARM_A_SINGLE_SHOT else 3

    @property
    def enforce_clinical_ast_hygiene(self) -> bool:
        """Whether Layer 1 enforces DOC-04 clinical hygiene (CROSS JOIN, SELECT *, NULLIF)."""
        return self.safety_arm == SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE

    @property
    def enable_explain_gate(self) -> bool:
        """Whether Layer 3 EXPLAIN (FORMAT JSON) gate is active."""
        return self.safety_arm == SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE

    @property
    def enable_sanity_gate(self) -> bool:
        """Whether Layer 4 post-execution semantic sanity gate is active."""
        return self.safety_arm == SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE

    @property
    def enable_statistical_compute(self) -> bool:
        """Whether Stage 5B deterministic statistical compute (engine/analytics) is active."""
        return self.statistical_arm == StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS

    def allowed_tables_by_schema(self) -> dict[str, frozenset[str]]:
        """Return exact schema -> table allowlist for the active Ablation #1 arm."""
        allowed: dict[str, frozenset[str]] = {
            "analytics_mart": ANALYTICS_MART_ALLOWED_TABLES,
            "vocab": VOCAB_ALLOWED_TABLES,
        }
        if self.schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM:
            allowed["omop_cdm"] = OMOP_CDM_ALLOWED_TABLES
        return allowed


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    """Top-level configuration bundle for Milestone M4 orchestration & safety gate."""

    db: OrchestratorDatabaseConfig = field(default_factory=OrchestratorDatabaseConfig)
    explain: ExplainCostGateConfig = field(default_factory=load_calibrated_explain_config)
    ablation: OrchestratorAblationConfig = field(default_factory=OrchestratorAblationConfig)
    tier1_row_limit: int = 5_000
    tier2_row_limit: int = 50_000
    tier2_max_row_limit: int = 100_000
    procedure_min_levels_limit: int = 3
    synthea_max_observation_date: str = "2026-12-01"

    def __post_init__(self) -> None:
        if not (0 < self.tier1_row_limit <= 5_000):
            raise ValueError("tier1_row_limit must be in (0, 5000].")
        if not (0 < self.tier2_row_limit <= self.tier2_max_row_limit <= 100_000):
            raise ValueError("tier2_row_limit must be in (0, tier2_max_row_limit <= 100000].")
        if self.procedure_min_levels_limit <= 0:
            raise ValueError("procedure_min_levels_limit must be positive.")


__all__ = [
    "ALWAYS_BLOCKED_SEQ_SCAN_TABLES",
    "ANALYTICS_MART_ALLOWED_TABLES",
    "LARGE_EVENT_MART_TABLES",
    "M4_CALIBRATION_MANIFEST_PATH",
    "OMOP_CDM_ALLOWED_TABLES",
    "ROLE_ENV_VARS",
    "SMALL_SUMMARY_MART_TABLES",
    "VOCAB_ALLOWED_TABLES",
    "ExplainCostGateConfig",
    "OrchestratorAblationConfig",
    "OrchestratorConfig",
    "OrchestratorDatabaseConfig",
    "SQLGenerationMode",
    "SafetyGateArm",
    "SchemaTargetArm",
    "StatisticalComputeArm",
    "get_role_password",
    "load_calibrated_explain_config",
    "require_role_password",
]
