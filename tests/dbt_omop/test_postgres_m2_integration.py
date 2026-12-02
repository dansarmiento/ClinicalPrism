"""Live PostgreSQL 18 integration tests for Milestone M2 (`pytest -m postgres`)."""

from __future__ import annotations

import json
import re

import psycopg
import pytest

from data_platform.dbt_omop.catalog_validator import validate_catalog_live_parity
from data_platform.dbt_omop.config import (
    MANIFESTS_DIR,
    REPO_ROOT,
    DbtDatabaseConfig,
    require_role_password,
)
from data_platform.dbt_omop.explain_checks import run_m2_explain_checks
from data_platform.dbt_omop.manifest_updater import (
    compute_index_inventory_hash,
    fetch_index_inventory,
    resolve_dbt_version,
)
from engine.contracts import DQAuditSummary, DQStatus, EnvironmentManifest

pytestmark = pytest.mark.postgres

POPULATED_OMOP_CDM_TABLES: tuple[str, ...] = (
    "location",
    "care_site",
    "provider",
    "person",
    "death",
    "payer_plan_period",
    "visit_occurrence",
    "condition_occurrence",
    "drug_exposure",
    "procedure_occurrence",
    "measurement",
    "observation",
    "device_exposure",
    "observation_period",
    "condition_era",
    "drug_era",
    "cdm_source",
)

ANALYTICS_MART_TABLES: tuple[str, ...] = (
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
)

EXPECTED_OMOP_LAYER2_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_measurement_concept_date_person",
        "(measurement_concept_id, measurement_date, person_id)",
    ),
    (
        "idx_condition_concept_date_person",
        "(condition_concept_id, condition_start_date, person_id)",
    ),
    (
        "idx_drug_concept_date_person",
        "(drug_concept_id, drug_exposure_start_date, person_id)",
    ),
    (
        "idx_observation_concept_date_person",
        "(observation_concept_id, observation_date, person_id)",
    ),
    (
        "idx_procedure_concept_date_person",
        "(procedure_concept_id, procedure_date, person_id)",
    ),
    (
        "idx_visit_concept_date_person",
        "(visit_concept_id, visit_start_date, person_id)",
    ),
)


def _connect(role: str, db_config: DbtDatabaseConfig) -> psycopg.Connection:
    pw = require_role_password(role)
    return psycopg.connect(db_config.conninfo(user=role, password=pw, dbname=db_config.dbname))


def _expected_ddl_not_nulls() -> dict[str, set[str]]:
    ddl_path = REPO_ROOT / "data_platform" / "ingest" / "sql" / "03_omop_cdm_ddl.sql"
    ddl = ddl_path.read_text(encoding="utf-8")
    expected: dict[str, set[str]] = {}
    populated = set(POPULATED_OMOP_CDM_TABLES)
    for match in re.finditer(r"CREATE TABLE IF NOT EXISTS omop_cdm\.(\w+)\s*\((.*?)\);", ddl, re.S):
        tbl, body = match.group(1), match.group(2)
        if tbl in populated:
            cols = {
                line.strip().split()[0].strip('"')
                for line in body.splitlines()
                if "NOT NULL" in line
            }
            expected[tbl] = cols
    return expected


def test_omop_cdm_populated_not_null_constraints_and_layer2_indexes_preserved() -> None:
    """All 17 omop_cdm tables match OHDSI NOT NULLs, invariants, and Layer 2 indexes."""
    db_config = DbtDatabaseConfig()
    expected_nn = _expected_ddl_not_nulls()
    assert len(expected_nn) == 17

    with _connect(db_config.ablation1_ro_role, db_config) as conn, conn.cursor() as cur:
        for table in POPULATED_OMOP_CDM_TABLES:
            cur.execute(f"SELECT COUNT(*) FROM omop_cdm.{table}")
            assert int(cur.fetchone()[0]) > 0, f"omop_cdm.{table} unexpectedly empty"

        cur.execute("SELECT COUNT(*), COUNT(DISTINCT person_source_value) FROM omop_cdm.person")
        p_tot, p_uniq = cur.fetchone()
        assert int(p_tot) == int(p_uniq) == 11804

        cur.execute("SELECT COUNT(*) FROM omop_cdm.cdm_source")
        assert int(cur.fetchone()[0]) == 1

        # Verify 0 dropped OHDSI NOT NULL constraints across all 17 populated tables
        cur.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'omop_cdm'
              AND is_nullable = 'NO'
            """
        )
        live_nn: dict[str, set[str]] = {}
        for tbl_name, col_name in cur.fetchall():
            live_nn.setdefault(str(tbl_name), set()).add(str(col_name))
        for tbl_name, req_cols in expected_nn.items():
            missing = sorted(req_cols - live_nn.get(tbl_name, set()))
            assert not missing, f"Dropped NOT NULL constraints on omop_cdm.{tbl_name}: {missing}"

        # 100% of person rows have >= 1 observation_period
        cur.execute(
            """
            SELECT COUNT(*)
            FROM omop_cdm.person AS p
            LEFT JOIN omop_cdm.observation_period AS op ON op.person_id = p.person_id
            WHERE op.person_id IS NULL
            """
        )
        assert int(cur.fetchone()[0]) == 0

        # M-3: Zero Drug-domain concepts in omop_cdm.observation.observation_concept_id
        cur.execute(
            """
            SELECT COUNT(*)
            FROM omop_cdm.observation AS o
            JOIN vocab.concept AS c ON c.concept_id = o.observation_concept_id
            WHERE c.domain_id = 'Drug'
            """
        )
        assert int(cur.fetchone()[0]) == 0

        cur.execute("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'omop_cdm'")
        indexes = {row[0]: row[1] for row in cur.fetchall()}

    for idx_name, cols in EXPECTED_OMOP_LAYER2_INDEXES:
        assert idx_name in indexes
        assert cols in indexes[idx_name]


def test_analytics_mart_ro_access_tier_abc_and_antifanout_guards() -> None:
    """All 11 marts are readable by clinicalprism_ro with Dual-Key and anti-fanout guards."""
    db_config = DbtDatabaseConfig()
    with _connect(db_config.ro_role, db_config) as conn:
        with conn.cursor() as cur:
            for table in ANALYTICS_MART_TABLES:
                cur.execute(f"SELECT COUNT(*) FROM analytics_mart.{table}")
                assert int(cur.fetchone()[0]) > 0, f"analytics_mart.{table} unexpectedly empty"

            # Zero hardcoded disease boolean flags on mart_patient_summary
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'analytics_mart'
                  AND table_name = 'mart_patient_summary'
                  AND data_type = 'boolean'
                """
            )
            assert [r[0] for r in cur.fetchall()] == ["is_deceased"]

            # Locked age_band values
            cur.execute(
                """
                SELECT DISTINCT age_band
                FROM analytics_mart.mart_patient_summary
                ORDER BY age_band
                """
            )
            assert {r[0] for r in cur.fetchall()} <= {
                "0-17",
                "18-34",
                "35-49",
                "50-64",
                "65-74",
                "75+",
            }

            # Anti-fanout grain guards (Safeguard 1)
            cur.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT drug_exposure_id)
                FROM analytics_mart.mart_drug_exposures
                """
            )
            tot_drug, uniq_drug = cur.fetchone()
            assert tot_drug == uniq_drug

            # C-2: Multi-ingredient recovery via all_ingredient_concept_ids matches drug_era
            for ing_cid in (1759842, 1174888):  # clavulanate, hydrocodone
                cur.execute(
                    """
                    SELECT COUNT(DISTINCT person_id)
                    FROM analytics_mart.mart_drug_exposures
                    WHERE %s = ANY(all_ingredient_concept_ids)
                    """,
                    (ing_cid,),
                )
                mart_persons = int(cur.fetchone()[0])
                cur.execute(
                    """
                    SELECT COUNT(DISTINCT person_id)
                    FROM analytics_mart.mart_clinical_eras
                    WHERE era_domain = 'Drug'
                      AND era_concept_id = %s
                    """,
                    (ing_cid,),
                )
                era_persons = int(cur.fetchone()[0])
                assert mart_persons == era_persons > 0

            cur.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT visit_occurrence_id)
                FROM analytics_mart.mart_encounters
                """
            )
            tot_enc, uniq_enc = cur.fetchone()
            assert tot_enc == uniq_enc

            cur.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT measurement_id)
                FROM analytics_mart.mart_measurements
                """
            )
            tot_meas, uniq_meas = cur.fetchone()
            assert tot_meas == uniq_meas

            # Exactly 1 latest row per (person_id, measurement_concept_id)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT person_id, measurement_concept_id
                    FROM analytics_mart.mart_measurements
                    WHERE is_latest_per_patient_concept
                    GROUP BY person_id, measurement_concept_id
                    HAVING COUNT(*) <> 1
                ) AS dup
                """
            )
            assert int(cur.fetchone()[0]) == 0

            # Tier B stratum-month grain on mart_person_time_monthly
            cur.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT (year_month, age_band, gender_concept_id))
                FROM analytics_mart.mart_person_time_monthly
                """
            )
            tot_ptm, uniq_ptm = cur.fetchone()
            assert tot_ptm == uniq_ptm
            assert tot_ptm < 50000

            # Tier C mart_active_concepts: >95% reduction vs all & standard vocab.concept
            cur.execute("SELECT COUNT(*) FROM analytics_mart.mart_active_concepts")
            active_cnt = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM vocab.concept")
            vocab_all_cnt = int(cur.fetchone()[0])
            cur.execute(
                """
                SELECT COUNT(*)
                FROM vocab.concept
                WHERE standard_concept = 'S' AND invalid_reason IS NULL
                """
            )
            vocab_std_cnt = int(cur.fetchone()[0])
            assert (1.0 - (active_cnt / vocab_all_cnt)) > 0.95
            assert (1.0 - (active_cnt / vocab_std_cnt)) > 0.95

            cur.execute(
                """
                SELECT COUNT(*)
                FROM analytics_mart.mart_active_concepts
                WHERE descendant_person_count > 11804
                   OR descendant_person_count < direct_person_count
                """
            )
            assert int(cur.fetchone()[0]) == 0

            cur.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'analytics_mart'
                  AND tablename = 'mart_active_concepts'
                """
            )
            mac_indexes = {r[0] for r in cur.fetchall()}
            assert "idx_mart_active_concepts_name_trgm" in mac_indexes
            assert "idx_mart_active_concepts_synonym_trgm" in mac_indexes

        # Confirm clinicalprism_ro remains strictly blocked from omop_cdm & synthea_raw
        for forbidden_sql in (
            "SELECT 1 FROM omop_cdm.person LIMIT 1",
            "SELECT 1 FROM synthea_raw.patients LIMIT 1",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(forbidden_sql)
            conn.rollback()


def test_c2_dq_audit_summary_live_parity() -> None:
    """Emitted C2 DQAuditSummary matches live analytics_mart.dq_audit_summary with 0 FAIL."""
    db_config = DbtDatabaseConfig()
    dq = DQAuditSummary.model_validate_json(
        (MANIFESTS_DIR / "dq_audit_summary.json").read_text(encoding="utf-8")
    )
    assert not any(c.status == DQStatus.FAIL for c in dq.kahn_checks)
    assert dq.overall_status != DQStatus.FAIL

    with _connect(db_config.ro_role, db_config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT check_id, status, violated_row_count, total_row_count
            FROM analytics_mart.dq_audit_summary
            ORDER BY check_id
            """
        )
        live_rows = {r[0]: (r[1], int(r[2]), int(r[3])) for r in cur.fetchall()}

    emitted_rows = {
        c.check_id: (c.status.value, c.violated_row_count, c.total_row_count)
        for c in dq.kahn_checks
    }
    assert emitted_rows == live_rows
    assert "completeness_device_unmapped_rate" in emitted_rows
    assert emitted_rows["plausibility_events_outside_observation_period"][1] > 0


def test_c3_catalog_and_c1_manifest_live_parity() -> None:
    """C3 YAML catalog has 100% live schema parity and C1 matches live PG18 + dbt."""
    db_config = DbtDatabaseConfig()
    parity = validate_catalog_live_parity(
        db_config,
        MANIFESTS_DIR / "semantic_metadata_catalog.yaml",
    )
    assert parity.analytics_mart_table_count == 11
    assert parity.vocab_table_count == 4

    c1 = EnvironmentManifest.model_validate_json(
        (MANIFESTS_DIR / "environment_manifest.json").read_text(encoding="utf-8")
    )
    assert c1.dbt_version == resolve_dbt_version()
    assert c1.dbt_version != "unconfigured"
    assert c1.postgres_index_inventory_hash == compute_index_inventory_hash(
        fetch_index_inventory(db_config)
    )


def test_m2_explain_analyze_populated_index_proofs() -> None:
    """All 4 live EXPLAIN ANALYZE proofs pass with zero forbidden Seq Scans."""
    db_config = DbtDatabaseConfig()
    checks = run_m2_explain_checks(db_config)
    assert len(checks) == 4
    assert (
        checks[0].matched_descendant_count is not None and checks[0].matched_descendant_count >= 2
    )
    for check in checks:
        assert check.has_index_scan, f"{check.check_name} lacked index scan: {check.node_types}"
        assert not check.has_forbidden_seq_scan, (
            f"{check.check_name} seq-scanned {check.seq_scan_relations}"
        )
        assert check.matched_expected_indexes, (
            f"{check.check_name} expected {check.expected_indexes}, got {check.index_names}"
        )

    saved = json.loads((MANIFESTS_DIR / "m2_explain_checks.json").read_text(encoding="utf-8"))
    assert len(saved["checks"]) == 4
