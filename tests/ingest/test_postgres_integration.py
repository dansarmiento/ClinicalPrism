"""Live PostgreSQL 18 integration tests for Milestone M1 (`pytest -m postgres`)."""

from __future__ import annotations

import json
from typing import Any

import psycopg
import pytest

from data_platform.ingest.audit import (
    DOMAIN_AUDIT_SPECS,
    EXPECTED_LAYER2_COMPOSITE_INDEXES,
    compute_m1_baseline_audit,
    run_explain_analyze_checks,
)
from data_platform.ingest.bootstrap import verify_bootstrap_state
from data_platform.ingest.config import (
    MANIFESTS_DIR,
    AthenaConfig,
    DatabaseConfig,
    require_role_password,
)
from data_platform.ingest.indexes import compute_index_inventory_hash, fetch_index_inventory
from data_platform.ingest.synthea import SYNTHEA_TABLES
from engine.contracts import DatabaseSchema, EnvironmentManifest, PostgresReadOnlyRole

pytestmark = pytest.mark.postgres


def _connect_role(
    role: str,
    db_config: DatabaseConfig,
    *,
    autocommit: bool = False,
) -> psycopg.Connection:
    password = require_role_password(role)
    return psycopg.connect(
        db_config.conninfo(
            user=role,
            password=password,
            dbname=db_config.dbname,
        ),
        autocommit=autocommit,
    )


def _assert_role_write_and_temp_denied(db_config: DatabaseConfig, role: str) -> None:
    """Prove dual-layer denial: ReadOnlySqlTransaction default & InsufficientPrivilege in RW."""
    with _connect_role(role, db_config) as conn:
        write_probes = (
            "CREATE TEMP TABLE _m1_tmp_probe (id int)",
            "CREATE TABLE public._m1_forbidden (id int)",
            "CREATE TABLE vocab._m1_forbidden (id int)",
            "CREATE TABLE omop_cdm._m1_forbidden (id int)",
            "CREATE TABLE analytics_mart._m1_forbidden (id int)",
            "INSERT INTO vocab.domain VALUES ('_X', '_X', 999999)",
        )
        # 1. Default transaction mode enforces default_transaction_read_only = on
        for probe_sql in write_probes:
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute(probe_sql)
            conn.rollback()

        # 2. Bypassing session read-only GUC via BEGIN READ WRITE MUST STILL fail on RBAC
        for probe_sql in write_probes:
            conn.execute("BEGIN READ WRITE")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(probe_sql)
            conn.rollback()


def _normalize_audit_for_parity(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip volatile timestamp and execution_time_ms fields for deterministic parity check."""
    normalized = json.loads(json.dumps(payload))
    normalized.pop("generated_at", None)
    for check in normalized.get("vocab_explain_analyze_checks", []):
        check.pop("execution_time_ms", None)
    return normalized


def test_pg18_four_schemas_extensions_temp_and_default_acls() -> None:
    """Verify PG 18, 4-schema ownership, extensions, TEMP revokes, and exact aclexplode ACLs."""
    db_config = DatabaseConfig()
    summary = verify_bootstrap_state(db_config)

    assert summary.server_major_version == 18
    assert summary.database == "clinicalprism"
    assert summary.extensions == {"pg_trgm": "vocab", "vector": "vocab"}
    assert summary.schema_owners == {
        "analytics_mart": "clinicalprism_admin",
        "omop_cdm": "clinicalprism_admin",
        "synthea_raw": "clinicalprism_admin",
        "vocab": "clinicalprism_admin",
    }
    assert summary.default_acl_count >= 3
    assert summary.table_counts_by_schema["omop_cdm"] == 29
    assert summary.table_counts_by_schema["synthea_raw"] == 18
    with _connect_role(db_config.ro_role, db_config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'vocab'
                  AND table_name = 'concept_embeddings'
            )
            """
        )
        has_concept_embeddings = bool(cur.fetchone()[0])
    expected_vocab_tables = 11 if has_concept_embeddings else 10
    assert summary.table_counts_by_schema["vocab"] == expected_vocab_tables
    assert summary.table_counts_by_schema["analytics_mart"] in {0, 11}

    with _connect_role(db_config.admin_role, db_config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                n.nspname AS schema_name,
                pg_get_userbyid(acl.grantee) AS grantee,
                acl.privilege_type
            FROM pg_default_acl AS d
            JOIN pg_namespace AS n ON n.oid = d.defaclnamespace
            CROSS JOIN LATERAL aclexplode(d.defaclacl) AS acl
            WHERE d.defaclrole = 'clinicalprism_admin'::regrole
            """
        )
        default_acls = {(row[0], row[1], row[2]) for row in cur.fetchall()}
        assert default_acls == {
            ("analytics_mart", "clinicalprism_ro", "SELECT"),
            ("vocab", "clinicalprism_ro", "SELECT"),
            ("analytics_mart", "clinicalprism_ablation1_ro", "SELECT"),
            ("omop_cdm", "clinicalprism_ablation1_ro", "SELECT"),
            ("vocab", "clinicalprism_ablation1_ro", "SELECT"),
        }

        for grantee in ("public", "clinicalprism_ro", "clinicalprism_ablation1_ro"):
            cur.execute(
                "SELECT has_schema_privilege(%s, 'public', 'USAGE')",
                (grantee,),
            )
            assert cur.fetchone()[0] is False
            cur.execute(
                "SELECT has_schema_privilege(%s, 'public', 'CREATE')",
                (grantee,),
            )
            assert cur.fetchone()[0] is False
            cur.execute(
                "SELECT has_database_privilege(%s, 'clinicalprism', 'TEMP')",
                (grantee,),
            )
            assert cur.fetchone()[0] is False


def test_clinicalprism_ro_privilege_isolation_and_gucs() -> None:
    """Verify `clinicalprism_ro` GUCs, allowed `vocab`/`analytics_mart`, and dual write blocks."""
    db_config = DatabaseConfig()
    with _connect_role(db_config.ro_role, db_config) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW default_transaction_read_only")
            assert cur.fetchone()[0] == "on"
            cur.execute("SHOW statement_timeout")
            assert cur.fetchone()[0] == "15s"
            cur.execute("SHOW lock_timeout")
            assert cur.fetchone()[0] == "5s"
            cur.execute("SHOW work_mem")
            assert cur.fetchone()[0] == "32MB"
            cur.execute("SHOW search_path")
            assert cur.fetchone()[0] == "analytics_mart, vocab"

            cur.execute(
                "SELECT has_schema_privilege('clinicalprism_ro', 'analytics_mart', 'USAGE')"
            )
            assert cur.fetchone()[0] is True
            cur.execute("SELECT has_schema_privilege('clinicalprism_ro', 'vocab', 'USAGE')")
            assert cur.fetchone()[0] is True
            cur.execute("SELECT has_schema_privilege('clinicalprism_ro', 'synthea_raw', 'USAGE')")
            assert cur.fetchone()[0] is False
            cur.execute("SELECT has_schema_privilege('clinicalprism_ro', 'omop_cdm', 'USAGE')")
            assert cur.fetchone()[0] is False
            cur.execute(
                "SELECT COUNT(*) FROM vocab.concept WHERE concept_name % 'type 2 diabetes mellitus'"
            )
            assert int(cur.fetchone()[0]) >= 1
            cur.execute("SELECT similarity('diabetes', 'diabetes'), '[1,2,3]'::vector")
            sim_val, vec_val = cur.fetchone()
            assert float(sim_val) == pytest.approx(1.0)
            assert str(vec_val) == "[1,2,3]"

        for forbidden_sql in (
            "SELECT 1 FROM synthea_raw.patients LIMIT 1",
            "SELECT 1 FROM omop_cdm.person LIMIT 1",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(forbidden_sql)
            conn.rollback()

    _assert_role_write_and_temp_denied(db_config, db_config.ro_role)


def test_clinicalprism_ablation1_ro_privilege_isolation_and_gucs() -> None:
    """Verify `clinicalprism_ablation1_ro` permits `omop_cdm` while isolating `synthea_raw`."""
    db_config = DatabaseConfig()
    with _connect_role(db_config.ablation1_ro_role, db_config) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW default_transaction_read_only")
            assert cur.fetchone()[0] == "on"
            cur.execute("SHOW statement_timeout")
            assert cur.fetchone()[0] == "15s"
            cur.execute("SHOW lock_timeout")
            assert cur.fetchone()[0] == "5s"
            cur.execute("SHOW work_mem")
            assert cur.fetchone()[0] == "32MB"
            cur.execute("SHOW search_path")
            assert cur.fetchone()[0] == "analytics_mart, omop_cdm, vocab"

            cur.execute(
                "SELECT has_schema_privilege("
                "'clinicalprism_ablation1_ro', 'analytics_mart', 'USAGE')"
            )
            assert cur.fetchone()[0] is True
            cur.execute(
                "SELECT has_schema_privilege('clinicalprism_ablation1_ro', 'synthea_raw', 'USAGE')"
            )
            assert cur.fetchone()[0] is False
            cur.execute("SELECT COUNT(*) FROM vocab.concept")
            assert int(cur.fetchone()[0]) > 0
            cur.execute("SELECT COUNT(*) FROM omop_cdm.person")
            assert int(cur.fetchone()[0]) in {0, 11804}

        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT 1 FROM synthea_raw.patients LIMIT 1")
        conn.rollback()

    _assert_role_write_and_temp_denied(db_config, db_config.ablation1_ro_role)


def test_tier2_synthea_and_scoped_athena_data_integrity() -> None:
    """Verify Tier 2 10K `synthea_raw`, 9 Athena `vocab` tables, zero CPT4/MedDRA, empty CDM."""
    db_config = DatabaseConfig()
    athena_cfg = AthenaConfig()
    with _connect_role(db_config.admin_role, db_config) as conn, conn.cursor() as cur:
        for table in SYNTHEA_TABLES:
            cur.execute(f'SELECT COUNT(*) FROM synthea_raw."{table}"')
            count = int(cur.fetchone()[0])
            assert count > 0, f"synthea_raw.{table} unexpectedly empty"

        cur.execute("SELECT COUNT(*) FROM synthea_raw.patients")
        assert int(cur.fetchone()[0]) == 11804
        cur.execute("SELECT COUNT(*) FROM synthea_raw.observations")
        assert int(cur.fetchone()[0]) == 11983027

        for table in (
            "vocabulary",
            "domain",
            "concept_class",
            "relationship",
            "concept",
            "concept_relationship",
            "concept_synonym",
            "concept_ancestor",
            "drug_strength",
        ):
            cur.execute(f"SELECT COUNT(*) FROM vocab.{table}")
            assert int(cur.fetchone()[0]) > 0, f"vocab.{table} unexpectedly empty"

        cur.execute("SELECT COUNT(*) FROM vocab.source_to_concept_map")
        assert int(cur.fetchone()[0]) == 0

        cur.execute("SELECT DISTINCT vocabulary_id FROM vocab.concept")
        concept_vocabs = {row[0] for row in cur.fetchall()}
        for required_vocab in athena_cfg.required_vocabularies:
            assert required_vocab in concept_vocabs, f"Missing {required_vocab} in vocab.concept"
        for forbidden_vocab in athena_cfg.forbidden_vocabularies:
            assert forbidden_vocab not in concept_vocabs, (
                f"Forbidden {forbidden_vocab} found in vocab.concept"
            )

        cur.execute(
            "SELECT COUNT(*) FROM vocab.vocabulary WHERE vocabulary_id = ANY(%s)",
            (list(athena_cfg.forbidden_vocabularies),),
        )
        assert int(cur.fetchone()[0]) == 0

        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'omop_cdm' AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        )
        omop_tables = [row[0] for row in cur.fetchall()]
        assert len(omop_tables) == 29
        omop_counts = {}
        for table in omop_tables:
            cur.execute(f"SELECT COUNT(*) FROM omop_cdm.{table}")
            omop_counts[table] = int(cur.fetchone()[0])
        # Either M1 pre-dbt empty (all 29 == 0) or M2 populated (17 > 0, 12 == 0)
        assert sum(1 for c in omop_counts.values() if c > 0) in {0, 17}


def test_explain_analyze_vocab_index_scans_and_omop_cdm_layer2_indexes() -> None:
    """Verify pinned Index Names on `vocab` under `clinicalprism_ro` and `omop_cdm` indexes."""
    db_config = DatabaseConfig()
    checks = run_explain_analyze_checks(db_config)
    assert len(checks) == 3

    for check in checks:
        assert check.has_index_scan, f"{check.check_name} lacked an index scan: {check.node_types}"
        assert not check.has_seq_scan, (
            f"{check.check_name} fell back to Seq Scan: {check.node_types}"
        )
        assert check.matched_expected_index, (
            f"{check.check_name} expected {check.expected_index_name}, got {check.index_names}"
        )

    ancestor_check = next(c for c in checks if c.check_name == "vocab_concept_ancestor_btree")
    assert ancestor_check.descendant_count is not None and ancestor_check.descendant_count >= 100

    with _connect_role(db_config.admin_role, db_config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'omop_cdm'
            """
        )
        omop_indexes = {row[0]: row[1] for row in cur.fetchall()}

    for _table, index_name, cols_spec in EXPECTED_LAYER2_COMPOSITE_INDEXES:
        assert index_name in omop_indexes, f"Missing Layer 2 index: {index_name}"
        assert cols_spec in omop_indexes[index_name], (
            f"Layer 2 column order mismatch for {index_name}: {omop_indexes[index_name]}"
        )


def test_frozen_c1_manifest_and_m1_baseline_audit_live_parity() -> None:
    """Verify frozen C1 manifest and fanout-safe M1 baseline audit match live DB state."""
    db_config = DatabaseConfig()
    manifest_path = MANIFESTS_DIR / "environment_manifest.json"
    audit_path = MANIFESTS_DIR / "m1_baseline_audit.json"

    manifest = EnvironmentManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    live_hash = compute_index_inventory_hash(fetch_index_inventory(db_config))

    with _connect_role(db_config.admin_role, db_config) as conn, conn.cursor() as cur:
        cur.execute("SHOW server_version_num")
        pg_major = int(cur.fetchone()[0]) // 10000
        cur.execute("SELECT vocabulary_version FROM vocab.vocabulary WHERE vocabulary_id = 'None'")
        vocab_release = str(cur.fetchone()[0]).strip()

        raw_counts: dict[str, int] = {}
        for spec in DOMAIN_AUDIT_SPECS:
            cur.execute(f'SELECT COUNT(*) FROM synthea_raw."{spec.domain_table}"')
            raw_counts[spec.domain_table] = int(cur.fetchone()[0])

    assert manifest.postgres_major_version == pg_major == 18
    assert bool(manifest.dbt_version.strip())
    assert manifest.omop_vocab_release == vocab_release
    assert manifest.postgres_index_inventory_hash == live_hash
    assert manifest.cohort_tier_size == 10000
    assert manifest.read_only_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert manifest.allowed_schemas == (DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB)

    saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    by_domain = {entry["domain_table"]: entry for entry in saved_audit["domain_unmapped_baselines"]}
    assert set(by_domain) == {spec.domain_table for spec in DOMAIN_AUDIT_SPECS}
    for domain_table, expected_total in raw_counts.items():
        assert by_domain[domain_table]["total_rows"] == expected_total

    assert by_domain["medications"]["total_rows"] == 826753
    assert by_domain["medications"]["distinct_mapped_standard_concepts"] == 361
    assert by_domain["procedures"]["out_of_scope_vocab_rows"] == 133474
    assert by_domain["procedures"]["in_scope_rows"] == 1685160

    live_audit = compute_m1_baseline_audit(db_config)
    assert _normalize_audit_for_parity(saved_audit) == _normalize_audit_for_parity(live_audit)
