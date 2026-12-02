"""Offline unit tests for Milestone M1 ingest SQL specs, CLI builders, and manifest helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from psycopg import sql

import data_platform.ingest.manifest as manifest_mod
from data_platform.ingest.athena import (
    ATHENA_TABLE_FILES,
    build_athena_copy_sql,
    validate_athena_directory,
)
from data_platform.ingest.audit import (
    DOMAIN_SPEC_BY_TABLE,
    EXPECTED_LAYER2_COMPOSITE_INDEXES,
    build_active_dictionary_baseline_sql,
    build_domain_unmapped_audit_sql,
    compute_active_dictionary_baseline,
    extract_plan_index_names,
    extract_plan_node_types,
)
from data_platform.ingest.config import (
    SQL_DIR,
    DatabaseConfig,
    SyntheaConfig,
    ensure_role_password,
)
from data_platform.ingest.indexes import compute_index_inventory_hash, vacuum_analyze_tables
from data_platform.ingest.manifest import build_environment_manifest, emit_environment_manifest
from data_platform.ingest.synthea import (
    SYNTHEA_TABLES,
    build_synthea_command,
    build_synthea_copy_sql,
    download_synthea_jar,
)
from engine.contracts import DatabaseSchema, PostgresReadOnlyRole


def _render_sql(composed: sql.Composed) -> str:
    return composed.as_string(None)


def test_sql_ddl_table_counts_and_zero_foreign_keys() -> None:
    """Verify exact table counts, TEMP revokes, qualified PK checks, and zero cross-table FKs."""
    sql_00 = (SQL_DIR / "00_bootstrap_admin_privileges.sql").read_text(encoding="utf-8")
    sql_01 = (SQL_DIR / "01_synthea_raw_ddl.sql").read_text(encoding="utf-8")
    sql_02 = (SQL_DIR / "02_omop_vocab_ddl.sql").read_text(encoding="utf-8")
    sql_03 = (SQL_DIR / "03_omop_cdm_ddl.sql").read_text(encoding="utf-8")
    sql_04 = (SQL_DIR / "04_post_load_indexes.sql").read_text(encoding="utf-8")

    assert "CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA vocab;" in sql_00
    assert "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA vocab;" in sql_00
    assert "ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin" in sql_00
    assert "REVOKE TEMP ON DATABASE clinicalprism FROM PUBLIC;" in sql_00
    assert (
        "REVOKE TEMP ON DATABASE clinicalprism FROM clinicalprism_ro, clinicalprism_ablation1_ro;"
        in sql_00
    )

    assert "connamespace = 'vocab'::regnamespace" in sql_04
    assert "connamespace = 'omop_cdm'::regnamespace" in sql_04

    synthea_tables = re.findall(r"CREATE TABLE IF NOT EXISTS synthea_raw\.(\w+)", sql_01)
    assert tuple(synthea_tables) == SYNTHEA_TABLES
    assert len(synthea_tables) == 18

    vocab_tables = re.findall(r"CREATE TABLE IF NOT EXISTS vocab\.(\w+)", sql_02)
    assert len(vocab_tables) == 10
    assert "source_to_concept_map" in vocab_tables

    omop_tables = re.findall(r"CREATE TABLE IF NOT EXISTS omop_cdm\.(\w+)", sql_03)
    assert len(omop_tables) == 29

    for label, text in (("02", sql_02), ("03", sql_03), ("04", sql_04)):
        sql_no_comments = re.sub(r"--[^\n]*", "", text)
        assert not re.search(r"\bFOREIGN\s+KEY\b", sql_no_comments, re.IGNORECASE), (
            f"Unexpected FOREIGN KEY in {label}"
        )


def test_layer2_strict_doc01_column_order_and_layer4_vocab_trgm() -> None:
    """Layer 2 indexes strictly follow (*_concept_id, *_date, person_id) and Layer 4 uses vocab."""
    sql_04 = (SQL_DIR / "04_post_load_indexes.sql").read_text(encoding="utf-8")
    normalized = " ".join(sql_04.split())

    for table, index_name, cols_spec in EXPECTED_LAYER2_COMPOSITE_INDEXES:
        expected_fragment = (
            f"CREATE INDEX IF NOT EXISTS {index_name} ON omop_cdm.{table} {cols_spec}"
        )
        assert expected_fragment in normalized, f"Missing Layer 2 index spec: {expected_fragment}"

    assert "USING gin (concept_name vocab.gin_trgm_ops)" in normalized
    assert "USING gin (concept_synonym_name vocab.gin_trgm_ops)" in normalized


def test_synthea_command_disables_fhir_and_pins_seeds(tmp_path: Path) -> None:
    """Synthea CLI explicitly disables FHIR/CCDA/JSON and pins -s 42 -cs 42 -r."""
    cfg = SyntheaConfig()
    cmd = build_synthea_command(
        tmp_path / "synthea-with-dependencies-3.3.0.jar",
        tmp_path / "tier2_10k",
        10000,
        cfg,
    )
    assert "-s" in cmd and cmd[cmd.index("-s") + 1] == "42"
    assert "-cs" in cmd and cmd[cmd.index("-cs") + 1] == "42"
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == "20261201"
    assert "-p" in cmd and cmd[cmd.index("-p") + 1] == "10000"
    assert "--exporter.csv.export=true" in cmd
    assert "--exporter.fhir.export=false" in cmd
    assert "--exporter.hospital.fhir.export=false" in cmd
    assert "--exporter.practitioner.fhir.export=false" in cmd
    assert "--exporter.ccda.export=false" in cmd
    assert "--exporter.json.export=false" in cmd
    assert cmd[-1] == "Massachusetts"


def test_download_synthea_jar_rejects_sha256_mismatch(tmp_path: Path) -> None:
    """Pinned JAR SHA-256 verification fails loudly on tampered/mismatched JAR."""
    bad_jar = tmp_path / "synthea.jar"
    bad_jar.write_bytes(b"corrupted jar bytes")
    cfg = SyntheaConfig(jar_path=bad_jar)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_synthea_jar(cfg)


def test_conninfo_escaping_and_rotate_env_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """make_conninfo escapes special password chars and rotate=True rejects env overrides."""
    dsn = DatabaseConfig().conninfo(user="clinicalprism_ro", password="p w=1'quote")
    assert "user=clinicalprism_ro" in dsn
    assert "password='p w=1\\'quote'" in dsn

    monkeypatch.setenv("CLINICALPRISM_RO_PASSWORD", "override-secret")
    with pytest.raises(ValueError, match="Cannot rotate password"):
        ensure_role_password("clinicalprism_ro", rotate=True)


def test_synthea_and_athena_copy_sql_safeguards() -> None:
    """Verify COPY SQL syntax including Athena QUOTE E'\\b' safeguard."""
    syn_sql = _render_sql(build_synthea_copy_sql("patients", ("Id", "BIRTHDATE")))
    assert syn_sql == (
        'COPY "synthea_raw"."patients" ("Id", "BIRTHDATE") '
        "FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')"
    )

    ath_sql = _render_sql(build_athena_copy_sql("concept", ("concept_id", "concept_name")))
    assert ath_sql == (
        'COPY "vocab"."concept" ("concept_id", "concept_name") '
        r"FROM STDIN WITH (FORMAT csv, DELIMITER E'\t', HEADER true, QUOTE E'\b', NULL '')"
    )


def test_athena_uses_9_csv_files_and_preflight_validation(tmp_path: Path) -> None:
    """Athena loader expects 9 `.csv` files, extracts release, and rejects CPT4/MedDRA."""
    assert len(ATHENA_TABLE_FILES) == 9
    assert all(filename.endswith(".csv") for _, filename in ATHENA_TABLE_FILES)
    assert all(table != "source_to_concept_map" for table, _ in ATHENA_TABLE_FILES)

    for _, filename in ATHENA_TABLE_FILES:
        (tmp_path / filename).write_text("col1\tcol2\n1\t2\n", encoding="utf-8")

    (tmp_path / "VOCABULARY.csv").write_text(
        "\n".join(
            [
                "vocabulary_id\tvocabulary_name\tvocabulary_reference\t"
                "vocabulary_version\tvocabulary_concept_id",
                "None\tOMOP Standardized Vocabularies\thttp://www.ohdsi.org\t"
                "v5.0 2025-11-01\t44819096",
                "SNOMED\tSNOMED\t\t\t44819097",
                "RxNorm\tRxNorm\t\t\t44819104",
                "LOINC\tLOINC\t\t\t44819102",
                "CVX\tCVX\t\t\t44819130",
                "UCUM\tUCUM\t\t\t44819107",
                "RxNorm Extension\tRxNorm Extension\t\t\t44819232",
                "ATC\tATC\t\t\t44819117",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    valid = validate_athena_directory(tmp_path)
    assert valid.is_valid
    assert valid.omop_vocab_release == "v5.0 2025-11-01"
    assert valid.forbidden_vocabularies_found == ()

    with (tmp_path / "VOCABULARY.csv").open("a", encoding="utf-8") as handle:
        handle.write("CPT4\tCPT4\t\t\t44819100\n")
    invalid_cpt4 = validate_athena_directory(tmp_path)
    assert not invalid_cpt4.is_valid
    assert invalid_cpt4.forbidden_vocabularies_found == ("CPT4",)

    (tmp_path / "DRUG_STRENGTH.csv").unlink()
    missing_file = validate_athena_directory(tmp_path)
    assert not missing_file.is_valid
    assert "DRUG_STRENGTH.csv" in missing_file.missing_files


def test_index_inventory_hash_is_order_independent() -> None:
    """Hash over pg_indexes rows is deterministic and invariant to input ordering."""
    rows_a = [
        ("vocab", "concept", "idx_b", "CREATE INDEX idx_b ON vocab.concept (concept_code)"),
        (
            "omop_cdm",
            "measurement",
            "idx_a",
            "CREATE INDEX idx_a ON omop_cdm.measurement (person_id)",
        ),
    ]
    rows_b = list(reversed(rows_a))
    hash_a = compute_index_inventory_hash(rows_a)
    hash_b = compute_index_inventory_hash(rows_b)
    assert hash_a == hash_b
    assert re.fullmatch(r"^[0-9a-f]{64}$", hash_a)


def test_vacuum_analyze_requires_autocommit() -> None:
    """VACUUM ANALYZE helper enforces autocommit=True and rejects transactional connections."""

    class _FakeCursor:
        def __init__(self, executed: list[str]) -> None:
            self._executed = executed

        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, query: sql.Composed) -> None:
            self._executed.append(query.as_string(None))

    class _FakeConn:
        def __init__(self, *, autocommit: bool) -> None:
            self.autocommit = autocommit
            self.executed: list[str] = []

        def cursor(self) -> _FakeCursor:
            return _FakeCursor(self.executed)

    tx_conn = _FakeConn(autocommit=False)
    with pytest.raises(RuntimeError, match="autocommit=True"):
        vacuum_analyze_tables(tx_conn, [("vocab", "concept")])  # type: ignore[arg-type]

    auto_conn = _FakeConn(autocommit=True)
    result = vacuum_analyze_tables(
        auto_conn,  # type: ignore[arg-type]
        [("vocab", "concept"), ("synthea_raw", "patients")],
    )
    assert result == ("vocab.concept", "synthea_raw.patients")
    assert auto_conn.executed == [
        'VACUUM ANALYZE "vocab"."concept"',
        'VACUUM ANALYZE "synthea_raw"."patients"',
    ]


def test_audit_sql_is_fanout_safe_and_vocabulary_aware() -> None:
    """Audit SQL aggregates raw rows pre-join, routes SYSTEM, and separates out-of-scope."""
    cond_sql = build_domain_unmapped_audit_sql(DOMAIN_SPEC_BY_TABLE["conditions"])
    assert "GROUP BY 1, 2" in cond_sql
    assert "WHEN 'ICD10' THEN 'ICD10CM'" in cond_sql
    assert "ARRAY_AGG(DISTINCT tgt.target_concept_id)" in cond_sql
    assert "out_of_scope_vocab_rows" in cond_sql
    assert "relationship_id = 'Maps to'" in cond_sql
    assert "standard_concept = 'S'" in cond_sql
    assert "invalid_reason IS NULL" in cond_sql

    proc_sql = build_domain_unmapped_audit_sql(DOMAIN_SPEC_BY_TABLE["procedures"])
    assert "WHEN 'CDT' THEN 'CDT'" in proc_sql

    allergy_sql = build_domain_unmapped_audit_sql(DOMAIN_SPEC_BY_TABLE["allergies"])
    assert "'SNOMED|RxNorm'" in allergy_sql

    med_sql = build_domain_unmapped_audit_sql(DOMAIN_SPEC_BY_TABLE["medications"])
    assert "UNNEST(ct.mapped_concept_ids)" in med_sql

    baseline_sql = build_active_dictionary_baseline_sql()
    assert "WHEN 'ICD10' THEN 'ICD10CM'" in baseline_sql
    assert "'SNOMED|RxNorm'" in baseline_sql

    metrics = compute_active_dictionary_baseline(
        cohort_active_standard_concepts=2500,
        total_vocab_concepts=1000000,
        total_active_standard_vocab_concepts=500000,
    )
    assert metrics.search_space_reduction_vs_all_vocab_pct == pytest.approx(99.75)
    assert metrics.search_space_reduction_vs_standard_vocab_pct == pytest.approx(99.5)


def test_extract_plan_node_types_and_index_names() -> None:
    """EXPLAIN JSON walkers collect nested Node Type and Index Name entries."""
    plan = {
        "Node Type": "Limit",
        "Plans": [
            {
                "Node Type": "Bitmap Heap Scan",
                "Plans": [
                    {
                        "Node Type": "Bitmap Index Scan",
                        "Index Name": "idx_concept_name_trgm",
                    }
                ],
            }
        ],
    }
    assert extract_plan_node_types(plan) == ("Limit", "Bitmap Heap Scan", "Bitmap Index Scan")
    assert extract_plan_index_names(plan) == ("idx_concept_name_trgm",)


def test_emit_environment_manifest_refuses_dirty_tree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """emit_environment_manifest fails loudly on a dirty git worktree unless allow_dirty=True."""
    monkeypatch.setattr(manifest_mod, "is_git_worktree_dirty", lambda: True)
    with pytest.raises(RuntimeError, match="dirty git worktree"):
        emit_environment_manifest(
            DatabaseConfig(),
            tmp_path / "environment_manifest.json",
            allow_dirty=False,
        )


def test_build_environment_manifest_validates_against_c1() -> None:
    """Frozen C1 manifest builder targets PG 18 and strict Law 3 allowed_schemas."""
    manifest = build_environment_manifest(
        postgres_major_version=18,
        omop_vocab_release="v5.0 2025-11-01",
        postgres_index_inventory_hash="a" * 64,
        cohort_tier_size=10000,
        git_sha="1234abc",
        python_version="3.12.16",
    )
    assert manifest.postgres_major_version == 18
    assert manifest.dbt_version == "unconfigured"
    assert manifest.read_only_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert manifest.allowed_schemas == (DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB)
