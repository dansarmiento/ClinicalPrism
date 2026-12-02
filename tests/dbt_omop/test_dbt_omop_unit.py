"""Offline unit and contract tests for Milestone M2 (`data_platform/dbt_omop/`)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from data_platform.dbt_omop import cli as dbt_cli
from data_platform.dbt_omop.catalog_validator import load_semantic_catalog
from data_platform.dbt_omop.config import DBT_PROJECT_DIR, MANIFESTS_DIR, DbtDatabaseConfig
from data_platform.dbt_omop.dq_emitter import (
    REQUIRED_BLOCKING_DBT_TESTS,
    _verify_dbt_run_results,
    rollup_overall_status,
)
from data_platform.dbt_omop.manifest_updater import (
    compute_index_inventory_hash,
    resolve_dbt_version,
    resolve_git_sha,
    update_environment_manifest,
)
from engine.contracts import (
    DatabaseSchema,
    DQAuditSummary,
    DQStatus,
    EnvironmentManifest,
    KahnCheckResult,
    KahnDQCategory,
)


def _sample_check(status: DQStatus, check_id: str = "chk_1") -> KahnCheckResult:
    return KahnCheckResult(
        check_id=check_id,
        category=KahnDQCategory.CONFORMANCE,
        description="sample check",
        table_name="omop_cdm.person",
        status=status,
        violated_row_count=1 if status != DQStatus.PASS else 0,
        total_row_count=100,
    )


def test_rollup_overall_status_honest_precedence() -> None:
    """FAIL > WARN > PASS honest glass-box rollup."""
    assert rollup_overall_status([_sample_check(DQStatus.PASS)]) == DQStatus.PASS
    assert (
        rollup_overall_status(
            [_sample_check(DQStatus.PASS, "c1"), _sample_check(DQStatus.WARN, "c2")]
        )
        == DQStatus.WARN
    )
    assert (
        rollup_overall_status(
            [
                _sample_check(DQStatus.PASS, "c1"),
                _sample_check(DQStatus.WARN, "c2"),
                _sample_check(DQStatus.FAIL, "c3"),
            ]
        )
        == DQStatus.FAIL
    )


def test_dbt_profiles_no_plaintext_passwords_and_zero_seeds() -> None:
    """profiles.yml must use env_var() only; dbt_project.yml must have zero bulk seeds."""
    profiles_text = (DBT_PROJECT_DIR / "profiles.yml").read_text(encoding="utf-8")
    profiles = yaml.safe_load(profiles_text)
    target_name = profiles["clinicalprism"]["target"]
    dev_cfg = profiles["clinicalprism"]["outputs"][target_name]
    assert dev_cfg["password"] == "{{ env_var('CLINICALPRISM_ADMIN_PASSWORD') }}"
    assert "env_var('CLINICALPRISM_ADMIN_PASSWORD')" in profiles_text

    dbt_project_text = (DBT_PROJECT_DIR / "dbt_project.yml").read_text(encoding="utf-8")
    assert "seed-paths" not in dbt_project_text
    seeds_dir = DBT_PROJECT_DIR / "seeds"
    if seeds_dir.exists():
        assert list(seeds_dir.rglob("*.csv")) == []


def test_index_inventory_hash_deterministic() -> None:
    """Index inventory hash is order-independent and deterministic."""
    rows_a = [
        ("analytics_mart", "mart_conditions", "xpk_mart_conditions", "CREATE UNIQUE INDEX ..."),
        ("omop_cdm", "person", "xpk_person", "CREATE UNIQUE INDEX ..."),
    ]
    rows_b = list(reversed(rows_a))
    assert compute_index_inventory_hash(rows_a) == compute_index_inventory_hash(rows_b)


def test_clean_tree_guard_refuses_dirty_manifest_update(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """update_environment_manifest without --allow-dirty fails loudly on dirty git tree."""
    monkeypatch.setattr(
        "data_platform.dbt_omop.manifest_updater.is_git_worktree_dirty",
        lambda: True,
    )
    with pytest.raises(RuntimeError, match="dirty git worktree"):
        update_environment_manifest(
            DbtDatabaseConfig(),
            tmp_path / "environment_manifest.json",
            allow_dirty=False,
        )


def test_resolve_git_sha_raises_on_git_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_git_sha must fail loudly rather than emitting a 40-zero sentinel."""
    monkeypatch.setattr(
        "data_platform.dbt_omop.manifest_updater.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=["git", "rev-parse", "HEAD"],
            returncode=128,
            stdout="",
            stderr="fatal: not a git repository",
        ),
    )
    with pytest.raises(RuntimeError, match="git rev-parse HEAD"):
        resolve_git_sha()


def test_verify_dbt_run_results_rejects_compile_and_partial_runs(tmp_path: Path) -> None:
    """dq_emitter must reject `dbt compile` outputs and missing blocking dbt tests."""
    compile_path = tmp_path / "compile_results.json"
    compile_path.write_text(
        json.dumps({"args": {"which": "compile"}, "results": []}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="dbt build"):
        _verify_dbt_run_results(compile_path)

    partial_path = tmp_path / "partial_results.json"
    partial_path.write_text(
        json.dumps(
            {
                "args": {"which": "build"},
                "results": [
                    {
                        "unique_id": (
                            "test.clinicalprism_omop.assert_all_persons_have_observation_period"
                        ),
                        "status": "pass",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="missing required passing blocking dbt tests"):
        _verify_dbt_run_results(partial_path)

    full_path = tmp_path / "full_results.json"
    full_path.write_text(
        json.dumps(
            {
                "args": {"which": "build"},
                "results": [
                    {
                        "unique_id": f"test.clinicalprism_omop.{name}",
                        "status": "pass",
                    }
                    for name in sorted(REQUIRED_BLOCKING_DBT_TESTS)
                ],
            }
        ),
        encoding="utf-8",
    )
    _verify_dbt_run_results(full_path)


def test_cli_emit_dq_exits_nonzero_when_c2_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI emit-dq fails non-zero when C2 overall_status is FAIL."""
    failing_dq = DQAuditSummary(
        audit_id="dq-fail-test",
        executed_at=datetime.now(UTC),
        manifest_id="env-manifest-m2-test",
        overall_status=DQStatus.FAIL,
        kahn_checks=(_sample_check(DQStatus.FAIL, "conformance_fail"),),
    )
    monkeypatch.setattr(dbt_cli, "emit_dq_audit_summary", lambda *a, **kw: failing_dq)
    with pytest.raises(RuntimeError, match="overall_status is FAIL"):
        dbt_cli.main(["emit-dq"])


def test_c3_semantic_catalog_yaml_validates_strictly() -> None:
    """manifests/semantic_metadata_catalog.yaml validates cleanly against C3."""
    catalog = load_semantic_catalog(MANIFESTS_DIR / "semantic_metadata_catalog.yaml")
    mart_tables = {
        t.table_name for t in catalog.tables if t.schema_name == DatabaseSchema.ANALYTICS_MART
    }
    vocab_tables = {t.table_name for t in catalog.tables if t.schema_name == DatabaseSchema.VOCAB}
    assert mart_tables == {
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
    assert vocab_tables == {
        "concept",
        "concept_ancestor",
        "concept_relationship",
        "concept_synonym",
    }
    assert all(
        t.schema_name not in {DatabaseSchema.OMOP_CDM, DatabaseSchema.SYNTHEA_RAW}
        for t in catalog.tables
    )
    assert len(catalog.canonical_kpis) >= 5
    assert len(catalog.allowed_join_graph) >= 12
    assert len(catalog.synthea_coverage_boundaries) >= 6


def test_c2_and_c1_manifests_validate_if_present() -> None:
    """Emitted C1 and C2 manifests validate against Pydantic contracts."""
    c1_path = MANIFESTS_DIR / "environment_manifest.json"
    c1 = EnvironmentManifest.model_validate_json(c1_path.read_text(encoding="utf-8"))
    assert c1.dbt_version == resolve_dbt_version()
    assert c1.dbt_version != "unconfigured"
    assert c1.created_at <= datetime.now(UTC)

    c2_path = MANIFESTS_DIR / "dq_audit_summary.json"
    c2 = DQAuditSummary.model_validate_json(c2_path.read_text(encoding="utf-8"))
    assert c2.manifest_id == c1.manifest_id
    assert not any(c.status == DQStatus.FAIL for c in c2.kahn_checks)
