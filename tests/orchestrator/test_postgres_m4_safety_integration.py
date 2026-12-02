"""Live PostgreSQL 18 integration tests for Milestone M4 4-Layer Safety Gate (`-m postgres`)."""

from __future__ import annotations

import json

import psycopg
import pytest

from engine.contracts import CohortSanityStatus, PostgresReadOnlyRole, SQLFailureBucket
from engine.orchestrator.calibration import CALIBRATION_QUERIES
from engine.orchestrator.config import (
    M4_CALIBRATION_MANIFEST_PATH,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SafetyGateArm,
    SchemaTargetArm,
    load_calibrated_explain_config,
)
from engine.orchestrator.safety_gate import (
    FourLayerSafetyGate,
    PostgresExecutionBackend,
    analyze_explain_plan,
    validate_sql_ast,
)

pytestmark = pytest.mark.postgres


def test_live_clinicalprism_ro_session_perimeter_and_row_truncation() -> None:
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with PostgresExecutionBackend(cfg) as backend:
        info = backend.verify_session_perimeter()
        assert info["current_user"] == PostgresReadOnlyRole.CLINICALPRISM_RO.value
        assert info["default_transaction_read_only"].casefold() == "on"
        assert info["statement_timeout"] == "15s"
        assert info["lock_timeout"] == "5s"
        assert info["work_mem"] == "32MB"
        assert info["search_path"] == "analytics_mart, vocab"

        # Verify streaming server-side cursor fetchmany(limit + 1) truncation on 11,804 patients
        gate = FourLayerSafetyGate(cfg, backend)
        outcome = gate.execute_with_retries(
            "SELECT person_id, gender_name, age_years "
            "FROM analytics_mart.mart_patient_summary ORDER BY person_id LIMIT 100",
            enforced_row_limit=10,
        )
        assert outcome.succeeded is True
        assert outcome.tabular_result is not None
        assert outcome.tabular_result.row_count == 10
        assert outcome.tabular_result.truncated is True
        assert outcome.receipts[0].row_count == 10
        assert outcome.receipts[0].enforced_row_limit == 10

        # Live PG permission denial if someone bypasses Layer 1 directly against synthea_raw
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            backend.execute_readonly("SELECT COUNT(*) FROM synthea_raw.patients", row_limit=10)


def test_live_layer3_explain_calibration_separates_canonical_from_pathological() -> None:
    assert M4_CALIBRATION_MANIFEST_PATH.exists(), "Run calibrate-explain --write-manifest first."
    manifest = json.loads(M4_CALIBRATION_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest["measurements"]) == 11

    cfg = OrchestratorConfig()
    sec_only = OrchestratorAblationConfig(
        schema_arm=cfg.ablation.schema_arm,
        safety_arm=SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
    )
    with PostgresExecutionBackend(cfg) as backend:
        gate = FourLayerSafetyGate(cfg, backend)

        for spec in CALIBRATION_QUERIES:
            if spec.category == "canonical":
                ast_res = validate_sql_ast(spec.sql_text, ablation=cfg.ablation)
                assert ast_res.passed is True, f"{spec.query_name} failed AST: {ast_res.violations}"
                outcome = gate.execute_with_retries(
                    spec.sql_text,
                    enforced_row_limit=spec.enforced_row_limit,
                )
                assert outcome.succeeded is True, (
                    f"Canonical query {spec.query_name} unexpectedly failed: {outcome.attempts}"
                )
                assert outcome.tabular_result is not None
                assert outcome.receipts[0].explain_plan is not None
            else:
                # Independently verify Layer 3 EXPLAIN blocks every pathological probe!
                assert validate_sql_ast(spec.sql_text, ablation=sec_only).passed is True
                raw_plan = backend.explain_json(spec.sql_text)
                checked = analyze_explain_plan(
                    raw_plan,
                    explain_config=cfg.explain,
                    enforced_row_limit=spec.enforced_row_limit,
                )
                assert checked.passed is False, (
                    f"Pathological query {spec.query_name} should have been blocked at Layer 3!"
                )
                assert checked.hard_rejections


def test_live_ablation1_arm_a_opt_in_role_and_synthea_raw_lockdown() -> None:
    cfg = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM),
    )
    with PostgresExecutionBackend(cfg) as backend:
        info = backend.verify_session_perimeter()
        assert info["current_user"] == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value
        assert info["default_transaction_read_only"].casefold() == "on"
        assert info["search_path"] == "analytics_mart, omop_cdm, vocab"

        gate = FourLayerSafetyGate(cfg, backend)
        ok = gate.execute_with_retries(
            "SELECT COUNT(DISTINCT p.person_id) AS person_count FROM omop_cdm.person AS p",
            enforced_row_limit=5_000,
        )
        assert ok.succeeded is True
        assert ok.tabular_result is not None
        assert ok.tabular_result.rows[0][0] == 11_804

        blocked = gate.execute_with_retries(
            "SELECT COUNT(*) AS n FROM synthea_raw.patients",
            enforced_row_limit=5_000,
        )
        assert blocked.succeeded is False
        assert blocked.receipts[0].failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR


def test_live_audit_security_seq_scan_and_nan_sanity_remediation() -> None:
    cfg = OrchestratorConfig()
    with PostgresExecutionBackend(cfg) as backend:
        gate_c = FourLayerSafetyGate(cfg, backend)

        # 1. CRITICAL-01: XML export + ::regclass blocked at Layer 1 across ALL arms
        xml_attack = (
            "SELECT table_to_xml_and_xmlschema('vocab.vocabulary'::regclass, true, false, '')"
        )
        for arm in (
            SafetyGateArm.ARM_A_SINGLE_SHOT,
            SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
            SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
        ):
            g = FourLayerSafetyGate(
                OrchestratorConfig(ablation=OrchestratorAblationConfig(safety_arm=arm)),
                backend,
            )
            out = g.execute_with_retries(xml_attack, enforced_row_limit=100)
            assert out.succeeded is False
            assert out.receipts[0].failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR

        # 2. CRITICAL-02: COALESCE(mc.condition_concept_id, 0) blocked at BOTH Layer 1 & Layer 3
        bad_cond_sql = (
            "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
            "FROM analytics_mart.mart_conditions AS mc "
            "WHERE COALESCE(mc.condition_concept_id, 0) = 201826"
        )
        out_l1 = gate_c.execute_with_retries(bad_cond_sql, enforced_row_limit=5_000)
        assert out_l1.succeeded is False
        assert any("NON_SARGABLE_CONCEPT_ID_FILTER" in v for v in out_l1.receipts[0].ast_violations)

        live_plan = backend.explain_json(bad_cond_sql)
        l3_check = analyze_explain_plan(
            live_plan, explain_config=cfg.explain, enforced_row_limit=5_000
        )
        assert l3_check.passed is False
        assert any("CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART" in r for r in l3_check.hard_rejections)

        # 3. HIGH-03: Live PostgreSQL 'NaN'::numeric caught by Layer 4 EMPTY_OR_NULL_ANOMALY!
        nan_sql = (
            "SELECT 'NaN'::numeric AS mean_value FROM analytics_mart.mart_patient_summary LIMIT 1"
        )
        out_nan = gate_c.execute_with_retries(nan_sql, enforced_row_limit=100)
        assert out_nan.succeeded is False
        assert out_nan.receipts[0].ast_passed is True
        assert out_nan.receipts[0].cohort_sanity_status == CohortSanityStatus.FAILED
        assert out_nan.receipts[0].failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY

        # Under Arm B (Layer 4 SKIPPED), NaN is safely coerced to None with diagnostic metadata
        gate_b = FourLayerSafetyGate(
            OrchestratorConfig(
                ablation=OrchestratorAblationConfig(
                    safety_arm=SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY
                )
            ),
            backend,
        )
        out_nan_b = gate_b.execute_with_retries(nan_sql, enforced_row_limit=100)
        assert out_nan_b.succeeded is True
        assert out_nan_b.tabular_result is not None
        assert out_nan_b.tabular_result.rows == ((None,),)
        assert out_nan_b.tabular_result.non_finite_columns == ("mean_value",)
