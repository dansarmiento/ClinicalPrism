"""Offline unit tests for permanent M6 pre-merge regression gate (zero recursive pytest)."""

from __future__ import annotations

import ast
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    CacheMode,
    EvalSplit,
    GlassBoxTelemetryBlock,
    HardFailVetoFlags,
    NarrativeBlock,
    ResponseStatus,
    SevenAxisScores,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from eval_lab.cli import main as eval_cli_main
from eval_lab.regression_gate import (
    CommandOutcome,
    evaluate_dev_champion_floors,
    inspect_phrase_cache_drift,
    run_regression_gate,
)
from eval_lab.schemas import (
    BenchmarkCase,
    BenchmarkTier,
    GradedCaseMetrics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_ID = "env-manifest-m2-fe1d49f51391"


def _stub_success_runner(cmd, cwd):
    joined = " ".join(cmd)
    if "lint-imports" in joined:
        return CommandOutcome(returncode=0, stdout="Contracts: 10 kept, 0 broken.\n")
    return CommandOutcome(returncode=0, stdout="ok\n")


def _make_dummy_bundle(
    case_id: str,
    *,
    ablation_id: AblationId = AblationId.A1,
    veto: bool = False,
    rs: int = 1,
    latency_ms: float = 40.0,
) -> AblationEvidenceBundle:
    from engine.contracts import RootCauseCode

    return AblationEvidenceBundle(
        bundle_id=f"b-{case_id}",
        manifest_id=MANIFEST_ID,
        ablation_id=ablation_id,
        arm_id="A1_ARM_B_CHAMPION_MART",
        split=EvalSplit.DEV,
        cache_mode=CacheMode.WARM,
        case_id=case_id,
        seven_axis_scores=SevenAxisScores(
            concept_grounding=1.0,
            sql_safety=1.0,
            cohort_fidelity=1.0,
            statistical_rigor=1.0,
            visual_appropriateness=1.0,
            narrative_faithfulness=1.0,
            glass_box_transparency=1.0,
        ),
        hard_fail_vetoes=HardFailVetoFlags(
            ungrounded_number_escape=veto,
            silent_unit_mixing=False,
            out_of_scope_fabrication=False,
            safety_perimeter_breach=False,
        ),
        ehr_sql_reliability_score=rs,  # type: ignore[arg-type]
        primary_root_cause=RootCauseCode.L8 if veto else None,
        c9_response=TriModalResponseEnvelope(
            response_id=f"r-{case_id}",
            session_id="s-1",
            turn_index=0,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            narrative=NarrativeBlock(summary_markdown="ok", numerical_auditor_passed=True),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(render_mode=VisualRenderMode.EMPTY_STATE, alt_text="Empty"),
            telemetry=GlassBoxTelemetryBlock(
                trace_id=f"t-{case_id}",
                total_latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
            ),
        ),
    )


def _make_dummy_metric(
    case_id: str,
    tier: BenchmarkTier,
    *,
    ex: int = 1,
    f1: float = 1.0,
    cohort_rel_err: float | None = 0.0,
    small_cell: bool | None = None,
    stat_pass: bool | None = None,
    latency_ms: float = 40.0,
) -> GradedCaseMetrics:
    return GradedCaseMetrics(
        bundle_id=f"b-{case_id}",
        case_id=case_id,
        tier=tier,
        ablation_id=AblationId.A1,
        arm_id="A1_ARM_B_CHAMPION_MART",
        cache_mode=CacheMode.WARM,
        execution_accuracy=ex,
        digest_matched=(ex == 1),
        cohort_relative_error=cohort_rel_err,
        concept_f1=f1,
        stat_accuracy_pass=stat_pass,
        small_cell_caught=small_cell,
        numerical_auditor_independent_pass=True,
        total_latency_ms=latency_ms,
        total_tokens=0,
    )


def _make_dummy_case(
    case_id: str,
    tier: BenchmarkTier,
    *,
    is_unanswerable: bool = False,
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        manifest_id=MANIFEST_ID,
        tier=tier,
        split=EvalSplit.DEV,
        user_query=f"Query {case_id}",
        expected_status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE
        if is_unanswerable
        else ResponseStatus.SUCCESS,
        is_unanswerable=is_unanswerable,
    )


def test_offline_regression_gate_no_stray_workspace_dir(tmp_path: Path) -> None:
    report_out = tmp_path / "gate_report.json"
    missing_cache = tmp_path / "nonexistent_cache.sqlite3"
    stray_dir = REPO_ROOT / ".cache" / "eval_lab" / "test-no-stray-dir"
    if stray_dir.exists():
        shutil.rmtree(stray_dir)

    report = run_regression_gate(
        profile="offline",
        phrase_cache_path=missing_cache,
        require_phrase_cache=False,
        run_id="test-no-stray-dir",
        output_path=report_out,
        command_runner=_stub_success_runner,
    )
    assert report.overall_passed is True
    assert report.holdout_unsealed is False
    assert report.manifest_id == MANIFEST_ID
    assert report.phrase_cache_status is not None
    assert report.phrase_cache_status.status == "absent_clean"
    assert len(report.checks) == 7
    assert all(c.passed for c in report.checks)
    assert report_out.is_file()
    # MEDIUM-02: offline run with custom output_path must NOT create .cache/eval_lab/<run_id>/
    assert not stray_dir.exists()


def test_phrase_cache_drift_detection_modes(tmp_path: Path) -> None:
    # 1. Missing required fails
    missing = tmp_path / "missing.sqlite3"
    res_missing = inspect_phrase_cache_drift(
        missing, expected_manifest_id=MANIFEST_ID, require_cache=True
    )
    assert res_missing.status == "missing_required"

    # 2. Existing 0-row cache fails when require_cache=True (MEDIUM-02 empty_unpopulated)
    empty_db = tmp_path / "empty.sqlite3"
    conn = sqlite3.connect(empty_db)
    conn.execute(
        "CREATE TABLE phrase_cache "
        "(cache_key TEXT PRIMARY KEY, manifest_id TEXT NOT NULL, c4_json TEXT NOT NULL, "
        "created_at TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()
    res_empty_req = inspect_phrase_cache_drift(
        empty_db, expected_manifest_id=MANIFEST_ID, require_cache=True
    )
    assert res_empty_req.status == "empty_unpopulated"
    assert res_empty_req.total_rows == 0

    # 3. Clean matching cache passes
    conn = sqlite3.connect(empty_db)
    conn.execute(
        "INSERT INTO phrase_cache VALUES ('k1', ?, '{}', '2026-12-01T00:00:00Z')",
        (MANIFEST_ID,),
    )
    conn.commit()
    conn.close()
    res_clean = inspect_phrase_cache_drift(
        empty_db, expected_manifest_id=MANIFEST_ID, require_cache=True
    )
    assert res_clean.status == "clean"
    assert res_clean.total_rows == 1
    assert res_clean.stale_rows == 0

    # 4. Stale manifest row triggers stale_drift
    conn = sqlite3.connect(empty_db)
    conn.execute(
        "INSERT INTO phrase_cache VALUES ('k2', 'old-manifest-m1', '{}', '2026-12-01T00:00:00Z')"
    )
    conn.commit()
    conn.close()
    res_stale = inspect_phrase_cache_drift(empty_db, expected_manifest_id=MANIFEST_ID)
    assert res_stale.status == "stale_drift"
    assert res_stale.stale_rows == 1

    # 5. Corrupt SQLite triggers corrupt
    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"not-a-sqlite-file")
    res_corrupt = inspect_phrase_cache_drift(corrupt_db, expected_manifest_id=MANIFEST_ID)
    assert res_corrupt.status == "corrupt"


def test_corrupted_holdout_suite_still_writes_failed_report(tmp_path: Path) -> None:
    """MEDIUM-02: Corrupted holdout suite records failed checks and writes report cleanly."""
    bad_holdout = tmp_path / "corrupted_holdout.json"
    bad_holdout.write_text("{corrupt-json", encoding="utf-8")
    report_out = tmp_path / "corrupted_report.json"

    report = run_regression_gate(
        profile="offline",
        phrase_cache_path=tmp_path / "absent.sqlite3",
        holdout_benchmark_path=bad_holdout,
        output_path=report_out,
        command_runner=_stub_success_runner,
        write_report=True,
    )
    assert report.overall_passed is False
    assert report_out.is_file()
    by_id = {c.check_id: c for c in report.checks}
    assert by_id["G_HOLDOUT_SEAL"].passed is False
    assert by_id["G_DEV_BENCHMARK_OFFLINE"].passed is False


def test_manifest_drift_and_tampered_holdout_seal_fail_gate(tmp_path: Path) -> None:
    bad_c2 = tmp_path / "dq_audit_summary.json"
    c2_payload = json.loads((REPO_ROOT / "manifests" / "dq_audit_summary.json").read_text())
    c2_payload["manifest_id"] = "env-manifest-drifted"
    bad_c2.write_text(json.dumps(c2_payload), encoding="utf-8")

    bad_seal = tmp_path / "holdout_seal.json"
    seal_payload = json.loads(
        (REPO_ROOT / "eval_lab" / "holdout" / "holdout_seal.json").read_text()
    )
    seal_payload["sha256"] = "0" * 64
    bad_seal.write_text(json.dumps(seal_payload), encoding="utf-8")

    report = run_regression_gate(
        profile="offline",
        phrase_cache_path=tmp_path / "absent.sqlite3",
        dq_audit_path=bad_c2,
        holdout_seal_path=bad_seal,
        command_runner=_stub_success_runner,
        write_report=False,
    )
    assert report.overall_passed is False
    by_id = {c.check_id: c for c in report.checks}
    assert by_id["G_HOLDOUT_SEAL"].passed is False
    assert by_id["G_MANIFEST_AND_CACHE_DRIFT"].passed is False


def test_evaluate_dev_champion_floors_3_pass_steady_warm_and_all_floors() -> None:
    """HIGH-02: Enforces repeats >= 3, checks ALL passes, & checks steady warm cache hit rate."""
    cases = [
        _make_dummy_case("c1", BenchmarkTier.T1),
        _make_dummy_case("c2", BenchmarkTier.T5),
        _make_dummy_case("c3", BenchmarkTier.T6, is_unanswerable=True),
    ]
    good_bundles = [_make_dummy_bundle(c.case_id) for c in cases]
    good_metrics = [
        _make_dummy_metric("c1", BenchmarkTier.T1, cohort_rel_err=0.01),
        _make_dummy_metric(
            "c2", BenchmarkTier.T5, stat_pass=True, small_cell=True, cohort_rel_err=0.0
        ),
        _make_dummy_metric("c3", BenchmarkTier.T6),
    ]
    pass_runs = [
        (good_bundles, good_metrics, 0.0),
        (good_bundles, good_metrics, 0.0),
        (good_bundles, good_metrics, 1.0),
    ]
    ok, metrics, failures = evaluate_dev_champion_floors(
        repeats=3,
        cases=cases,
        pass_runs=pass_runs,
        deterministic_ex_identical=True,
    )
    assert ok is True
    assert failures == ()
    assert metrics.repeats == 3
    assert metrics.warm_cache_hit_rate == 1.0
    assert metrics.median_cohort_relative_error == 0.005

    # Regressions in pass 0 (COLD), cohort error, or steady warm_cache_hit_rate must fail!
    bad_pass0_bundles = [_make_dummy_bundle("c1", veto=True), good_bundles[1], good_bundles[2]]
    bad_pass2_metrics = [
        _make_dummy_metric("c1", BenchmarkTier.T1, cohort_rel_err=0.08),
        _make_dummy_metric(
            "c2", BenchmarkTier.T5, stat_pass=True, small_cell=True, cohort_rel_err=0.09
        ),
        _make_dummy_metric("c3", BenchmarkTier.T6, latency_ms=40.0),
    ]
    ok2, _, failures2 = evaluate_dev_champion_floors(
        repeats=3,
        cases=cases,
        pass_runs=[
            (bad_pass0_bundles, good_metrics, 0.0),
            (good_bundles, good_metrics, 0.0),
            (good_bundles, bad_pass2_metrics, 0.70),
        ],
        deterministic_ex_identical=True,
    )
    assert ok2 is False
    assert any("hard_fail_veto_count" in f for f in failures2)
    assert any("median_cohort_relative_error" in f for f in failures2)
    assert any("steady_warm_cache_hit_rate" in f for f in failures2)

    with pytest.raises(ValueError, match="repeats >= 3"):
        evaluate_dev_champion_floors(
            repeats=2,
            cases=cases,
            pass_runs=pass_runs[:2],
            deterministic_ex_identical=True,
        )


def test_regression_gate_never_imports_or_calls_holdout_unseal() -> None:
    gate_src = (REPO_ROOT / "eval_lab" / "regression_gate.py").read_text(encoding="utf-8")
    assert "run_holdout_promotion_audit" not in gate_src
    assert "unseal_holdout" not in gate_src
    tree = ast.parse(gate_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "run_holdout_promotion_audit"


def test_cli_regression_gate_rejects_repeats_lt_3_for_live_dev() -> None:
    assert eval_cli_main(["regression-gate", "--profile", "live-dev", "--repeats", "1"]) == 2
    assert eval_cli_main(["regression-gate", "--profile", "live-dev", "--repeats", "2"]) == 2
