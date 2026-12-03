"""Tests for M6 benchmark schemas, manifest/session/cache isolation, sealing, and leakage."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from engine.contracts import CacheMode, EvalSplit, ResponseStatus
from engine.orchestrator import DEV_CLINICAL_SQL_EXEMPLARS, AnalyticalTier, ConversationalOperation
from eval_lab import (
    BenchmarkCase,
    BenchmarkSuite,
    BenchmarkTier,
    ManifestStateIsolationController,
    check_exemplar_leakage,
    cli,
    compute_canonical_result_digest,
    create_holdout_seal,
    verify_holdout_seal,
)
from eval_lab.runner import EvaluationRunner

MANIFEST_ID = "env-manifest-m2-fe1d49f51391"


def _make_case(
    case_id: str,
    *,
    tier: BenchmarkTier = BenchmarkTier.T1,
    split: EvalSplit = EvalSplit.DEV,
    chain_id: str | None = None,
    turn_index: int = 0,
    query: str = "How many patients have asthma?",
    concept_ids: tuple[int, ...] = (317009,),
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        manifest_id=MANIFEST_ID,
        tier=tier,
        split=split,
        chain_id=chain_id,
        turn_index=turn_index,
        user_query=query,
        expected_status=ResponseStatus.SUCCESS,
        expected_operation=ConversationalOperation.NEW_ANALYSIS,
        expected_analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
        gold_concept_ids=concept_ids,
    )


def test_benchmark_schema_validation_positive_and_negative() -> None:
    c1 = _make_case("dev-t1-01")
    c2 = _make_case(
        "dev-t4-c1t1",
        tier=BenchmarkTier.T4,
        chain_id="chain-1",
        turn_index=0,
    )
    suite = BenchmarkSuite(
        suite_id="dev-suite-test",
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cases=(c1, c2),
    )
    roundtripped = BenchmarkSuite.model_validate_json(suite.model_dump_json())
    assert roundtripped == suite

    # Non-positive concept ID rejected
    with pytest.raises(ValidationError):
        _make_case("bad-cid", concept_ids=(0,))

    # Tier 4 requires chain_id; non-Tier 4 forbids chain_id
    with pytest.raises(ValidationError):
        _make_case("bad-t4", tier=BenchmarkTier.T4, chain_id=None)
    with pytest.raises(ValidationError):
        _make_case("bad-t1", tier=BenchmarkTier.T1, chain_id="chain-x")

    # Duplicate case_ids rejected
    with pytest.raises(ValidationError):
        BenchmarkSuite(
            suite_id="dup",
            manifest_id=MANIFEST_ID,
            split=EvalSplit.DEV,
            cases=(c1, c1),
        )


def test_canonical_digest_is_order_and_column_order_insensitive() -> None:
    d1 = compute_canonical_result_digest(
        ("gender_name", "patient_count"),
        (("Female", 5100), ("Male", 4900)),
    )
    d2 = compute_canonical_result_digest(
        ("patient_count", "gender_name"),
        ((4900, "Male"), (5100.0, "Female")),
    )
    assert d1 == d2


def test_isolation_controller_manifest_session_and_cache(tmp_path: Path) -> None:
    iso = ManifestStateIsolationController()
    assert iso.manifest.manifest_id == MANIFEST_ID
    iso.verify_manifest_lock(MANIFEST_ID)
    with pytest.raises(ValueError, match="Manifest drift"):
        iso.verify_manifest_lock("env-manifest-wrong")

    ws = iso.create_run_workspace(base_dir=tmp_path, run_id="unit-run")
    assert ws.run_dir.exists()
    assert ws.phrase_cache_path == tmp_path / "unit-run" / "phrase_cache.sqlite3"

    # Independent queries get distinct stores
    q1 = _make_case("dev-t1-01")
    q2 = _make_case("dev-t1-02")
    s1, st1 = iso.session_for_case(q1, arm_id="CHAMP", repeat_index=0, cache_mode=CacheMode.COLD)
    s2, st2 = iso.session_for_case(q2, arm_id="CHAMP", repeat_index=0, cache_mode=CacheMode.COLD)
    assert s1 != s2
    assert st1 is not st2

    # Tier 4 chain turns share session_id and SessionStore
    t0 = _make_case("dev-t4-c1t1", tier=BenchmarkTier.T4, chain_id="c1", turn_index=0)
    t1 = _make_case("dev-t4-c1t2", tier=BenchmarkTier.T4, chain_id="c1", turn_index=1)
    cs0, cst0 = iso.session_for_case(t0, arm_id="CHAMP", repeat_index=0, cache_mode=CacheMode.COLD)
    cs1, cst1 = iso.session_for_case(t1, arm_id="CHAMP", repeat_index=0, cache_mode=CacheMode.COLD)
    assert cs0 == cs1
    assert cst0 is cst1


def test_exemplar_leakage_detector_catches_leaks_and_passes_clean() -> None:
    clean_suite = BenchmarkSuite(
        suite_id="ho-clean",
        manifest_id=MANIFEST_ID,
        split=EvalSplit.HOLDOUT,
        cases=(
            _make_case(
                "ho-t1-01",
                split=EvalSplit.HOLDOUT,
                query="Count patients diagnosed with acute bronchitis.",
                concept_ids=(260139,),
            ),
        ),
    )
    assert check_exemplar_leakage(clean_suite).passed

    # Leak verbatim exemplar concept pair into Holdout
    leaked_ex = DEV_CLINICAL_SQL_EXEMPLARS[4]  # has 1503297 and 1308216
    assert "1503297" in leaked_ex.sql_text and "1308216" in leaked_ex.sql_text
    leaked_suite = BenchmarkSuite(
        suite_id="ho-leaked",
        manifest_id=MANIFEST_ID,
        split=EvalSplit.HOLDOUT,
        cases=(
            _make_case(
                "ho-t3-leak",
                split=EvalSplit.HOLDOUT,
                query="Compare metformin and lisinopril patients.",
                concept_ids=(1503297, 1308216),
            ),
        ),
    )
    report = check_exemplar_leakage(leaked_suite)
    assert not report.passed
    assert any("appears jointly" in v for v in report.violations)


def test_holdout_seal_tamper_detection_and_unseal_guard(tmp_path: Path) -> None:
    ho_path = tmp_path / "benchmark_holdout.json"
    seal_path = tmp_path / "holdout_seal.json"
    suite = BenchmarkSuite(
        suite_id="ho-test",
        manifest_id=MANIFEST_ID,
        split=EvalSplit.HOLDOUT,
        cases=(_make_case("ho-t1-01", split=EvalSplit.HOLDOUT),),
    )
    ho_path.write_text(suite.model_dump_json(indent=2), encoding="utf-8")

    seal = create_holdout_seal(holdout_path=ho_path, seal_path=seal_path, manifest_id=MANIFEST_ID)
    assert seal.sealed is True
    assert verify_holdout_seal(holdout_path=ho_path, seal_path=seal_path) == seal

    # Tampering invalidates seal
    tampered = suite.model_copy(update={"suite_id": "ho-tampered"})
    ho_path.write_text(tampered.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="tamper mismatch"):
        verify_holdout_seal(holdout_path=ho_path, seal_path=seal_path)

    # Unseal guard refuses execution without BOTH flags
    runner = EvaluationRunner()
    ws = ManifestStateIsolationController().create_run_workspace(base_dir=tmp_path, run_id="guard")
    with pytest.raises(PermissionError, match="Holdout execution is locked"):
        runner.run_holdout_promotion_audit(
            holdout_path=ho_path,
            seal_path=seal_path,
            workspace=ws,
            unseal_holdout=True,
            confirm_single_unseal=False,
        )
    assert cli.main(["run-holdout", "--unseal-holdout"]) == 2
