"""Live PostgreSQL 18 read-only smoke verification for M6 Dev & Sealed Holdout references."""

from __future__ import annotations

import pytest

from eval_lab import (
    DEFAULT_DEV_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_SEAL_PATH,
    ManifestStateIsolationController,
    load_benchmark_suite,
    verify_benchmark_suite,
    verify_holdout_seal,
)

pytestmark = pytest.mark.postgres


def test_live_pg18_manifest_lock_and_reference_sql_parity() -> None:
    """Verify frozen C1 manifest lock and read-only reference SQL digests (zero engine calls)."""
    iso = ManifestStateIsolationController()
    iso.verify_manifest_lock("env-manifest-m2-fe1d49f51391")

    dev_suite = load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
    ho_suite = load_benchmark_suite(DEFAULT_HOLDOUT_BENCHMARK_PATH)
    seal = verify_holdout_seal(
        holdout_path=DEFAULT_HOLDOUT_BENCHMARK_PATH,
        seal_path=DEFAULT_HOLDOUT_SEAL_PATH,
    )
    assert seal.case_count == 18

    dev_rep = verify_benchmark_suite(
        dev_suite,
        companion_suite=ho_suite,
        isolation=iso,
        verify_live_sql=True,
    )
    assert dev_rep.leakage_report.passed
    assert dev_rep.sql_verified_count >= 25
    assert dev_rep.sql_mismatches == ()

    # Holdout reference SQL & canonical digest verification ONLY (zero orchestrator execution)
    ho_rep = verify_benchmark_suite(
        ho_suite,
        companion_suite=dev_suite,
        isolation=iso,
        verify_live_sql=True,
    )
    assert ho_rep.leakage_report.passed
    assert ho_rep.sql_verified_count >= 16
    assert ho_rep.sql_mismatches == ()
