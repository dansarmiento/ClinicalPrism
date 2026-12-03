"""Offline tests enforcing 48-query Dev/Holdout split parity, leakage, and seal."""

from __future__ import annotations

from collections import Counter

from engine.contracts import EvalSplit, StatTestFamily
from eval_lab import (
    DEFAULT_DEV_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_SEAL_PATH,
    BenchmarkTier,
    check_exemplar_leakage,
    load_benchmark_suite,
    verify_holdout_seal,
)

MANIFEST_ID = "env-manifest-m2-fe1d49f51391"


def test_dev_and_holdout_suites_exact_stratification_and_coverage() -> None:
    dev = load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
    holdout = load_benchmark_suite(DEFAULT_HOLDOUT_BENCHMARK_PATH)

    assert dev.split == EvalSplit.DEV
    assert holdout.split == EvalSplit.HOLDOUT
    assert dev.manifest_id == MANIFEST_ID
    assert holdout.manifest_id == MANIFEST_ID
    assert len(dev.cases) == 30
    assert len(holdout.cases) == 18

    dev_tiers = Counter(c.tier for c in dev.cases)
    ho_tiers = Counter(c.tier for c in holdout.cases)
    assert dev_tiers == {
        BenchmarkTier.T1: 4,
        BenchmarkTier.T2: 5,
        BenchmarkTier.T3: 6,
        BenchmarkTier.T4: 6,
        BenchmarkTier.T5: 5,
        BenchmarkTier.T6: 4,
    }
    assert ho_tiers == {
        BenchmarkTier.T1: 2,
        BenchmarkTier.T2: 3,
        BenchmarkTier.T3: 4,
        BenchmarkTier.T4: 3,
        BenchmarkTier.T5: 4,
        BenchmarkTier.T6: 2,
    }

    # Tier 4 chain structure: 2 Dev chains x 3 turns, 1 Holdout chain x 3 turns
    dev_chains = Counter(c.chain_id for c in dev.cases if c.tier == BenchmarkTier.T4)
    ho_chains = Counter(c.chain_id for c in holdout.cases if c.tier == BenchmarkTier.T4)
    assert len(dev_chains) == 2 and set(dev_chains.values()) == {3}
    assert len(ho_chains) == 1 and set(ho_chains.values()) == {3}

    # All 5 analytics families covered across Tier 5, with small-cell traps in BOTH Dev & Holdout
    all_t5 = [c for c in (*dev.cases, *holdout.cases) if c.tier == BenchmarkTier.T5]
    covered_families = {
        fam
        for c in all_t5
        if c.expected_stat_spec is not None
        for fam in c.expected_stat_spec.expected_families
    }
    assert {
        StatTestFamily.CHI_SQUARE,
        StatTestFamily.KAPLAN_MEIER_LOG_RANK,
        StatTestFamily.MANN_KENDALL,
        StatTestFamily.SANKEY_PATHWAY,
    }.issubset(covered_families)
    assert any(
        f in covered_families
        for f in (
            StatTestFamily.WELCH_T_TEST,
            StatTestFamily.MANN_WHITNEY_U,
            StatTestFamily.KRUSKAL_WALLIS,
            StatTestFamily.ANOVA,
        )
    )
    assert any(
        c.expected_stat_spec is not None and c.expected_stat_spec.small_cell_expected
        for c in dev.cases
        if c.tier == BenchmarkTier.T5
    )
    assert any(
        c.expected_stat_spec is not None and c.expected_stat_spec.small_cell_expected
        for c in holdout.cases
        if c.tier == BenchmarkTier.T5
    )


def test_zero_exemplar_and_cross_split_leakage_and_holdout_seal() -> None:
    dev = load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
    holdout = load_benchmark_suite(DEFAULT_HOLDOUT_BENCHMARK_PATH)

    dev_leak = check_exemplar_leakage(dev, companion_suite=holdout)
    ho_leak = check_exemplar_leakage(holdout, companion_suite=dev)
    assert dev_leak.passed, f"Dev leakage violations: {dev_leak.violations}"
    assert ho_leak.passed, f"Holdout leakage violations: {ho_leak.violations}"

    seal = verify_holdout_seal(
        holdout_path=DEFAULT_HOLDOUT_BENCHMARK_PATH,
        seal_path=DEFAULT_HOLDOUT_SEAL_PATH,
    )
    assert seal.sealed is True
    assert seal.case_count == 18
    assert seal.manifest_id == MANIFEST_ID
