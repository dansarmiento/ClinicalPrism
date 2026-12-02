"""Live PostgreSQL 18 + pinned SapBERT integration tests for Milestone M3 (`-m postgres`)."""

from __future__ import annotations

import time
from pathlib import Path

import psycopg
import pytest

from engine.contracts import CacheMode, ConfidenceBand, OMOPDomain
from engine.terminology import (
    SAPBERT_EMBEDDING_DIM,
    SAPBERT_MODEL_ID,
    SAPBERT_MODEL_REVISION,
    ConceptResolver,
    PhraseCache,
    PostgresTerminologyRepository,
    ResolutionMode,
    SapBERTEmbedder,
    TerminologyConfig,
    connect_readonly,
    load_environment_manifest,
    run_m3_explain_checks,
)

pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def live_embedder() -> SapBERTEmbedder:
    """Shared offline-cached pinned SapBERT encoder for live PG18 integration tests."""
    return SapBERTEmbedder(
        model_id=SAPBERT_MODEL_ID,
        model_revision=SAPBERT_MODEL_REVISION,
        local_files_only=True,
    )


@pytest.fixture(scope="module")
def live_resolver(live_embedder: SapBERTEmbedder) -> ConceptResolver:
    cfg = TerminologyConfig(cache_path=None)
    manifest = load_environment_manifest()
    resolver = ConceptResolver(
        manifest=manifest,
        repository=PostgresTerminologyRepository(cfg),
        embedder=live_embedder,
        cache=PhraseCache(None),
        config=cfg,
        local_files_only=True,
    )
    yield resolver
    resolver.close()


def test_vocab_concept_embeddings_integrity_and_ro_perimeter() -> None:
    """Verify vocab.concept_embeddings counts, 9 indexes, canonical text, and RO write denial."""
    cfg = TerminologyConfig()
    with connect_readonly(cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (WHERE standard_concept = 'S'),
                    COUNT(*) FILTER (WHERE standard_concept = 'C'),
                    COUNT(*) FILTER (WHERE embedded_text = concept_name)
                FROM vocab.concept_embeddings
                """
            )
            total, s_cnt, c_cnt, canon_cnt = cur.fetchone()
            assert int(s_cnt) == 6364
            assert int(c_cnt) == 681
            assert int(total) == 7045
            # H-2: All rows embed clean canonical concept_name (no synonym blobs)
            assert int(canon_cnt) == 7045

            cur.execute(
                """
                SELECT DISTINCT embedding_model_id, embedding_model_revision
                FROM vocab.concept_embeddings
                """
            )
            assert cur.fetchall() == [(SAPBERT_MODEL_ID, SAPBERT_MODEL_REVISION)]

            cur.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'vocab'
                  AND tablename = 'concept_embeddings'
                """
            )
            indexes = {str(r[0]) for r in cur.fetchall()}
            expected_indexes = {
                "concept_embeddings_pkey",
                "idx_concept_embeddings_hnsw_condition",
                "idx_concept_embeddings_hnsw_drug",
                "idx_concept_embeddings_hnsw_measurement",
                "idx_concept_embeddings_hnsw_procedure",
                "idx_concept_embeddings_hnsw_observation",
                "idx_concept_embeddings_hnsw_other",
                "idx_concept_embeddings_hnsw_all",
                "idx_concept_embeddings_atc_name_trgm",
                "idx_concept_embeddings_atc_synonym_trgm",
            }
            assert expected_indexes <= indexes

        # Confirm clinicalprism_ro write denial remains strictly enforced
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("DELETE FROM vocab.concept_embeddings WHERE concept_id = -1")
        conn.rollback()

        conn.execute("BEGIN READ WRITE")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM vocab.concept_embeddings WHERE concept_id = -1")
        conn.rollback()


def test_live_explain_analyze_production_sql_zero_hints(
    live_embedder: SapBERTEmbedder,
) -> None:
    """All 10 production-SQL EXPLAIN proofs pass under clinicalprism_ro with zero hints."""
    checks = run_m3_explain_checks(
        TerminologyConfig(),
        embedder=live_embedder,
        output_path=None,
        local_files_only=True,
    )
    assert len(checks) == 10
    for chk in checks:
        assert chk.has_index_scan, f"{chk.check_name} lacked index scan: {chk.node_types}"
        assert not chk.has_forbidden_seq_scan, (
            f"{chk.check_name} seq-scanned: {chk.seq_scan_relations}"
        )
        assert chk.matched_expected_indexes, (
            f"{chk.check_name} expected {chk.expected_indexes}, got {chk.index_names}"
        )
        assert chk.within_timeout_budget, (
            f"{chk.check_name} exceeded budget: {chk.execution_time_ms}ms"
        )


def test_live_dev_clinical_sweep_conditions_and_surgical_exclusions(
    live_resolver: ConceptResolver,
) -> None:
    """Verify Condition resolution, acronyms, context homonym PE, and surgical DM exclusions."""
    t2dm = live_resolver.resolve_phrase("T2DM", cache_mode=CacheMode.COLD).contract
    assert t2dm.confidence_band == ConfidenceBand.HIGH
    assert t2dm.concepts[0].concept_id == 201826
    assert t2dm.matched_distinct_person_count == 819
    assert t2dm.dominant_unit_concept_id is None
    assert t2dm.unit_homogeneity_flag is True

    dm = live_resolver.resolve_phrase("diabetes mellitus", cache_mode=CacheMode.COLD).contract
    assert dm.confidence_band == ConfidenceBand.HIGH
    included_dm = [c for c in dm.concepts if not c.is_excluded]
    excluded_dm = [c for c in dm.concepts if c.is_excluded]
    assert included_dm[0].concept_id == 201820
    assert included_dm[0].include_descendants is True
    assert 4024659 in dm.excluded_concept_ids
    assert any(c.concept_id == 4024659 for c in excluded_dm)
    # M-1: Pre-existing T1DM/T2DM in pregnancy MUST NOT be excluded
    for pre_existing_preg_id in (43531008, 43531010, 43531009, 4129519, 43531007):
        assert pre_existing_preg_id not in dm.excluded_concept_ids
    assert all(c.standard_concept == "S" for c in dm.concepts)
    assert dm.matched_distinct_person_count == 819

    htn = live_resolver.resolve_phrase("HTN", cache_mode=CacheMode.COLD).contract
    assert htn.confidence_band == ConfidenceBand.HIGH
    assert htn.concepts[0].concept_id == 320128
    assert htn.matched_distinct_person_count == 4404

    pe_ctx = live_resolver.resolve_phrase(
        "PE",
        context_text="patients on anticoagulants with PE",
        cache_mode=CacheMode.COLD,
    ).contract
    assert pe_ctx.confidence_band == ConfidenceBand.HIGH
    assert pe_ctx.concepts[0].concept_id == 440417
    assert pe_ctx.matched_distinct_person_count == 69


def test_live_dev_clinical_sweep_drugs_and_atc_rollup(
    live_resolver: ConceptResolver,
) -> None:
    """Verify ATC 'C' -> strictly 'S' RxNorm Ingredient rollup and multi-ingredient counts."""
    statins = live_resolver.resolve_phrase("statins", cache_mode=CacheMode.COLD).contract
    assert statins.confidence_band == ConfidenceBand.HIGH
    assert len(statins.concepts) == 6
    assert all(
        c.standard_concept == "S"
        and c.vocabulary_id == "RxNorm"
        and c.include_descendants is True
        and c.is_excluded is False
        for c in statins.concepts
    )
    assert {c.concept_id for c in statins.concepts} == {
        1539403,
        1545958,
        1510813,
        1551860,
        1592085,
        40165636,
    }
    assert any(
        p.concept_id == 21601855 and "ATC Class:" in p.matched_synonym
        for p in statins.rrf_provenance
    )
    assert statins.matched_distinct_person_count == 2698
    assert statins.dominant_unit_concept_id is None
    assert statins.unit_homogeneity_flag is True

    metformin = live_resolver.resolve_phrase(
        "metformin", domain_hint=OMOPDomain.DRUG, cache_mode=CacheMode.COLD
    ).contract
    assert metformin.confidence_band == ConfidenceBand.HIGH
    assert metformin.concepts[0].concept_id == 1503297
    assert metformin.concepts[0].standard_concept == "S"
    assert metformin.matched_distinct_person_count == 393

    lisinopril = live_resolver.resolve_phrase(
        "lisinopril", domain_hint=OMOPDomain.DRUG, cache_mode=CacheMode.COLD
    ).contract
    assert lisinopril.confidence_band == ConfidenceBand.HIGH
    assert lisinopril.concepts[0].concept_id == 1308216
    assert lisinopril.matched_distinct_person_count == 3095


def test_live_dev_clinical_sweep_measurements_and_unit_homogeneity(
    live_resolver: ConceptResolver,
) -> None:
    """Verify live LOINC unit homogeneity across core Synthea labs & composite panels."""
    hba1c = live_resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.COLD).contract
    assert hba1c.confidence_band == ConfidenceBand.HIGH
    assert [c.concept_id for c in hba1c.concepts] == [3004410]
    assert hba1c.dominant_unit_concept_id == 8554
    assert hba1c.unit_homogeneity_flag is True
    assert hba1c.matched_distinct_person_count == 5138

    bp = live_resolver.resolve_phrase("blood pressure", cache_mode=CacheMode.COLD).contract
    assert bp.confidence_band == ConfidenceBand.HIGH
    assert [c.concept_id for c in bp.concepts] == [3004249, 3012888]
    assert all(not c.include_descendants for c in bp.concepts)
    assert bp.dominant_unit_concept_id == 8876
    assert bp.unit_homogeneity_flag is True
    assert bp.matched_distinct_person_count == 11804

    lipid = live_resolver.resolve_phrase("lipid panel", cache_mode=CacheMode.COLD).contract
    assert lipid.confidence_band == ConfidenceBand.HIGH
    assert [c.concept_id for c in lipid.concepts] == [3027114, 3009966, 3007070, 3022192]
    assert lipid.dominant_unit_concept_id == 8840
    assert lipid.unit_homogeneity_flag is True
    assert lipid.matched_distinct_person_count == 7700

    for lab_query, expected_cid in (
        ("LDL", 3009966),
        ("HDL", 3007070),
        ("total cholesterol", 3027114),
        ("creatinine", 3051825),
    ):
        c4 = live_resolver.resolve_phrase(lab_query, cache_mode=CacheMode.COLD).contract
        assert c4.confidence_band == ConfidenceBand.HIGH
        assert [c.concept_id for c in c4.concepts] == [expected_cid]
        assert c4.dominant_unit_concept_id == 8840
        assert c4.unit_homogeneity_flag is True

    bmi = live_resolver.resolve_phrase("BMI", cache_mode=CacheMode.COLD).contract
    assert bmi.confidence_band == ConfidenceBand.HIGH
    assert [c.concept_id for c in bmi.concepts] == [3038553]
    assert bmi.dominant_unit_concept_id == 9531
    assert bmi.unit_homogeneity_flag is True

    egfr = live_resolver.resolve_phrase("eGFR", cache_mode=CacheMode.COLD).contract
    assert egfr.confidence_band == ConfidenceBand.HIGH
    assert [c.concept_id for c in egfr.concepts] == [46236952]
    assert egfr.dominant_unit_concept_id == 8795
    assert egfr.unit_homogeneity_flag is False


def test_live_procedures_ambiguity_and_epistemic_refusal_latencies(
    live_resolver: ConceptResolver,
) -> None:
    """Verify bounded Procedures, AMBIGUOUS homonyms, ZERO_COHORT, and ABSTAIN latencies."""
    colonoscopy = live_resolver.resolve_phrase(
        "colonoscopy", domain_hint=OMOPDomain.PROCEDURE, cache_mode=CacheMode.COLD
    ).contract
    assert colonoscopy.confidence_band == ConfidenceBand.HIGH
    assert colonoscopy.concepts[0].concept_id == 4249893
    assert colonoscopy.matched_distinct_person_count == 3153

    surgery = live_resolver.resolve_phrase(
        "Surgical procedure", domain_hint=OMOPDomain.PROCEDURE, cache_mode=CacheMode.COLD
    ).contract
    assert surgery.confidence_band == ConfidenceBand.HIGH
    assert surgery.concepts[0].concept_id == 4301351
    assert surgery.resolved_descendant_count > 0
    assert surgery.matched_distinct_person_count == 2380

    for homonym in ("MS", "PE"):
        amb = live_resolver.resolve_phrase(homonym, cache_mode=CacheMode.COLD).contract
        assert amb.confidence_band == ConfidenceBand.AMBIGUOUS
        assert 2 <= len(amb.concepts) <= 5
        assert all(not c.include_descendants and c.standard_concept == "S" for c in amb.concepts)
        assert all("cohort_persons=" in p.matched_synonym for p in amb.rrf_provenance)

    for rare_term in ("Ebola virus disease", "Huntington's chorea"):
        t0 = time.perf_counter()
        res = live_resolver.resolve_phrase(rare_term, cache_mode=CacheMode.COLD)
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 5.0, f"ZERO_COHORT query '{rare_term}' too slow: {elapsed_s:.2f}s"
        assert res.contract.confidence_band == ConfidenceBand.ZERO_COHORT
        assert res.contract.matched_distinct_person_count == 0
        assert len(res.contract.concepts) >= 1
        assert all(c.standard_concept == "S" for c in res.contract.concepts)

    for oos_term in ("stock price of Pfizer", "quantum flux capacitor"):
        t0 = time.perf_counter()
        res = live_resolver.resolve_phrase(oos_term, cache_mode=CacheMode.COLD)
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 5.0, f"ABSTAIN query '{oos_term}' too slow: {elapsed_s:.2f}s"
        assert res.contract.confidence_band == ConfidenceBand.ABSTAIN
        assert res.contract.concepts == ()
        assert res.contract.matched_distinct_person_count == 0
        assert res.contract.unit_homogeneity_flag is True


def test_live_unseen_16_phrase_generalization_sweep(
    live_resolver: ConceptResolver,
) -> None:
    """Verify all 16 unseen clinical, lay, drug-class, lab, and OOS phrases against live PG18."""
    # 1. heart attack -> MI 4329847 (552 pts)
    ha = live_resolver.resolve_phrase("heart attack", cache_mode=CacheMode.COLD).contract
    assert ha.confidence_band == ConfidenceBand.HIGH
    assert ha.concepts[0].concept_id == 4329847
    assert ha.matched_distinct_person_count == 552

    # 2 & 3. hypertension & high blood pressure -> Condition 316866/320128 (4,404 pts)
    for bp_term in ("hypertension", "high blood pressure"):
        htn = live_resolver.resolve_phrase(bp_term, cache_mode=CacheMode.COLD).contract
        assert htn.confidence_band == ConfidenceBand.HIGH
        assert htn.concepts[0].domain_id == OMOPDomain.CONDITION
        assert htn.concepts[0].concept_id in {316866, 320128}
        assert htn.matched_distinct_person_count == 4404

    # 4. kidney failure -> 192359 Renal failure syndrome (444 pts)
    kf = live_resolver.resolve_phrase("kidney failure", cache_mode=CacheMode.COLD).contract
    assert kf.confidence_band == ConfidenceBand.HIGH
    assert kf.concepts[0].concept_id == 192359
    assert kf.matched_distinct_person_count == 444

    # 5. flu shot -> 40213154 Influenza CVX vaccine (11,718 pts)
    flu = live_resolver.resolve_phrase("flu shot", cache_mode=CacheMode.COLD).contract
    assert flu.confidence_band == ConfidenceBand.HIGH
    assert flu.concepts[0].concept_id == 40213154
    assert flu.concepts[0].domain_id == OMOPDomain.DRUG
    assert flu.matched_distinct_person_count == 11718

    # 6. cardiovascular disease -> 134057 Disorder of cardiovascular system (5,838 pts)
    cvd = live_resolver.resolve_phrase("cardiovascular disease", cache_mode=CacheMode.COLD).contract
    assert cvd.confidence_band == ConfidenceBand.HIGH
    assert cvd.concepts[0].concept_id == 134057
    assert cvd.matched_distinct_person_count == 5838

    # 7 & 8. blood thinners & anticoagulants -> 4 true anticoagulant ingredients (999 pts)
    for ac_term in ("blood thinners", "anticoagulants"):
        ac = live_resolver.resolve_phrase(ac_term, cache_mode=CacheMode.COLD).contract
        assert ac.confidence_band == ConfidenceBand.HIGH
        assert {c.concept_id for c in ac.concepts} == {1367571, 1301025, 1310149, 19084670}
        assert all(c.standard_concept == "S" for c in ac.concepts)
        assert ac.matched_distinct_person_count == 999

    # 9. opioid prescriptions -> ATC N02A Opioids ingredients
    op = live_resolver.resolve_phrase("opioid prescriptions", cache_mode=CacheMode.COLD).contract
    assert op.confidence_band == ConfidenceBand.HIGH
    assert op.concepts[0].domain_id == OMOPDomain.DRUG
    assert all(c.standard_concept == "S" for c in op.concepts)
    assert op.matched_distinct_person_count >= 1960

    # 10. cholesterol -> populated Measurement leaf(s), NEVER 0-patient HIGH
    chol = live_resolver.resolve_phrase("cholesterol", cache_mode=CacheMode.COLD).contract
    assert chol.confidence_band in {ConfidenceBand.HIGH, ConfidenceBand.AMBIGUOUS}
    assert chol.matched_distinct_person_count == 7700
    assert all(
        c.domain_id == OMOPDomain.MEASUREMENT and c.concept_id != 4299360 for c in chol.concepts
    )

    # 11. gestational diabetes -> ZERO_COHORT, 4024659, NOT self-excluded
    gdm = live_resolver.resolve_phrase("gestational diabetes", cache_mode=CacheMode.COLD).contract
    assert gdm.confidence_band == ConfidenceBand.ZERO_COHORT
    assert [c.concept_id for c in gdm.concepts] == [4024659]
    assert gdm.matched_distinct_person_count == 0
    assert gdm.excluded_concept_ids == ()

    # 12. type 1 diabetes -> ZERO_COHORT, 201254 Type 1 diabetes mellitus
    t1d = live_resolver.resolve_phrase("type 1 diabetes", cache_mode=CacheMode.COLD).contract
    assert t1d.confidence_band == ConfidenceBand.ZERO_COHORT
    assert [c.concept_id for c in t1d.concepts] == [201254]
    assert t1d.matched_distinct_person_count == 0

    # 13. asthma -> HIGH, 317009 Asthma (263 pts)
    asthma = live_resolver.resolve_phrase("asthma", cache_mode=CacheMode.COLD).contract
    assert asthma.confidence_band == ConfidenceBand.HIGH
    assert asthma.concepts[0].concept_id == 317009
    assert asthma.matched_distinct_person_count == 263

    # 14. chronic kidney disease -> HIGH, 46271022 CKD (1,883 pts)
    ckd = live_resolver.resolve_phrase("chronic kidney disease", cache_mode=CacheMode.COLD).contract
    assert ckd.confidence_band == ConfidenceBand.HIGH
    assert ckd.concepts[0].concept_id == 46271022
    assert ckd.matched_distinct_person_count == 1883

    # 15. multi-entity proximity query -> warfarin (Drug, 129) + atrial fibrillation (Cond, 99)
    multi = live_resolver.resolve_query(
        "patients taking warfarin with atrial fibrillation", cache_mode=CacheMode.COLD
    )
    assert len(multi) == 2
    by_dom = {r.contract.concepts[0].domain_id: r.contract for r in multi}
    assert by_dom[OMOPDomain.DRUG].concepts[0].concept_id == 1310149
    assert by_dom[OMOPDomain.DRUG].matched_distinct_person_count == 129
    assert by_dom[OMOPDomain.CONDITION].concepts[0].concept_id == 313217
    assert by_dom[OMOPDomain.CONDITION].matched_distinct_person_count == 99

    # 16. best pizza in Boston -> ABSTAIN
    pizza = live_resolver.resolve_phrase("best pizza in Boston", cache_mode=CacheMode.COLD).contract
    assert pizza.confidence_band == ConfidenceBand.ABSTAIN
    assert pizza.concepts == ()
    assert pizza.matched_distinct_person_count == 0


def test_live_ablation_a2_arm_b_vs_arm_c_and_sqlite_cache(
    live_embedder: SapBERTEmbedder,
    tmp_path: Path,
) -> None:
    """Verify Arm B vs Arm C cohort-recall delta and COLD zero-disk / WARM SQLite cache."""
    cache_file = tmp_path / "cold_isolated" / "m3_live_cache.sqlite3"
    cfg = TerminologyConfig(cache_path=cache_file)
    manifest = load_environment_manifest()
    cache = PhraseCache(cfg.cache_path)

    with ConceptResolver(
        manifest=manifest,
        repository=PostgresTerminologyRepository(cfg),
        embedder=live_embedder,
        cache=cache,
        config=cfg,
        local_files_only=True,
    ) as resolver:
        # Arm B vs Arm C on hierarchical Condition ("diabetes mellitus")
        dm_arm_b = resolver.resolve_phrase(
            "diabetes mellitus",
            cache_mode=CacheMode.COLD,
            resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
        ).contract
        dm_arm_c = resolver.resolve_phrase(
            "diabetes mellitus",
            cache_mode=CacheMode.COLD,
            resolution_mode=ResolutionMode.CHAMPION,
        ).contract
        assert dm_arm_b.concepts[0].include_descendants is False
        assert dm_arm_b.resolved_descendant_count == 0
        assert dm_arm_b.matched_distinct_person_count == 0
        assert dm_arm_c.matched_distinct_person_count == 819

        # Arm B vs Arm C on ATC Drug Class ("statins"):
        # Pure Arm B skips ATC 'C' -> 'S' rollup and recovers 0 patients vs 2,698 in Arm C.
        statin_arm_b = resolver.resolve_phrase(
            "statins",
            cache_mode=CacheMode.COLD,
            resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
        ).contract
        statin_arm_c = resolver.resolve_phrase(
            "statins",
            cache_mode=CacheMode.COLD,
            resolution_mode=ResolutionMode.CHAMPION,
        ).contract
        assert all(c.standard_concept == "S" for c in statin_arm_b.concepts)
        assert statin_arm_b.matched_distinct_person_count == 0
        assert statin_arm_c.matched_distinct_person_count == 2698

        # M-3: COLD calls above must NOT have created cache directory or SQLite file
        assert not cache_file.exists()
        assert not cache_file.parent.exists()
        assert cache.count() == 0

        warm_miss = resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.WARM)
        assert warm_miss.cache_hit is False
        assert cache_file.exists()
        assert cache.count() == 1

        warm_hit = resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.WARM)
        assert warm_hit.cache_hit is True
        assert warm_hit.contract == warm_miss.contract
        assert warm_hit.latency_ms < warm_miss.latency_ms
        assert live_embedder.dimension == SAPBERT_EMBEDDING_DIM

        drifted_manifest = manifest.model_copy(update={"postgres_index_inventory_hash": "f" * 64})
        resolver_drifted = ConceptResolver(
            manifest=drifted_manifest,
            repository=PostgresTerminologyRepository(cfg),
            embedder=live_embedder,
            cache=cache,
            config=cfg,
            local_files_only=True,
        )
        try:
            drifted = resolver_drifted.resolve_phrase("HbA1c", cache_mode=CacheMode.WARM)
            assert drifted.cache_hit is False
        finally:
            resolver_drifted.close()
    cache.close()
