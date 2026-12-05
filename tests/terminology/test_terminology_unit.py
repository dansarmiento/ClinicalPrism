"""Hermetic offline unit tests for Milestone M3 (zero network, zero HF download, zero PG)."""

from __future__ import annotations

import ast
import math
import sqlite3
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from engine.contracts import (
    CacheMode,
    ConfidenceBand,
    DatabaseSchema,
    EnvironmentManifest,
    OMOPDomain,
    PostgresReadOnlyRole,
)
from engine.terminology import (
    PIPELINE_RULES_VERSION,
    SAPBERT_EMBEDDING_DIM,
    SAPBERT_MODEL_REVISION,
    CandidateRow,
    ConceptResolver,
    ConceptRollupEngine,
    DisambiguationOutcome,
    ExtractedEntity,
    FusedCandidate,
    LLMDisambiguationDecision,
    MeasurementUnitStat,
    PhraseCache,
    ResolutionMode,
    RRFConfig,
    SapBERTEmbedder,
    StubEmbedder,
    TerminologyConfig,
    TerminologyGuardrailError,
    analyze_entity_span,
    build_cache_key,
    build_hnsw_semantic_sql,
    build_tier1_lexical_sql,
    build_tier2_fallback_sql,
    compute_frequency_prior,
    extract_clinical_entities,
    format_embedded_text,
    fuse_weighted_rrf,
)
from engine.terminology.embeddings import validate_pinned_revision

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINOLOGY_DIR = REPO_ROOT / "engine" / "terminology"


def _make_manifest(
    *,
    manifest_id: str = "env-manifest-m3-unit",
    vocab_release: str = "v5.0 29-AUG-26",
    index_hash: str = "a" * 64,
) -> EnvironmentManifest:
    return EnvironmentManifest(
        manifest_id=manifest_id,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        git_sha="56c429a84c97e36132163b95515797e3985eb94f",
        python_version="3.12.16",
        postgres_major_version=18,
        dbt_version="1.12.7",
        synthea_version="3.3.0",
        synthea_seed=42,
        synthea_geography="Massachusetts",
        cohort_tier_size=10000,
        omop_cdm_version="5.4",
        omop_vocab_release=vocab_release,
        postgres_index_inventory_hash=index_hash,
        llm_provider="unconfigured",
        llm_model_id="unconfigured",
        read_only_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        allowed_schemas=(DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB),
        isolated_schemas=(
            DatabaseSchema.SYNTHEA_RAW,
            DatabaseSchema.VOCAB,
            DatabaseSchema.OMOP_CDM,
            DatabaseSchema.ANALYTICS_MART,
        ),
    )


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _jaccard_trigrams(a: str, b: str) -> float:
    def _tris(s: str) -> set[str]:
        norm = f"  {' '.join(s.casefold().split())} "
        return {norm[i : i + 3] for i in range(max(1, len(norm) - 2))}

    ta, tb = _tris(a), _tris(b)
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0


class FakeTerminologyRepository:
    """Deterministic in-memory PostgreSQL vocabulary + active mart stub for hermetic tests."""

    def __init__(self, embedder: StubEmbedder) -> None:
        self._embedder = embedder
        self.cohort_size = 11_804
        self.embeddings_fingerprint = "7045:2026-12-01T23:00:00Z"
        self.tier1_rows: list[CandidateRow] = [
            CandidateRow(
                201820,
                "Diabetes mellitus",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "DM | Diabetes",
                0,
                819,
                False,
                1.0,
                "Diabetes mellitus",
            ),
            CandidateRow(
                201826,
                "Type 2 diabetes mellitus",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "T2DM | Non-insulin dependent diabetes mellitus",
                819,
                819,
                True,
                1.0,
                "Type 2 diabetes mellitus",
            ),
            CandidateRow(
                320128,
                "Essential hypertension",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "HTN | Primary hypertension",
                4404,
                4404,
                True,
                1.0,
                "Essential hypertension",
            ),
            CandidateRow(
                440417,
                "Pulmonary embolism",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "PE | Pulmonary thromboembolism",
                0,
                69,
                False,
                1.0,
                "Pulmonary embolism",
            ),
            CandidateRow(
                439393,
                "Pre-eclampsia",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "Pre-eclampsia",
                218,
                218,
                True,
                1.0,
                "Pre-eclampsia",
            ),
            CandidateRow(
                315273,
                "Mitral valve stenosis",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "Mitral stenosis",
                3,
                3,
                True,
                1.0,
                "Mitral valve stenosis",
            ),
            CandidateRow(
                4329847,
                "Myocardial infarction",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "Heart attack | Infarction of heart",
                277,
                552,
                True,
                1.0,
                "Myocardial infarction",
            ),
            CandidateRow(
                46271022,
                "Chronic kidney disease",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "CKD",
                0,
                1883,
                False,
                1.0,
                "Chronic kidney disease",
            ),
            CandidateRow(
                313217,
                "Atrial fibrillation",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "AFib",
                99,
                99,
                True,
                1.0,
                "Atrial fibrillation",
            ),
            CandidateRow(
                1110410,
                "morphine",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "Morphine sulfate",
                0,
                188,
                False,
                1.0,
                "morphine",
            ),
            CandidateRow(
                21601855,
                "HMG CoA reductase inhibitors",
                "Drug",
                "ATC",
                "ATC 4th",
                "C",
                "Statins",
                0,
                2696,
                False,
                1.0,
                "HMG CoA reductase inhibitors",
            ),
            CandidateRow(
                21601787,
                "lisinopril; oral",
                "Drug",
                "ATC",
                "ATC 5th",
                "C",
                "oral lisinopril",
                0,
                3076,
                False,
                1.0,
                "lisinopril; oral",
            ),
            CandidateRow(
                21604254,
                "OPIOIDS",
                "Drug",
                "ATC",
                "ATC 3rd",
                "C",
                "opioid",
                0,
                1960,
                False,
                1.0,
                "OPIOIDS",
            ),
            CandidateRow(
                1539403,
                "simvastatin",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                2567,
                False,
                1.0,
                "simvastatin",
            ),
            CandidateRow(
                1545958,
                "atorvastatin",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                281,
                False,
                1.0,
                "atorvastatin",
            ),
            CandidateRow(
                1308216,
                "lisinopril",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                3095,
                False,
                1.0,
                "lisinopril",
            ),
            CandidateRow(
                1310149,
                "warfarin",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                129,
                False,
                1.0,
                "warfarin",
            ),
            CandidateRow(
                1367571,
                "heparin",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                664,
                False,
                1.0,
                "heparin",
            ),
            CandidateRow(
                1174888,
                "hydrocodone",
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                "",
                0,
                1427,
                False,
                1.0,
                "hydrocodone",
            ),
            CandidateRow(
                3004249,
                "Systolic blood pressure",
                "Measurement",
                "LOINC",
                "Clinical Observation",
                "S",
                "SBP",
                11804,
                11804,
                True,
                1.0,
                "Systolic blood pressure",
            ),
            CandidateRow(
                3012888,
                "Diastolic blood pressure",
                "Measurement",
                "LOINC",
                "Clinical Observation",
                "S",
                "DBP",
                11804,
                11804,
                True,
                1.0,
                "Diastolic blood pressure",
            ),
            CandidateRow(
                3004410,
                "Hemoglobin A1c/Hemoglobin.total in Blood",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "HbA1c | A1C",
                5138,
                5138,
                True,
                1.0,
                "Hemoglobin A1c/Hemoglobin.total in Blood",
            ),
            CandidateRow(
                4299360,
                "Cholesterol measurement",
                "Measurement",
                "SNOMED",
                "Procedure",
                "S",
                "cholesterol",
                0,
                7700,
                False,
                1.0,
                "Cholesterol measurement",
            ),
            CandidateRow(
                3027114,
                "Cholesterol [Mass/volume] in Serum or Plasma",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "Total cholesterol | cholesterol",
                7700,
                7700,
                True,
                1.0,
                "Cholesterol [Mass/volume] in Serum or Plasma",
            ),
            CandidateRow(
                3009966,
                "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "LDL cholesterol",
                7700,
                7700,
                True,
                1.0,
                "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
            ),
            CandidateRow(
                3007070,
                "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "HDL cholesterol",
                7700,
                7700,
                True,
                1.0,
                "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
            ),
            CandidateRow(
                3022192,
                "Triglyceride [Mass/volume] in Serum or Plasma",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "Triglycerides",
                7700,
                7700,
                True,
                1.0,
                "Triglyceride [Mass/volume] in Serum or Plasma",
            ),
            CandidateRow(
                46236952,
                "Glomerular filtration rate [Volume Rate/Area] in Serum, Plasma or Blood by "
                "Creatinine-based formula (MDRD)/1.73 sq M",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "eGFR",
                5322,
                5322,
                True,
                1.0,
                "Glomerular filtration rate",
            ),
            CandidateRow(
                9900001,
                "Mixed unit lab assay",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "",
                100,
                100,
                True,
                1.0,
                "Mixed unit lab assay",
            ),
            CandidateRow(
                9900002,
                "Null only unit assay",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "",
                50,
                50,
                True,
                1.0,
                "Null only unit assay",
            ),
            CandidateRow(
                4301351,
                "Surgical procedure",
                "Procedure",
                "SNOMED",
                "Procedure",
                "S",
                "Surgery",
                0,
                4706,
                False,
                1.0,
                "Surgical procedure",
            ),
            CandidateRow(
                4024659,
                "Gestational diabetes mellitus",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "GDM",
                0,
                12,
                False,
                1.0,
                "Gestational diabetes mellitus",
            ),
            CandidateRow(
                43531010,
                "Pre-existing type 2 diabetes mellitus in pregnancy",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "",
                0,
                5,
                False,
                1.0,
                "Pre-existing type 2 diabetes mellitus in pregnancy",
            ),
        ]
        self.tier2_rows: list[CandidateRow] = [
            CandidateRow(
                4270861,
                "Ebola virus disease",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "Ebola hemorrhagic fever",
                0,
                0,
                False,
                1.0,
                "Ebola virus disease",
            ),
            CandidateRow(
                374919,
                "Multiple sclerosis",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "MS",
                0,
                0,
                False,
                1.0,
                "Multiple sclerosis",
            ),
            CandidateRow(
                7700001,
                "Rare plasma biomarker assay",
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                "",
                0,
                0,
                False,
                1.0,
                "Rare plasma biomarker assay",
            ),
            # C-1 fixture: a concept found via Tier 2 fallback that actually HAS live patients
            CandidateRow(
                7700002,
                "Hidden cohort cardiac finding",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                "",
                0,
                0,
                False,
                1.0,
                "Hidden cohort cardiac finding",
            ),
            # Non-'S' / non-ATC 'C' Tier 2 fixture (M-2)
            CandidateRow(
                7700003,
                "Nonstandard measurement code",
                "Measurement",
                "LOINC",
                "Answer",
                "C",
                "",
                0,
                0,
                False,
                1.0,
                "Nonstandard measurement code",
            ),
        ]
        self.atc_rows_by_code: dict[str, CandidateRow] = {
            "B01AA": CandidateRow(
                21600962,
                "Vitamin K antagonists",
                "Drug",
                "ATC",
                "ATC 4th",
                "C",
                "",
                0,
                129,
                False,
                1.0,
                "Vitamin K antagonists",
            ),
            "B01AB": CandidateRow(
                21600972,
                "Heparin group",
                "Drug",
                "ATC",
                "ATC 4th",
                "C",
                "",
                0,
                848,
                False,
                1.0,
                "Heparin group",
            ),
        }
        # H-2: clean canonical concept_name embedding (matching production)
        self._tier1_vecs = {
            r.concept_id: embedder.embed_texts([format_embedded_text(r.concept_name)])[0]
            for r in self.tier1_rows
        }
        # Tuple: (descendant_id, min_levels_of_separation, max_levels_of_separation)
        self.descendants_by_ancestor: dict[int, list[tuple[int, int, int]]] = {
            201820: [
                (201820, 0, 0),
                (201826, 1, 1),
                (4024659, 1, 1),
                (4024660, 2, 2),
                (43531010, 2, 2),
            ],
            4024659: [(4024659, 0, 0), (4024660, 1, 1)],
            4301351: [
                (4301351, 0, 0),
                (4301352, 1, 1),
                # H-4: min=2, max=5 MUST be included under min_levels_limit=3
                (4301353, 2, 5),
                (4301354, 3, 4),
                # min=4 MUST be excluded under min_levels_limit=3
                (4301355, 4, 4),
            ],
            1539403: [(1539403, 0, 0), (1539411, 1, 1)],
            1545958: [(1545958, 0, 0), (1545959, 1, 1)],
            1308216: [(1308216, 0, 0), (19080128, 1, 1)],
            440417: [(440417, 0, 0), (45768439, 1, 1)],
            46271022: [(46271022, 0, 0), (443614, 1, 1)],
            313217: [(313217, 0, 0)],
            4329847: [(4329847, 0, 0), (312327, 1, 1)],
        }
        self.atc_to_ingredients: dict[int, list[CandidateRow]] = {
            21601855: [r for r in self.tier1_rows if r.concept_id in {1539403, 1545958}],
            21601787: [r for r in self.tier1_rows if r.concept_id == 1308216],
            21604254: [r for r in self.tier1_rows if r.concept_id == 1174888],
            21600962: [r for r in self.tier1_rows if r.concept_id == 1310149],
            21600972: [r for r in self.tier1_rows if r.concept_id == 1367571],
        }
        self.exclusions_by_ancestor: dict[int, list[CandidateRow]] = {
            # M-1: Only gestational/neonatal diabetes, NEVER pre-existing T2DM in pregnancy
            201820: [r for r in self.tier1_rows if r.concept_id == 4024659],
        }
        self.unit_stats: dict[int, tuple[MeasurementUnitStat, ...]] = {
            3004410: (MeasurementUnitStat(8554, 118081),),
            3004249: (MeasurementUnitStat(8876, 201756),),
            3012888: (MeasurementUnitStat(8876, 201756),),
            3027114: (MeasurementUnitStat(8840, 62812),),
            3009966: (MeasurementUnitStat(8840, 62812),),
            3007070: (MeasurementUnitStat(8840, 62812),),
            3022192: (MeasurementUnitStat(8840, 62812),),
            46236952: (MeasurementUnitStat(8795, 56222), MeasurementUnitStat(None, 120000)),
            9900001: (MeasurementUnitStat(8554, 90), MeasurementUnitStat(9529, 10)),
            9900002: (MeasurementUnitStat(None, 50),),
        }

    def fetch_cohort_size(self) -> int:
        return self.cohort_size

    def fetch_embeddings_fingerprint(self) -> str:
        return self.embeddings_fingerprint

    def query_tier1_lexical(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        trigram_threshold: float = 0.25,
        word_similarity_threshold: float = 0.55,
    ) -> list[CandidateRow]:
        out: list[CandidateRow] = []
        p_low = phrase.casefold().strip()
        for row in self.tier1_rows:
            if domain is not None and row.domain_id != domain.value:
                continue
            if row.concept_class_id == "Answer":
                continue
            name_low = row.concept_name.casefold()
            if name_low == p_low:
                best = 1.0
                matched = row.concept_name
            else:
                syns = [s.strip() for s in row.concept_synonym_names.split(" | ") if s.strip()]
                exact_syn = next((s for s in syns if s.casefold() == p_low), None)
                if exact_syn is not None:
                    best = 0.98
                    matched = exact_syn
                else:
                    n_sim = 0.90 * _jaccard_trigrams(p_low, row.concept_name)
                    s_sim = 0.85 * max(_jaccard_trigrams(p_low, s) for s in syns) if syns else 0.0
                    best = max(n_sim, s_sim)
                    matched = row.concept_name if n_sim >= s_sim else row.concept_synonym_names
            if best >= min(trigram_threshold, word_similarity_threshold * 0.5):
                out.append(
                    CandidateRow(
                        row.concept_id,
                        row.concept_name,
                        row.domain_id,
                        row.vocabulary_id,
                        row.concept_class_id,
                        row.standard_concept,
                        row.concept_synonym_names,
                        row.direct_person_count,
                        row.descendant_person_count,
                        row.is_direct_cohort_concept,
                        best,
                        matched,
                    )
                )
        out.sort(key=lambda r: (-r.score, -r.descendant_person_count, r.concept_id))
        return out[:top_k]

    def query_tier1_semantic(
        self,
        query_vector: Sequence[float],
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        overfetch: int = 45,
        ef_search: int = 64,
    ) -> list[CandidateRow]:
        del overfetch, ef_search
        scored: list[CandidateRow] = []
        for row in self.tier1_rows:
            if domain is not None and row.domain_id != domain.value:
                continue
            if row.concept_class_id == "Answer":
                continue
            sim = _cosine(query_vector, self._tier1_vecs[row.concept_id])
            scored.append(
                CandidateRow(
                    row.concept_id,
                    row.concept_name,
                    row.domain_id,
                    row.vocabulary_id,
                    row.concept_class_id,
                    row.standard_concept,
                    row.concept_synonym_names,
                    row.direct_person_count,
                    row.descendant_person_count,
                    row.is_direct_cohort_concept,
                    sim,
                    row.concept_name,
                )
            )
        scored.sort(key=lambda r: (-r.score, r.concept_id))
        return scored[:top_k]

    def query_tier2_athena(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 25,
        trigram_threshold: float = 0.35,
    ) -> list[CandidateRow]:
        out: list[CandidateRow] = []
        p_low = phrase.casefold().strip()
        for row in self.tier2_rows:
            if domain is not None and row.domain_id != domain.value:
                continue
            if row.concept_class_id == "Answer":
                continue
            if row.standard_concept != "S" and not (
                row.standard_concept == "C"
                and row.vocabulary_id == "ATC"
                and row.domain_id == "Drug"
            ):
                continue
            sim = (
                1.0
                if row.concept_name.casefold() == p_low
                else 0.90 * _jaccard_trigrams(p_low, row.concept_name)
            )
            if sim >= trigram_threshold:
                out.append(
                    CandidateRow(
                        row.concept_id,
                        row.concept_name,
                        row.domain_id,
                        row.vocabulary_id,
                        row.concept_class_id,
                        row.standard_concept,
                        row.concept_synonym_names,
                        0,
                        0,
                        False,
                        sim,
                        row.concept_name,
                    )
                )
        out.sort(key=lambda r: (-r.score, r.concept_id))
        return out[:top_k]

    def fetch_standard_descendant_ids(
        self,
        ancestor_ids: Sequence[int],
        *,
        min_levels_limit: int | None = None,
    ) -> tuple[int, ...]:
        found: set[int] = set()
        for anc in ancestor_ids:
            for desc_id, min_lvl, _max_lvl in self.descendants_by_ancestor.get(anc, [(anc, 0, 0)]):
                if min_levels_limit is None or min_lvl <= min_levels_limit:
                    found.add(desc_id)
        return tuple(sorted(found))

    def fetch_atc_rxnorm_ingredients(
        self,
        atc_concept_ids: Sequence[int],
        *,
        active_only: bool = True,
    ) -> list[CandidateRow]:
        del active_only
        out: list[CandidateRow] = []
        for aid in atc_concept_ids:
            out.extend(self.atc_to_ingredients.get(aid, []))
        return out

    def fetch_atc_concepts_by_codes(self, atc_codes: Sequence[str]) -> list[CandidateRow]:
        return [
            self.atc_rows_by_code[c.upper()]
            for c in atc_codes
            if c.upper() in self.atc_rows_by_code
        ]

    def fetch_exclusion_candidates(
        self,
        ancestor_concept_id: int,
        name_patterns: Sequence[str],
    ) -> list[CandidateRow]:
        del name_patterns
        return list(self.exclusions_by_ancestor.get(ancestor_concept_id, []))

    def fetch_exact_distinct_person_count(
        self,
        domain: OMOPDomain,
        included_concept_ids: Sequence[int],
        *,
        excluded_concept_ids: Sequence[int] = (),
        use_drug_ancestor_join: bool = False,
    ) -> int:
        inc = set(included_concept_ids) - set(excluded_concept_ids)
        if domain == OMOPDomain.DRUG and use_drug_ancestor_join:
            if {1310149, 1367571}.issubset(inc):
                return 793
            if {1539403, 1545958}.issubset(inc):
                return 2696
            if 1308216 in inc:
                return 3095
            if 1174888 in inc:
                return 1427
            if 1310149 in inc:
                return 129
        if domain == OMOPDomain.CONDITION:
            if 201826 in inc:
                return 819
            if 4329847 in inc:
                return 552
            if 46271022 in inc:
                return 1883
            if 313217 in inc:
                return 99
            if 440417 in inc:
                return 69
            if 7700002 in inc:
                return 42
        if domain == OMOPDomain.MEASUREMENT:
            if {3004249, 3012888}.issubset(inc):
                return 11804
            if {3027114, 3009966, 3007070, 3022192}.issubset(inc):
                return 7700
        if domain == OMOPDomain.PROCEDURE and 4301351 in inc:
            return 4100
        return sum(r.direct_person_count for r in self.tier1_rows if r.concept_id in inc)

    def fetch_measurement_unit_stats(
        self,
        measurement_concept_ids: Sequence[int],
    ) -> tuple[MeasurementUnitStat, ...]:
        totals: dict[int | None, int] = {}
        for cid in measurement_concept_ids:
            for stat in self.unit_stats.get(cid, ()):
                totals[stat.unit_concept_id] = totals.get(stat.unit_concept_id, 0) + stat.row_count
        return tuple(
            MeasurementUnitStat(uid, cnt)
            for uid, cnt in sorted(
                totals.items(),
                key=lambda kv: (-kv[1], kv[0] is None, kv[0] or 0),
            )
        )

    def fetch_active_concepts_by_exact_names(
        self,
        concept_names: Sequence[str],
        *,
        domain: OMOPDomain | None = None,
    ) -> list[CandidateRow]:
        wanted = {n.casefold() for n in concept_names}
        return [
            r
            for r in self.tier1_rows
            if r.standard_concept == "S"
            and r.concept_name.casefold() in wanted
            and (domain is None or r.domain_id == domain.value)
        ]

    def fetch_active_concept_stats_by_ids(
        self,
        concept_ids: Sequence[int],
    ) -> dict[int, tuple[int, int]]:
        wanted = set(concept_ids)
        return {
            r.concept_id: (r.direct_person_count, r.descendant_person_count)
            for r in self.tier1_rows
            if r.concept_id in wanted
        }


# ---------------------------------------------------------------------------
# 1. Stage 1 Extractor Tests (H-1 Proximity, H-2 Suffixes, H-3 Anticoagulants, M-7)
# ---------------------------------------------------------------------------


def test_stage1_proximity_domain_inference_and_admin_suffixes() -> None:
    # H-1: CKD taking lisinopril -> CKD=Condition (NOT Drug!), lisinopril=Drug
    ckd_entities = extract_clinical_entities("chronic kidney disease taking lisinopril")
    by_span = {e.raw_span.casefold(): e for e in ckd_entities}
    assert by_span["chronic kidney disease"].inferred_domain == OMOPDomain.CONDITION
    assert by_span["lisinopril"].inferred_domain == OMOPDomain.DRUG

    # H-1: patients taking warfarin with atrial fibrillation -> warfarin=Drug, AF=Condition
    af_entities = extract_clinical_entities("patients taking warfarin with atrial fibrillation")
    by_span2 = {e.raw_span.casefold(): e for e in af_entities}
    assert by_span2["warfarin"].inferred_domain == OMOPDomain.DRUG
    assert by_span2["atrial fibrillation"].inferred_domain == OMOPDomain.CONDITION

    # H-2: Admin suffix stripping preserves Drug cue and expands cleanly
    opioid_rx = analyze_entity_span("opioid prescriptions")
    assert opioid_rx.raw_span == "opioid prescriptions"
    assert opioid_rx.canonical_query == "OPIOIDS"
    assert opioid_rx.inferred_domain == OMOPDomain.DRUG

    statin_tx = analyze_entity_span("statin therapy")
    assert statin_tx.canonical_query == "HMG CoA reductase inhibitors"
    assert statin_tx.inferred_domain == OMOPDomain.DRUG

    # H-3: Anticoagulants & blood thinners map strictly to B01AA/B01AB/B01AE/B01AF
    for term in ("anticoagulants", "blood thinners"):
        ent = analyze_entity_span(term)
        assert ent.inferred_domain == OMOPDomain.DRUG
        assert ent.atc_class_codes == ("B01AA", "B01AB", "B01AE", "B01AF")


def test_stage1_homonyms_substring_and_stop_nouns() -> None:
    bare_pe = analyze_entity_span("PE")
    assert bare_pe.is_homonym_ambiguous is True

    # M-7: Generic 'diagnosed' no longer forces PE -> Pulmonary embolism
    diag_pe = analyze_entity_span("PE", context_text="patients diagnosed with PE")
    assert diag_pe.is_homonym_ambiguous is True

    # M-7: Substring homonym detection inside short phrase
    preg_pe = analyze_entity_span("PE during pregnancy")
    assert preg_pe.is_homonym_ambiguous is False
    assert preg_pe.canonical_query == "Pre-eclampsia"
    assert preg_pe.inferred_domain == OMOPDomain.CONDITION

    # M-7: Demographic stop-nouns ('women', 'smokers', 'signs') filtered cleanly
    multi = extract_clinical_entities("women with asthma and smokers")
    spans = {e.raw_span.casefold() for e in multi}
    assert "asthma" in spans
    assert "women" not in spans
    assert "smokers" not in spans


# ---------------------------------------------------------------------------
# 2. Stage 2 Pure Weighted RRF & Dynamic Frequency Prior Tests (C-3, M-5)
# ---------------------------------------------------------------------------


def test_stage2_pure_weighted_rrf_math_without_sort_override() -> None:
    cfg = RRFConfig()
    assert compute_frequency_prior(0, cfg) == 0.0
    assert compute_frequency_prior(11_804, cfg, cohort_size=11_804) == pytest.approx(cfg.prior_cap)
    assert compute_frequency_prior(10_000_000, cfg, cohort_size=11_804) == pytest.approx(
        cfg.prior_cap
    )

    rare_winner = CandidateRow(
        100,
        "Pulmonary hypertension",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "",
        5,
        5,
        True,
        0.95,
        "Pulmonary hypertension",
    )
    freq_runner_up = CandidateRow(
        200,
        "Essential hypertension",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "",
        4404,
        4404,
        True,
        0.70,
        "Essential hypertension",
    )

    fused = fuse_weighted_rrf(
        "Pulmonary hypertension",
        lexical_rows=[rare_winner, freq_runner_up],
        semantic_rows=[rare_winner, freq_runner_up],
        cfg=cfg,
        tier=1,
        cohort_size=11_804,
    )
    assert fused[0].row.concept_id == 100
    expected_r1 = (0.60 / 61) + (0.40 / 61) + compute_frequency_prior(5, cfg, cohort_size=11_804)
    assert fused[0].rrf_score == pytest.approx(expected_r1, rel=1e-9)

    # C-3 / M-5: If semantic ranks a synonym/semantic match #1 overall in RRF even when lexical has
    # an exact-name candidate ranked lower, pure RRF order wins (zero exact-name sort override!).
    c_semantic_leader = CandidateRow(
        301,
        "Cardiac arrest",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "",
        10,
        10,
        True,
        0.95,
        "Cardiac arrest",
    )
    c_exact_lower_rrf = CandidateRow(
        302,
        "Heart",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "",
        10,
        10,
        True,
        0.10,
        "Heart",
    )
    fused_pure = fuse_weighted_rrf(
        "Heart",
        lexical_rows=[c_semantic_leader, c_exact_lower_rrf],
        semantic_rows=[c_semantic_leader, c_exact_lower_rrf],
        cfg=cfg,
    )
    assert fused_pure[0].row.concept_id == 301


# ---------------------------------------------------------------------------
# 3. Stage 3 Cache Isolation, Eviction & Complete Key Drift Tests (H-8, M-3)
# ---------------------------------------------------------------------------


def test_stage3_cold_zero_disk_write_corrupt_eviction_and_rrf_key_drift(tmp_path: Path) -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    manifest_v1 = _make_manifest(manifest_id="env-m3-v1", index_hash="1" * 64)
    nested_cache = tmp_path / "cold_dir" / "phrase_cache.sqlite3"
    cache = PhraseCache(nested_cache)

    resolver = ConceptResolver(
        manifest=manifest_v1,
        repository=repo,
        embedder=embedder,
        cache=cache,
    )

    # M-3: CacheMode.COLD must NEVER create .cache/ directory or SQLite file on disk
    cold_res = resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.COLD)
    assert cold_res.cache_hit is False
    assert cache.count() == 0
    assert not nested_cache.exists()
    assert not nested_cache.parent.exists()

    # WARM populates cache
    warm_miss = resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.WARM)
    assert warm_miss.cache_hit is False
    assert nested_cache.exists()
    assert cache.count() == 1
    assert resolver.resolve_phrase("HbA1c", cache_mode=CacheMode.WARM).cache_hit is True
    cache.close()

    # M-3: Corrupt cached JSON on disk -> caught, evicted, and treated as clean cache miss
    raw_conn = sqlite3.connect(str(nested_cache))
    with raw_conn:
        raw_conn.execute("UPDATE phrase_cache SET c4_json = '{corrupt-not-valid-c4'")
    raw_conn.close()

    reopened = PhraseCache(nested_cache)
    assert reopened.get(warm_miss.cache_key, cache_mode=CacheMode.WARM) is None
    assert reopened.count() == 0

    # M-3: Stored manifest_id mismatch -> evicted and treated as miss
    reopened.put(
        warm_miss.cache_key,
        manifest_id="stale-manifest-id",
        contract=warm_miss.contract,
        cache_mode=CacheMode.WARM,
    )
    assert (
        reopened.get(
            warm_miss.cache_key,
            cache_mode=CacheMode.WARM,
            expected_manifest_id=manifest_v1.manifest_id,
        )
        is None
    )
    assert reopened.count() == 0
    reopened.close()

    # H-8: Changing RRFConfig, procedure_min_levels_limit, rules version, or embeddings_fp
    # invalidates the deterministic cache key.
    base_key = build_cache_key(
        manifest=manifest_v1,
        embedding_model_id=embedder.model_id,
        embedding_model_revision=embedder.model_revision,
        embeddings_fingerprint="7045:t1",
        rrf_config=RRFConfig(),
        procedure_min_levels_limit=3,
        pipeline_rules_version=PIPELINE_RULES_VERSION,
        llm_mode="deterministic",
        resolution_mode=ResolutionMode.CHAMPION,
        normalized_phrase="hba1c",
        domain_hint=OMOPDomain.MEASUREMENT,
    )
    diff_rrf = build_cache_key(
        manifest=manifest_v1,
        embedding_model_id=embedder.model_id,
        embedding_model_revision=embedder.model_revision,
        embeddings_fingerprint="7045:t1",
        rrf_config=RRFConfig(w_lex=0.55, w_sem=0.45),
        procedure_min_levels_limit=3,
        pipeline_rules_version=PIPELINE_RULES_VERSION,
        llm_mode="deterministic",
        resolution_mode=ResolutionMode.CHAMPION,
        normalized_phrase="hba1c",
        domain_hint=OMOPDomain.MEASUREMENT,
    )
    diff_fp = build_cache_key(
        manifest=manifest_v1,
        embedding_model_id=embedder.model_id,
        embedding_model_revision=embedder.model_revision,
        embeddings_fingerprint="7045:t2",
        rrf_config=RRFConfig(),
        procedure_min_levels_limit=3,
        pipeline_rules_version=PIPELINE_RULES_VERSION,
        llm_mode="deterministic",
        resolution_mode=ResolutionMode.CHAMPION,
        normalized_phrase="hba1c",
        domain_hint=OMOPDomain.MEASUREMENT,
    )
    assert base_key != diff_rrf
    assert base_key != diff_fp


# ---------------------------------------------------------------------------
# 4. Stage 4 Adversarial Mock-LLM Zero-ID-Invention & H-6 Semantic Guardrails
# ---------------------------------------------------------------------------


class _MockLLMClient:
    def __init__(self, decision: LLMDisambiguationDecision, model_id: str = "mock-llm-v1") -> None:
        self._decision = decision
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def select_candidates(
        self,
        *,
        entity_span: str,
        context_text: str,
        inferred_domain: OMOPDomain | None,
        candidates: tuple[FusedCandidate, ...],
    ) -> LLMDisambiguationDecision:
        del entity_span, context_text, inferred_domain, candidates
        return self._decision


@pytest.mark.parametrize(
    "bad_decision",
    [
        LLMDisambiguationDecision(ConfidenceBand.HIGH, (99999999,), "invented concept id"),
        LLMDisambiguationDecision(ConfidenceBand.HIGH, (0,), "zero concept id"),
        LLMDisambiguationDecision(ConfidenceBand.HIGH, (-42,), "negative concept id"),
        LLMDisambiguationDecision(ConfidenceBand.HIGH, (), "empty selection on HIGH"),
        LLMDisambiguationDecision(
            ConfidenceBand.HIGH, (201826,), "SELECT * FROM vocab.concept WHERE 1=1"
        ),
        LLMDisambiguationDecision(
            ConfidenceBand.HIGH, (201826,), "valid; DROP TABLE vocab.concept"
        ),
        # H-6: AMBIGUOUS with < 2 IDs
        LLMDisambiguationDecision(ConfidenceBand.AMBIGUOUS, (201826,), "single id ambiguous"),
        # H-6: ABSTAIN with non-empty IDs
        LLMDisambiguationDecision(ConfidenceBand.ABSTAIN, (201826,), "abstain with id"),
        # H-6: ZERO_COHORT on populated candidate (819 patients)
        LLMDisambiguationDecision(ConfidenceBand.ZERO_COHORT, (201826,), "falsely claims zero"),
    ],
)
def test_stage4_adversarial_mock_llm_rejected_fail_closed(
    bad_decision: LLMDisambiguationDecision,
) -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=embedder,
        cache=PhraseCache(None),
        llm_client=_MockLLMClient(bad_decision),
    )
    with pytest.raises(TerminologyGuardrailError):
        resolver.resolve_phrase("Type 2 diabetes mellitus", cache_mode=CacheMode.COLD)


def test_stage4_llm_rejects_mixed_domains_and_non_standard_in_non_drug() -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    # Mixed domains on HIGH
    mixed_llm = _MockLLMClient(
        LLMDisambiguationDecision(ConfidenceBand.HIGH, (201826, 3004410), "mixed cond+meas")
    )
    # Inject a query whose bounded set includes both Condition (201826) and Measurement (3004410)
    # by testing _validate_llm_decision directly via a custom stub candidate set.
    from engine.terminology.disambiguator import _validate_llm_decision

    cond_fc = FusedCandidate(
        repo.tier1_rows[1], 1, 1, 1.0, 1.0, 0.0, 0.02, "Type 2 diabetes mellitus", True, 1
    )
    meas_fc = FusedCandidate(repo.tier1_rows[21], 2, 2, 0.8, 0.8, 0.0, 0.015, "HbA1c", False, 1)
    non_std_cond = FusedCandidate(
        CandidateRow(
            999111,
            "Classification cond",
            "Condition",
            "SNOMED",
            "Class",
            "C",
            "",
            0,
            0,
            False,
            0.9,
            "Classification cond",
        ),
        3,
        3,
        0.7,
        0.7,
        0.0,
        0.01,
        "Classification cond",
        False,
        1,
    )

    with pytest.raises(TerminologyGuardrailError, match="mixed OMOP domains"):
        _validate_llm_decision(
            mixed_llm.select_candidates(
                entity_span="x",
                context_text="x",
                inferred_domain=None,
                candidates=(cond_fc, meas_fc),
            ),
            (cond_fc, meas_fc),
        )

    with pytest.raises(TerminologyGuardrailError, match="non-standard concept"):
        _validate_llm_decision(
            LLMDisambiguationDecision(ConfidenceBand.HIGH, (999111,), "non-standard cond"),
            (cond_fc, non_std_cond),
        )


# ---------------------------------------------------------------------------
# 5. Stage 5 Rollup, Live Count Governance, Surgical Exclusions, Depth & Arm B
# ---------------------------------------------------------------------------


def test_stage5_c1_tier2_live_count_promotion_and_unknown_domain_fail_closed() -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=embedder,
        cache=PhraseCache(None),
    )

    # C-1: Tier 2 candidate 7700002 has 42 live patients -> MUST promote to HIGH (not ZERO_COHORT!)
    res = resolver.resolve_phrase("Hidden cohort cardiac finding", cache_mode=CacheMode.COLD)
    assert res.contract.confidence_band == ConfidenceBand.HIGH
    assert res.contract.matched_distinct_person_count == 42

    # M-2: Non-standard / Answer Tier 2 row degrades cleanly to ABSTAIN without IndexError
    ans_res = resolver.resolve_phrase("Nonstandard measurement code", cache_mode=CacheMode.COLD)
    assert ans_res.contract.confidence_band == ConfidenceBand.ABSTAIN

    # C-3: Unknown domain string fails closed instead of silently coercing to Observation
    rollup = ConceptRollupEngine(repo, TerminologyConfig(cache_path=None))
    bad_row = CandidateRow(
        999222,
        "Bogus Note",
        "Note",
        "LOINC",
        "Clinical Note",
        "S",
        "",
        10,
        10,
        True,
        1.0,
        "Bogus Note",
    )
    bad_fc = FusedCandidate(bad_row, 1, 1, 1.0, 1.0, 0.0, 0.02, "Bogus Note", True, 1)
    with pytest.raises(ValueError, match="Unsupported/non-clinical OMOP domain_id"):
        rollup.build_contract(
            ExtractedEntity("Bogus Note", "Bogus Note", None, "Bogus Note"),
            DisambiguationOutcome(ConfidenceBand.HIGH, (bad_fc,), (bad_fc,), tier_used=1),
        )


def test_stage5_surgical_diabetes_exclusions_and_c4_populated_cholesterol_leaf() -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=embedder,
        cache=PhraseCache(None),
    )

    # M-1: Excludes gestational (4024659), keeps pre-existing T2DM in pregnancy (43531010)
    general = resolver.resolve_phrase("Diabetes mellitus", cache_mode=CacheMode.COLD).contract
    assert 4024659 in general.excluded_concept_ids
    assert 43531010 not in general.excluded_concept_ids

    # M-1: Gestational diabetes itself is NOT self-excluded
    gdm = resolver.resolve_phrase(
        "Gestational diabetes mellitus", cache_mode=CacheMode.COLD
    ).contract
    assert 4024659 not in gdm.excluded_concept_ids

    # C-4: "cholesterol" must NEVER return 0-patient HIGH on abstract parent 4299360
    chol = resolver.resolve_phrase("cholesterol", cache_mode=CacheMode.COLD).contract
    assert chol.matched_distinct_person_count > 0
    if chol.confidence_band == ConfidenceBand.HIGH:
        assert all(c.concept_id != 4299360 for c in chol.concepts)
    else:
        assert chol.confidence_band == ConfidenceBand.AMBIGUOUS
        assert len(chol.concepts) >= 2


def test_stage5_procedure_min_levels_vs_max_levels_and_pure_arm_b() -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=embedder,
        cache=PhraseCache(None),
    )

    # H-4: 4301353 has min_levels=2, max_levels=5 -> MUST be included when min_levels_limit=3
    # while 4301355 has min_levels=4 -> MUST be excluded (3 total: 4301352, 4301353, 4301354)
    proc = resolver.resolve_phrase(
        "Surgical procedure",
        domain_hint=OMOPDomain.PROCEDURE,
        cache_mode=CacheMode.COLD,
    ).contract
    assert proc.resolved_descendant_count == 3

    # H-7: Pure Arm B bypasses ATC 'C' -> 'S' rollup and multi-concept AMBIGUOUS homonyms
    arm_b_statin = resolver.resolve_phrase(
        "statins",
        cache_mode=CacheMode.COLD,
        resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
    ).contract
    assert len(arm_b_statin.concepts) == 1
    assert arm_b_statin.concepts[0].standard_concept == "S"
    assert arm_b_statin.concepts[0].include_descendants is False
    assert arm_b_statin.resolved_descendant_count == 0
    assert arm_b_statin.matched_distinct_person_count == 0

    arm_b_ms = resolver.resolve_phrase(
        "MS",
        cache_mode=CacheMode.COLD,
        resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
    ).contract
    assert arm_b_ms.confidence_band != ConfidenceBand.AMBIGUOUS
    assert len(arm_b_ms.concepts) <= 1


def test_stage5_anticoagulants_atc_and_loinc_units() -> None:
    embedder = StubEmbedder()
    repo = FakeTerminologyRepository(embedder)
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=embedder,
        cache=PhraseCache(None),
    )

    # H-3: "blood thinners" / "anticoagulants" expand strictly to B01AA/AB/AE/AF ingredients
    for phrase in ("anticoagulants", "blood thinners"):
        c4 = resolver.resolve_phrase(phrase, cache_mode=CacheMode.COLD).contract
        assert c4.confidence_band == ConfidenceBand.HIGH
        assert {c.concept_id for c in c4.concepts} == {1310149, 1367571}
        assert c4.matched_distinct_person_count == 793
        assert all(c.standard_concept == "S" and c.include_descendants for c in c4.concepts)

    # LOINC unit checks & ZERO_COHORT measurement
    egfr = resolver.resolve_phrase("eGFR", cache_mode=CacheMode.COLD).contract
    assert egfr.dominant_unit_concept_id == 8795
    assert egfr.unit_homogeneity_flag is False

    zc_meas = resolver.resolve_phrase(
        "Rare plasma biomarker assay",
        domain_hint=OMOPDomain.MEASUREMENT,
        cache_mode=CacheMode.COLD,
    ).contract
    assert zc_meas.confidence_band == ConfidenceBand.ZERO_COHORT
    assert zc_meas.dominant_unit_concept_id is None
    assert zc_meas.unit_homogeneity_flag is True


# ---------------------------------------------------------------------------
# 6. Behavioral SapBERT [CLS] Pooling, SQL Hygiene & Import Boundary Tests
# ---------------------------------------------------------------------------


def test_sapbert_cls_pooling_behavior_and_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(SAPBERT_MODEL_REVISION) == 40
    assert validate_pinned_revision(SAPBERT_MODEL_REVISION) == SAPBERT_MODEL_REVISION
    assert SAPBERT_EMBEDDING_DIM == 768
    with pytest.raises(ValueError):
        validate_pinned_revision("main")

    # Behavioral proof: outputs.last_hidden_state[:, 0] is used, NOT pooler_output
    cls_vec = torch.zeros((1, 1, SAPBERT_EMBEDDING_DIM), dtype=torch.float32)
    cls_vec[0, 0, 0] = 3.0
    cls_vec[0, 0, 1] = 4.0  # L2 norm -> [0.6, 0.8, 0, ...]
    pooler_vec = torch.zeros((1, SAPBERT_EMBEDDING_DIM), dtype=torch.float32)
    pooler_vec[0, 5] = 9.0  # Distinct tensor to prove pooler_output is ignored

    class _FakeTokenizer:
        def __call__(self, batch, **_kwargs):
            return {"input_ids": torch.ones((len(batch), 2), dtype=torch.long)}

    class _FakeModel:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, **_encoded):
            return SimpleNamespace(last_hidden_state=cls_vec, pooler_output=pooler_vec)

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeTokenizer()),
        AutoModel=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    embedder = SapBERTEmbedder(device="cpu")
    assert embedder.local_files_only is True
    vecs = embedder.embed_texts(["heart attack"])
    assert len(vecs) == 1
    assert vecs[0][0] == pytest.approx(0.6, abs=1e-6)
    assert vecs[0][1] == pytest.approx(0.8, abs=1e-6)
    assert vecs[0][5] == pytest.approx(0.0, abs=1e-6)

    # Verify clean canonical text formatting drops synonym blobs
    assert format_embedded_text("Myocardial infarction", "Heart attack | MI") == (
        "Myocardial infarction"
    )

    # Verify SQL builders emit literal clinical predicates and word_similarity <%
    for dom in (
        OMOPDomain.CONDITION,
        OMOPDomain.DRUG,
        OMOPDomain.MEASUREMENT,
        OMOPDomain.PROCEDURE,
        OMOPDomain.OBSERVATION,
    ):
        hnsw_sql = build_hnsw_semantic_sql(dom)
        assert f"WHERE domain_id = '{dom.value}' AND concept_class_id <> 'Answer'" in hnsw_sql
        assert "domain_id = %s" not in hnsw_sql

    lex_sql = build_tier1_lexical_sql(OMOPDomain.CONDITION)
    assert "OPERATOR(vocab.<%%)" in lex_sql
    t2_sql = build_tier2_fallback_sql(None)
    assert "concept_class_id <> 'Answer'" in t2_sql

    # Verify zero forbidden internal imports across engine/terminology/*.py
    forbidden_prefixes = (
        "engine.orchestrator",
        "engine.analytics",
        "engine.presentation",
        "data_platform",
        "eval_lab",
        "desktop_ui",
    )
    for py_file in sorted(TERMINOLOGY_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import {alias.name} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(forbidden_prefixes), (
                    f"Forbidden from-import {mod} in {py_file.name}"
                )


def test_trend_domain_agnostic_and_multi_entity_conjunction_event_splits() -> None:
    # 1. Domain-agnostic "trend" cue must NOT force MEASUREMENT onto Condition entities (dev-t2-02)
    t2dm_ent = analyze_entity_span(
        "type 2 diabetes mellitus",
        context_text="Show the monthly trend of type 2 diabetes mellitus since 2020",
    )
    assert t2dm_ent.inferred_domain != OMOPDomain.MEASUREMENT

    # 2. Compound "both X and Y" and clinical event predicates split cleanly (dev-t3-01, dev-t3-03)
    both_ents = extract_clinical_entities(
        "How many patients have both essential hypertension and chronic kidney disease?"
    )
    assert [e.raw_span for e in both_ents] == [
        "essential hypertension",
        "chronic kidney disease",
    ]

    htn_mi_ents = extract_clinical_entities("How many patients with HTN had a heart attack?")
    assert [e.canonical_query for e in htn_mi_ents] == ["Essential hypertension", "heart attack"]

    for pred in ("developed", "experienced"):
        ents = extract_clinical_entities(f"How many patients with type 2 diabetes {pred} stroke?")
        assert len(ents) == 2

    # 3. Preserve single-entity event phrasing without spurious empty split
    proc_ents = extract_clinical_entities("How many patients had a surgical procedure?")
    assert len(proc_ents) == 1
    assert proc_ents[0].raw_span == "surgical procedure"


def test_drug_on_cue_requires_clinical_exposure_anchor() -> None:
    # Analytical/statistical "on" phrasing must NOT force OMOPDomain.DRUG onto a Condition
    assert (
        analyze_entity_span(
            "asthma",
            context_text="monthly trend and anomaly on asthma",
        ).inferred_domain
        is None
    )
    assert (
        analyze_entity_span(
            "heart failure",
            context_text="statistical analysis on heart failure",
        ).inferred_domain
        is None
    )
    assert (
        analyze_entity_span(
            "hypertension",
            context_text="report on hypertension",
        ).inferred_domain
        is None
    )
    for analytical_noun in (
        "trend",
        "anomaly",
        "anomalies",
        "analysis",
        "test",
        "report",
        "study",
        "data",
        "statistics",
        "rates",
        "effect",
        "impact",
        "focus",
        "check",
    ):
        assert (
            analyze_entity_span(
                "asthma",
                context_text=f"Show {analytical_noun} on asthma",
            ).inferred_domain
            != OMOPDomain.DRUG
        )

    # Genuine clinical-exposure "on" anchors MUST continue inferring OMOPDomain.DRUG
    assert (
        analyze_entity_span("warfarin", context_text="patients on warfarin").inferred_domain
        == OMOPDomain.DRUG
    )
    assert (
        analyze_entity_span(
            "statins",
            context_text="adults currently on statins",
        ).inferred_domain
        == OMOPDomain.DRUG
    )
    assert (
        analyze_entity_span(
            "metformin",
            context_text="patients with diabetes who are on metformin",
        ).inferred_domain
        == OMOPDomain.DRUG
    )
    assert (
        analyze_entity_span(
            "metformin",
            context_text="patients on metformin vs lisinopril",
        ).inferred_domain
        == OMOPDomain.DRUG
    )
    assert (
        analyze_entity_span(
            "albuterol",
            context_text="Compare patients on albuterol vs. those not on albuterol",
        ).inferred_domain
        == OMOPDomain.DRUG
    )
    assert (
        analyze_entity_span(
            "anticoagulants",
            context_text="patients on anticoagulants with PE",
        ).inferred_domain
        == OMOPDomain.DRUG
    )
    pe_ent = analyze_entity_span("PE", context_text="patients on anticoagulants with PE")
    assert pe_ent.canonical_query == "Pulmonary embolism"
    assert pe_ent.inferred_domain == OMOPDomain.CONDITION


def test_high01_extractor_unseen_probes_condition_on_drug_and_procedures() -> None:
    # Probe 2: <Condition> on <Drug> splits cleanly and resolves CONDITION + DRUG
    ents = extract_clinical_entities("patients with Parkinson disease on levodopa")
    assert [e.raw_span for e in ents] == ["Parkinson disease", "levodopa"]
    assert ents[0].inferred_domain == OMOPDomain.CONDITION
    assert ents[1].inferred_domain == OMOPDomain.DRUG

    # Probe 4/analytical "on": report on atrial fibrillation NOT forced to DRUG
    assert (
        analyze_entity_span(
            "atrial fibrillation",
            context_text="report on atrial fibrillation",
        ).inferred_domain
        is None
    )

    # Probe 5: Non-drug support procedures on "on <X>" NOT forced to DRUG, zero stray 'are'
    dial_ents = extract_clinical_entities("How many patients are currently on dialysis?")
    assert [e.raw_span for e in dial_ents] == ["dialysis"]
    assert dial_ents[0].inferred_domain != OMOPDomain.DRUG

    for proc_term in ("hemodialysis", "mechanical ventilation", "ecmo", "cpap"):
        assert (
            analyze_entity_span(
                proc_term,
                context_text=f"patients currently on {proc_term}",
            ).inferred_domain
            != OMOPDomain.DRUG
        )


def test_pr2_existential_and_clinic_trailing_noise_stripping() -> None:
    """PR #2: existential and clinic breakdown suffixes are stripped cleanly."""
    ca_ents = extract_clinical_entities("how many cancer patients are there")
    assert [e.raw_span for e in ca_ents] == ["cancer"]

    dm_ents = extract_clinical_entities("how many diabetes patients are there in each clinic")
    assert [e.raw_span for e in dm_ents] == ["diabetes"]

    direct = analyze_entity_span("cancer patients are there")
    assert direct.raw_span == "cancer"
    assert direct.canonical_query == "cancer"

    # Acronyms and homonyms remain untouched
    assert analyze_entity_span("PE").is_homonym_ambiguous is True
    assert analyze_entity_span("BP").canonical_query == "blood pressure"


def test_pr2_grain_level_compounds_do_not_force_measurement_domain() -> None:
    """HIGH-03: Grain-level compounds never trigger MEASUREMENT while real lab levels do."""
    for grain_ctx, span in (
        ("Give me a patient-level line list of cancer patients", "cancer"),
        ("Export patient-level line list of asthma patients", "asthma"),
        ("Show person-level extract of cancer patients", "cancer"),
        ("Pull cohort-level table for asthma patients", "asthma"),
        ("Generate row-level list of cancer patients", "cancer"),
        ("Show patient level list of asthma patients", "asthma"),
        ("Produce visit-level summary for cancer patients", "cancer"),
    ):
        ent = analyze_entity_span(span, context_text=grain_ctx)
        assert ent.inferred_domain != OMOPDomain.MEASUREMENT, grain_ctx
        assert ent.inferred_domain is None, grain_ctx

    assert (
        analyze_entity_span(
            "HbA1c",
            context_text="What is the average HbA1c level for diabetic patients?",
        ).inferred_domain
        == OMOPDomain.MEASUREMENT
    )
    assert (
        analyze_entity_span(
            "glucose",
            context_text="Show fasting glucose levels in adults",
        ).inferred_domain
        == OMOPDomain.MEASUREMENT
    )
    assert (
        analyze_entity_span(
            "serum potassium",
            context_text="Check latest serum potassium level",
        ).inferred_domain
        == OMOPDomain.MEASUREMENT
    )
