# Milestone M3 Verification Receipt — PASSED

- **Milestone ID**: `M3` — *Clinical Concept Resolution Engine (`engine/terminology/`)*
- **Status**: **PASSED** (Clean-tree `C1` manifest frozen on Commit #1; all 164/164 offline + live PostgreSQL 18 tests green)
- **Timestamp**: `2026-12-02T07:24:58Z`
- **M3 Code Freeze Commit #1**: `910fc5a498d3bcc227be715072d5193d165afae0` (`910fc5a`)
- **Frozen `C1` (`manifests/environment_manifest.json`)**: `manifest_id = env-manifest-m2-fe1d49f51391`, `git_sha = 910fc5a498d3bcc227be715072d5193d165afae0`, `postgres_index_inventory_hash = ae350a3e1526b18bb438b461d7d1012364169b65b85d672d3da36c145bbb451c`
- **Frozen `C2` (`manifests/dq_audit_summary.json`)**: `dq-audit-m2-311e03accd6a` (`manifest_id = env-manifest-m2-fe1d49f51391`, `overall_status = WARN`) — synced via `clinicalprism-dbt emit-dq` against the frozen M3 `C1` manifest and verified in live parity with `analytics_mart.dq_audit_summary` (zero changes to `data_platform/dbt_omop/`, `omop_cdm`, or `analytics_mart`).
- **Database**: `clinicalprism` on `PostgreSQL 18.7 (Homebrew)` with `pgvector 0.8.7` & `pg_trgm 1.6` (`WITH SCHEMA vocab`)
- **Pinned Embedding Model**: `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` @ `090663c3ae57bf35ffe4d0d468a2a88d03051a4d` (`model.safetensors`, `outputs.last_hidden_state[:, 0]`, 768-dim L2-normalized, clean canonical `concept_name` inputs, Apple Silicon `mps`, `local_files_only=True` default at runtime)
- **Python / uv**: `Python 3.12.16` / `uv` (`uv sync --locked`)

---

## 1. `vocab.concept_embeddings` Build Summary (`clinicalprism_admin`)

- **Build Elapsed Time**: `21.392s` (local cached SapBERT `mps` encoding + bulk load + 9 indexes + `autocommit=True` `VACUUM ANALYZE`)
- **Storage Tuning**: `WITH (toast_tuple_target = 8160)` + `ALTER COLUMN embedding SET STORAGE PLAIN` (inline `3,080`-byte `vocab.vector(768)`, zero TOAST overhead)
- **Row Counts**: `7,045` total (`6,364` active `'S'` from `analytics_mart.mart_active_concepts` + `681` active-ancestor ATC `'C'` drug classes joined via `vocab.concept_ancestor.descendant_concept_id = analytics_mart.mart_drug_exposures.drug_concept_id`; `100%` embedding clean canonical `concept_name`)
- **By `domain_id`**: `Condition` `2,532` | `Drug` `2,118` | `Procedure` `933` | `Measurement` `846` | `Observation` `593` | `Visit` `9` | `Race` `5` | `Note` `3` | `Ethnicity` `2` | `Gender` `2` | `Episode` `1` | `Spec Anatomic Site` `1`

---

## 2. Production-SQL `EXPLAIN (ANALYZE, FORMAT JSON)` Proofs (`manifests/m3_explain_checks.json`)

Executed strictly under `clinicalprism_ro` against **actual production SQL builders** (`build_hnsw_semantic_sql`, `build_tier1_lexical_sql`, `build_tier2_fallback_sql`) with **zero planner hints** (`enable_seqscan` untouched):

| Check Name | Verified Index(es) | Exec Time (ms) | Rows | Forbidden Seq Scan |
| :--- | :--- | ---: | ---: | :---: |
| `hnsw_condition_partial` | `idx_concept_embeddings_hnsw_condition` | 2.848 | 30 | No |
| `hnsw_drug_partial` | `idx_concept_embeddings_hnsw_drug` | 3.005 | 30 | No |
| `hnsw_measurement_partial` | `idx_concept_embeddings_hnsw_measurement` | 2.741 | 30 | No |
| `hnsw_procedure_partial` | `idx_concept_embeddings_hnsw_procedure` | 2.862 | 30 | No |
| `hnsw_observation_partial` | `idx_concept_embeddings_hnsw_observation` | 2.007 | 30 | No |
| `hnsw_all_clinical` | `idx_concept_embeddings_hnsw_all` | 5.576 | 30 | No |
| `tier1_lexical_condition_production` | `idx_mart_active_concepts_name_trgm`, `idx_mart_active_concepts_synonym_trgm` | 2.330 | 5 | No |
| `tier1_lexical_drug_production` | `idx_mart_active_concepts_name_trgm`, `idx_mart_active_concepts_synonym_trgm`, `idx_concept_embeddings_atc_name_trgm`, `idx_concept_embeddings_atc_synonym_trgm` | 2.165 | 14 | No |
| `tier2_athena_zero_cohort_production` | `idx_concept_name_trgm`, `idx_concept_synonym_name_trgm` | 1228.515 | 25 | No |
| `tier2_athena_abstain_production` | `idx_concept_name_trgm`, `idx_concept_synonym_name_trgm` | 574.111 | 0 | No |

---

## 3. Live PostgreSQL 18 Dev Clinical Sweep (Tier 3 & Tier 6)

| Query Phrase | Band | Resolved `'S'` Anchor(s) | `include_desc` | Excluded IDs | Persons (Arm C) | Arm B → Arm C | Dom. Unit ID | Unit Homog. |
| :--- | :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| `T2DM` | `HIGH` | `201826` Type 2 diabetes mellitus | `True` | `0` | 819 | — | `None` | `True` |
| `diabetes mellitus` | `HIGH` | `201820` Diabetes mellitus | `True` | `18` (gestational/neonatal only; keeps `43531008`/`43531010`) | 819 | `0 → 819` | `None` | `True` |
| `HTN` | `HIGH` | `320128` Essential hypertension | `True` | `0` | 4,404 | — | `None` | `True` |
| `PE` *(ctx: anticoagulants)* | `HIGH` | `440417` Pulmonary embolism | `True` | `0` | 69 | `0 → 69` | `None` | `True` |
| `statins` | `HIGH` | 6 RxNorm `'S'` Ingredients; ATC `21601855` in provenance | `True` | `0` | 2,698 | `0 → 2,698` | `None` | `True` |
| `metformin` | `HIGH` | `1503297` metformin | `True` | `0` | 393 | `0 → 393` | `None` | `True` |
| `lisinopril` | `HIGH` | `1308216` lisinopril | `True` | `0` | 3,095 | `0 → 3,095` | `None` | `True` |
| `HbA1c` | `HIGH` | `3004410` Hemoglobin A1c | `False` | `0` | 5,138 | — | `8554` | `True` |
| `blood pressure` | `HIGH` | `3004249` Systolic, `3012888` Diastolic | `False` | `0` | 11,804 | — | `8876` | `True` |
| `lipid panel` | `HIGH` | `3027114`, `3009966`, `3007070`, `3022192` | `False` | `0` | 7,700 | — | `8840` | `True` |
| `LDL` / `HDL` / `total chol` / `creat` | `HIGH` | `3009966` / `3007070` / `3027114` / `3051825` | `False` | `0` | 7,700 / 5,617 | — | `8840` | `True` |
| `BMI` | `HIGH` | `3038553` Body mass index (BMI) [Ratio] | `False` | `0` | 11,521 | — | `9531` | `True` |
| `eGFR` | `HIGH` | `46236952` Glomerular filtration rate (MDRD) | `False` | `0` | 3,907 | — | `8795` | **`False`** |
| `colonoscopy` | `HIGH` | `4249893` Colonoscopy | `True` | `0` | 3,153 | — | `None` | `True` |
| `Surgical procedure` | `HIGH` | `4301351` Surgical procedure (`min_levels <= 3`) | `True` | `0` | 2,380 | `0 → 2,380` | `None` | `True` |
| `MS` | `AMBIGUOUS` | `374919`, `1110410`, `315273` *(per-option counts in provenance)* | `False` | `0` | 188 *(lead pre-clarif)* | — | `None` | `True` |
| `PE` | `AMBIGUOUS` | `440417`, `439393`, `4240345` *(per-option counts in provenance)* | `False` | `0` | 69 *(lead pre-clarif)* | — | `None` | `True` |
| `Ebola virus disease` | `ZERO_COHORT` | `4285805` Ebola virus disease | `True` | `0` | 0 | — | `None` | `True` |
| `Huntington's chorea` | `ZERO_COHORT` | `374341` Huntington's chorea | `True` | `0` | 0 | — | `None` | `True` |
| `stock price of Pfizer` / `quantum flux capacitor` | `ABSTAIN` | *(empty)* | `False` | `0` | 0 | — | `None` | `True` |

---

## 4. Live PostgreSQL 18 Unseen 16-Phrase Generalization Sweep

| # | Unseen Query Phrase | Band | Resolved `'S'` Anchor(s) | Domain | Persons | Dom. Unit ID | Unit Homog. | Latency (ms) |
| :-: | :--- | :--- | :--- | :--- | ---: | :---: | :---: | ---: |
| 1 | `heart attack` | `HIGH` | `4329847` Myocardial infarction | `Condition` | 552 | `None` | `True` | 35.41 |
| 2 | `hypertension` | `HIGH` | `316866` Hypertensive disorder *(+ `4279525`, `4167493`)* | `Condition` | 4,404 | `None` | `True` | 36.96 |
| 3 | `high blood pressure` | `HIGH` | `316866` Hypertensive disorder *(+ `4279525`, `4167493`)* | `Condition` | 4,404 | `None` | `True` | 42.48 |
| 4 | `kidney failure` | `HIGH` | `192359` Renal failure syndrome | `Condition` | 444 | `None` | `True` | 32.05 |
| 5 | `flu shot` | `HIGH` | `40213154` Influenza, split virus, trivalent, injectable, preservative free | `Drug` | 11,718 | `None` | `True` | 124.09 |
| 6 | `cardiovascular disease` | `HIGH` | `134057` Disorder of cardiovascular system | `Condition` | 5,838 | `None` | `True` | 96.85 |
| 7 | `blood thinners` | `HIGH` | `1367571` heparin, `1301025` enoxaparin, `1310149` warfarin, `19084670` bivalirudin | `Drug` | 999 | `None` | `True` | 77.75 |
| 8 | `anticoagulants` | `HIGH` | `1367571` heparin, `1301025` enoxaparin, `1310149` warfarin, `19084670` bivalirudin | `Drug` | 999 | `None` | `True` | 49.82 |
| 9 | `opioid prescriptions` | `HIGH` | 9 RxNorm `'S'` opioid ingredients (`1174888`, `1124957`, `1154029`, `1102527`, `1103314`, `1110410`, `1201620`, `1133201`, `1103640`) | `Drug` | 2,704 | `None` | `True` | 173.73 |
| 10 | `cholesterol` | `AMBIGUOUS` | `3007070` HDL, `3009966` LDL, `3027114` Total Cholesterol *(populated leaves)* | `Measurement` | 7,700 *(lead pre-clarif)* | `None` | `True` | 36.63 |
| 11 | `gestational diabetes` | `ZERO_COHORT` | `4024659` Gestational diabetes mellitus *(NOT self-excluded)* | `Condition` | 0 | `None` | `True` | 1752.96 |
| 12 | `type 1 diabetes` | `ZERO_COHORT` | `201254` Type 1 diabetes mellitus | `Condition` | 0 | `None` | `True` | 776.93 |
| 13 | `asthma` | `HIGH` | `317009` Asthma | `Condition` | 263 | `None` | `True` | 33.82 |
| 14 | `chronic kidney disease` | `HIGH` | `46271022` Chronic kidney disease | `Condition` | 1,883 | `None` | `True` | 91.35 |
| 15 | `patients taking warfarin with atrial fibrillation` | `HIGH` / `HIGH` | `1310149` warfarin (`Drug`) + `313217` Atrial fibrillation (`Condition`) | `Drug` + `Condition` | 129 / 99 | `None` | `True` | 102.88 |
| 16 | `best pizza in Boston` | `ABSTAIN` | *(empty)* | `—` | 0 | `None` | `True` | 625.65 |

---

## 5. Final Verification Gates Summary (M3 Freeze)

- **Lint & Format**: `uv run ruff check .` (pass), `uv run ruff format --check .` (pass).
- **Import Boundaries**: `uv run lint-imports` (`10 kept, 0 broken`).
- **Offline Suite**: `uv run pytest -v` (`145 passed, 19 deselected` — `19` M3 offline unit tests in `tests/terminology/test_terminology_unit.py` + `126` M0–M2 offline tests).
- **Live PostgreSQL 18 Suite**: `uv run pytest -v -m postgres` (`19 passed, 145 deselected in 25.22s` — `6` M1 + `5` M2 + `8` M3).
- **Combined Milestone Total**: **164 / 164 tests green** (`0` failures, `0` skips).
- **Manifest Freeze Parity**: `C1` (`manifests/environment_manifest.json`) updated cleanly against Commit #1 (`910fc5a`) capturing the 9 new `vocab.concept_embeddings` indexes (`postgres_index_inventory_hash = ae350a3e1526b18bb438b461d7d1012364169b65b85d672d3da36c145bbb451c`); `C2` (`manifests/dq_audit_summary.json`, `dq-audit-m2-311e03accd6a`, `manifest_id = env-manifest-m2-fe1d49f51391`, `overall_status = WARN`) synced via `clinicalprism-dbt emit-dq` against the frozen M3 `C1` manifest and verified in live parity with `analytics_mart.dq_audit_summary` (zero changes to `data_platform/dbt_omop/`, `omop_cdm`, or `analytics_mart`).
- **Untouched Fences**: `engine/contracts/`, `manifests/postgres_readonly_role.sql`, `manifests/semantic_metadata_catalog.yaml`, `data_platform/`, `eval_lab/holdout/`.
