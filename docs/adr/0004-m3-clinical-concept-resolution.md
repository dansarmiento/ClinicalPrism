# ADR-0004: Milestone M3 Clinical Concept Resolution Engine (`engine/terminology/`)

- **Status**: Accepted (Milestone M3 — Remediated Post-Adversarial Audit; Pending Clean-Tree `C1`/`C2` Sync)
- **Date**: 2026-12-01
- **Scope**: Pinned local SapBERT embeddings (`vocab.concept_embeddings` embedding clean canonical `concept_name`), inline `STORAGE PLAIN` + `ef_search = 64` planner tuning, 9-index `pgvector 0.8.7` HNSW + partial ATC `'C'` GIN trigram inventory, Stages 1–5 headless resolution pipeline strictly under `clinicalprism_ro`, production-SQL `EXPLAIN` verification, live-cohort-governed `HIGH` vs. `ZERO_COHORT`, true anticoagulant ATC mapping, surgical diabetes exclusions, `procedure_min_levels_limit = 3`, complete `C1`+`RRF`+index cache key with `COLD` isolation, and deferred clean-tree `C1`/`C2` sync.

---

## 1. Context

Milestone M2 established the 11 Dual-Key `analytics_mart` tables (including `analytics_mart.mart_active_concepts` with `6,364` active standard `'S'` concepts, `99.9017%` reduction vs. `6.48M` `vocab.concept` rows) and enforced exact base-table parity between live `analytics_mart` and `manifests/semantic_metadata_catalog.yaml` (`C3`). Milestone M3 implements the headless Clinical Concept Resolution Engine inside `engine/terminology/`, strictly isolated from sibling `engine/*` modules, `data_platform/*`, `eval_lab/*`, and `desktop_ui/*`, emitting validated, SQL-free `C4 ConceptSetContract` payloads exclusively via `clinicalprism_ro` at query time.

---

## 2. Architectural Decisions

### 2.1 `vocab.concept_embeddings` Placement, Scope & Multi-Ingredient ATC Integrity
- **Schema Placement**: Store biomedical vector embeddings in a dedicated `vocab.concept_embeddings` table owned by `clinicalprism_admin`. Placing this table in `vocab`:
  1. Preserves exact 11-table `analytics_mart` parity with `C3` (`manifests/semantic_metadata_catalog.yaml`) with zero edits to `data_platform/dbt_omop/`.
  2. Survives `dbt build` rebuilds untouched.
  3. Automatically grants read-only `SELECT` to `clinicalprism_ro` and `clinicalprism_ablation1_ro` via M1's `ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA vocab` with zero edits to `manifests/postgres_readonly_role.sql`.
  4. Co-locates embeddings with `pgvector 0.8.7` and `pg_trgm 1.6` extensions installed `WITH SCHEMA vocab`.
  - *Compatibility note*: `tests/ingest/test_postgres_integration.py:99` verifies `summary.table_counts_by_schema["vocab"] == (11 if has_concept_embeddings else 10)` against live `information_schema.tables` (never a vacuous `in {10, 11}`).
- **Population Scope (`7,045` rows)**:
  - All **`6,364`** active standard (`'S'`) concepts from `analytics_mart.mart_active_concepts` (joining `vocab.concept` for actual `standard_concept`).
  - **`681`** active-ancestor **ATC `'C'`** drug classes (`vocabulary_id = 'ATC' AND standard_concept = 'C' AND invalid_reason IS NULL`), joined via `vocab.concept_ancestor.descendant_concept_id = analytics_mart.mart_drug_exposures.drug_concept_id` (NEVER `primary_ingredient_concept_id` alone) so multi-ingredient combination drugs are counted accurately via `COUNT(DISTINCT mde.person_id)`.

### 2.2 Pinned Local SapBERT (`safetensors`), Clean Canonical Text & Hermetic Offline Testing
- **Model Pin**: `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` pinned at exact 40-character Hugging Face commit SHA `090663c3ae57bf35ffe4d0d468a2a88d03051a4d` (`model.safetensors`, `438 MB`, loaded with `use_safetensors=True`; never `"main"`). `SapBERTEmbedder` defaults to `local_files_only=True` so runtime queries never trigger unexpected network traffic (`local_files_only=False` is opt-in only for `build-index`).
- **Canonical Pooling & Clean Input**: Extracts `outputs.last_hidden_state[:, 0]` (`[CLS]` token before pooler — explicitly **not** `outputs.pooler_output`), L2-normalized to `float32` (`768`-dim `vocab.vector(768)`). `format_embedded_text` embeds **clean canonical English `concept_name` only** (matching SapBERT pretraining rather than concatenating multilingual pipe-delimited synonym blobs that dilute cosine scores), while `concept_synonym_names` remains indexed via `pg_trgm` GIN in both `mart_active_concepts` and `vocab.concept_embeddings`.
- **Offline Hermeticity**: `EmbeddingBackend` Protocol enables `StubEmbedder` (deterministic 768-dim char-3gram + token-hash vectors) for default `uv run pytest -v`, gating live SapBERT + PostgreSQL 18 tests under `@pytest.mark.postgres`.

### 2.3 Inline Vector Storage (`STORAGE PLAIN`), `ef_search = 64` & Clinical 9-Index Inventory
- **Inline Storage (Zero Planner Hints)**: `WITH (toast_tuple_target = 8160)` + `ALTER TABLE vocab.concept_embeddings ALTER COLUMN embedding SET STORAGE PLAIN` stores `3,080`-byte `vocab.vector(768)` values inline inside `8 KB` heap pages, eliminating TOAST detoast overhead and giving PG18 accurate heap-page cost estimates.
- **Clinical-Only & Anti-`Answer` HNSW Partial Indexes (No `$1` Parameter Trap)**: `engine/terminology/db.py` dispatches semantic queries through a static whitelisted dictionary keyed by `OMOPDomain | None` emitting literal predicates (`WHERE domain_id = '<Domain>' AND concept_class_id <> 'Answer'`, or `WHERE domain_id IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') AND concept_class_id <> 'Answer'` when domain is `None`), explicitly preventing LOINC `Answer`, `Note`, `Meas Value`, or `Metadata` leakage. Queries execute under `SET LOCAL hnsw.iterative_scan = relaxed_order` and `SET LOCAL hnsw.ef_search = 64` wrapped in `WITH knn AS MATERIALIZED (...)` re-sorted by `(cosine_distance + 0.0) ASC, concept_id ASC`.
- **Exact 9-Index Inventory on `vocab.concept_embeddings`** (plus PK `concept_embeddings_pkey`, followed by `autocommit=True` `VACUUM ANALYZE vocab.concept_embeddings`):
  1–5. `idx_concept_embeddings_hnsw_{condition,drug,measurement,procedure,observation}` (`WHERE domain_id = '<Domain>' AND concept_class_id <> 'Answer'`)
  6. `idx_concept_embeddings_hnsw_other` (`WHERE domain_id NOT IN (...) AND concept_class_id <> 'Answer'`)
  7. `idx_concept_embeddings_hnsw_all` (`WHERE domain_id IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation') AND concept_class_id <> 'Answer'`)
  8–9. `idx_concept_embeddings_atc_name_trgm`, `idx_concept_embeddings_atc_synonym_trgm` (`USING gin (... vocab.gin_trgm_ops) WHERE standard_concept = 'C'`)
- **Production-SQL `EXPLAIN` Verification**: `run_m3_explain_checks` executes `EXPLAIN (ANALYZE, FORMAT JSON)` on the **actual production SQL builders** (`build_hnsw_semantic_sql`, `build_tier1_lexical_sql`, `build_tier2_fallback_sql`) under `clinicalprism_ro` with **zero planner hints** (`enable_seqscan` untouched), proving live index scans on all 6 HNSW indexes, all 4 Tier 1 GIN trigram indexes (`name` + `synonym` `<%`), and both Tier 2 Athena GIN indexes (`idx_concept_name_trgm`, `idx_concept_synonym_name_trgm`).

### 2.4 Static Parameterized `db.py` Coupling Boundary, Keychain Reuse & Fail-Closed Domains
- `engine/terminology/db.py` executes **strictly static, parameterized metadata and cohort-footprint queries** over a cached Keychain `conninfo` and reusable read-only `clinicalprism_ro` session (`CURRENT_USER = 'clinicalprism_ro'`, `default_transaction_read_only = 'on'`), never generating dynamic user SQL, never computing analytical aggregations, and importing zero sibling `engine/*`, `data_platform/*`, `eval_lab/*`, or `desktop_ui/*` modules (`import-linter`: `10 kept, 0 broken`).
- Unknown or non-clinical `domain_id` values fail closed in `_to_omop_domain` (`ValueError`) rather than silently coercing to `OMOPDomain.OBSERVATION`.

### 2.5 Proximity Domain Inference, Pure Weighted RRF, Live Count Governance & Clinical Safety
- **Proximity-Based Domain Inference (Stage 1)**: Replaces fixed `DRUG`-first regex priority with clause-bounded token-distance proximity (`"chronic kidney disease taking lisinopril"` → CKD=`Condition`, lisinopril=`Drug`; `"patients taking warfarin with atrial fibrillation"` → warfarin=`Drug`, AF=`Condition`), strips trailing administrative modifiers (`prescriptions`, `therapy`, `levels`), filters demographic stop-nouns (`women`, `smokers`, `signs`), and supports substring homonym detection (`"PE during pregnancy"` → `Pre-eclampsia`) without generic `"diagnosed"` cue bias.
- **GIN `<%` Word-Similarity & Pure Weighted RRF (Stage 2)**: Tier 1 synonym search uses `%s OPERATOR(vocab.<%) concept_synonym_names` (`SET LOCAL pg_trgm.word_similarity_threshold = 0.55`) with 4-tier lexical scoring (`1.00` exact canonical, `0.98` exact `' | '`-delimited synonym via `STRPOS`, `<= 0.90` `similarity`, `<= 0.85` `word_similarity`). Ranking flows strictly through Weighted RRF ($w_{\text{lex}} = 0.60$, $w_{\text{sem}} = 0.40$, $k = 60$) + dynamic `cohort_size` log-prior capped at `0.0003` (zero sort overrides).
- **Live Cohort Count Governs `HIGH` vs. `ZERO_COHORT`**: Tier 2 fallback (`vocab.concept` + `vocab.concept_synonym` scoped strictly to valid clinical `'S'` or Drug ATC `'C'`, excluding `'Answer'`) never forces `ZERO_COHORT`. Stage 5 always verifies live deduplicated patient counts against `analytics_mart`: `matched_distinct_person_count > 0` → `HIGH`; `matched_distinct_person_count == 0` → `ZERO_COHORT`. In `CHAMPION` mode, `HIGH` **never** emits `0` patients (including Measurement queries like `"cholesterol"`, which prefer populated LOINC leaves `direct_person_count > 0` over unpopulated abstract parents).
- **True Anticoagulant Mapping**: `"anticoagulants"` and `"blood thinners"` map strictly to `B01AA`, `B01AB`, `B01AE`, and `B01AF` (`999` patients across `heparin`, `enoxaparin`, `warfarin`, `bivalirudin`), excluding `B01AC` antiplatelets and `B01AD` thrombolytics.
- **Surgical Diabetes Exclusions**: Narrowed strictly to `%gestational%` and `%neonatal%` descendants so pre-existing Type 1/Type 2 diabetes in pregnancy (`43531008`, `43531010`, `43531009`, `4129519`, `43531007`) are preserved, and `"gestational diabetes"` (`4024659`) is never self-excluded.
- **`TerminologyLLMClient` Semantic Guardrails**: Rejects with `TerminologyGuardrailError` on out-of-set/non-positive IDs, raw SQL, `AMBIGUOUS` with `< 2` IDs, `ABSTAIN` with non-empty IDs, mixed-domain `HIGH`, `ZERO_COHORT` on populated concepts, or non-`'S'` non-Drug concepts.
- **`AMBIGUOUS` Semantics & Transparency**: Requires `>= 2` verified `'S'` candidates, records each option's verified cohort count inside `rrf_provenance`, and sets `matched_distinct_person_count` to the leading candidate's pre-clarification count (never a finalized cohort total).

### 2.6 Procedure Depth Alignment, Pure Arm B & Complete `C1` Cache Key
- **Procedure Depth Contract (`min_levels_of_separation <= 3`)**: Per DOC-03 §3, `procedure_min_levels_limit = 3` filters `vocab.concept_ancestor.min_levels_of_separation <= 3`. **Binding M4 Downstream Contract**: Milestone M4's deterministic SQL compiler MUST apply the identical `ca.min_levels_of_separation <= 3` predicate whenever compiling a `ConceptSetContract` with `domain_id == OMOPDomain.PROCEDURE` and `include_descendants == True`, guaranteeing exact cohort count parity with `C4`.
- **Pure Arm B (`HYBRID_TOP1_NO_ROLLUP`)**: Bypasses ATC `'C'` → `'S'` shortcuts, composite panels, and multi-concept `AMBIGUOUS` homonym branches, selecting strictly Top-1 standard `'S'` candidate (`include_descendants = False`, `resolved_descendant_count = 0`, `direct_person_count`). Arm B's `0`-direct-row hits on parent concepts (`201820`, `440417`) represent the authentic Ablation #2 undercounting signal, whereas `CHAMPION` Arm C strictly enforces `matched_distinct_person_count > 0` for `HIGH`.
- **Complete Cache Key & `COLD` Isolation**: `build_cache_key` hashes `C1` (`manifest_id`, `omop_vocab_release`, `postgres_index_inventory_hash`), SapBERT `model_id`/`revision`, live `embeddings_fingerprint`, full `RRFConfig`, `procedure_min_levels_limit`, `PIPELINE_RULES_VERSION`, `llm_mode`, `resolution_mode`, `normalized_phrase`, and `domain_hint`. `PhraseCache` lazily opens SQLite only on `WARM` operations (`CacheMode.COLD` creates zero directories or files) and evicts corrupted or stale-`manifest_id` entries cleanly.

### 2.7 Deferred Clean-Tree `C1`/`C2` Manifest Sync
- `uv run clinicalprism-dbt update-manifest` → `uv run clinicalprism-dbt emit-dq` will run strictly on a clean committed tree after verification so `C1` (`postgres_index_inventory_hash`, `git_sha`) and `C2` (`manifest_id`) stay synchronized cleanly.

---

## 3. Consequences

- `engine/terminology/` delivers sub-second hybrid clinical concept grounding strictly under `clinicalprism_ro` across both curated Dev and unseen lay/clinical phrases with zero invented IDs, zero raw SQL in `C4`, zero planner hints, and `10/10` `import-linter` contracts kept.
