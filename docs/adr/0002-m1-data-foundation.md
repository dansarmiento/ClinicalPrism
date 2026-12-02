# ADR-0002: Milestone M1 Data Foundation & Indexed PostgreSQL 18

- **Status**: Accepted (Milestone M1)
- **Date**: 2026-12-01
- **Scope**: PostgreSQL 18 runtime, `pgvector` + `pg_trgm` placement, bootstrap privilege split, Synthea v3.3.0 generation, OHDSI Athena ingestion safeguards, 4-layer indexing, DOC-01 Checkpoint #5 baseline, and honest M1 vs. M2 `EXPLAIN ANALYZE` verification boundaries.

---

## 1. Context

Milestone M1 establishes ClinicalPrism's reproducible local PostgreSQL data foundation (`synthea_raw`, `vocab`, `omop_cdm`, `analytics_mart`) on Apple Silicon without Docker/OrbStack, prepares raw Synthea v3.3.0 cohorts and OHDSI OMOP CDM v5.4 tables, and enforces Law 3 (4-schema isolation & read-only perimeter) and Law 4 (zero `dbt seed` bulk data).

---

## 2. Decisions

### 2.1 Native Homebrew PostgreSQL 18, `pgvector`, and `openjdk@17`
- **PostgreSQL 18 (`postgresql@18`) + `pgvector`**: Homebrew's current `pgvector` bottle targets `postgresql@18` / `postgresql@19`. Using `postgresql@18` avoids manual C source compilation while meeting `C1 EnvironmentManifest`'s `postgres_major_version >= 14` contract (`postgres_major_version = 18`).
- **Java (`openjdk@17`) & Cohort Sizing Semantics**: Pinned Synthea v3.3.0 (`SHA-256: 8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445`) runs under Homebrew `openjdk@17` (`-s 42 -cs 42 -r 20261201`) with `--exporter.csv.export=true` and all FHIR/CCDA/JSON exporters explicitly disabled (`--exporter.fhir.export=false`, `--exporter.hospital.fhir.export=false`, `--exporter.practitioner.fhir.export=false`, `--exporter.ccda.export=false`, `--exporter.json.export=false`). In `C1 EnvironmentManifest`, `cohort_tier_size = 10000` records the Synthea living-population target flag (`-p 10000`), whereas `synthea_raw.patients` contains `11,804` total rows (`10,000` living + `1,804` deceased patients generated during simulation).

### 2.2 Superuser vs. `clinicalprism_admin` Bootstrap Split & Defense-in-Depth (`REVOKE TEMP`)
- In PostgreSQL 18, `ALTER ROLE ... NOSUPERUSER ... NOREPLICATION` inside `manifests/postgres_readonly_role.sql` requires superuser execution, whereas `ALTER DEFAULT PRIVILEGES` binds only to the role that executes it unless `FOR ROLE <owner>` is specified.
- **Decision**: Keep `manifests/postgres_readonly_role.sql` **100% unmodified**. A one-time superuser bootstrap creates non-superuser `clinicalprism_admin`, creates database `clinicalprism OWNER clinicalprism_admin`, executes `manifests/postgres_readonly_role.sql` verbatim, transfers ownership of all 4 schemas to `clinicalprism_admin`, and executes `data_platform/ingest/sql/00_bootstrap_admin_privileges.sql` binding `ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin` for `clinicalprism_ro` and `clinicalprism_ablation1_ro`.
- **User-Context GUC Defense vs. M4 Layer 1 AST Guard & `TEMP` Lockdown**: Role-level GUCs (`default_transaction_read_only = on`, `statement_timeout = '15s'`, `lock_timeout = '5s'`, `work_mem = '32MB'`) are user-context defaults that a session could attempt to override with `BEGIN READ WRITE` or `SET`. Therefore, RBAC forms the hard DB perimeter (`REVOKE ALL` on `synthea_raw`/`omop_cdm`/`public` + `REVOKE TEMP ON DATABASE clinicalprism` from `PUBLIC`, `clinicalprism_ro`, and `clinicalprism_ablation1_ro`, ensuring even `BEGIN READ WRITE` fails with `InsufficientPrivilege` on `CREATE TEMP TABLE` or any schema write), complemented in M4 by the Layer 1 SQLGlot AST guardrail rejecting non-`SELECT` statements before execution.
- **Credential Hygiene**: Passwords for `clinicalprism_admin`, `clinicalprism_ro`, and `clinicalprism_ablation1_ro` are generated randomly and stored in macOS Keychain (`service = "clinicalprism-postgres"`), with runtime env-var overrides (`--rotate-passwords` refuses if an env override is active) and zero plaintext credentials on disk.

### 2.3 Installing `pg_trgm` and `vector` Inside `vocab` (Trust Assumption)
- Because `manifests/postgres_readonly_role.sql` revokes all privileges on `public` from `PUBLIC`, `clinicalprism_ro`, and `clinicalprism_ablation1_ro` and sets `search_path = analytics_mart, vocab`, installing `pg_trgm` and `vector` into `public` would block operator resolution for read-only roles.
- **Decision & Trust Assumption**: Install both extensions `WITH SCHEMA vocab` so `%`, `similarity()`, `vocab.gin_trgm_ops`, and `vector` types/operators resolve cleanly via `search_path` without relaxing the `public` lockdown. Because `vocab` precedes nothing sensitive in `search_path = analytics_mart, vocab` and `clinicalprism_admin` is the sole owner of `vocab` (with zero `CREATE` privilege granted to `clinicalprism_ro` or `clinicalprism_ablation1_ro`), placing extensions in `vocab` introduces no untrusted object-shadowing surface.

### 2.4 OHDSI CDM v5.4 DDL, Scoped Athena Bundle, Zero Cross-Table FKs & `COPY` Safeguard
- Official OHDSI CommonDataModel v5.4 PostgreSQL DDL is split cleanly into `vocab` (10 vocabulary tables, leaving `source_to_concept_map` empty) and `omop_cdm` (29 clinical/derived/metadata/cohort tables, initialized empty in M1 for M2 dbt).
- **Scoped Athena Bundle Composition**: The unpacked OHDSI Athena `v5.0 29-AUG-26` bundle contains **58 distinct vocabularies** in `vocab.concept` (plus the `None` metadata row in `vocab.vocabulary`, `59` rows total): Athena's mandatory OMOP CDM structural defaults (e.g., `Domain`, `Concept Class`, `Relationship`, `Type Concept`, `Gender`, `Race`, `Ethnicity`, `Visit`, `Currency`, `ICD10CM`, `HCPCS`, `NDC`, etc.) plus our **7 explicitly selected clinical vocabularies** (`SNOMED`, `RxNorm`, `LOINC`, `CVX`, `UCUM`, `RxNorm Extension`, `ATC`), while explicitly excluding `CPT4` and `MedDRA`. The 3 supplemental Athena metadata CSVs (`CONCEPT_METADATA.csv`, `CONCEPT_RELATIONSHIP_METADATA.csv`, `PACK_CONTENT.csv`) are ignored.
- Cross-table `FOREIGN KEY` constraints are omitted so scoped Athena vocabularies and M2 dbt table rebuilds are never blocked.
- **Athena `COPY` Safeguard**: Athena exports 9 tab-delimited `.csv` files (`CONCEPT.csv`, `VOCABULARY.csv`, `DOMAIN.csv`, `CONCEPT_CLASS.csv`, `CONCEPT_RELATIONSHIP.csv`, `RELATIONSHIP.csv`, `CONCEPT_SYNONYM.csv`, `CONCEPT_ANCESTOR.csv`, `DRUG_STRENGTH.csv`) containing unescaped literal `"` inside `concept_name`. Streaming `COPY ... FROM STDIN` uses `WITH (FORMAT csv, DELIMITER E'\t', HEADER true, QUOTE E'\b', NULL '')` to prevent quote-parsing crashes.

### 2.5 Load-First, Index-Second 4-Layer Indexing & DOC-01 Layer 2 Order
- Primary keys (qualified by `connamespace`) and 4-layer indexes (`04_post_load_indexes.sql`) are created strictly **after** bulk `COPY` loads, followed by `VACUUM ANALYZE` executed under `autocommit=True`.
- Layer 2 composite analytics B-tree indexes strictly follow DOC-01 `(*_concept_id, *_date, person_id)` ordering (e.g., `idx_measurement_concept_date_person` on `omop_cdm.measurement (measurement_concept_id, measurement_date, person_id)`) so date-range queries benefit from leftmost-prefix index scans.

### 2.6 Vocabulary-Aware Audit, Checkpoint #5 Baseline, M1 vs. M2 `EXPLAIN ANALYZE` & Non-Circular Manifest Workflow
- **Vocabulary-Aware, Fanout-Safe Audit**: Baseline unmapped-code auditing routes Synthea `"SYSTEM"` codes accurately (`conditions`: `SNOMED-CT` -> `SNOMED`, `ICD10` -> `ICD10CM`; `procedures`: `SNOMED-CT` -> `SNOMED`, `CDT` -> `CDT`; `allergies`: `Unknown` -> `SNOMED|RxNorm`), aggregates raw rows pre-join to prevent 1-to-many `'Maps to'` inflation, and separates out-of-scope vocabularies (`CDT` in `procedures`) from in-scope unmapped rates.
- **M1 `EXPLAIN ANALYZE` Boundary**: Because `omop_cdm` is intentionally empty in M1, M1 runs live `EXPLAIN (ANALYZE, FORMAT JSON)` assertions under `clinicalprism_ro` verifying pinned `Index Name`s (`idx_concept_name_trgm`, `idx_concept_synonym_name_trgm`, `idx_concept_ancestor_anc_sep_desc` on a broad `>= 100`-descendant SNOMED clinical ancestor) and verifies `omop_cdm` composite indexes exist in `pg_indexes`. Populated `vocab.concept_ancestor -> omop_cdm.measurement` join scan verification runs in M2 once dbt populates `omop_cdm`.
- **DOC-01 Checkpoint #5 Active Dictionary Baseline**: `manifests/m1_baseline_audit.json` records per-domain baseline unmapped rates alongside the exact count of distinct active standard `concept_id > 0` resolved across all Synthea domains vs. total concepts in scoped `vocab.concept` as the M2 `mart_active_concepts` search-space reduction baseline.
- **Non-Circular `C1 EnvironmentManifest` Provenance**: `clinicalprism-ingest emit-manifest` refuses dirty git worktrees by default unless `--allow-dirty` is passed for pre-commit verification. The final frozen clean-tree manifest (without `--allow-dirty`) is emitted immediately after committing M1 code so `git_sha` points non-circularly to the M1 commit.

---

## 3. Consequences

- M1 locks a verifiable, isolated PostgreSQL 18 foundation ready for M2 dbt transformations (`data_platform/dbt_omop/`) without leaking raw `synthea_raw` tables or unpopulated `omop_cdm` scans into false claims.
- `data_platform/ingest/` remains strictly decoupled from `data_platform/dbt_omop/`, `engine/terminology/`, `engine/orchestrator/`, `engine/analytics/`, `engine/presentation/`, `eval_lab/`, and `desktop_ui/`, importing only `engine.contracts` (`EnvironmentManifest`, `DatabaseSchema`, `PostgresReadOnlyRole`).
