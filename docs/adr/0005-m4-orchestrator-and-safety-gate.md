# ADR-0005: Milestone M4 Orchestration Graph, Session Cohort State & 4-Layer PostgreSQL Safety Gate

- **Status**: Accepted (Milestone M4 — Adversarial Audit Remediated)
- **Date**: 2026-12-02
- **Scope**: Six-stage directed orchestration graph (`engine/orchestrator/`), deterministic-first Stage 1 Intent & Analytical Tier Router, read-only OMOP Visit-domain concept grounder (`engine/orchestrator/visit_grounder.py`), Stage 2 versioned `C5 SessionCohortState` DAG & locked `C4` retention (`InMemorySessionStore` + lazy `SQLiteSessionStore`), Stage 3 scoped `C3` + Dev-only SQL exemplar linker, Stage 4 PostgreSQL SQL planner/compiler & `sqlglot` AST refiner enforcing M3 `Procedure` depth-3 parity, `C3` Combination-Drug/LOINC-unit/Epidemiological KPI invariants, Stage 5 4-Layer PostgreSQL Safety Gate (`sqlglot` AST policy, streaming read-only PG18 execution, calibrated `EXPLAIN (FORMAT JSON)` gate, post-execution semantic sanity & anti-stall Max-3 reflective retry loop), and M6 Ablation #1/#3 switches.

---

## 1. Context

Milestone M3 delivered sub-second clinical concept grounding (`engine/terminology/`) emitting SQL-free `C4 ConceptSetContract` payloads strictly under `clinicalprism_ro`, and established a binding downstream contract requiring `OMOPDomain.PROCEDURE` (`include_descendants=True`) queries to apply `min_levels_of_separation <= 3` (`docs/adr/0004-m3-clinical-concept-resolution.md`). Milestone M4 builds the headless Control Plane & Execution Subgraph in `engine/orchestrator/` connecting M3 concept resolution to governed PostgreSQL 18 execution while preserving acyclic dependency boundaries (`engine.orchestrator` imports strictly `engine.contracts` and `engine.terminology`, never `data_platform`, `eval_lab`, or `desktop_ui`).

---

## 2. Architectural Decisions

### 2.1 Layer 1 Static SQL AST Policy Gate (`sqlglot`, `read="postgres"`) & Frozen-`C6` Redaction
- **Parser Choice**: Use pure-Python `sqlglot` (`dialect="postgres"`) paired with Layer 3 live PostgreSQL 18 `EXPLAIN (FORMAT JSON)` for exact server grammar validation.
- **Whole-AST Security Perimeter (Always On across All Ablation #3 Arms)**:
  - Rejects blank SQL, parse errors, multi-statement chaining, non-`SELECT`/`WITH`/`UNION` roots, `WITH RECURSIVE` (`exp.With(recursive=True)`), `exp.Command` fallbacks, DML/DDL/transaction/session nodes, data-modifying CTEs, `SELECT ... INTO`, and row-locking clauses (`FOR UPDATE` / `FOR SHARE`).
  - Blocks XML/catalog export functions (`_to_xml`, `xmlschema`, `cursor_to_xml`, `xpath`, `xpath_exists`), PostgreSQL OID object-reference casts (`::regclass`, `::regproc`, `::regprocedure`, `::regoper`, `::regoperator`, `::regtype`, `::regrole`, `::regnamespace`, `::regconfig`, `::regdictionary`) and `to_reg*` functions, session/catalog/privilege inspection functions & SQL keywords (`CURRENT_USER`, `SESSION_USER`, `USER`, `CURRENT_ROLE`, `CURRENT_CATALOG`, `CURRENT_SCHEMA`, `current_database`, `current_schemas`, `version`, `inet_server_*`, `inet_client_*`, `has_*_privilege`), administrative/side-effect functions (`pg_*`, `lo_*`, `dblink*`, `set_config`, `current_setting`, `txid_current`), and unbounded `generate_series` (`exp.ExplodingGenerateSeries`).
  - Uses `sqlglot.optimizer.scope.build_scope` to reject 3-part catalog references (`source.catalog`), enforce explicit schema qualification on every non-CTE base table, and enforce the strict table allowlist:
    - `analytics_mart`: exact `11` `C3` tables.
    - `vocab`: strict `4`-table `C3` parity (`concept`, `concept_ancestor`, `concept_relationship`, `concept_synonym` — explicitly rejecting `vocab.concept_embeddings` and unreferenced auxiliary vocab tables).
    - `omop_cdm`: exact `17` M2 tables **solely** when `SchemaTargetArm.ARM_A_RAW_OMOP_CDM` + `PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO` are explicitly opted in.
    - Rejects unqualified tables, `synthea_raw`, `public`, `pg_catalog`, `information_schema`, and `pg_temp`.
- **DOC-04 Clinical Hygiene (Arm C)**:
  - Prohibits `CROSS JOIN`, implicit comma joins, `NATURAL JOIN`, `JOIN` lacking `ON`/`USING`, `SELECT *`/`alias.*`, and whole-row composite projections (`SELECT mc`, `row_to_json(mc)`, `to_json(mc)`, `to_jsonb(mc)`) on large event marts (`mart_measurements`, `mart_conditions`, `mart_drug_exposures`, `mart_encounters`, `mart_procedures`, `mart_observations`, `mart_clinical_eras`, and `omop_cdm` event tables).
  - Rejects non-sargable function, cast, or arithmetic wrappers around `*_concept_id` or `person_id` inside `WHERE` / `JOIN ON` predicates (`NON_SARGABLE_CONCEPT_ID_FILTER`).
  - Enforces strict zero-denominator guards across `/`, `div(a, b)`, `%`, and `mod(a, b)`: validates exact unwrapped denominator identity and branch polarity inside `CASE`, and rejects `COALESCE` denominators whose fallback can evaluate to `0` (e.g., `COALESCE(NULLIF(x, 0), 0)`).
- **Frozen-`C6` Blocked-Schema Redaction**: Because `engine/contracts/c6_sql_safety.py` forbids `synthea_raw.` (and `omop_cdm.` under `clinicalprism_ro`) in `C6.sql_text` and `C6.referenced_schemas`, blocked attempts hash the exact unredacted SQL into `query_hash = sha256(raw_sql)`, redact forbidden schema prefixes (including comment-separated forms such as `synthea_raw/*comment*/.patients`) to `[REDACTED_FORBIDDEN_SCHEMA].` / `[REDACTED_UNAUTHORIZED_SCHEMA].` in `C6.sql_text`, omit blocked schemas from `referenced_schemas`, and record the unredacted blocked schema/table in `ast_violations`.

### 2.2 Layer 2 Streaming Read-Only Execution Perimeter & Zero-Pandas Stage 6 Handoff
- `PostgresExecutionBackend` connects strictly via `clinicalprism_ro` (or opt-in `clinicalprism_ablation1_ro` under A1 Arm A) using Keychain/env credentials, verifies `CURRENT_USER`, `default_transaction_read_only = 'on'`, `statement_timeout = '15s'`, `lock_timeout = '5s'`, `work_mem = '32MB'`, and exact `current_setting('search_path')` (`analytics_mart, vocab` for `clinicalprism_ro`; `analytics_mart, omop_cdm, vocab` for `clinicalprism_ablation1_ro`).
- Every query runs inside an explicit `SET TRANSACTION READ ONLY` transaction via a named server-side cursor (`conn.cursor(name=...)`, `itersize = row_limit + 1`) with `fetchmany(row_limit + 1)` (`5,000` Tier 1 descriptive default / `50,000` Tier 2 extract default up to `100,000`), preventing client-side RAM buffering even under Ablation #3 Arms A/B.
- Raw cursor values are inspected for `NaN`/`±Inf` (`math.isnan`/`math.isinf`/`Decimal.is_nan`/`Decimal.is_infinite`) before `TabularResultSet` validation: offending column names are captured in `TabularResultSet.non_finite_columns` and non-finite cells are safely coerced to `None`.
- Stage 6 hands off a zero-pandas immutable `TabularResultSet` (`column_names`, `column_pg_types`, `rows`, `row_count`, `enforced_row_limit`, `truncated`, `non_finite_columns`, `.to_records()`) ready for M5A `engine/analytics/` and M5B `engine/presentation/`.

### 2.3 Layer 3 Live 10K Synthea `EXPLAIN (FORMAT JSON)` Calibration
- Layer 3 executes strictly `EXPLAIN (FORMAT JSON)` (never `EXPLAIN ANALYZE`) under the active read-only role. Because PostgreSQL 18 omits `"Schema"` from non-verbose `EXPLAIN (FORMAT JSON)` nodes, `analyze_explain_plan` matches both qualified (`analytics_mart.mart_measurements`) and bare (`mart_measurements`) relation names.
- `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART` unconditionally hard-blocks any `Seq Scan` on a large event mart whose `Filter` references `*_concept_id` or `person_id` regardless of post-filter `Plan Rows`.
- Un-limited exploratory queries (including `SELECT DISTINCT` / `Unique` plans lacking an outer `Limit`) are hard-blocked whenever `estimated_rows > enforced_row_limit`.
- `OrchestratorConfig.explain` auto-loads calibrated thresholds via `field(default_factory=load_calibrated_explain_config)`.
- Calibrated empirically against 11 read-only benchmark queries (`manifests/m4_explain_calibration.json`):
  - **7/7 Canonical Queries PASS** (`canonical_max_cost = 217,034.92`, `canonical_max_rows = 12,652`), including exact active condition era period prevalence via PostgreSQL 18 `range_agg(daterange(mce.era_start_date, mce.era_end_date, '[]'))` overlapping `mart_person_time_monthly`.
  - **4/4 Pathological Queries BLOCK**:
    1. `pathological_undeduplicated_concept_ancestor_fanout` (`top_total_cost = 370,999.90`, `Nested Loop Plan Rows = 14,505,353` -> `RUNAWAY_TOTAL_COST` + `NESTED_LOOP_OR_FANOUT_EXPLOSION` + `MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN`).
    2. `pathological_function_wrapped_concept_id_seq_scan` (`mart_measurements`, `Plan Rows = 17,554` -> `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART`).
    3. `pathological_function_wrapped_condition_concept_id_seq_scan` (`mart_conditions`, `top_total_cost = 5,545.99`, `Plan Rows = 1,034` -> `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART`).
    4. `pathological_unlimited_raw_event_mart_scan` (`top_total_cost = 259,309.64`, `estimated_rows = 6,394,212` -> `NESTED_LOOP_OR_FANOUT_EXPLOSION` + `MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN`).
  - **Calibrated Thresholds (`ExplainCostGateConfig`)**: `max_total_cost = 320,000.0`, `max_nested_loop_rows = 100,000`, `max_estimated_plan_rows = 100,000`, `concept_seq_scan_row_floor = 5,000`. Benign `Seq Scan`s on small tables emit advisory `plan_warnings` only.

### 2.4 Layer 4 Semantic Sanity, `sqlglot` AST Refiner & Anti-Stall Retry Loop
- Non-finite `NaN`/`±Inf` values (`TabularResultSet.non_finite_columns`) fail Layer 4 directly with `CohortSanityStatus.FAILED` + `SQLFailureBucket.EMPTY_OR_NULL_ANOMALY` (`NAN_OR_INF_COLLAPSE`) in Arm C (never misclassified as `SYNTAX_OR_SCHEMA_ERROR`), while Arms A/B safely receive `None`-coerced cells with diagnostic column metadata.
- `filters_unit_concept_id` is set `True` strictly for positive integer literal locks (`unit_concept_id = 8554` or single-value `IN (8554)`), never for `unit_concept_id IS NOT NULL`.
- Recognizes exact numeric aliases (`avg`, `mean`, `median`, `p50`, `rate`, `pct`) and count suffixes (`*_count`, `*_patients`, `*_persons`), flagging all-zero multi-row temporal/breakdown spines on unconstrained single-cohort queries as `EMPTY_OR_NULL_ANOMALY`.
- `refine_sql_deterministically` uses `sqlglot` AST transformations (zero fragile regex surgery) for `NULLIF(..., 0)` wrapping (preserving `COUNT(DISTINCT ...)` syntax), unwrapping function/cast/arithmetic `*_concept_id` wrappers, adding `LIMIT`, and hoisting un-deduplicated `vocab.concept_ancestor` joins into `SELECT DISTINCT` CTEs.
- Anti-stall guard: if an LLM refiner returns identical SQL, `_reflective_refiner` falls back to deterministic AST repair; if still unchanged, `FourLayerSafetyGate.execute_with_retries` terminates early without re-running identical failing SQL.

### 2.5 Clinical Generalization, Visit Grounding, Epidemiological KPIs & Disjoint Arms
- **Stage 1 Router (`router.py`)**: Fixes `"vs."` period boundary parsing, natural age bounds (`"patients over 65"` / `"under 18"`), anaphoric wrapper stripping (`"Restrict that to..."`), epidemiological denominator stripping (`per 1,000 person-years`, `new-onset`, `monthly prevalence of`, `drug persistence duration`), multi-entity Cohort + Measurement decomposition (`"average blood pressure for patients with diabetes"`), complement-arm detection (`"albuterol vs. those not on albuterol"`), shared-cohort two-arm decomposition (`"Compare HbA1c levels between diabetic patients on metformin versus insulin"`), and clean topic-pivot reset detection (standalone demographic/date words never force `REFINE_COHORT` across unrelated clinical entities).
- **Read-Only OMOP Visit Grounding (`visit_grounder.py`)**: Grounds clinical encounter spans (`emergency visits`, `inpatient visits`, `outpatient visits`, `urgent care`, `telehealth`, `home visits`) live against `vocab.concept` (`domain_id='Visit'`, `standard_concept='S'`) and `analytics_mart.mart_encounters` (`COUNT(DISTINCT person_id)`) under `clinicalprism_ro`, emitting validated `C4 ConceptSetContract` payloads (`OMOPDomain.VISIT`) without modifying `engine/terminology/`.
- **Stage 4 Epidemiological & Comparative SQL (`sql_planner.py`)**:
  - `COHORT_INCIDENCE`: `MIN(condition_start_date)` with `is_within_observation_period = TRUE` over `SUM(active_person_years)` from `mart_person_time_monthly`, guarded by `NULLIF`.
  - `DRUG_PERSISTENCE`: `AVG` and `PERCENTILE_CONT(0.5)` of `era_duration_days` over `analytics_mart.mart_clinical_eras` (`era_domain = 'Drug'`).
  - Condition `TEMPORAL_TREND`: active-era period prevalence via `analytics_mart.mart_clinical_eras` (`era_domain = 'Condition'`) + PG18 `range_agg(daterange(...))` overlapping `mart_person_time_monthly`.
  - `COMPARE_ARMS_EXTRACT`: enforces strictly **mutually exclusive disjoint arms** (`0` overlapping `person_id` between positive arms) and `LEFT JOIN ... IS NULL` complement arms (`0` overlapping `person_id` between exposed and unexposed arms), ready for M5A inferential testing.

---

## 3. Consequences

- `engine/orchestrator/` delivers deterministic-first, safety-gated headless clinical orchestration with full per-stage `StageTelemetryEntry` waterfalls, exact M3 `Procedure` depth-3 parity, verified multi-turn `C5` DAG state management, live Visit grounding, zero-overlap comparative extracts, and `10/10` `import-linter` contracts kept.
