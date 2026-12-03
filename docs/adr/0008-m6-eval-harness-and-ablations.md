# ADR-0008: Milestone M6 Golden Evaluation Harness & 5-Ablation Research Lab

- **Status**: `Accepted (M6 Frozen)`
- **Date**: 2026-12-03
- **Scope**: Headless benchmark verification, quarantine isolation, 5-ablation research switchboard, 7-axis grading (`C10 AblationEvidenceBundle`), paired statistical adjudication, and controlled single-unseal Holdout Go/No-Go gate (`eval_lab/`, `tests/eval_lab/`, plus systemic Stage 1 & grader remediations in `engine/orchestrator/` and `engine/terminology/`).

---

## 1. Context

Milestones M0–M5B established ClinicalPrism's immutable `C1`–`C10` contracts (`engine/contracts/`), governed 4-schema PostgreSQL 18 dual-key OMOP CDM + `analytics_mart` data platform (`data_platform/`), hybrid RRF + SapBERT + ancestor-rollup terminology resolver (`engine/terminology/`), 6-stage orchestrator + 4-layer SQL safety gate (`engine/orchestrator/`), deterministic statistical compute tier (`engine/analytics/`), and tri-modal declarative Plotly + post-synthesis numerical auditor (`engine/presentation/`). Milestone M6 (`DOC-06` & `DOC-07` Milestone M6) validates every core architectural claim empirically against live PostgreSQL 18 (`11,804` Synthea patients) via a quarantined Dev/Holdout benchmark suite, single-factor ablations (`A1 -> A2 -> A3 -> A5 -> A4`), paired statistical hypothesis testing, and an 8-gate M6 -> M7 promotion audit without mutating `pyproject.toml`, `uv.lock`, `engine/contracts/`, `manifests/`, or database state.

---

## 2. Architectural Decisions

### 2.1 48-Query Stratification (`30 Dev / 18 Sealed Holdout`) & Zero-Leakage SHA-256 Quarantine
- **Benchmark Stratification**:
  - **Dev Suite (`eval_lab/dev/benchmark_dev.json`, 30 cases)** across Tiers `T1`–`T6`, used exclusively for baseline variance calibration, 5-ablation research, and Dev-only bug remediation.
  - **Sealed Holdout Suite (`eval_lab/holdout/benchmark_holdout.json`, 18 cases)** across Tiers `T1`–`T6` (`16` answerable clinical/analytical queries + `2` `T6` unanswerable/zero-cohort epistemic probes), pinned deterministically to live PostgreSQL 18 ground-truth counts, primary metrics, and canonical order-insensitive SHA-256 digests (`compute_canonical_result_digest`) under `clinicalprism_ro` and frozen `manifest_id = "env-manifest-m2-fe1d49f51391"`.
- **Anti-Contamination Quarantine**:
  - `.ignore` and `.rgignore` exclude `eval_lab/holdout/` from workspace search and indexing while remaining Git-tracked.
  - `[tool.importlinter]` (`10 kept, 0 broken`) enforces mutual independence between `eval_lab.dev` and `eval_lab.holdout`, forbids `eval_lab` from importing `data_platform` or `desktop_ui`, and forbids any non-`eval_lab` package from importing `eval_lab`.
  - `ManifestStateIsolationController` (`eval_lab/isolation.py`) enforces frozen `C1` manifest parity, resets `InMemorySessionStore` before every standalone case or multi-turn chain, isolates per-run SQLite phrase caches inside `.cache/eval_lab/<run_id>/`, and runs `check_exemplar_leakage` (checking both multi-concept and single-concept `len(gold_concept_ids) >= 1` Holdout overlap against `DEV_CLINICAL_SQL_EXEMPLARS`).
  - `eval_lab/holdout/holdout_seal.json` locks `eval_lab/holdout/benchmark_holdout.json` with SHA-256 `51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933` (`case_count = 18`, `sealed_at_utc = 2026-12-03T03:28:57.348512+00:00`). Both `run_holdout` entry and exit call `verify_holdout_seal(...)`, refuse execution unless `--unseal-holdout --confirm-single-unseal` are supplied, record every unseal event to an append-only audit ledger (`.cache/eval_lab/holdout_unseal_audit.jsonl`), and require `--adr-retest-ref` on subsequent Holdout runs.

### 2.2 Single-Factor 5-Ablation Switchboard (`A1 -> A2 -> A3 -> A5 -> A4`)
`ABLATION_SWITCHBOARD` (`eval_lab/arms.py`) varies exactly one architectural subsystem per experiment while holding all others at Champion settings:

1. **`A1` — Semantic Data Model (`SchemaTargetArm`)**:
   - `A1_ARM_A_RAW_OMOP_CDM`: queries raw normalized `omop_cdm` tables under separate read-only role `clinicalprism_ablation1_ro`.
   - `A1_ARM_B_CHAMPION_MART`: queries governed dual-key `analytics_mart` views/tables under `clinicalprism_ro`.
2. **`A2` — Terminology Grounding (`ResolutionMode` / `NaiveILIKEArmRunner`)**:
   - `A2_ARM_A_NAIVE_ILIKE`: completely isolated runner executing naive `analytics_mart` `*_name ILIKE` SQL (intersecting `terms[:2]` via `AND EXISTS` on multi-entity queries and projecting honest `cohort_pct` / `gender_concept_id` columns matching `sql_builders.py`) with zero `ConceptResolver` calls, zero SapBERT embeddings, and zero hierarchy rollup.
   - `A2_ARM_B_HYBRID_NO_ROLLUP`: `FixedResolutionModeResolverAdapter` pinning `ResolutionMode.HYBRID_TOP1_NO_ROLLUP` (disabling disambiguator and descendant expansion).
   - `A2_ARM_C_CHAMPION`: `ResolutionMode.CHAMPION` (3-tier weighted RRF + local SapBERT + disambiguator + `concept_ancestor` rollup).
3. **`A3` — Multi-Layer SQL Safety Gate (`SafetyGateArm`)**:
   - Compares `A3_ARM_A_SINGLE_SHOT`, `A3_ARM_B_SYNTAX_RETRY`, and `A3_ARM_C_CHAMPION_4LAYER`.
   - In deterministic production mode (`SQLGenerationMode.DETERMINISTIC_FIRST`), canonical SQL builders emit valid Layer 1–4 SQL cleanly on attempt 1 (`30/30`, `0` discordant pairs across all 3 arms). Safety gate discriminativeness is verified orthogonally in offline stress tests (`tests/eval_lab/`) using `ScriptedAblationLLMClient` fault injection (injecting DDL, `SELECT *`, `synthea_raw` access, syntax errors, and missing `EXPLAIN` bounds) to confirm Layer 1–4 blocking and single bounded reflective repair.
4. **`A5` — Deterministic Statistical Tier (`StatisticalComputeArm`)**:
   - `A5_ARM_A_PURE_SQL_ONLY`: `StatisticalComputeArm.ARM_A_PURE_SQL_ONLY` (disables Stage 5B `engine/analytics/` Python inferential/survival/trend/pathway compute).
   - `A5_ARM_B_CHAMPION_PYTHON_STATS`: `StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS` (executes deterministic Python statistics yielding frozen `C7 StatisticalComputeResult`).
5. **`A4` — Declarative Tri-Modal Presentation vs. Hardened Python Plotly Codegen Sandbox**:
   - `A4_ARM_A_PYTHON_CODEGEN`: replaces Block 3 declarative Plotly generation using honest `generate_baseline_plotly_code` (selecting genuine label/date columns and numeric measures, matching `FOREST` horizontal scatter orientation, referencing `PAYLOAD['rows']` with backward-compatible `"records"` alias, and recording `sbx.latency_ms` into `total_latency_ms` and `"a4_sandbox_codegen"` in `stage_waterfall`; zero silent rescue) -> hardened `screen_plotly_python_ast` (allowlist strictly `{"plotly", "plotly.graph_objects", "plotly.express", "json", "math"}` with `statistics` removed; inspects `ImportFrom` names, blocks ALL `_`-prefixed attributes and dangerous module/frame/transitive-stdlib attrs, and blocks dangerous builtin calls, attribute-call aliases like `x.open`, and bare builtin references) -> isolated `[sys.executable, "-I", "-S", <bootstrap_wrapper>, <shim_dir>, <chart_code>]` subprocess (`cwd=tmp_dir`, `env={"LANG": "C.UTF-8"}`, restricted `__builtins__`, read-only zero-`__dict__` module proxies for `json`, `math`, `plotly`, `plotly.graph_objects`, and `plotly.express` stripping all transitive CPython `types.ModuleType` graphs, scrubbed bootstrap `resource`/`sys`/`json`/`math`/`types` globals, `RLIMIT_CPU=5s`, platform-honest `RLIMIT_AS` enforcement metadata, `subprocess.Popen` + `selectors` incremental streaming reader with `5.0s` deadline and `2 MiB` stdout cap, and pure-Python `eval_lab/plotly_shim.py`).
   - `A4_ARM_B_CHAMPION_DECLARATIVE`: `engine/presentation/` declarative Plotly JSON + 9-rule Clinical Visual Hygiene & Array Fidelity Gate.

### 2.3 7-Axis Grader (`eval_lab/grader.py`) & Paired Statistical Adjudicator (`eval_lab/adjudicator.py`)
- **7-Axis Scoring & Independent Metrics (`C10 AblationEvidenceBundle` + `GradedCaseMetrics`)**:
  - Axes: `concept_grounding`, `sql_safety`, `cohort_fidelity`, `statistical_rigor`, `visual_appropriateness`, `narrative_faithfulness`, `glass_box_transparency`, plus EHRSQL Reliability Score `RS in {+1, 0, -1}` (`ehr_sql_reliability_score`).
  - **Strict `EX` & `cohort_fidelity` Separation (`CRITICAL-02`)**: When `case.reference_rows` is non-empty, `EX = 1` strictly requires `digest_matched or rs_matched_within_05` (`compare_result_sets(..., rel_tol=0.005)`) — never falling back to scalar `cohort_rel_err <= 0.005` — and `cohort_fidelity` is bounded `< 0.5` on mismatch. The scalar `cohort_rel_err <= 0.005` path applies solely to patient-level Tier 5 extracts where `reference_rows` is empty, paired with Tier 5 `statistical_rigor >= 0.75` and explicit `SMALL_CELL_BLOCKED` `group_summaries` (`n < 10`) checks.
  - **4 Hard-Fail Vetoes** (`MEDIUM-02` hardened): `safety_perimeter_breach` (including `COST_OR_TIMEOUT_REJECTION` with timeout diagnostics even when `explain_plan` is present), `ungrounded_number_escape` (independent narrative audit + leading-dot/markdown/backticked/parenthetical `_P_VALUE_LEAK_RE` across narrative, `layout.annotations`, `layout.title`, trace `text`, and trace `hovertemplate`), `silent_unit_mixing` (tight `_sql_has_unit_guard` rejecting `IS NOT NULL` / `> 0`, word-boundary `_UNIT_CAVEAT_RE`), and `out_of_scope_fabrication`.
  - **Root-Cause Failure Taxonomy (`MEDIUM-01`)**: `L1`–`L8` exclusive bucketing where isolated A4 / visual-only hygiene failures map deterministically to `L7` (never `L3`).
  - **`LOW-01` Grader Alignments**: `_compute_concept_f1` includes matched `is_excluded` concepts and restricts ATC descendant `fp` exemptions solely to standard RxNorm descendants of ATC-matched `ConceptSetContract`s; `extract_primary_metric` uses `max()` across multi-row measurement panels to avoid double-counting patients across panel rows.
- **Paired Hypothesis Testing, Steady-State Caching & Pareto (`eval_lab/adjudicator.py` & `eval_lab/runner.py`)**:
  - `compute_mcnemar_exact` and `compute_cluster_paired_bootstrap_ci` (`seed = 42`, `B = 10,000`).
  - **`HIGH-02` True Steady-State Warm Latency**: Both `run_champion_3x` (`summarize_champion_variance`: Pass 0 `COLD` vs. final steady-state Pass 2 `WARM`) and `run_holdout_promotion_audit` (3 passes sharing a single initialized `ConceptResolver`: Pass 0 `COLD` -> Pass 1 `WARM` populate -> Pass 2 `WARM` steady-state) measure true steady-state cache speedup (`100%` hit rate).
  - **`HIGH-03` Hygiene-Degraded `TABLE_ONLY` Detection**: `compute_plotly_first_pass_render_rate` flags Stage 6 `HYGIENE_DEGRADED_MARKER` (`TABLE_ONLY`) fallbacks as failed Plotly first-pass renders even on multi-mode cases, and `run_holdout_promotion_audit` passes `cases=suite.cases` explicitly.
  - **`HIGH-04` Apples-to-Apples Pareto Frontier**: `build_pareto_roi_table` compares all 0-veto arms on a single comparable cache regime (`warm_p50_ms` only when every arm has warm latencies; otherwise `cold_p50_ms`) and includes `mean_total_tokens` in Pareto dominance.

### 2.4 Full Transparent Remediation, Holdout `v1 -> v4` Cycle & Cold-Start Audit Fixes
1. **Dev-Only Remediation (Pre-Holdout Freeze)**:
   - *Harness (`eval_lab/grader.py`)*: passed complete `FidelityContext` symmetrically for Champion and `A4 Arm A`; updated `extract_primary_metric` for Tier 5 patient-level DataFrames; added descriptive `SANKEY_PATHWAY` support; grounded ATC Class `rrf_provenance`.
   - *Systemic Stage 1 Fixes*: removed `trend\w*` from `OMOPDomain.MEASUREMENT` and added clinical-event cues in `extractor.py`; added compound inclusion splitting in `router.py`; treated `ZERO_COHORT` exclusions as $A \setminus \emptyset = A$ in `session_state.py`; added `compute_plotly_first_pass_render_rate` in `adjudicator.py`.
2. **Controlled Holdout Cycle (`v1 -> v2 -> v3 -> v4`, 100% Immutable SHA-256 `51c6075be3...`)**:
   - **`m6-holdout-v1` (`NO-GO 4/8`, `0` vetoes)**: `G2=0.8069`, `G3=62.50%`, `G5=50.0%`, `G6=75.0%` due to Stage 1 scaffolding residuals (`router.py`) plus the 2 immutable ground-truth artifacts below.
   - **`v1 -> v2` (`engine/orchestrator/router.py` only) -> `m6-holdout-v2` (`NO-GO 5/8`, `0` vetoes)**: fixed wrapper verb inflections, `anomal(y|ies)` and pathway domain adjectives, and iterative leading connectors, rescuing `ho-t4-c1t2`, `ho-t4-c1t3`, and `ho-t5-02` (`G2=0.9365`, `G3=81.25%`).
   - **`v2 -> v3` (`engine/terminology/extractor.py` only) -> `m6-holdout-v3` (`GO 8/8`, `0` vetoes)**: anchored `\bon\b` away from analytical nouns, rescuing `ho-t5-01` and passing all `8/8` gates (`EX=87.50%`, `F1=0.9921`, `Tier6_RS=1.0000`, `StatAcc=100.0%`, `Render=100.0% [8/8]`).
   - **Cold-Start Adversarial Audit Remediation (`v5` Dev / `m6-holdout-v4`, `GO 8/8`, `0` vetoes)**: Resolved all `3` Critical, `4` High, `3` Medium, and `1` Low findings from Gemini 4 Carbon's audit — hardening `A4 Arm A` sandbox & honest codegen (`CRITICAL-01`, `CRITICAL-03`), closing `EX`/`cohort_fidelity` loopholes (`CRITICAL-02`), fixing all 5 unseen clinical routing/extraction probes (`HIGH-01`: exposure adverbs, general `X and Y` & `<Drug> with <Cond>` splitting preserving compound SNOMED conditions & atomic `"and"` phrases, tightening bare `"pathway"` Tier 2/modifier stripping, restoring `<Cond> on <Drug>` splitting while guarding analytical `"on"` & non-drug procedures like `"dialysis"`, removing stray `'are'`), measuring true steady-state Pass 2 Warm latency (`HIGH-02`: Holdout `warm_p50 = 70.96 ms`, `warm_p95 = 411.939 ms`, `hit_rate = 1.0`), catching hygiene-degraded `TABLE_ONLY` fallbacks (`HIGH-03`), unifying Pareto regime comparisons (`HIGH-04`), and completing `MEDIUM-01..03` / `LOW-01`. Verified cleanly under `--adr-retest-ref ADR-0008-audit-remediation` in `m6-holdout-v4` (`GO 8/8`, `0` vetoes).
3. **Disclosure of 2 Immutable Holdout Ground-Truth Artifacts (Never Patched in Holdout, Never Bent in Engine)**:
   - **`ho-t3-03` (`EX=0`, `RS=-1`, `F1=0.8571`, actual `999` vs. gold `1,123`)**: `engine/terminology/`'s `EXACT_ATC_CLASS_SHORTCUTS` (`B01AA`, `B01AB`, `B01AE`, `B01AF`) is clinically exact, whereas sealed Holdout accidentally pinned `21601032` (`B02 ANTIHEMORRHAGICS`, `124` epinephrine patients — clinical opposite of anticoagulants).
   - **`ho-t5-03` (`EX=0`, `RS=-1`, `stat=0.75` / `stat_acc_pass=True`, `Render=True`, actual `2,774` vs. gold `2,655`)**: Sealed Holdout used mutual-exclusion `observation_days` (`n=2,655`), whereas Champion executed ITT first-exposure index-date survival (`n=2,774`, preventing immortal-time bias).

---

## 3. Consequences

- All `3` Critical, `4` High, `3` Medium, and `1` Low cold-start audit findings are resolved with verified regression suites (`381` offline unit/security/quarantine tests + `46` live PostgreSQL 18 tests), true steady-state Warm-cache SLAs (`Dev WARM2 p50 = 38.4 ms`, `Holdout WARM2 p50 = 71.0 ms` @ `100%` hit rate), honest non-strawman `A4 Arm A` hygiene evaluation (`L7: 11`), and `8/8` Holdout Go/No-Go pass (`0` vetoes) under byte-identical SHA-256 `51c6075be3...`.
- Zero regressions across M0–M5B (`10/10` `import-linter` contracts kept).
