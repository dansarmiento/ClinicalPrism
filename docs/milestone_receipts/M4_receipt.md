# Milestone M4 Verification Receipt — PASSED

- **Milestone ID**: `M4` — *Orchestration Graph, Session Cohort State & 4-Layer PostgreSQL Safety Gate (`engine/orchestrator/`)*
- **Status**: **PASSED** (Phase 1 + Phase 2 + Cold-Start Adversarial Audit Remediation complete; `253/253` offline + `29/29` live M1–M4 PostgreSQL 18 tests green; `10/10` `import-linter` contracts kept)
- **Timestamp**: `2026-12-02T16:16:40Z`
- **Base `main` Commit**: `d27570b` (worktree branch `milestone_four_orchestrator`, uncommitted per milestone freeze discipline)
- **Dependency Addition**: `sqlglot==26.33.0` (`sqlglot>=25,<27`), CLI script `clinicalprism-orchestrator = "engine.orchestrator.cli:main"`
- **Frozen `C1` / `C2` / `C3` / `postgres_readonly_role.sql` / `engine/contracts/` / `engine/terminology/`**: **Untouched** (`0` edits to protected fences)

---

## 1. Layer 3 Live PG18 `EXPLAIN (FORMAT JSON)` Calibration (`manifests/m4_explain_calibration.json`)

Executed strictly read-only under `clinicalprism_ro` (`EXPLAIN (FORMAT JSON)`, zero `EXPLAIN ANALYZE`).

### Calibrated Thresholds (`ExplainCostGateConfig`)
- `max_total_cost = 320000.0` (canonical max `217034.92`, pathological min `5545.99`)
- `max_nested_loop_rows = 100000` (canonical max `12652`)
- `max_estimated_plan_rows = 100000`
- `concept_seq_scan_row_floor = 5000` *(superseded by unconditional `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART` on any `Seq Scan` filtering `*_concept_id`/`person_id`)*

| Query Name | Category | `top_total_cost` | `estimated_rows` | Layer 3 Verdict | Notes / Red Flags |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `canonical_t1_active_condition_era_prevalence` | canonical | 217034.92 | 120 | **PASS** | Exact active-era overlap via PG18 `range_agg(daterange(...))` + `mart_person_time_monthly` |
| `canonical_t1_new_onset_condition_incidence` | canonical | 7450.34 | 1 | **PASS** | `MIN(condition_start_date)` + `is_within_observation_period = TRUE` over `active_person_years` |
| `canonical_t1_latest_measurement_hba1c` | canonical | 168989.44 | 31 | **PASS** | Unit-locked (`8554`), `is_latest_per_patient_concept = TRUE` |
| `canonical_t1_multi_ingredient_drug_exposure` | canonical | 166029.86 | 4 | **PASS** | Advisory `mart_patient_summary` `Seq Scan` only |
| `canonical_t1_inpatient_30d_readmission_rate` | canonical | 16933.40 | 6 | **PASS** | `visit_concept_id = 9201` + `NULLIF` |
| `canonical_t1_procedure_depth3_parity` | canonical | 129029.81 | 1 | **PASS** | `min_levels_of_separation <= 3` |
| `canonical_t2_two_arm_measurement_extract` | canonical | 171211.52 | 12652 | **PASS** | Tier 2 compact extract (`LIMIT 50000`) |
| `pathological_undeduplicated_concept_ancestor_fanout` | pathological | 370999.90 | 10618 | **BLOCK** | `RUNAWAY_TOTAL_COST` + `NESTED_LOOP_OR_FANOUT_EXPLOSION` (`14505353` rows) + `MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN` |
| `pathological_function_wrapped_concept_id_seq_scan` | pathological | 205119.29 | 1 | **BLOCK** | `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART` (`mart_measurements`, `17554` rows) |
| `pathological_function_wrapped_condition_concept_id_seq_scan` | pathological | 5545.99 | 1 | **BLOCK** | `CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART` (`mart_conditions`, `1034` rows — unconditional block) |
| `pathological_unlimited_raw_event_mart_scan` | pathological | 259309.64 | 6394212 | **BLOCK** | `NESTED_LOOP_OR_FANOUT_EXPLOSION` + `MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN` |

---

## 2. Live End-to-End Clinical Walkthroughs & Unseen Audit Probes

Executed end-to-end via `ClinicalPrismOrchestrator` + live `ConceptResolver` (`local_files_only=True`) + live PostgreSQL 18 (`clinicalprism_ro`):

| Probe | User Query | Operation | Plan Mode | `C5` Version (`parent`) | `C6` Verdict | Rows | Arm Counts & Overlap |
| :--- | :--- | :--- | :--- | :---: | :--- | ---: | :--- |
| `doc04#0` | Show monthly emergency visits since 2021 | `NEW_ANALYSIS` | `TEMPORAL_TREND` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 72 | — |
| `doc04#1` | Restrict that to patients with asthma | `REFINE_COHORT` | `TEMPORAL_TREND` | `v2` (`1`) | **PASS** (`att=1`, `PASSED`) | 72 | — |
| `doc04#2` | Compare patients on albuterol vs. those not on albuterol | `COMPARE_ARMS` | `COMPARE_ARMS_EXTRACT` | `v3` (`2`) | **PASS** (`att=1`, `PASSED`) | 187 | `arm-1=184, arm-2=3` (`overlap=0`) |
| `doc04#3` | Undo the last step | `UNDO_STEP` | `TEMPORAL_TREND` | `v4` (`2`) | **PASS** (`att=1`, `PASSED`) | 72 | — |
| `doc04#4` | Show patients diagnosed with myocardial infarction | `NEW_ANALYSIS` | `COHORT_PREVALENCE` | `v5` (`4`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`552` pts, `4.68%`) |
| `u1#0` | How many female patients over 65 have hypertension since 2020? | `NEW_ANALYSIS` | `COHORT_PREVALENCE` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`31` pts, `0.26%`) |
| `u2#0` | What is the average blood pressure for patients with diabetes? | `NEW_ANALYSIS` | `MEASUREMENT_SUMMARY` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 2 | — (`819` pts, unit `8876`) |
| `u3#0` | What is the monthly prevalence of hypertension per 1,000 active patients since 2022? | `NEW_ANALYSIS` | `TEMPORAL_TREND` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 60 | — (`era_domain='Condition'`) |
| `u4#0` | What is the new-onset incidence of hypertension per 1,000 person-years? | `NEW_ANALYSIS` | `COHORT_INCIDENCE` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`4404` pts, `11.244/1000 PY`) |
| `u5#0` | What is the median drug persistence duration for lisinopril? | `NEW_ANALYSIS` | `DRUG_PERSISTENCE` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`3095` pts, median `3662.0d`) |
| `u6#0` | Compare HbA1c levels between diabetic patients on metformin versus insulin | `COMPARE_ARMS` | `COMPARE_ARMS_EXTRACT` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 450 | `arm-1=253, arm-2=197` (`overlap=0`) |
| `pivot#0` | How many patients have Type 2 Diabetes? | `NEW_ANALYSIS` | `COHORT_PREVALENCE` | `v1` (`None`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`1984` pts, `16.81%`) |
| `pivot#1` | How many female patients have asthma since 2022? | `NEW_ANALYSIS` *(pivot)* | `COHORT_PREVALENCE` | `v2` (`1`) | **PASS** (`att=1`, `PASSED`) | 1 | — (`13` pts, `0.11%`) |

- **Live M3 -> M4 `Procedure` Depth-3 Parity (`"How many patients had a surgical procedure?"`, `4301351`)**: `C4.matched_distinct_person_count == 2380 == SQL patient_count` (`min_levels_of_separation <= 3`).
- **Live Phase 3 Short-Circuits (`0` SQL receipts, `tabular_result=None`)**: `"PE"` -> `AMBIGUOUS_CLARIFICATION`, `"gestational diabetes"` -> `ZERO_COHORT`, `"best pizza in Boston"` -> `ABSTAIN_OUT_OF_SCOPE`.
- **Live Security & Layer 4 Adversarial Checks**:
  - `table_to_xml_and_xmlschema('vocab.vocabulary'::regclass, ...)` blocked at Layer 1 across ALL Ablation #3 arms.
  - `COALESCE(mc.condition_concept_id, 0) = 201826` blocked independently at Layer 1 (`NON_SARGABLE_CONCEPT_ID_FILTER`) AND Layer 3 (`CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART`).
  - Live `'NaN'::numeric` routed to Layer 4 `CohortSanityStatus.FAILED` + `SQLFailureBucket.EMPTY_OR_NULL_ANOMALY` under Arm C (safe `None` coercion + `non_finite_columns` under Arm B).
  - Ablation #1 parity: Arm A (`clinicalprism_ablation1_ro` -> `omop_cdm.condition_occurrence`, `search_path='analytics_mart, omop_cdm, vocab'`) == Arm B (`clinicalprism_ro` -> `analytics_mart.mart_conditions`, `search_path='analytics_mart, vocab'`) == `819`.

---

## 3. Verification Gate Summary

- `uv sync --locked`: clean, `0` drift
- `uv run clinicalprism-orchestrator calibrate-explain`: `7/7` canonical PASS, `4/4` pathological BLOCK
- `uv run ruff check .`: `All checks passed!`
- `uv run ruff format --check .`: `93 files already formatted`
- `uv run lint-imports`: `Analyzed 63 files, 184 dependencies. Contracts: 10 kept, 0 broken.`
- `uv run pytest -v`: `253 passed, 29 deselected`
- `uv run pytest -v -m postgres`: `29 passed, 253 deselected` (full M1 + M2 + M3 + M4 live PG18 suite)
