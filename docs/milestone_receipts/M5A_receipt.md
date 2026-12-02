# Milestone M5A Verification Receipt (`M5A — Deterministic Statistical Compute Tier`)

- **Date**: 2026-12-02
- **Worktree / Branch**: `m5a_statistical_compute_tier` (branched from `main` @ `634a6e9`)
- **Governance ADR**: `docs/adr/0006-m5a-statistical-compute-tier.md`
- **Scope**: Phase 1 (`engine/analytics/` + `numpy`/`scipy` + offline unit/gold/AST hygiene tests), Phase 2 (Stage 5B orchestrator dispatch + 5-family Tier 2 SQL compiler + Ablation #5 switchboard + live PostgreSQL 18 integration tests), and Post-Audit Remediation Passes (all 10 initial findings + all 5 follow-up items `HIGH-A`, `HIGH-B`, `MEDIUM-A`, `MEDIUM-B`, `LOW-A` closed and verified offline + live PostgreSQL 18).
- **Untouched Fences Verified**: Zero edits to `engine/contracts/`, `manifests/`, `data_platform/`, `engine/terminology/`, `engine/presentation/`, `desktop_ui/`, or `eval_lab/` (and zero reads of `eval_lab/holdout/`).

---

## 1. Live PostgreSQL 18 Remediation Summary Table

| Audit Item | Live PG18 Scenario | Verified Post-Remediation Result |
| :--- | :--- | :--- |
| **`CRITICAL-01` & `HIGH-B`** (`omop_cdm` pathways, readmission, HbA1c, `age_years`, 6-bin `age_band`) | `ARM_A_RAW_OMOP_CDM` vs `ARM_B_ANALYTICS_MART` across diabetes pathways, 30-day readmission OR, HbA1c, over-65 HbA1c, KM survival by `age_band`, and `6x2` 30-day readmission by `age_band` | **Bit-for-bit row-count, group-summary, p-value, and effect-size parity** across all 6 parity suites (`COALESCE(d.death_date, DATE '2026-12-01')`, exact 6 canonical bins `'0-17'`, `'18-34'`, `'35-49'`, `'50-64'`, `'65-74'`, `'75+'`, `latest_meas rn=1`, `visit_occurrence` readmission, `drug_era` EXPLAIN cost `26,667.27`). |
| **`CRITICAL-02`** (Mantel-Haenszel HR) | 3-arm survival: *"Compare Kaplan-Meier survival across patients taking metformin, lisinopril, and furosemide"* | Exact MH HR `R/S` eliminates Peto 485M blowup: `lisinopril vs furosemide` `HR=0.0175 [0.0134, 0.0229]`, `metformin vs furosemide` `HR=0.0115 [0.0056, 0.0236]`, `metformin vs lisinopril` `HR=0.8873 [0.6931, 1.1358]`; `overlap=0`, `min_dur=0`. |
| **`CRITICAL-03` & `HIGH-03`** (`n=0` arm dropout & small-cell + `under N`) | *"Compare HbA1c between patients under 30 (and under 36) taking metformin vs furosemide"* | Under 30: `metformin n=0`, `furosemide n=10` → `SMALL_CELL_BLOCKED`, `p=None`. Under 36: `metformin n=5`, `furosemide n=14` → `SMALL_CELL_BLOCKED`, `p=None`. Zero `"under 30"` SapBERT leakage. |
| **`HIGH-A` & `HIGH-02`** (Strictly-prior MAD + resolution floor) | Monthly diabetes prevalence since 2020 + un-ramped flat plateau unit fixtures (`[70.0]*5+[70.001]`, `[70.0]*11+[70.001]`, `5x` spike, all-constant) | Level-relative floor `max(1e-3, 0.005 * max(|g_med|, |m_t|))` prevents flat-plateau jitter spikes (`|Z| < 3.0`, `anomaly_count=0.0`), preserves genuine `5x` spike detection (`flag=1.0`), and holds live F4 anomalies to `<= 3.0`. |
| **`HIGH-01` & `MEDIUM-01`** (Post-diagnosis anchoring + cohort summary) | Diabetes pathways + diabetic complement-arm survival | Pathways anchored via `cohort_index_dates` (`total_pathway_cohort=780`, zero spurious `LOW_POWER`); complement survival anchored to diagnosis date (`overlap=0`, `min_dur=3`). |
| **`MEDIUM-A` & `MEDIUM-B`** (Binary `Compare` routing + symmetric unanchored lookback + `"Without <term>"`) | *"Compare 30-day readmission / mortality between metformin vs lisinopril"* + *"Evaluate association between asthma and pneumonia"* | Binary/Condition arm comparisons route to `CATEGORICAL_CONTINGENCY_EXTRACT` without explicit test keywords (bare `"Compare patients taking metformin vs lisinopril"` stays `COMPARE_ARMS_EXTRACT`). Unanchored complements use `lookback=cross_sectional_symmetric` (zero `arm_index_date` asymmetry) and label Condition/Procedure complements `"Without <term>"` (`["asthma", "Without asthma"]`). |
| **`LOW-A` & `MEDIUM-02`** (Docstring/comment/ADR sync + $\varepsilon^2$ & BC upper CI) | Offline gold & hygiene tests + `ADR-0006` | `R x 2` Bernoulli `sd = sqrt(p*(1-p))`, `epsilon_squared = H / (N - 1)` (`add_df_offset_to_upper=True`), Mantel-Haenszel pairwise comment, and R-compatible Brookmeyer-Crowley upper CI synced verbatim. |

---

## 2. Verbatim Exit-Gate Verification Receipts

### 2.1 `uv sync --locked`
```text
Resolved 109 packages in 3ms
Checked 89 packages in 12ms
```

### 2.2 `uv run ruff check .`
```text
All checks passed!
```

### 2.3 `uv run ruff format --check .`
```text
111 files already formatted
```

### 2.4 `uv run lint-imports`
```text
---------
Contracts
---------

Analyzed 71 files, 217 dependencies.
------------------------------------

Contracts zero internal dependencies KEPT
Engine leaf siblings are independent KEPT
Engine leaf siblings only depend on contracts KEPT
Orchestrator stays inside engine KEPT
Data platform submodules are independent KEPT
Data platform only imports pure contracts KEPT
Desktop UI only imports contracts and orchestrator KEPT
Eval lab dev and holdout are mutually quarantined KEPT
Eval lab never imports data platform or desktop UI KEPT
Nothing outside eval lab imports eval lab KEPT

Contracts: 10 kept, 0 broken.
```

### 2.5 `uv run pytest -v` (Full Offline Suite — M0–M5A)
```text
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-8.4.2, pluggy-1.7.0 -- /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/m5a_statistical_compute_tier/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/m5a_statistical_compute_tier
configfile: pyproject.toml
testpaths: tests
collected 340 items / 39 deselected / 301 selected
...
====================== 301 passed, 39 deselected in 2.90s ======================
```

### 2.6 `uv run pytest -v -m postgres` (Full Live PostgreSQL 18 Suite — M1–M5A)
```text
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-8.4.2, pluggy-1.7.0 -- /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/m5a_statistical_compute_tier/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/m5a_statistical_compute_tier
configfile: pyproject.toml
testpaths: tests
collected 340 items / 301 deselected / 39 selected

tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_family1_group_comparison_arm_b_vs_arm_a PASSED [  2%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_family2_categorical_association_arm_b_vs_arm_a PASSED [  5%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_family3_survival_analysis_arm_b_vs_arm_a PASSED [  7%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_family4_time_series_trend_anomaly_arm_b_vs_arm_a PASSED [ 10%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_family5_treatment_pathways_arm_b_vs_arm_a PASSED [ 12%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_remediation_three_arm_group_comparison_and_bh_fdr PASSED [ 15%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_remediation_three_arm_imbalanced_and_complement_survival PASSED [ 17%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_remediation_small_cell_zero_arm_and_categorical_association PASSED [ 20%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_remediation_ablation1_arm_a_omop_cdm_exact_parity PASSED [ 23%]
tests/analytics/test_postgres_m5a_integration.py::test_live_m5a_remediation_high_b_and_medium_b_omop_age_band_and_symmetric_assoc PASSED [ 25%]
tests/dbt_omop/test_postgres_m2_integration.py::test_omop_cdm_populated_not_null_constraints_and_layer2_indexes_preserved PASSED [ 28%]
tests/dbt_omop/test_postgres_m2_integration.py::test_analytics_mart_ro_access_tier_abc_and_antifanout_guards PASSED [ 30%]
tests/dbt_omop/test_postgres_m2_integration.py::test_c2_dq_audit_summary_live_parity PASSED [ 33%]
tests/dbt_omop/test_postgres_m2_integration.py::test_c3_catalog_and_c1_manifest_live_parity PASSED [ 35%]
tests/dbt_omop/test_postgres_m2_integration.py::test_m2_explain_analyze_populated_index_proofs PASSED [ 38%]
tests/ingest/test_postgres_integration.py::test_pg18_four_schemas_extensions_temp_and_default_acls PASSED [ 41%]
tests/ingest/test_postgres_integration.py::test_clinicalprism_ro_privilege_isolation_and_gucs PASSED [ 43%]
tests/ingest/test_postgres_integration.py::test_clinicalprism_ablation1_ro_privilege_isolation_and_gucs PASSED [ 46%]
tests/ingest/test_postgres_integration.py::test_tier2_synthea_and_scoped_athena_data_integrity PASSED [ 48%]
tests/ingest/test_postgres_integration.py::test_explain_analyze_vocab_index_scans_and_omop_cdm_layer2_indexes PASSED [ 51%]
tests/ingest/test_postgres_integration.py::test_frozen_c1_manifest_and_m1_baseline_audit_live_parity PASSED [ 53%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_tier4_multiturn_chain_locked_c4_undo_explain_and_topic_pivot PASSED [ 56%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_m3_to_m4_procedure_depth3_exact_count_parity PASSED [ 58%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_phase3_short_circuits_never_execute_sql PASSED [ 61%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_tier2_unit_locked_two_arm_extract_and_ablation1_parity PASSED [ 64%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_doc04_five_turn_walkthrough_visit_complement_undo_and_pivot PASSED [ 66%]
tests/orchestrator/test_postgres_m4_orchestrator_integration.py::test_live_unseen_audit_clinical_probes_and_pivot_trap PASSED [ 69%]
tests/orchestrator/test_postgres_m4_safety_integration.py::test_live_clinicalprism_ro_session_perimeter_and_row_truncation PASSED [ 71%]
tests/orchestrator/test_postgres_m4_safety_integration.py::test_live_layer3_explain_calibration_separates_canonical_from_pathological PASSED [ 74%]
tests/orchestrator/test_postgres_m4_safety_integration.py::test_live_ablation1_arm_a_opt_in_role_and_synthea_raw_lockdown PASSED [ 76%]
tests/orchestrator/test_postgres_m4_safety_integration.py::test_live_audit_security_seq_scan_and_nan_sanity_remediation PASSED [ 79%]
tests/terminology/test_postgres_m3_integration.py::test_vocab_concept_embeddings_integrity_and_ro_perimeter PASSED [ 82%]
tests/terminology/test_postgres_m3_integration.py::test_live_explain_analyze_production_sql_zero_hints PASSED [ 84%]
tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_conditions_and_surgical_exclusions PASSED [ 87%]
tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_drugs_and_atc_rollup PASSED [ 89%]
tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_measurements_and_unit_homogeneity PASSED [ 92%]
tests/terminology/test_postgres_m3_integration.py::test_live_procedures_ambiguity_and_epistemic_refusal_latencies PASSED [ 94%]
tests/terminology/test_postgres_m3_integration.py::test_live_unseen_16_phrase_generalization_sweep PASSED [ 97%]
tests/terminology/test_postgres_m3_integration.py::test_live_ablation_a2_arm_b_vs_arm_c_and_sqlite_cache PASSED [100%]

===================== 39 passed, 301 deselected in 58.12s ======================
```
