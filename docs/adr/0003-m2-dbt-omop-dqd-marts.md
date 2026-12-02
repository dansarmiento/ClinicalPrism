# ADR-0003: Milestone M2 dbt OMOP CDM v5.4, Kahn DQD Gate & Semantic Marts

- **Status**: Accepted (Milestone M2 — Remediated Post-Adversarial Audit)
- **Date**: 2026-12-01
- **Scope**: Ephemeral dbt staging, 17 populated OHDSI OMOP CDM v5.4 tables (all 73 `NOT NULL` DDL constraints restored), 11 Dual-Key `analytics_mart` tables (DOC-02 Tier A/B/C enrichments + multi-ingredient `all_ingredient_concept_ids`), full 7-table Kahn Framework DQD blocking vs. diagnostic gate (`C2`), authoritative YAML Semantic Metadata Catalog (`C3`), updated `C1 EnvironmentManifest`, and 4 live `EXPLAIN (ANALYZE, FORMAT JSON)` index proofs.

---

## 1. Context

Milestone M1 delivered the isolated 4-schema PostgreSQL 18 foundation (`synthea_raw`, `vocab`, `omop_cdm`, `analytics_mart`) with Tier 2 Massachusetts Synthea v3.3.0 (`11,804` patients, `11.98M` observations) and scoped OHDSI Athena v5.0 (`6.48M` concepts). Milestone M2 populates canonical `omop_cdm` v5.4, enforces full-scope Kahn DQD checks, materializes Dual-Key `analytics_mart` tables for `clinicalprism_ro`, and validates `C1`/`C2`/`C3` contracts.

---

## 2. Decisions

### 2.1 Strict 4-Schema Isolation via Ephemeral Staging & `generate_schema_name`
- All staging/mapping models under `models/staging/` materialize as `ephemeral` CTEs, while `omop_cdm` and `analytics_mart` models materialize directly as `table` relations via a custom `generate_schema_name` macro (zero 5th staging schema, zero `dbt seed` bulk usage).
- Post-hooks restore all 73 OHDSI v5.4 `NOT NULL` constraints matching `03_omop_cdm_ddl.sql`, recreate exact OHDSI primary keys (`xpk_*`) and Layer 1–2 composite indexes (`(*_concept_id, *_date, person_id)`) matching `04_post_load_indexes.sql`, and enforce `NOT NULL` on core `analytics_mart` keys/labels, followed by `autocommit=True` `VACUUM ANALYZE`.

### 2.2 Domain-Split Staging, OHDSI `domain_id` Routing, Chronic Meds & Clinical Safety
- Distinct `(source_vocab, source_code)` pairs are resolved against `vocab.concept` + `'Maps to'` `vocab.concept_relationship` before joining raw tables, and staging is split per raw table so `synthea_raw.observations` (`11.98M` rows) is never scanned by unrelated domain builds.
- Surrogate `ROW_NUMBER()` primary keys include deterministic full natural-key tie-breakers (`"CATEGORY"`, `"TYPE"`, `"VALUE"`, `"UNITS"`, `"ENCOUNTER"`, `source_concept_id`, `value_as_concept_id`).
- **Chronic Medications (`STOP IS NULL`) & Date Clamping**: Ongoing prescriptions with `STOP IS NULL` derive `drug_exposure_end_date` from `GREATEST(start_date, LEAST(start_date + (GREATEST(COALESCE(DISPENSES, 1), 1) * 30 - 1), COALESCE(death_date, DATE '2026-12-01')))` and populate `days_supply`. Raw `STOP < START` timestamps (`848` meds, `1` procedure) are clamped `>= start_date`, and `visit_occurrence` / `payer_plan_period` end dates are clamped against `COALESCE(death_date, DATE '2026-12-01')`. `observation_period` follows the ETL-Synthea end-at-last-event convention bounded by birth and `COALESCE(death_date, DATE '2026-12-01')`.
- **OHDSI Allergy Domain Conformance (`observation.sql`)**: Drug-domain allergy substances from `synthea_raw.allergies` record `observation_concept_id = 439224` (`'Allergy to drug'`, SNOMED `416098002`, `domain_id = 'Observation'`) and preserve the RxNorm allergen concept in `value_as_concept_id`, ensuring allergen documentation is both domain-conformant and never conflated with `drug_exposure`.
- **Unmapped & Out-of-Scope Boundaries**:
  - Out-of-scope `CDT` dental procedure rows and `careplans` rows are excluded in staging and documented dynamically in `C2` caveats and `C3` `SyntheaCoverageBoundary` gaps.
  - In-scope unmapped rows (including synthetic `DALY`/`QALY`/`QOLS` rows) remain in `omop_cdm` with `concept_id = 0` for `C2 DomainUnmappedRate` auditing, while `analytics_mart` clinical tables strictly filter `primary *_concept_id > 0` and normalize optional secondary `0`s to `NULL`.

### 2.3 Dual-Key `analytics_mart` (11 Tables), Combination-Drug Completeness & Overlap-Safe Readmissions
- Materializes the 7 wide clinical marts (`mart_patient_summary`, `mart_encounters`, `mart_conditions`, `mart_measurements`, `mart_drug_exposures`, `mart_procedures`, `mart_observations`), `mart_person_time_monthly` (stratum-month grain), `mart_clinical_eras` (30-day persistence windows across Condition and RxNorm Ingredient), `mart_active_concepts` (direct + `vocab.concept_ancestor` rollup concepts with GIN `pg_trgm` indexes on `concept_name` and `concept_synonym_names`), and `dq_audit_summary`.
- **Combination-Drug Ingredient Completeness (`mart_drug_exposures`)**: Maintains strict 1-row `drug_exposure_id` grain while exposing both deterministic `primary_ingredient_concept_id`/`primary_ingredient_name` AND complete `is_multi_ingredient`, `all_ingredient_concept_ids` (`integer[]`), and `all_ingredient_names` (`text`). Downstream ingredient queries MUST use `vocab.concept_ancestor` on `drug_concept_id`, `= ANY(all_ingredient_concept_ids)`, or `mart_clinical_eras WHERE era_domain = 'Drug'`.
- **Overlap-Safe Readmissions (`mart_encounters`)**: Uses `EXISTS` over `visit_occurrence` (`visit_concept_id = 9201`, `visit_occurrence_id <> cur.visit_occurrence_id`) checking `1 <= cur.visit_start_date - prev.visit_end_date <= 30` (excluding same-day `0-day` transfers).
- **Deduplicated Dictionary & Zero Disease Flags**: `mart_active_concepts.descendant_person_count` uses true `COUNT(DISTINCT person_id)` across cohort `(person_id, concept_id)` pairs joined to `vocab.concept_ancestor`; `mart_patient_summary` contains zero hardcoded disease boolean flags (only `is_deceased`).

### 2.4 Full 7-Table Kahn DQD Gate, Fail-Closed Emission & Phase 6 Manifest Order
- Blocking `CONFORMANCE` tests (`severity: error`) verify exact raw->OMOP row conservation (`assert_synthea_to_omop_row_conservation`), 100% `observation_period` coverage, active standard concepts (primary + value + unit), interval validity across all interval/era tables, Dual-Key completeness, >95% dictionary reduction vs. both all and active standard `vocab.concept`, and zero disease flags in `mart_patient_summary`.
- Diagnostic `COMPLETENESS` and `PLAUSIBILITY` tests (`severity: warn`) scan all 7 clinical tables (`condition_occurrence`, `drug_exposure`, `procedure_occurrence`, `measurement`, `observation`, `device_exposure`, `visit_occurrence`) for post-death events and out-of-observation-period events, plus per-domain unmapped rates > 1% (incl. `Device`), numeric measurement unit completeness < 95%, and implausible numeric values.
- `dq_emitter.py` requires `run_results.json` from a full `dbt build`/`dbt test` run with all 7 blocking singular tests passing, and `cli.py` exits non-zero whenever `C2.overall_status == FAIL`.
- **Exact Phase 6 Post-Commit Order**: After committing M2 changes, execute `uv run clinicalprism-dbt update-manifest` (clean-tree `C1` freeze) **followed by** `uv run clinicalprism-dbt emit-dq` so `C2.manifest_id == C1.manifest_id` stays strictly synchronized.

---

## 3. Consequences

- `clinicalprism_ro` queries 11 indexed, Dual-Key `analytics_mart` tables alongside `vocab` while remaining hard-blocked from `omop_cdm` and `synthea_raw`.
- All 4 live `EXPLAIN (ANALYZE, FORMAT JSON)` proofs (including multi-descendant `vocab.concept_ancestor -> omop_cdm.measurement` under `clinicalprism_ablation1_ro` and both `concept_name` and `concept_synonym_names` `pg_trgm` GIN scans under `clinicalprism_ro`) pass with zero forbidden sequential scans.
