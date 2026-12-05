# Milestone M2 Verification Receipt (Frozen — Merged via 3d02fdd)

- **Milestone ID**: `M2` — *dbt OMOP CDM v5.4, Kahn DQD Gate & Semantic Marts*
- **Timestamp**: `2026-12-02T05:15:04Z`
- **Database**: `clinicalprism` on `PostgreSQL 18.7 (Homebrew)`
- **dbt Runtime**: `dbt-core 1.12.7` / `dbt-postgres 1.11.0`
- **Python / uv**: `Python 3.12.16` / `uv` (`uv sync --locked`)
- **C1 Manifest State**: Phases 1–5 verified pre-commit below (`--allow-dirty`), subsequently frozen on a clean tree in commit `3d02fdd` via `uv run clinicalprism-dbt update-manifest` (and pinned to `env-manifest-m2-fe1d49f51391` at M3 data-freeze commit `910fc5a`)
- **Status**: **PASSED** (Phases 1–5 remediated and verified; `0` blocking DQD errors; all offline and live `@pytest.mark.postgres` checks green)

---

## 1. Populated `omop_cdm` (17 Tables) & `analytics_mart` (11 Tables) Row Counts

### Canonical `omop_cdm` v5.4 Tables (17 Populated + 12 Unapplicable Empty OHDSI Tables = 29 Total)
| `omop_cdm` Table | Row Count |
| :--- | ---: |
| `location` | 11,804 |
| `care_site` | 1,143 |
| `provider` | 1,143 |
| `person` | 11,804 |
| `death` | 1,804 |
| `payer_plan_period` | 117,282 |
| `visit_occurrence` | 902,996 |
| `condition_occurrence` | 210,177 |
| `drug_exposure` | 1,002,495 |
| `procedure_occurrence` | 961,853 |
| `measurement` | 8,424,676 |
| `observation` | 4,560,627 |
| `device_exposure` | 21,422 |
| `observation_period` | 11,804 |
| `condition_era` | 203,531 |
| `drug_era` | 108,746 |
| `cdm_source` | 1 |

### Dual-Key `analytics_mart` Tables (11 Physical Tables)
| `analytics_mart` Table | Row Count |
| :--- | ---: |
| `mart_patient_summary` | 11,804 |
| `mart_encounters` | 902,996 |
| `mart_conditions` | 206,723 |
| `mart_measurements` | 8,424,676 |
| `mart_drug_exposures` | 1,002,495 |
| `mart_procedures` | 958,259 |
| `mart_observations` | 4,234,271 |
| `mart_person_time_monthly` | 10,129 |
| `mart_clinical_eras` | 312,277 |
| `mart_active_concepts` | 6,364 |
| `dq_audit_summary` | 13 |

- **`mart_active_concepts` Search-Space Reduction**: `6,364` active standard concepts (`1,706` direct cohort concepts + `4,658` `vocab.concept_ancestor` rollup ancestors) vs. `6,475,735` total `vocab.concept` rows = **`99.9017%`** reduction (`99.7677%` vs. `2,739,081` active standard vocab concepts).

---

## 2. Adversarial Audit Remediations Verified Against Live PG18

- **OHDSI v5.4 `NOT NULL` Preservation (`H-4`)**: `0` dropped `NOT NULL` constraints across all populated `omop_cdm` tables relative to `data_platform/ingest/sql/03_omop_cdm_ddl.sql` (`134` total `NOT NULL` columns across `omop_cdm`), plus `NOT NULL` enforced on core PK/FK/concept columns across all `11` `analytics_mart` tables.
- **Populated Layer 1–4 Indexes Preserved (`pg_indexes`)**: `78` indexes in `omop_cdm` and `30` indexes in `analytics_mart` preserved cleanly across dbt rebuilds (`create_indexes.sql` drops `__dbt_backup CASCADE` prior to recreating PKs and indexes).
- **Combination-Drug Multi-Ingredient Recovery (`C-2`)**:
  - `clavulanate` (`1759842`): `primary_ingredient_concept_id` alone captures `0` distinct patients; `1759842 = ANY(all_ingredient_concept_ids)` recovers **`2,474`** distinct patients (exact 100% match with `omop_cdm.drug_era`).
  - `hydrocodone` (`1174888`): `primary_ingredient_concept_id` alone captures `269` distinct patients; `1174888 = ANY(all_ingredient_concept_ids)` recovers **`1,427`** distinct patients (exact 100% match with `omop_cdm.drug_era`).
- **Full 7-Table Kahn Plausibility Scans (`C-1`)**: Both `plausibility_events_after_death_date` and `plausibility_events_outside_observation_period` scan all `7` clinical tables (`16,084,246` total rows) and honestly report `5,036` flagged rows as `WARN`, plus `completeness_device_unmapped_rate` (`1,469` / `21,422` rows) as `WARN`.
- **Synthea Conservation & Mapping Refinements**:
  - `assert_synthea_to_omop_row_conservation` (`ERROR`-severity blocking test) verifies exact raw→OMOP conservation (`16,084,246` clinical event rows + `133,474` CDT procedures + `41,960` careplans).
  - Drug-domain allergies (`2,990` rows) routed via `observation_concept_id = 439224` (`'Allergy to drug'`) with RxNorm allergen `value_as_concept_id`; UCUM `'U/L'` mapped to `'[iU]/L'` (`8645`); `visit_occurrence` & `payer_plan_period` end dates clamped to `COALESCE(death_date, DATE '2026-12-01')`.

---

## 3. Kahn DQD Gate (`C2`), `C3` Catalog & `EXPLAIN ANALYZE` Proofs

- **`C1` (`manifests/environment_manifest.json`)**: `manifest_id = "env-manifest-m2-d264d5d24030"`, `dbt_version = "1.12.7"`, `postgres_index_inventory_hash = "9558ca7db0be01b68a174e59bfcdf17814390e542bbb40283bcffbb7dc4b8c60"`.
- **`C2` (`manifests/dq_audit_summary.json`)**: `audit_id = "dq-audit-m2-13836aa7b3a5"`, `manifest_id = "env-manifest-m2-d264d5d24030"`, `overall_status = "WARN"`, `0` `FAIL` checks across all `6` blocking `CONFORMANCE` gates and `1` passing `PLAUSIBILITY` gate (`plausibility_implausible_measurement_values`), `6` diagnostic `WARN` findings (`4` completeness + `2` 7-table plausibility checks), and `13` caveats.
- **`C3` (`manifests/semantic_metadata_catalog.yaml`)**: Validated via `CatalogValidator` (`validate-catalog`) for strict schema, column type, Dual-Key completeness, KPI definitions, and `all_ingredient_concept_ids` / `all_ingredient_names` parity across all `11` `analytics_mart` + `4` `vocab` tables (zero `omop_cdm` / `synthea_raw` tables).
- **`EXPLAIN (ANALYZE, FORMAT JSON)` (`manifests/m2_explain_checks.json`)**:
  - `vocab_concept_ancestor_to_omop_measurement` (`clinicalprism_ablation1_ro`): `2.761 ms`, `879` rows (`ancestor_concept_id = 4250175`, `matched_descendant_count = 2`), indexes `idx_concept_ancestor_anc_sep_desc` + `idx_measurement_concept_date_person`, `0` forbidden `Seq Scan`.
  - `mart_measurements_concept_date_person` (`clinicalprism_ro`): `2.967 ms`, `879` rows, index `idx_mart_measurements_concept_date_person`, `0` forbidden `Seq Scan`.
  - `mart_active_concepts_name_pg_trgm` (`clinicalprism_ro`): `0.964 ms`, `13` rows, index `idx_mart_active_concepts_name_trgm`, `0` forbidden `Seq Scan`.
  - `mart_active_concepts_synonym_pg_trgm` (`clinicalprism_ro`): `6.422 ms`, `10` rows, index `idx_mart_active_concepts_synonym_trgm`, `0` forbidden `Seq Scan`.

---

## 4. Verification Commands Summary

All 7 final verification commands passed cleanly after all Phase 1–5 remediations (`0` failures, `0` commits created, `engine/contracts/`, `manifests/postgres_readonly_role.sql`, and `manifests/environment_manifest.template.json` untouched):
- `uv sync --locked`
- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run lint-imports` (`Contracts: 10 kept, 0 broken.`)
- `uv run pytest -v` (`126 passed, 11 deselected`)
- `uv run pytest -v -m postgres` (`11 passed, 126 deselected`)
- `git status --short`

*(Clean-tree C1 manifest freeze completed in commit `3d02fdd` via `uv run clinicalprism-dbt update-manifest`.)*
