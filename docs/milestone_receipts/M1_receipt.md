# Milestone M1 Verification Receipt

- **Milestone ID**: `M1` — *Data Foundation & Indexed PostgreSQL*
- **Timestamp**: `2026-12-01T15:46:49-08:00` (post-adversarial-audit remediation)
- **Database**: `clinicalprism` on `PostgreSQL 18.7 (Homebrew)`
- **Extensions**: `pg_trgm 1.6`, `vector 0.8.7` (installed `WITH SCHEMA vocab`)
- **Java / Synthea**: `OpenJDK 17.0.21.1+0` / `Synthea v3.3.0` (`SHA-256: 8ba04f7d73abadd5a377e41edf24c5c83935a1cb07c6d982cd5db731ef1cf445`)
- **Python / uv**: `Python 3.12.16` / `uv 0.13.10` / `psycopg 3.3.9`
- **OMOP CDM / Athena Release**: `OMOP CDM 5.4` / `v5.0 29-AUG-26` (58 distinct vocabularies in `vocab.concept` + `None` metadata row)
- **Status**: **PASSED** (all offline and live `@pytest.mark.postgres` exit gates exited with code `0`)

---

## 1. Loaded `vocab` Table Row Counts, Tier 2 `synthea_raw` & Baseline Audit Summary

### OHDSI Athena `vocab` Bulk `COPY` (`omop_vocab_release = "v5.0 29-AUG-26"`)
| `vocab` Table | Loaded Rows |
| :--- | ---: |
| `vocabulary` | 59 |
| `domain` | 50 |
| `concept_class` | 433 |
| `relationship` | 724 |
| `concept` | 6,475,735 |
| `concept_relationship` | 39,650,834 |
| `concept_synonym` | 2,734,709 |
| `concept_ancestor` | 76,444,981 |
| `drug_strength` | 2,966,568 |
| `source_to_concept_map` | 0 *(intentionally empty)* |

### Synthea Tier 2 (`tier2_10k`, `-s 42 -cs 42 -r 20261201 -p 10000`) `synthea_raw` Counts
- `patients`: `11,804` (`10,000` living + `1,804` deceased), `organizations`: `1,143`, `providers`: `1,143`, `payers`: `10`, `payer_transitions`: `117,282`, `encounters`: `902,996`, `conditions`: `482,747`, `medications`: `826,753`, `observations`: `11,983,027`, `procedures`: `1,818,634`, `immunizations`: `172,464`, `allergies`: `10,324`, `devices`: `20,391`, `careplans`: `41,960`, `imaging_studies`: `969,250`, `supplies`: `118,239`, `claims`: `1,729,749`, `claims_transactions`: `11,937,302`.
- All `29` `omop_cdm` tables remain empty (`0` rows).
- Post-load 4-layer indexing (`04_post_load_indexes.sql`) + `autocommit=True` `VACUUM ANALYZE` across all `57` tables: `119` indexes across the 4 isolated schemas, `postgres_index_inventory_hash = 3c004ad8d36732dfc0f64cdcc916a9a7e7904677fe155994420bdd88f87f4c8a`.
- Vocabulary-aware, fanout-safe baseline highlights (`manifests/m1_baseline_audit.json`):
  - `conditions`: `482,747` rows, `in_scope_unmapped_rate = 0.007155` (`3,454` unmapped rows across `14` codes, `688` mapped standard concepts across `SNOMED` + `ICD10CM`).
  - `medications`: `826,753` rows, `0.0` unmapped, `361` distinct mapped standard concepts (`RxNorm` 1-to-many fanout-safe).
  - `procedures`: `1,818,634` total rows (`1,685,160` in-scope `SNOMED` with `0.002133` unmapped rate; `133,474` out-of-scope `CDT` rows separated cleanly).
  - `allergies`: `10,324` rows, `0.0` unmapped (`23` distinct mapped standard concepts across `SNOMED|RxNorm`).
  - DOC-01 Checkpoint #5 Active Dictionary Baseline: `1,748` cohort active standard concepts vs. `6,475,735` total `vocab.concept` rows (`99.973%` search-space reduction; `99.9362%` vs. `2,739,081` active standard vocab concepts).
  - Pinned `vocab` `EXPLAIN (ANALYZE, FORMAT JSON)` index scans under `clinicalprism_ro`: `idx_concept_name_trgm` (`685.566 ms`), `idx_concept_synonym_name_trgm` (`393.019 ms`), `idx_concept_ancestor_anc_sep_desc` (`0.053 ms`, `Index Only Scan`, `ancestor_concept_id = 201820`, `descendant_count = 133`).

---

## 2. Lockfile, Lint, Format & Import-Boundary Verification

```text
$ uv sync --locked && uv run ruff check . && uv run ruff format --check . && uv run lint-imports
Resolved 22 packages in 5ms
Checked 20 packages in 0.71ms
All checks passed!
46 files already formatted

╔══╗─────────▶╔╗ ╔╗      ╔╗◀───┐
╚╣╠╝◀─────┐  ╔╝╚╗║║────▶╔╝╚╗   │
 ║║   ╔══╦══╦╩╗╔╝║║  ╔╦═╩╗╔╝╔═╦══╗
 ║║╔══╣╔╗║╔╗║╔╣║ ║║ ╔╬╣╔╗║║ ║│║╔═╝
╔╣╠╣║║║╚╝║╚╝║║║╚╗║╚═╝║║║║║╚╗║═╣║
╚══╩╩╩╣╔═╩══╩╝╚═╝╚═══╩╩╝╚╩═╩╩═╩╝
  └──▶║║                    ▲ 
      ╚╝────────────────────┘


---------
Contracts
---------

Analyzed 33 files, 59 dependencies.
-----------------------------------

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

Exit code: `0`

---

## 3. Offline Test Suite (`uv run pytest -v`)

```text
$ uv run pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-8.4.2, pluggy-1.7.0 -- /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/milestone_one_data_foundation/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/milestone_one_data_foundation
configfile: pyproject.toml
testpaths: tests
collecting ... 
collected 123 items / 6 deselected / 117 selected                              

tests/architecture/test_import_boundaries.py::test_import_linter_contracts_kept PASSED [  0%]
tests/architecture/test_import_boundaries.py::test_engine_contracts_pure_imports_ast PASSED [  1%]
tests/architecture/test_import_boundaries.py::test_postgres_readonly_role_ddl_governance_spec PASSED [  2%]
tests/architecture/test_import_boundaries.py::test_holdout_quarantine_and_gitignore_rules PASSED [  3%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c1] PASSED [  4%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c2] PASSED [  5%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c3] PASSED [  5%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c4] PASSED [  6%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c5] PASSED [  7%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c6] PASSED [  8%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c7] PASSED [  9%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c8] PASSED [ 10%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c9] PASSED [ 11%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c10] PASSED [ 11%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c1-manifest_id-mutated] PASSED [ 12%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c2-audit_id-mutated] PASSED [ 13%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c3-catalog_version-9.9.9] PASSED [ 14%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c4-entity_span-mutated] PASSED [ 15%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c5-turn_diff_summary-mutated] PASSED [ 16%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c6-receipt_id-mutated] PASSED [ 17%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c7-compute_id-mutated] PASSED [ 17%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c8-profile_id-mutated] PASSED [ 18%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c9-response_id-mutated] PASSED [ 19%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c10-bundle_id-mutated] PASSED [ 20%]
tests/contracts/test_contracts_negative.py::test_invalid_enums_rejected PASSED [ 21%]
tests/contracts/test_contracts_negative.py::test_strict_bool_rejects_int_and_string_coercion PASSED [ 22%]
tests/contracts/test_contracts_negative.py::test_c1_schema_isolation_and_hash_validators PASSED [ 23%]
tests/contracts/test_contracts_negative.py::test_c2_dq_audit_validators PASSED [ 23%]
tests/contracts/test_contracts_negative.py::test_c3_dual_key_mart_and_schema_validators PASSED [ 24%]
tests/contracts/test_contracts_negative.py::test_c4_zero_id_invention_and_confidence_invariants PASSED [ 25%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-SELECT * FROM vocab.concept] PASSED [ 26%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-SELECT pg_sleep(5)] PASSED [ 27%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 28%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-CREATE TABLE evil(id INT)] PASSED [ 29%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 29%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-DROP TABLE vocab.concept] PASSED [ 30%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-DELETE FROM vocab.concept] PASSED [ 31%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-INSERT INTO vocab.concept VALUES (1)] PASSED [ 32%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 33%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-WHERE 1 = 1] PASSED [ 34%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-1 UNION SELECT 2] PASSED [ 35%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes;] PASSED [ 35%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes -- comment] PASSED [ 36%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes /* comment */] PASSED [ 37%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-SELECT * FROM vocab.concept] PASSED [ 38%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-SELECT pg_sleep(5)] PASSED [ 39%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 40%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-CREATE TABLE evil(id INT)] PASSED [ 41%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 41%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-DROP TABLE vocab.concept] PASSED [ 42%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-DELETE FROM vocab.concept] PASSED [ 43%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-INSERT INTO vocab.concept VALUES (1)] PASSED [ 44%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 45%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-WHERE 1 = 1] PASSED [ 46%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-1 UNION SELECT 2] PASSED [ 47%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes;] PASSED [ 47%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes -- comment] PASSED [ 48%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes /* comment */] PASSED [ 49%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-SELECT * FROM vocab.concept] PASSED [ 50%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-SELECT pg_sleep(5)] PASSED [ 51%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 52%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-CREATE TABLE evil(id INT)] PASSED [ 52%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 53%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-DROP TABLE vocab.concept] PASSED [ 54%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-DELETE FROM vocab.concept] PASSED [ 55%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-INSERT INTO vocab.concept VALUES (1)] PASSED [ 56%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 57%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-WHERE 1 = 1] PASSED [ 58%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-1 UNION SELECT 2] PASSED [ 58%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes;] PASSED [ 59%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes -- comment] PASSED [ 60%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes /* comment */] PASSED [ 61%]
tests/contracts/test_contracts_negative.py::test_c5_version_monotonicity_and_bounds PASSED [ 62%]
tests/contracts/test_contracts_negative.py::test_c6_sql_safety_validators PASSED [ 63%]
tests/contracts/test_contracts_negative.py::test_c7_small_cell_blocked_and_ci_mandatory_validators PASSED [ 64%]
tests/contracts/test_contracts_negative.py::test_c8_dataframe_profile_validators PASSED [ 64%]
tests/contracts/test_contracts_negative.py::test_c9_trimodal_response_validators PASSED [ 65%]
tests/contracts/test_contracts_negative.py::test_c10_ablation_bundle_validators PASSED [ 66%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[nan] PASSED [ 67%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[inf] PASSED [ 68%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[-inf] PASSED [ 69%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[True] PASSED [ 70%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[False] PASSED [ 70%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[0.04] PASSED [ 71%]
tests/contracts/test_contracts_negative.py::test_strict_int_and_json_numeric_coercion_rejected PASSED [ 72%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c1-EnvironmentManifest] PASSED [ 73%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c2-DQAuditSummary] PASSED [ 74%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c3-SemanticMetadataCatalog] PASSED [ 75%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c4-ConceptSetContract] PASSED [ 76%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c5-SessionCohortState] PASSED [ 76%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c6-SQLSafetyExecutionReceipt] PASSED [ 77%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c7-StatisticalComputeResult] PASSED [ 78%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c8-object] PASSED [ 79%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c9-TriModalResponseEnvelope] PASSED [ 80%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c10-AblationEvidenceBundle] PASSED [ 81%]
tests/contracts/test_contracts_positive.py::test_c1_template_manifest_validates PASSED [ 82%]
tests/contracts/test_contracts_positive.py::test_c4_abstain_allows_empty_concepts PASSED [ 82%]
tests/contracts/test_contracts_positive.py::test_c6_layer1_blocked_and_ablation1_omop_cdm_allowed PASSED [ 83%]
tests/contracts/test_contracts_positive.py::test_c7_small_cell_blocked_without_p_values PASSED [ 84%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[narrative] PASSED [ 85%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[stat_guardrail] PASSED [ 86%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[dq_ref] PASSED [ 87%]
tests/contracts/test_contracts_positive.py::test_c4_allows_clinical_substrings_like_malunion_and_selectin PASSED [ 88%]
tests/contracts/test_contracts_positive.py::test_c9_plain_success_allows_empty_c4_and_dq_refs_with_c5_and_c6 PASSED [ 88%]
tests/ingest/test_ingest_unit.py::test_sql_ddl_table_counts_and_zero_foreign_keys PASSED [ 89%]
tests/ingest/test_ingest_unit.py::test_layer2_strict_doc01_column_order_and_layer4_vocab_trgm PASSED [ 90%]
tests/ingest/test_ingest_unit.py::test_synthea_command_disables_fhir_and_pins_seeds PASSED [ 91%]
tests/ingest/test_ingest_unit.py::test_download_synthea_jar_rejects_sha256_mismatch PASSED [ 92%]
tests/ingest/test_ingest_unit.py::test_conninfo_escaping_and_rotate_env_guard PASSED [ 93%]
tests/ingest/test_ingest_unit.py::test_synthea_and_athena_copy_sql_safeguards PASSED [ 94%]
tests/ingest/test_ingest_unit.py::test_athena_uses_9_csv_files_and_preflight_validation PASSED [ 94%]
tests/ingest/test_ingest_unit.py::test_index_inventory_hash_is_order_independent PASSED [ 95%]
tests/ingest/test_ingest_unit.py::test_vacuum_analyze_requires_autocommit PASSED [ 96%]
tests/ingest/test_ingest_unit.py::test_audit_sql_is_fanout_safe_and_vocabulary_aware PASSED [ 97%]
tests/ingest/test_ingest_unit.py::test_extract_plan_node_types_and_index_names PASSED [ 98%]
tests/ingest/test_ingest_unit.py::test_emit_environment_manifest_refuses_dirty_tree PASSED [ 99%]
tests/ingest/test_ingest_unit.py::test_build_environment_manifest_validates_against_c1 PASSED [100%]

====================== 117 passed, 6 deselected in 0.37s =======================
```

Exit code: `0`

---

## 4. Live PostgreSQL 18 Integration Suite (`uv run pytest -v -m postgres`)

```text
$ uv run pytest -v -m postgres
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-8.4.2, pluggy-1.7.0 -- /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/milestone_one_data_foundation/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/milestone_one_data_foundation
configfile: pyproject.toml
testpaths: tests
collecting ... 
collected 123 items / 117 deselected / 6 selected                              

tests/ingest/test_postgres_integration.py::test_pg18_four_schemas_extensions_temp_and_default_acls PASSED [ 16%]
tests/ingest/test_postgres_integration.py::test_clinicalprism_ro_privilege_isolation_and_gucs PASSED [ 33%]
tests/ingest/test_postgres_integration.py::test_clinicalprism_ablation1_ro_privilege_isolation_and_gucs PASSED [ 50%]
tests/ingest/test_postgres_integration.py::test_tier2_synthea_and_scoped_athena_data_integrity PASSED [ 66%]
tests/ingest/test_postgres_integration.py::test_explain_analyze_vocab_index_scans_and_omop_cdm_layer2_indexes PASSED [ 83%]
tests/ingest/test_postgres_integration.py::test_frozen_c1_manifest_and_m1_baseline_audit_live_parity PASSED [100%]

====================== 6 passed, 117 deselected in 19.23s ======================
```

Exit code: `0`
