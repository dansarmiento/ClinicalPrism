# Milestone M0 Verification Receipt

- **Milestone ID**: `M0` — *Workspace Governance & Typed Contract Skeleton*
- **Timestamp**: `2026-12-01T12:53:08-08:00`
- **Python**: `Python 3.12.16` (`.venv/bin/python`)
- **uv**: `uv 0.13.10`
- **Status**: **PASSED** (all 5 exit-gate checks exited with code `0`, post M0 audit remediation)

---

## 1. Lockfile & Environment Verification (`uv sync --locked`)

```text
$ uv sync --locked
Resolved 19 packages in 2ms
Checked 18 packages in 0.46ms
```

Exit code: `0`

---

## 2. Static Lint Check (`uv run ruff check .`)

```text
$ uv run ruff check .
All checks passed!
```

Exit code: `0`

---

## 3. Formatting Check (`uv run ruff format --check .`)

```text
$ uv run ruff format --check .
33 files already formatted
```

Exit code: `0`

---

## 4. Architectural Import-Boundary Enforcement (`uv run lint-imports`)

```text
$ uv run lint-imports

---------
Contracts
---------

Analyzed 25 files, 43 dependencies.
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

## 5. Contract Fixtures, AST Hygiene & DDL Spec Audit (`uv run pytest -v tests/contracts tests/architecture`)

```text
$ uv run pytest -v tests/contracts tests/architecture
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-8.4.2, pluggy-1.7.0 -- /Users/danielsarmiento/Developer/ClinicalPrism/.venv/bin/python
cachedir: .pytest_cache
rootdir: /Users/danielsarmiento/Developer/ClinicalPrism
configfile: pyproject.toml
collecting ... 
collected 104 items                                                            

tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c1] PASSED [  0%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c2] PASSED [  1%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c3] PASSED [  2%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c4] PASSED [  3%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c5] PASSED [  4%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c6] PASSED [  5%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c7] PASSED [  6%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c8] PASSED [  7%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c9] PASSED [  8%]
tests/contracts/test_contracts_negative.py::test_extra_undeclared_fields_rejected[make_c10] PASSED [  9%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c1-manifest_id-mutated] PASSED [ 10%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c2-audit_id-mutated] PASSED [ 11%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c3-catalog_version-9.9.9] PASSED [ 12%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c4-entity_span-mutated] PASSED [ 13%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c5-turn_diff_summary-mutated] PASSED [ 14%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c6-receipt_id-mutated] PASSED [ 15%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c7-compute_id-mutated] PASSED [ 16%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c8-profile_id-mutated] PASSED [ 17%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c9-response_id-mutated] PASSED [ 18%]
tests/contracts/test_contracts_negative.py::test_contracts_are_frozen_immutable[make_c10-bundle_id-mutated] PASSED [ 19%]
tests/contracts/test_contracts_negative.py::test_invalid_enums_rejected PASSED [ 20%]
tests/contracts/test_contracts_negative.py::test_strict_bool_rejects_int_and_string_coercion PASSED [ 21%]
tests/contracts/test_contracts_negative.py::test_c1_schema_isolation_and_hash_validators PASSED [ 22%]
tests/contracts/test_contracts_negative.py::test_c2_dq_audit_validators PASSED [ 23%]
tests/contracts/test_contracts_negative.py::test_c3_dual_key_mart_and_schema_validators PASSED [ 24%]
tests/contracts/test_contracts_negative.py::test_c4_zero_id_invention_and_confidence_invariants PASSED [ 25%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-SELECT * FROM vocab.concept] PASSED [ 25%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-SELECT pg_sleep(5)] PASSED [ 26%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 27%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-CREATE TABLE evil(id INT)] PASSED [ 28%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 29%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-DROP TABLE vocab.concept] PASSED [ 30%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-DELETE FROM vocab.concept] PASSED [ 31%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-INSERT INTO vocab.concept VALUES (1)] PASSED [ 32%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 33%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-WHERE 1 = 1] PASSED [ 34%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-1 UNION SELECT 2] PASSED [ 35%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes;] PASSED [ 36%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes -- comment] PASSED [ 37%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[entity_span-diabetes /* comment */] PASSED [ 38%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-SELECT * FROM vocab.concept] PASSED [ 39%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-SELECT pg_sleep(5)] PASSED [ 40%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 41%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-CREATE TABLE evil(id INT)] PASSED [ 42%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 43%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-DROP TABLE vocab.concept] PASSED [ 44%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-DELETE FROM vocab.concept] PASSED [ 45%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-INSERT INTO vocab.concept VALUES (1)] PASSED [ 46%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 47%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-WHERE 1 = 1] PASSED [ 48%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-1 UNION SELECT 2] PASSED [ 49%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes;] PASSED [ 50%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes -- comment] PASSED [ 50%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[matched_synonym-diabetes /* comment */] PASSED [ 51%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-SELECT * FROM vocab.concept] PASSED [ 52%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-SELECT pg_sleep(5)] PASSED [ 53%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-GRANT ALL ON SCHEMA vocab TO PUBLIC] PASSED [ 54%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-CREATE TABLE evil(id INT)] PASSED [ 55%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-COPY vocab.concept TO '/tmp/out.csv'] PASSED [ 56%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-DROP TABLE vocab.concept] PASSED [ 57%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-DELETE FROM vocab.concept] PASSED [ 58%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-INSERT INTO vocab.concept VALUES (1)] PASSED [ 59%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-UPDATE vocab.concept SET concept_name = 'x'] PASSED [ 60%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-WHERE 1 = 1] PASSED [ 61%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-1 UNION SELECT 2] PASSED [ 62%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes;] PASSED [ 63%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes -- comment] PASSED [ 64%]
tests/contracts/test_contracts_negative.py::test_c4_raw_sql_rejected_across_text_fields[concept_name-diabetes /* comment */] PASSED [ 65%]
tests/contracts/test_contracts_negative.py::test_c5_version_monotonicity_and_bounds PASSED [ 66%]
tests/contracts/test_contracts_negative.py::test_c6_sql_safety_validators PASSED [ 67%]
tests/contracts/test_contracts_negative.py::test_c7_small_cell_blocked_and_ci_mandatory_validators PASSED [ 68%]
tests/contracts/test_contracts_negative.py::test_c8_dataframe_profile_validators PASSED [ 69%]
tests/contracts/test_contracts_negative.py::test_c9_trimodal_response_validators PASSED [ 70%]
tests/contracts/test_contracts_negative.py::test_c10_ablation_bundle_validators PASSED [ 71%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[nan] PASSED [ 72%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[inf] PASSED [ 73%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[-inf] PASSED [ 74%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[True] PASSED [ 75%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[False] PASSED [ 75%]
tests/contracts/test_contracts_negative.py::test_strict_numeric_rejects_nan_inf_bool_and_string_coercion[0.04] PASSED [ 76%]
tests/contracts/test_contracts_negative.py::test_strict_int_and_json_numeric_coercion_rejected PASSED [ 77%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c1-EnvironmentManifest] PASSED [ 78%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c2-DQAuditSummary] PASSED [ 79%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c3-SemanticMetadataCatalog] PASSED [ 80%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c4-ConceptSetContract] PASSED [ 81%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c5-SessionCohortState] PASSED [ 82%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c6-SQLSafetyExecutionReceipt] PASSED [ 83%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c7-StatisticalComputeResult] PASSED [ 84%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c8-object] PASSED [ 85%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c9-TriModalResponseEnvelope] PASSED [ 86%]
tests/contracts/test_contracts_positive.py::test_all_contracts_json_roundtrip[make_c10-AblationEvidenceBundle] PASSED [ 87%]
tests/contracts/test_contracts_positive.py::test_c1_template_manifest_validates PASSED [ 88%]
tests/contracts/test_contracts_positive.py::test_c4_abstain_allows_empty_concepts PASSED [ 89%]
tests/contracts/test_contracts_positive.py::test_c6_layer1_blocked_and_ablation1_omop_cdm_allowed PASSED [ 90%]
tests/contracts/test_contracts_positive.py::test_c7_small_cell_blocked_without_p_values PASSED [ 91%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[narrative] PASSED [ 92%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[stat_guardrail] PASSED [ 93%]
tests/contracts/test_contracts_positive.py::test_c9_success_with_caveats_accepts_any_caveat_source[dq_ref] PASSED [ 94%]
tests/contracts/test_contracts_positive.py::test_c4_allows_clinical_substrings_like_malunion_and_selectin PASSED [ 95%]
tests/contracts/test_contracts_positive.py::test_c9_plain_success_allows_empty_c4_and_dq_refs_with_c5_and_c6 PASSED [ 96%]
tests/architecture/test_import_boundaries.py::test_import_linter_contracts_kept PASSED [ 97%]
tests/architecture/test_import_boundaries.py::test_engine_contracts_pure_imports_ast PASSED [ 98%]
tests/architecture/test_import_boundaries.py::test_postgres_readonly_role_ddl_governance_spec PASSED [ 99%]
tests/architecture/test_import_boundaries.py::test_holdout_quarantine_and_gitignore_rules PASSED [100%]

============================= 104 passed in 0.23s ==============================
```

Exit code: `0`

---

## 6. Worktree Hygiene (`git status --short`)

```text
$ git status --short
?? .gitignore
?? .ignore
?? .rgignore
?? AGENTS.md
?? data_platform/
?? desktop_ui/
?? docs/
?? engine/
?? eval_lab/
?? manifests/
?? pyproject.toml
?? tests/
?? uv.lock
```

Exit code: `0`
