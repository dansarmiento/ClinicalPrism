# Milestone M7 Verification Receipt (`M7 — Antigravity Progressive-Disclosure Desktop UI & Permanent Regression Gate`)

> [!IMPORTANT]
> **STATUS: PASSED — RED-GATE VERIFIED & FROZEN**
> Verified across offline unit/AST/DOM-XSS/boundary suites (`414` passed), live PostgreSQL 18 integration tests (`47` passed, including `CRITICAL-01` decoupled `turn_seq`, `CRITICAL-02` `MEASUREMENT_SUMMARY` + `CATEGORICAL_CONTINGENCY_EXTRACT` `UNDO_STEP` preservation, and `LOW-NEW-01` Tier 1 `"Explain prior query provenance"` chip execution under `--mode live`), and the permanent 3-pass `COLD -> WARM -> WARM` pre-merge regression gate (`--profile live-dev --repeats 3`, `10 / 10` checks passed, `warm_cache_hit_rate = 1.0`).

- **Date**: 2026-12-03
- **Worktree / Branch**: `desktop_ui_regression_gate` (branched cleanly from `main` @ `656cc99`)
- **Governance ADR**: [docs/adr/0009-m7-desktop-ui-and-regression-gate.md](../adr/0009-m7-desktop-ui-and-regression-gate.md)
- **Pinned Manifest ID**: `env-manifest-m2-fe1d49f51391`
- **Holdout Seal SHA-256 (Unchanged / Never Unsealed in M7)**: `51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933` (`18` cases, `eval_lab/holdout/holdout_seal.json`, `holdout_unsealed = false`)
- **Untouched Fences Verified**: Zero edits to `uv.lock`, `.gitignore`, `.ignore`, `.rgignore`, `engine/contracts/`, `engine/terminology/`, `engine/analytics/`, `engine/presentation/`, `manifests/`, `data_platform/`, `eval_lab/holdout/`, or `.cache/eval_lab/holdout_unseal_audit.jsonl`. (`pyproject.toml` retains only the authorized 1-line `allow_indirect_imports = true` fix on `"Desktop UI only imports contracts and orchestrator"`, with zero dependency or lockfile changes.)

---

## 1. Local Plotly.js v2.35.2 Staging Receipt

```text
Staged Plotly.js v2.35.2 -> /Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.cache/desktop_ui/plotly.min.js
sha256: 6d21266ce1bd7d9e5ab4e115989c70c20de0382fd973a8f26ab58619eba4d603
sha384-sri: sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7
size_bytes: 4558696
```

---

## 2. Verbatim Verification Receipts

### 2.1 `uv sync --locked --offline`
```text
Resolved 109 packages in 3ms
Checked 89 packages in 2ms
```

### 2.2 `uv run --offline python -m eval_lab.cli seal-holdout --verify`
```json
{
  "schema_version": "1.0.0",
  "manifest_id": "env-manifest-m2-fe1d49f51391",
  "benchmark_relpath": "eval_lab/holdout/benchmark_holdout.json",
  "sha256": "51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933",
  "case_count": 18,
  "sealed_at_utc": "2026-12-03T03:28:57.348512+00:00",
  "sealed": true
}
```

### 2.3 `uv run --offline python -m eval_lab.cli regression-gate --profile live-dev --repeats 3` (`gate-live-dev-2ab47b43`)
```json
{
  "schema_version": "1.0.0",
  "run_id": "gate-live-dev-2ab47b43",
  "profile": "live-dev",
  "manifest_id": "env-manifest-m2-fe1d49f51391",
  "executed_at_utc": "2026-12-03T16:20:18.605793+00:00",
  "overall_passed": true,
  "holdout_seal_sha256": "51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933",
  "holdout_unsealed": false,
  "checks": [
    {
      "schema_version": "1.0.0",
      "check_id": "G_RUFF_LINT",
      "profile": "live-dev",
      "passed": true,
      "summary": "Command exited 0 (19.0 ms).",
      "detail": {
        "command": [
          "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.venv/bin/ruff",
          "check",
          "."
        ],
        "output_tail": [
          "All checks passed!"
        ]
      },
      "elapsed_ms": 19.002
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_RUFF_FORMAT",
      "profile": "live-dev",
      "passed": true,
      "summary": "Command exited 0 (15.6 ms).",
      "detail": {
        "command": [
          "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.venv/bin/ruff",
          "format",
          "--check",
          "."
        ],
        "output_tail": [
          "164 files already formatted"
        ]
      },
      "elapsed_ms": 15.648
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_IMPORT_LINTER",
      "profile": "live-dev",
      "passed": true,
      "summary": "Command exited 0 (116.1 ms).",
      "detail": {
        "command": [
          "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.venv/bin/lint-imports"
        ],
        "output_tail": [
          "Data platform submodules are independent KEPT",
          "Data platform only imports pure contracts KEPT",
          "Desktop UI only imports contracts and orchestrator KEPT",
          "Eval lab dev and holdout are mutually quarantined KEPT",
          "Eval lab never imports data platform or desktop UI KEPT",
          "Nothing outside eval lab imports eval lab KEPT",
          "",
          "Contracts: 10 kept, 0 broken."
        ]
      },
      "elapsed_ms": 116.091
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_PYTEST_OFFLINE",
      "profile": "live-dev",
      "passed": true,
      "summary": "Command exited 0 (7522.8 ms).",
      "detail": {
        "command": [
          "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.venv/bin/python",
          "-m",
          "pytest",
          "-v",
          "-m",
          "not postgres"
        ],
        "output_tail": [
          "tests/terminology/test_terminology_unit.py::test_stage5_procedure_min_levels_vs_max_levels_and_pure_arm_b PASSED [ 98%]",
          "tests/terminology/test_terminology_unit.py::test_stage5_anticoagulants_atc_and_loinc_units PASSED [ 99%]",
          "tests/terminology/test_terminology_unit.py::test_sapbert_cls_pooling_behavior_and_hygiene PASSED [ 99%]",
          "tests/terminology/test_terminology_unit.py::test_trend_domain_agnostic_and_multi_entity_conjunction_event_splits PASSED [ 99%]",
          "tests/terminology/test_terminology_unit.py::test_drug_on_cue_requires_clinical_exposure_anchor PASSED [ 99%]",
          "tests/terminology/test_terminology_unit.py::test_high01_extractor_unseen_probes_condition_on_drug_and_procedures PASSED [100%]",
          "",
          "====================== 414 passed, 47 deselected in 6.86s ======================"
        ]
      },
      "elapsed_ms": 7522.794
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_HOLDOUT_SEAL",
      "profile": "live-dev",
      "passed": true,
      "summary": "Holdout seal verified (18 cases, sha256=51c6075be3dd...).",
      "detail": {
        "sha256": "51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933",
        "case_count": 18
      },
      "elapsed_ms": 1.197
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_DEV_BENCHMARK_OFFLINE",
      "profile": "live-dev",
      "passed": true,
      "summary": "Dev suite (30 cases) zero-leakage & manifest lock verified.",
      "detail": {
        "case_count": 30,
        "violations": []
      },
      "elapsed_ms": 1.381
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_MANIFEST_AND_CACHE_DRIFT",
      "profile": "live-dev",
      "passed": true,
      "summary": "Manifests aligned (env-manifest-m2-fe1d49f51391); phrase cache=clean.",
      "detail": {
        "manifests": {
          "c1_environment_manifest": "env-manifest-m2-fe1d49f51391",
          "c2_dq_audit_summary": "env-manifest-m2-fe1d49f51391",
          "dev_benchmark_suite": "env-manifest-m2-fe1d49f51391",
          "holdout_seal": "env-manifest-m2-fe1d49f51391"
        },
        "phrase_cache": {
          "schema_version": "1.0.0",
          "path": "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.cache/terminology_phrase_cache.sqlite3",
          "status": "clean",
          "total_rows": 15,
          "stale_rows": 0,
          "observed_manifest_ids": [
            "env-manifest-m2-fe1d49f51391"
          ]
        }
      },
      "elapsed_ms": 1.066
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_PYTEST_POSTGRES",
      "profile": "live-dev",
      "passed": true,
      "summary": "Command exited 0 (72702.1 ms).",
      "detail": {
        "command": [
          "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.venv/bin/python",
          "-m",
          "pytest",
          "-v",
          "-m",
          "postgres"
        ],
        "output_tail": [
          "tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_conditions_and_surgical_exclusions PASSED [ 89%]",
          "tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_drugs_and_atc_rollup PASSED [ 91%]",
          "tests/terminology/test_postgres_m3_integration.py::test_live_dev_clinical_sweep_measurements_and_unit_homogeneity PASSED [ 93%]",
          "tests/terminology/test_postgres_m3_integration.py::test_live_procedures_ambiguity_and_epistemic_refusal_latencies PASSED [ 95%]",
          "tests/terminology/test_postgres_m3_integration.py::test_live_unseen_16_phrase_generalization_sweep PASSED [ 97%]",
          "tests/terminology/test_postgres_m3_integration.py::test_live_ablation_a2_arm_b_vs_arm_c_and_sqlite_cache PASSED [100%]",
          "",
          "================ 47 passed, 414 deselected in 71.78s (0:01:11) ================="
        ]
      },
      "elapsed_ms": 72702.144
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_DEV_BENCHMARK_LIVE_SQL",
      "profile": "live-dev",
      "passed": true,
      "summary": "Verified 26 live PG18 Dev reference SQL digests.",
      "detail": {
        "sql_verified_count": 26,
        "sql_mismatches": []
      },
      "elapsed_ms": 1456.459
    },
    {
      "schema_version": "1.0.0",
      "check_id": "G_LIVE_DEV_CHAMPION",
      "profile": "live-dev",
      "passed": true,
      "summary": "Dev Champion 3-pass COLD->WARM->WARM passed strict parity (EX=1.00, F1=1.0000, warm_hit=1.0000, warm_p50=40.2ms).",
      "detail": {
        "failures": [],
        "metrics": {
          "schema_version": "1.0.0",
          "repeats": 3,
          "total_cases": 30,
          "answerable_cases": 27,
          "hard_fail_veto_count": 0,
          "answerable_ex_rate": 1.0,
          "concept_f1": 1.0,
          "median_cohort_relative_error": 0.0,
          "tier6_mean_rs": 1.0,
          "tier6_min_rs": 1,
          "tier5_stat_accuracy": 1.0,
          "tier5_small_cell_catch_rate": 1.0,
          "plotly_first_pass_render_rate": 1.0,
          "array_fidelity_rate": 1.0,
          "numerical_auditor_pass_rate": 1.0,
          "cold_p50_ms": 156.159,
          "warm_p50_ms": 40.246,
          "warm_p95_ms": 738.968,
          "warm_cache_hit_rate": 1.0,
          "deterministic_ex_identical": true
        }
      },
      "elapsed_ms": 35887.475
    }
  ],
  "phrase_cache_status": {
    "schema_version": "1.0.0",
    "path": "/Users/danielsarmiento/.gemini/antigravity/worktrees/ClinicalPrism/desktop_ui_regression_gate/.cache/terminology_phrase_cache.sqlite3",
    "status": "clean",
    "total_rows": 15,
    "stale_rows": 0,
    "observed_manifest_ids": [
      "env-manifest-m2-fe1d49f51391"
    ]
  },
  "dev_champion_metrics": {
    "schema_version": "1.0.0",
    "repeats": 3,
    "total_cases": 30,
    "answerable_cases": 27,
    "hard_fail_veto_count": 0,
    "answerable_ex_rate": 1.0,
    "concept_f1": 1.0,
    "median_cohort_relative_error": 0.0,
    "tier6_mean_rs": 1.0,
    "tier6_min_rs": 1,
    "tier5_stat_accuracy": 1.0,
    "tier5_small_cell_catch_rate": 1.0,
    "plotly_first_pass_render_rate": 1.0,
    "array_fidelity_rate": 1.0,
    "numerical_auditor_pass_rate": 1.0,
    "cold_p50_ms": 156.159,
    "warm_p50_ms": 40.246,
    "warm_p95_ms": 738.968,
    "warm_cache_hit_rate": 1.0,
    "deterministic_ex_identical": true
  }
}
```
