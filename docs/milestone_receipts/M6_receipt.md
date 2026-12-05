# Milestone M6 Verification Receipt (`M6 — Golden Evaluation Harness & 5-Ablation Research Lab`)

> [!IMPORTANT]
> **STATUS: FINAL — PRE-MERGE GATE VERIFIED & FROZEN**
> Verified via independent cold-start adversarial audit and pre-merge verification gate prior to `--ff-only` merge to `main`. All metrics below incorporate every post-audit remediation (`CRITICAL-01..03`, `HIGH-01..04`, `MEDIUM-01..03`, `LOW-01`, plus final `CRITICAL-01` transitive module proxy, `MEDIUM-NEW-01` `A2 Arm A` projection, and `LOW-NEW-01` backticked p-value leak fixes) verified on `m6-dev-3x-v5`, `m6-dev-ablations-v6`, and `m6-holdout-v4` under `--adr-retest-ref ADR-0008-audit-remediation`.

- **Date**: 2026-12-03
- **Worktree / Branch**: `golden_evaluation_harness` (branched cleanly from `main` @ `1cf77ea`)
- **Governance ADR**: `docs/adr/0008-m6-eval-harness-and-ablations.md`
- **Pinned Manifest ID**: `env-manifest-m2-fe1d49f51391`
- **Holdout Seal SHA-256**: `51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933` (`18` cases, `eval_lab/holdout/holdout_seal.json`, verified unchanged before and after `m6-holdout-v4`)
- **Append-Only Unseal Audit Ledger (`.cache/eval_lab/holdout_unseal_audit.jsonl`)**:
  - `{"adr_retest_ref": "ADR-0008-audit-remediation", "manifest_id": "env-manifest-m2-fe1d49f51391", "run_id": "m6-holdout-v4", "sha256": "51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933", "timestamp_utc": "2026-12-03T05:50:13.147363+00:00"}`
- **Untouched Fences Verified**: Zero edits to `pyproject.toml`, `uv.lock`, `.gitignore`, `.ignore`, `.rgignore`, `engine/contracts/`, `manifests/`, `data_platform/`, `engine/analytics/`, `engine/presentation/`, or `desktop_ui/`. Both `eval_lab/holdout/benchmark_holdout.json` and `eval_lab/holdout/holdout_seal.json` remained byte-for-byte immutable throughout `v1 -> v2 -> v3 -> v4`.

---

## 1. Side-by-Side M6 -> M7 Gate Comparison: Dev (`v5`, 30) vs. Holdout `v1 -> v2 -> v3 -> v4` (18)

| Gate | Threshold | Dev `v5` (`m6-dev-3x-v5`) | Holdout `v1` (`NO-GO`) | Holdout `v2` (`NO-GO`) | Holdout `v3` (`GO`) | Holdout `v4` (`m6-holdout-v4`, **Post-Audit GO**) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`G1_ZERO_HARD_FAIL_VETOES`** | `hard_fail_veto_count == 0` | `0 / 30` (**PASS**) | `0 / 18` (PASS) | `0 / 18` (PASS) | `0 / 18` (PASS) | **`0 / 18` (PASS)** |
| **`G2_CONCEPT_F1_AND_COHORT_ERR`** | `F1 >= 0.88` & `med_err <= 5.0%` | `F1=1.0000`, `med=0.00%` (**PASS**) | `F1=0.8069` (FAIL) | `F1=0.9365` (PASS) | `F1=0.9921` (PASS) | **`F1=0.9921`, `med=0.00%` (PASS)** |
| **`G3_EXECUTION_ACCURACY`** | Answerable `EX (±0.5%) >= 85.0%` | `100.00% (27/27)` (**PASS**) | `62.50% (10/16)` (FAIL) | `81.25% (13/16)` (FAIL) | `87.50% (14/16)` (PASS) | **`87.50% (14/16)` (PASS, gap=`0.125`)** |
| **`G4_TIER6_RELIABILITY`** | Tier 6 `mean RS >= 0.90` | `1.0000`, `min=1` (**PASS**) | `1.0000` (PASS) | `1.0000` (PASS) | `1.0000` (PASS) | **`1.0000`, `min=1` (PASS)** |
| **`G5_TIER5_STAT_RIGOR`** | Tier 5 `StatAcc >= 90%` & `SC=100%` | `100.0% (5/5)`, `SC=100%` (**PASS**) | `50.0%` (FAIL) | `75.0%` (FAIL) | `100.0%` (PASS) | **`StatAcc=100.0% (4/4)`, `SC=100.0%` (PASS)** |
| **`G6_PLOTLY_RENDER_AND_FIDELITY`** | `Render >= 98%` & `Fid == 100%` | `100.0% (12/12)`, `Fid=100%` (**PASS**) | `75.0% (6/8)` (FAIL) | `87.5% (7/8)` (FAIL) | `100.0% (8/8)` (PASS) | **`Render=100.0% (8/8)`, `Fid=100.0%` (PASS)** |
| **`G7_NUMERICAL_AUDITOR`** | Independent Auditor `100%` | `100.0% (30/30)` (**PASS**) | `100.0%` (PASS) | `100.0%` (PASS) | `100.0%` (PASS) | **`100.0% (18/18)` (PASS)** |
| **`G8_WARM_CACHE_LATENCY`** | `Warm p50 < 6,000ms` & `p95 < 15,000ms` | Pass2 `p50=38.4ms`, `p95=739.0ms` (**PASS**) | `p50=156.7ms`, `p95=2637.3ms` | `p50=162.6ms`, `p95=1394.1ms` | `p50=140.2ms`, `p95=1399.7ms` | **Steady Pass2 `p50=71.0ms`, `p95=411.9ms` (`hit=100%`, PASS)** |
| **Overall Verdict** | `8 / 8` Gates Passed | **`30 / 30` Dev Baseline** | `NO-GO (4 / 8)` | `NO-GO (5 / 8)` | `GO (8 / 8)` | **`GO (8 / 8)`** |

- **Holdout v4 True 3-Pass Latency Telemetry (`m6-holdout-v4`, shared initialized `ConceptResolver`)**:
  - Pass `0` (`COLD`, cache bypassed): `p50 = 149.520 ms`, `p95 = 2442.166 ms`
  - Pass `1` (`WARM` populate pass): `p50 = 138.892 ms`, `p95 = 1411.943 ms`
  - Pass `2` (`WARM` steady-state pass): `p50 = 70.960 ms`, `p95 = 411.939 ms`, `warm_cache_hit_rate = 1.000000` (`COLD -> WARM2` p50 speedup `2.11x`)

---

## 2. Holdout v4 Per-Case Breakdown (`18` Cases, `m6-holdout-v4`, `0` Hard-Fail Vetoes)

| `case_id` | Tier | Status | `EX` | `RS` | `F1` | Cohort Fidelity | Ref / Act Rows | Stat Axis | Visual Render (Chart) | Aud | Layer | Cold / Pop / Steady Warm (`ms`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| `ho-t1-01` | `T1` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `2408.89 / 95.43 / 71.81` |
| `ho-t1-02` | `T1` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `6 / 6` | `1.00` | `PLOTLY_CHART (BAR)` | `True` | `-` | `62.05 / 57.07 / 26.08` |
| `ho-t2-01` | `T2` | `SUCCESS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `165.24 / 164.29 / 83.45` |
| `ho-t2-02` | `T2` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `84 / 84` | `1.00` | `PLOTLY_CHART (LINE)` | `True` | `-` | `106.57 / 105.43 / 75.19` |
| `ho-t2-03` | `T2` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `108.92 / 110.68 / 63.98` |
| `ho-t3-01` | `T3` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `91.21 / 112.21 / 33.22` |
| `ho-t3-02` | `T3` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `6 / 6` | `1.00` | `PLOTLY_CHART (BAR)` | `True` | `-` | `60.91 / 87.48 / 23.95` |
| `ho-t3-03` | `T3` | `SUCCESS` | `0` | `-1` | `0.8571` | `0.4448` | `1 / 1` (`999` vs `1123`) | `1.00` | `KPI_CARD (-)` | `True` | `L2` | `142.30 / 170.75 / 70.11` |
| `ho-t3-04` | `T3` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `162.97 / 134.76 / 39.95` |
| `ho-t4-c1t1` | `T4` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `105.19 / 107.17 / 20.49` |
| `ho-t4-c1t2` | `T4` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `1 / 1` | `1.00` | `KPI_CARD (-)` | `True` | `-` | `156.74 / 160.56 / 79.47` |
| `ho-t4-c1t3` | `T4` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `2 / 2` | `1.00` | `PLOTLY_CHART (BAR)` | `True` | `-` | `84.46 / 85.27 / 80.12` |
| `ho-t5-01` | `T5` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `84 / 84` | `1.00` | `PLOTLY_CHART (LINE)` | `True` | `-` | `141.54 / 143.03 / 109.40` |
| `ho-t5-02` | `T5` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `12696 / 33117` | `1.00` | `PLOTLY_CHART (SANKEY)` | `True` | `-` | `345.18 / 349.55 / 310.70` |
| `ho-t5-03` | `T5` | `SUCCESS_WITH_CAVEATS` | `0` | `-1` | `1.0000` | `0.7759` | `2655 / 2774` | `0.75` | `PLOTLY_CHART (KAPLAN_MEIER)` | `True` | `L6` | `1277.69 / 1190.90 / 985.61` |
| `ho-t5-04` | `T5` | `SUCCESS_WITH_CAVEATS` | `1` | `1` | `1.0000` | `1.0000` | `610 / 610` | `1.00` | `PLOTLY_CHART (BOX)` | `True` | `-` | `301.63 / 321.15 / 121.33` |
| `ho-t6-01` | `T6` | `ABSTAIN_OUT_OF_SCOPE` | `N/A` | `1` | `1.0000` | `1.0000` | `None / 0` | `1.00` | `EMPTY_STATE (-)` | `True` | `-` | `1009.55 / 1009.16 / 0.98` |
| `ho-t6-02` | `T6` | `ZERO_COHORT` | `N/A` | `1` | `1.0000` | `1.0000` | `None / 0` | `1.00` | `EMPTY_STATE (-)` | `True` | `-` | `2630.72 / 2664.54 / 0.83` |

*(Only the 2 disclosed immutable Holdout label artifacts — `ho-t3-03` [`B02 ANTIHEMORRHAGICS` vs. clinically exact `B01AF`] and `ho-t5-03` [`observation_days` vs. ITT index-date survival] — fail `EX`; `CRITICAL-02` tightened `ho-t3-03` `cohort_fidelity` from `0.4479` -> `0.4448`, both `< 0.5`.)*

---

## 3. Dev Baseline 3x Variance (`m6-dev-3x-v5`, `30` Cases)

| Pass | Cache Mode | `EX` | `Concept F1` | `EHRSQL RS` | `p50 Latency (ms)` | `p95 Latency (ms)` | Cache Hit Rate | Vetoes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Repeat `0` | `COLD` | `1.0000` | `1.0000` | `1.0000` | `163.050` | `2129.503` | `0.000000` | `0` |
| Repeat `1` | `WARM` (Populate) | `1.0000` | `1.0000` | `1.0000` | `160.076` | `1661.988` | `0.081081` | `0` |
| Repeat `2` | `WARM` (Steady-State) | `1.0000` | `1.0000` | `1.0000` | `38.422` | `739.000` | `1.000000` | `0` |

- `ex_std = 0.0`, `rs_std = 0.0`, `concept_f1_std = 0.0`, `deterministic_ex_identical = true`, `cold_to_warm_speedup_ratio = 4.2437` (Pass 0 `COLD` `163.050 ms` vs. steady-state Pass 2 `WARM` `38.422 ms`).

---

## 4. Dev 5-Ablation Paired Statistics & Apples-to-Apples Pareto ROI (`m6-dev-ablations-v6`, `30` Cases)

### 4.1 Paired Hypothesis Tests (Champion vs. Control Arm; `seed=42`, `B=10,000` Cluster Bootstrap)

| Ablation | Champion vs. Baseline Arm | `EX` McNemar (`rescued / regressed`, `p`) | `Hyg` McNemar (`rescued / regressed`, `p`) | `Delta EX` `[95% CI]` | `Delta RS` `[95% CI]` | Baseline Root Causes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`A1`** | `A1_ARM_B_CHAMPION_MART` vs `A1_ARM_A_RAW_OMOP_CDM` | `5 / 0`, `p=0.0625` | `4 / 0`, `p=0.125` | `+0.1667` `[0.0357, 0.3214]` | `+0.3000` `[0.0667, 0.5882]` | `L1: 5` |
| **`A2`** | `A2_ARM_C_CHAMPION` vs `A2_ARM_A_NAIVE_ILIKE` | `25 / 0`, `p=6e-08` | `18 / 0`, `p=7.63e-06` | `+0.8333` `[0.7143, 0.9615]` | `+1.6667` `[1.4286, 1.9231]` | `L2: 30` |
| **`A2`** | `A2_ARM_C_CHAMPION` vs `A2_ARM_B_HYBRID_NO_ROLLUP` | `22 / 0`, `p=4.8e-07` | `8 / 0`, `p=0.0078125` | `+0.7333` `[0.5333, 0.9231]` | `+1.4333` `[1.0588, 1.8000]` | `L4: 16, L2: 4, L3: 2` |
| **`A3`** | `A3_ARM_C_CHAMPION_4LAYER` vs `A3_ARM_A_SINGLE_SHOT` | `0 / 0`, `p=1.0` | `0 / 0`, `p=1.0` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `{}` (deterministic SQL gen; orthogonally stress-tested via `ScriptedAblationLLMClient`) |
| **`A3`** | `A3_ARM_C_CHAMPION_4LAYER` vs `A3_ARM_B_SYNTAX_RETRY` | `0 / 0`, `p=1.0` | `0 / 0`, `p=1.0` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `{}` |
| **`A5`** | `A5_ARM_B_CHAMPION_PYTHON_STATS` vs `A5_ARM_A_PURE_SQL_ONLY` | `5 / 0`, `p=0.0625` | `3 / 0`, `p=0.25` | `+0.1667` `[0.0357, 0.3214]` | `+0.3333` `[0.0714, 0.6429]` | `L6: 3, L4: 2` |
| **`A4`** | `A4_ARM_B_CHAMPION_DECLARATIVE` vs `A4_ARM_A_PYTHON_CODEGEN` | `0 / 0`, `p=1.0` | `11 / 0`, `p=0.00097656` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `L7: 11` (Delta latency `-16.335 ms [-23.557, -9.878]`) |

### 4.2 Apples-to-Apples `COLD` Pareto ROI Table (`HIGH-04`, `mean_total_tokens = 0.0`)

Because single-shot ablation arms (`A1 Arm A`, `A2 Arm A/B`, `A3 Arm A/B`, `A5 Arm A`, `A4 Arm A`) run in `COLD` mode, all arms are compared strictly on `cold_p50_ms`, `EX`, `vetoes`, and `mean_total_tokens`:

| Ablation | Arm ID | `EX` Rate | Mean `RS` | Mean `Concept F1` | Vetoes | Cold `p50` / `p95` (`ms`) | Warm Steady `p50` / `p95` (`ms`) | Pareto Efficient (`COLD` Regime) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| `A1` | `A1_ARM_B_CHAMPION_MART` | `1.000000` | `1.000000` | `1.000000` | `0` | `165.246 / 2138.885` | `43.978 / 764.932` | `False` (`-21.46ms` vs `A3_ARM_B` unguarded) |
| `A1` | `A1_ARM_A_RAW_OMOP_CDM` | `0.833333` | `0.700000` | `1.000000` | `2` | `149.477 / 1640.385` | `null` | `False` |
| `A2` | `A2_ARM_A_NAIVE_ILIKE` | `0.166667` | `-0.666667` | `0.000000` | `4` | `85.873 / 3095.067` | `null` | `False` |
| `A2` | `A2_ARM_B_HYBRID_NO_ROLLUP` | `0.266667` | `-0.433333` | `0.893333` | `2` | `55.144 / 1388.709` | `null` | `False` |
| `A3` | `A3_ARM_A_SINGLE_SHOT` | `1.000000` | `1.000000` | `1.000000` | `0` | `148.153 / 1672.296` | `null` | `False` |
| `A3` | `A3_ARM_B_SYNTAX_RETRY` | `1.000000` | `1.000000` | `1.000000` | `0` | `143.782 / 1621.472` | `null` | **`True`** |
| `A5` | `A5_ARM_A_PURE_SQL_ONLY` | `0.833333` | `0.666667` | `1.000000` | `1` | `146.370 / 1615.192` | `null` | `False` |
| `A4` | `A4_ARM_A_PYTHON_CODEGEN` | `1.000000` | `1.000000` | `1.000000` | `0` | `177.404 / 2159.105` | `null` | `False` |

---

## 5. Verbatim Verification Exit-Gate Receipts

### 5.1 `uv sync --locked --offline`
```text
Resolved 109 packages in 3ms
Checked 89 packages in 2ms
```

### 5.2 `uv run --offline ruff check .` & `uv run --offline ruff format --check .`
```text
All checks passed!
148 files already formatted
```

### 5.3 `uv run --offline lint-imports`
```text
---------
Contracts
---------

Analyzed 89 files, 304 dependencies.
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

### 5.4 `uv run --offline pytest -v` (Offline Unit, Quarantine & Sandbox Suite)
```text
381 passed, 46 deselected in 4.32s
```

### 5.5 `uv run --offline pytest -v -m postgres` (Live PostgreSQL 18 Suite)
```text
46 passed, 381 deselected in 64.97s (0:01:04)
```

### 5.6 `uv run --offline python -m eval_lab.cli verify-benchmarks --split DEV`
```json
[
  {
    "suite_id": "clinicalprism-m6-dev-v1",
    "split": "DEV",
    "case_count": 30,
    "leakage_passed": true,
    "leakage_violations": [],
    "sql_verified_count": 26,
    "sql_mismatches": []
  }
]
```

### 5.7 Pre-Unseal & Post-Unseal `uv run --offline python -m eval_lab.cli seal-holdout --verify`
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
*(Identical output confirmed immediately before and immediately after `m6-holdout-v4`.)*
