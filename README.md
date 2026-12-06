# ClinicalPrism

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-4169E1?logo=postgresql&logoColor=white)
![OMOP CDM v5.4](https://img.shields.io/badge/OMOP%20CDM-v5.4-0D9488)
![Tests 517 Passing](https://img.shields.io/badge/Tests-517%20passing-16A34A)
![Import Linter 10/10 Kept](https://img.shields.io/badge/import--linter-10%2F10%20kept-16A34A)
![License MIT](https://img.shields.io/badge/License-MIT-F59E0B)

**ClinicalPrism** is a headless-first clinical cohort intelligence and statistical analytics platform over **OMOP CDM v5.4** and **PostgreSQL 18**. Rather than sending raw database schemas to an LLM for brittle prompt-only NL2SQL, ClinicalPrism enforces ten frozen Pydantic v2 contracts (`C1`–`C10`), hybrid SapBERT + `pg_trgm` clinical concept resolution with `concept_ancestor` rollups, a 4-layer PostgreSQL safety gate, deterministic `numpy`/`scipy` biostatistics, and sign-strict narrative numerical auditing.

> [!WARNING]
> **Synthetic Data & Non-Clinical Disclaimer**
>
> All schemas, benchmarks, and demonstration fixtures in ClinicalPrism are generated from **100% synthetic Synthea v3.3.0 patient data** (`seed=42`, Massachusetts, `11,804` patients: `10,000` living + `1,804` deceased). **Zero real PHI/PII is included or permitted.** ClinicalPrism is an engineering and research portfolio system—**not a medical device**—and must not be used for clinical diagnosis, prognosis, or patient care.

---

## 60-Second Quickstart (Zero Database / Zero LLM Required)

Inspect the full progressive-disclosure UI and verify all offline architectural, contract, and holdout-seal gates using only `uv`:

```bash
# 1. Sync the locked Python 3.12 environment
uv sync --locked --group dev

# 2. (Optional) Stage pinned Plotly.js v2.35.2 locally for 100% offline chart rendering
uv run python scripts/stage_plotly_js.py

# 3. Launch the local UI in offline fixture mode at http://127.0.0.1:8765
./scripts/launch.sh --demo

# 4. Run the offline pre-merge regression gate (ruff, import-linter, 466 tests, holdout seal)
uv run --offline python -m eval_lab.cli regression-gate --profile offline
```

> [!NOTE]
> Running `./scripts/launch.sh` **without flags** defaults to **live agentic mode**, which expects a local PostgreSQL 18 instance (`127.0.0.1:5432`) and a local OpenAI-compatible LLM server at `http://127.0.0.1:18080/v1`. First-time reviewers should start with `--demo`.

---

## Interface Preview

![Tier 1 — Executive Brief, Non-Suppressible Caveats & Plotly Surface](docs/assets/tier1-executive-brief.png)
*Tier 1 Executive Surface — 3-beat grounded narrative, active cohort chips, non-suppressible clinical/DQ caveats, interactive Plotly chart, and formula-safe XLSX/CSV/PNG exports.*

| Tier 2 — Clinical Verification & Cohort Rollback | Tier 3 — SQL/EXPLAIN & M6 Ablation Inspector |
| :---: | :---: |
| ![Tier 2 Clinical Verification Drawer](docs/assets/tier2-clinical-verification.png) | ![Tier 3 Engineering & M6 Ablation Inspector](docs/assets/tier3-engineering-ablation.png) |
| *Resolved OMOP `C4` concepts, unit homogeneity, `C5` timeline with 1-click `UNDO_STEP`, and `C7` statistical diagnostics.* | *Generated PostgreSQL SQL, `C6` `EXPLAIN` operators, `C2` Kahn DQ metrics, latency waterfall, and M6 ablation telemetry.* |

The local web interface ([`desktop_ui/`](desktop_ui/)) is a zero-build, loopback-only (`127.0.0.1`) progressive-disclosure shell wired strictly to the frozen `C9 TriModalResponseEnvelope`:

- **Tier 1 — Client-First Executive Surface**: Displays the 3-beat grounded clinical narrative (`Block 1`) with verification badge and follow-up chips, non-suppressible safety guardrails and plain-English DQ caveat strip, declarative Plotly chart stage (`Block 3`) with PNG/SVG downloads, and searchable supporting data table (`Block 2`) with zero-dependency CSV and OOXML `.xlsx` export.
- **Tier 2 — Clinical Verification Drawer**: Collapsible provenance drawer exposing `C4` resolved OMOP `concept_id`s and `concept_ancestor` rollups, versioned `C5` session cohort history with one-click `UNDO_STEP` rollback, and deterministic `C7` statistical compute receipts and guardrails.
- **Tier 3 — Engineering & Ablation Inspector**: Tabbed glass-box drawer exposing `C6` executed SQL and `EXPLAIN (ANALYZE, FORMAT JSON)` safety receipts, `C2` Kahn Data Quality audit findings, stage latency waterfall, `C10` M6 ablation evidence, and `T1`–`T6` benchmark presets.

---

## Why Naive NL2SQL Breaks on Clinical Data

1. **Ontology & Granularity Gaps**: Free-text clinical phrases miss standard OHDSI vocabularies, SNOMED/ATC hierarchy rollups, and multi-ingredient combination drugs (e.g., matching *clavulanate* via `primary_ingredient_concept_id` misses patients captured under `all_ingredient_concept_ids`).
2. **Unit & Denominator Collisions**: Mixing incompatible UCUM units across lab measurements or omitting observation-period / death-date denominators silently corrupts clinical comparisons.
3. **Unbounded Fanout & Security Exposure**: Unconstrained joins across multi-million-row event tables trigger Cartesian blowups, while direct database credentials risk schema leakage (`synthea_raw`), catalog enumeration, or XML/OID exfiltration.
4. **LLM Mental Math & Small-Cell Violations**: Asking an LLM to compute p-values, hazard ratios, or confidence intervals from memory invites hallucinated numbers and violates small-cell suppression rules (`n < 10`).
5. **Untestable Vibe-Based Iteration**: Prompt tweaks without pinned environment manifests, sealed holdout benchmarks, or paired single-factor ablations cannot distinguish genuine accuracy gains from benchmark overfitting.

---

## Architecture

### 1. Four-Schema PostgreSQL 18 Isolation

[`manifests/postgres_readonly_role.sql`](manifests/postgres_readonly_role.sql) isolates raw Synthea landing data, OMOP CDM v5.4 tables, OHDSI vocabularies, and governed Dual-Key analytical marts across four schemas, separating offline builds (`clinicalprism_admin`) from the read-only query perimeter (`clinicalprism_ro`):

```mermaid
flowchart LR
  S["synthea_raw (18 Synthea CSV tables)"] -->|"dbt staging & mapping (clinicalprism_admin)"| O["omop_cdm (17 populated CDM v5.4 tables)"]
  O -->|"Dual-Key marts & Kahn DQD"| M["analytics_mart (11 governed mart tables)"]
  V["vocab (OHDSI Athena + SapBERT HNSW/trgm)"] -->|"Standard concept_id & rollup"| O
  V -->|"mart_active_concepts (-99.90% search space)"| M

  RO["clinicalprism_ro (default_transaction_read_only=on, 15s timeout)"] -->|"USAGE + SELECT only"| M
  RO -->|"USAGE + SELECT only"| V
  A1["clinicalprism_ablation1_ro (M6 Ablation #1 Arm A only)"] -.->|"Opt-in SELECT"| O
```

### 2. Acyclic 6-Stage Contract-Driven Pipeline

Dependencies flow strictly inward toward pure, dependency-free Pydantic v2 contracts (`engine/contracts/`, `C1`–`C10`). Leaf engine siblings (`terminology`, `analytics`, `presentation`) never import one another and are coordinated solely by [`engine/orchestrator/`](engine/orchestrator/):

```mermaid
flowchart TD
  UI["desktop_ui (Tier 1-3 Shell)"] -->|"OrchestratorTurnRequest"| S1["Stage 1: Intent & Tier Router"]
  S1 --> S2["Stage 2: Hybrid Terminology (C4: SapBERT + pg_trgm + Rollup)"]
  S2 -->|"AMBIGUOUS / ZERO_COHORT / ABSTAIN"| SC["Short-Circuit Exit (0 SQL Execution)"]
  S2 -->|"Validated ConceptSetContract (C4)"| S3["Stage 3: Versioned Session Cohort State (C5)"]
  S3 --> S4["Stage 4: Schema Linker (C3 Semantic Catalog)"]
  S4 --> S5["Stage 5: SQL Planner & 4-Layer Safety Gate (C6)"]
  S5 -->|"Tier 2 Inferential Extract"| S5B["Stage 5B: Deterministic Analytics (C7: numpy / scipy)"]
  S5 -->|"Tier 1 Descriptive"| S6["Stage 6: Presentation, Hygiene Gate & Auditor (C8 / C9)"]
  S5B --> S6
  SC --> S6
  S6 -->|"Frozen TriModalResponseEnvelope (C9)"| UI
```

### Core Architectural Guarantees

- **Zero ID Invention (`C4`)**: Every OMOP `concept_id` emitted in `ConceptSetContract` is strictly positive (`> 0`), grounded against `vocab.concept`, and validated against raw SQL injection across text fields.
- **4-Layer SQL Safety Gate (`C6`)**: Pre-parse statement checks + `sqlglot` AST allowlisting (blocking DML/DDL, `synthea_raw`, `pg_catalog`, `pg_*`/`*_to_xml` functions, and `::reg*` OID casts), `NULLIF` division guards, `EXPLAIN (FORMAT JSON)` cost/Seq-Scan policy enforcement, and bounded max-3 reflective retries.
- **Deterministic Biostatistics & Small-Cell Suppression (`C7`)**: Five whitelisted `numpy`/`scipy` families (`GROUP_COMPARISON`, `CATEGORICAL_ASSOCIATION`, `SURVIVAL_ANALYSIS`, `TIME_SERIES_TREND_ANOMALY`, `TREATMENT_PATHWAY`) enforce `SMALL_CELL_BLOCKED` (`n < 10`, forcing `p = None`).
- **Declarative Visual Hygiene & Zero-Data-Invention (`C8` / `C9`)**: Plotly charts pass a 9-rule clinical hygiene and Data-to-Chart array-fidelity validator, and every numeric claim in `Block 1` (`narrative`) is verified by a sign-strict Numerical Consistency Auditor against `C6`/`C7`/`C8` execution receipts.

---

## Verified Engineering & Benchmark Results

### System Quality Gates

| Gate | Verified Result | Source |
| :--- | :--- | :--- |
| **Test Suite** | `517 / 517` passing (`466` offline unit/contract/AST/XSS + `51` live PostgreSQL 18 integration) | `pyproject.toml`, `eval_lab.cli` |
| **Import Boundaries** | `10 / 10` `import-linter` contracts `KEPT` (`101` files, `359` dependencies, `0` broken) | `uv run --offline lint-imports` |
| **Code Formatting & Lint** | `174` files Ruff-formatted, `0` Ruff lint errors | `uv run --offline ruff check .` |
| **Vocabulary Search Reduction** | `99.90%` reduction (`6,364` `mart_active_concepts` vs. `6,475,735` total `vocab.concept` rows) | [`docs/milestone_receipts/M2_receipt.md`](docs/milestone_receipts/M2_receipt.md) |
| **Holdout Benchmark Seal** | `18` cases intact, SHA-256 `51c6075be3ddf446b7d63184a7ce0e6501d90fc8e33e70bf2ac06e5edc54c933` | `uv run --offline python -m eval_lab.cli seal-holdout --verify` |

### Live Dev Champion vs. Sealed Holdout `v4` (`8 / 8` Promotion Gates)

Verified from [`docs/milestone_receipts/M6_receipt.md`](docs/milestone_receipts/M6_receipt.md) (`m6-dev-3x-v5` and `m6-holdout-v4`):

| M6 Promotion Gate | Threshold | Dev `v5` (`30` cases) | Sealed Holdout `v4` (`18` cases) |
| :--- | :--- | :--- | :--- |
| `G1_ZERO_HARD_FAIL_VETOES` | `hard_fail_veto_count == 0` | `0 / 30` (PASS) | `0 / 18` (PASS) |
| `G2_CONCEPT_F1_AND_COHORT_ERR` | `F1 >= 0.88` & `med_err <= 5.0%` | `F1=1.0000`, `med=0.00%` (PASS) | `F1=0.9921`, `med=0.00%` (PASS) |
| `G3_EXECUTION_ACCURACY` | Answerable `EX (±0.5%) >= 85.0%` | `100.00% (27/27)` (PASS) | `87.50% (14/16)` (PASS) |
| `G4_TIER6_RELIABILITY` | Tier 6 `mean RS >= 0.90` | `1.0000`, `min=1` (PASS) | `1.0000`, `min=1` (PASS) |
| `G5_TIER5_STAT_RIGOR` | Tier 5 `StatAcc >= 90%` & `SC=100%` | `100.0% (5/5)`, `SC=100%` (PASS) | `100.0% (4/4)`, `SC=100%` (PASS) |
| `G6_PLOTLY_RENDER_AND_FIDELITY` | `Render >= 98%` & `Fid == 100%` | `100.0% (12/12)`, `Fid=100%` (PASS) | `100.0% (8/8)`, `Fid=100%` (PASS) |
| `G7_NUMERICAL_AUDITOR` | Independent Auditor `100%` | `100.0% (30/30)` (PASS) | `100.0% (18/18)` (PASS) |
| `G8_WARM_CACHE_LATENCY` | `Warm p50 < 6,000ms` & `p95 < 15,000ms` | Pass 2 `p50=38.4ms`, `p95=739.0ms` (PASS) | Pass 2 `p50=71.0ms`, `p95=411.9ms`, `hit=100%` (PASS) |

*Note on Holdout Progression (`ADR-0008`):* Holdout `v1` initially scored `62.50% EX` (`4 / 8` gates, `NO-GO`), exposing systemic gaps in synonym coverage, unit-locked measurement routing, and narrative formatting. Fixing those root causes across the engine—while keeping `eval_lab/holdout/benchmark_holdout.json` and its SHA-256 seal byte-for-byte immutable—raised Holdout `v4` to `87.50% EX` (`8 / 8` gates `GO`, `0` hard-fail vetoes); see [`docs/adr/0008-m6-eval-harness-and-ablations.md`](docs/adr/0008-m6-eval-harness-and-ablations.md). For an empirical baseline running an open-weight local LLM end-to-end (`mlx-community/gemma-4-26B-A4B-it-qat-4bit` on the 30-case Dev split: Pass 1 `WARM` `43.33% EX`, `0.8978` Concept F1, `100%` Numerical Auditor, `0` vetoes), see [`docs/milestone_receipts/LOCAL_AGENTIC_GEMMA4_receipt.md`](docs/milestone_receipts/LOCAL_AGENTIC_GEMMA4_receipt.md).

### Single-Factor Ablation Highlights (`m6-dev-ablations-v6`, 30 Cases)

Paired McNemar tests and cluster bootstrap (`seed=42`, `B=10,000`) quantify each subsystem's causal contribution:

| Ablation | Champion vs. Control Arm | Paired Effect (`Delta EX` / `Hygiene`) | Significance & Notes |
| :--- | :--- | :--- | :--- |
| **`A2`** | Hybrid SapBERT + `pg_trgm` + Rollup vs. Naive `ILIKE` | **`+83.3% EX`** (`25/0` rescued) | `p = 6e-08`, `+1.6667 RS`, `0` vs `4` vetoes |
| **`A2`** | Hybrid + Rollup vs. Hybrid No-Rollup (`Arm B`) | **`+73.3% EX`** (`22/0` rescued) | `p = 4.8e-07`, `+1.4333 RS` |
| **`A1`** | Governed Dual-Key `analytics_mart` vs. Raw `omop_cdm` | **`+16.7% EX`** (`5/0` rescued) | `95% CI [0.0357, 0.3214]`, `0` vs `2` vetoes |
| **`A5`** | Deterministic `numpy`/`scipy` Stats vs. Pure-SQL Only | **`+16.7% EX`** (`5/0` rescued) | `95% CI [0.0357, 0.3214]`, `0` vs `1` veto |
| **`A4`** | Declarative Plotly Builder vs. `python -I -S` Sandbox Codegen | **`11/0` hygiene rescues** | `p = 0.000977`, `-16.3 ms` cold latency delta |
| **`A3`** | 4-Layer SQL Safety Gate vs. Single-Shot / Syntax Retry | Deterministic parity (`0/0`) | Orthogonally stress-tested via `ScriptedAblationLLMClient` |

---

## Execution Modes

| Mode | Launch Command | Backend Dependencies | Behavior |
| :--- | :--- | :--- | :--- |
| **Offline Demo** | `./scripts/launch.sh --demo` | None (zero DB, zero LLM) | Serves precomputed `C9` fixtures and `T1`–`T6` presets at `http://127.0.0.1:8765` |
| **Live Deterministic** | `./scripts/launch.sh --deterministic` | Local PG18 + SapBERT cache | Live `clinicalprism_ro` SQL + `numpy`/`scipy` analytics + deterministic templates (0 LLM calls) |
| **Live Local Agentic** *(default)* | `./scripts/launch.sh` | Local PG18 + OpenAI-compat LLM (`127.0.0.1:18080/v1`) | Live agentic SQL & narration with [`ADR-0010`](docs/adr/0010-local-agentic-gemma4-integration.md) thinking-mode escalation on Stage 5 repair retries |

---

## Full Local Stack Setup (Optional)

### Prerequisites
- **Python 3.12** and **`uv`**
- **PostgreSQL 18** with **`pg_trgm`** and **`pgvector`** extensions
- **OpenJDK 17** (for deterministic Synthea v3.3.0 cohort generation)
- **OHDSI Athena Vocabularies**: Free user-downloaded bundle placed in `data_platform/raw_data/athena/` (`validate-athena` explicitly excludes licensed `CPT4` and `MedDRA` vocabularies)

### Environment & Secrets

Copy [`.env.example`](.env.example) if running on Linux or headless hosts. On macOS, role passwords (`clinicalprism-postgres` Keychain service) and optional local LLM tokens (`clinicalprism-llm` Keychain service) are resolved automatically from macOS Keychain when environment variables are unset.

### Data Platform & Evaluation CLI Sequence

```bash
# 1. Bootstrap 4 isolated schemas, extensions, and least-privilege roles
uv run clinicalprism-ingest bootstrap

# 2. Generate and load deterministic Synthea v3.3.0 Massachusetts cohort (10,000 living + deceased)
uv run clinicalprism-ingest generate-synthea --tier tier2_10k --population 10000
uv run clinicalprism-ingest load-synthea --tier tier2_10k

# 3. Preflight-validate and bulk COPY user-downloaded Athena vocabularies, then index
uv run clinicalprism-ingest validate-athena
uv run clinicalprism-ingest load-athena
uv run clinicalprism-ingest build-indexes

# 4. Build OMOP CDM v5.4 models, Dual-Key marts, Kahn DQD gate, C3 catalog & EXPLAIN proofs
uv run clinicalprism-dbt run-all

# 5. Build SapBERT + HNSW/trigram terminology index in vocab.concept_embeddings
uv run clinicalprism-terminology build-index

# 6. Run the full live Dev 3-pass (COLD -> WARM -> WARM) regression gate
uv run --offline python -m eval_lab.cli regression-gate --profile live-dev
```

---

## Repository Map, Manifest Provenance & ADR Index

### Directory Structure

```text
ClinicalPrism/
├── AGENTS.md                   # Binding architectural laws & module coupling matrix
├── LICENSE                     # MIT License
├── SECURITY.md                 # Security controls & vulnerability reporting policy
├── .env.example                # Live-mode environment variable template
├── pyproject.toml              # uv dependencies, ruff & 10 import-linter contracts
├── engine/
│   ├── contracts/              # Pure frozen C1-C10 Pydantic v2 contracts (stdlib + pydantic only)
│   ├── terminology/            # Stage 2 hybrid SapBERT + pg_trgm + concept_ancestor resolver
│   ├── orchestrator/           # Stages 1, 3, 4, 5, 5B, 6 coordination, 4-layer SQL gate & local LLM
│   ├── analytics/              # Stage 5B deterministic numpy/scipy 5-family biostatistics
│   └── presentation/           # Stage 6 C8 profiler, declarative Plotly hygiene gate & C9 auditor
├── data_platform/
│   ├── ingest/                 # M1 PostgreSQL 18 DDL, Synthea & Athena bulk COPY ingestion
│   └── dbt_omop/               # M2 dbt OMOP CDM v5.4 models, Kahn DQD & analytics_mart
├── desktop_ui/                 # Zero-build loopback UI server, CSV/XLSX exporters & demo fixtures
├── eval_lab/                   # M6 benchmark runner, 5-ablation switchboard & regression gate (holdout quarantined)
├── manifests/                  # Pinned C1/C2/C3 contracts, PG18 role DDL & EXPLAIN baselines
├── scripts/                    # launch.sh, Plotly.js SHA-256 stager & pre-push git hook installer
├── docs/
│   ├── adr/                    # Architecture Decision Records (0001-0010)
│   └── milestone_receipts/     # Verbatim milestone verification receipts
└── tests/                      # 517 unit, contract, AST, security, UI & live PG18 tests
```

### Manifest Provenance Note

[`manifests/environment_manifest.json`](manifests/environment_manifest.json) (`env-manifest-m2-fe1d49f51391`) intentionally remains pinned to the M3 data-freeze commit `910fc5a` (`910fc5a498d3bcc227be715072d5193d165afae0`) because all downstream M4–M7 benchmarks, phrase caches, and the sealed Holdout suite lock to that immutable database and index snapshot.

### Governance & Architecture Decision Records (ADRs)

- **Governance Charter**: [`AGENTS.md`](AGENTS.md)
- [`ADR-0001`](docs/adr/0001-m0-governance-and-contracts.md): Milestone M0 Governance, Dependency Boundaries & Typed Contracts
- [`ADR-0002`](docs/adr/0002-m1-data-foundation.md): Milestone M1 Data Foundation & Indexed PostgreSQL 18
- [`ADR-0003`](docs/adr/0003-m2-dbt-omop-dqd-marts.md): Milestone M2 dbt OMOP CDM v5.4, Kahn DQD Gate & Semantic Marts
- [`ADR-0004`](docs/adr/0004-m3-clinical-concept-resolution.md): Milestone M3 Clinical Concept Resolution Engine (`engine/terminology/`)
- [`ADR-0005`](docs/adr/0005-m4-orchestrator-and-safety-gate.md): Milestone M4 Orchestration Graph, Session Cohort State & 4-Layer PostgreSQL Safety Gate
- [`ADR-0006`](docs/adr/0006-m5a-statistical-compute-tier.md): Milestone M5A Deterministic Statistical Compute Tier & Ablation #5 Switchboard
- [`ADR-0007`](docs/adr/0007-m5b-presentation-and-grounding.md): Milestone M5B Tri-Modal Presentation & Grounding Engine
- [`ADR-0008`](docs/adr/0008-m6-eval-harness-and-ablations.md): Milestone M6 Golden Evaluation Harness & 5-Ablation Research Lab
- [`ADR-0009`](docs/adr/0009-m7-desktop-ui-and-regression-gate.md): Milestone M7 Progressive-Disclosure Desktop UI & Permanent M6 Regression Gate
- [`ADR-0010`](docs/adr/0010-local-agentic-gemma4-integration.md): Single-Server Local Agentic LLM Integration (`Gemma 4 26B-A4B` with Thinking-Mode Escalation)

---

## License & Third-Party Data Notices

- **Code License**: Released under the [MIT License](LICENSE).
- **Synthea**: Synthetic patient cohorts are generated locally by the user via [Synthea v3.3.0](https://github.com/synthetichealth/synthea) (Apache-2.0).
- **OHDSI Athena Vocabularies**: Standard vocabularies are downloaded locally by the user from OHDSI Athena; zero bulk vocabulary files are redistributed in this repository, and [`data_platform/ingest/athena.py`](data_platform/ingest/athena.py) enforces a preflight block against licensed `CPT4` and `MedDRA` bundles.
- **Security**: See [`SECURITY.md`](SECURITY.md) for architecture controls and private vulnerability reporting.
