# ClinicalPrism Governance Charter (`AGENTS.md`)

This document is the binding engineering and architectural governance charter for **ClinicalPrism**. Every contributor and coding agent MUST adhere to these laws across all milestones.

---

## 1. Six Core Architectural Laws

1. **Headless-First Contract Supremacy**
   - All cross-boundary payloads, state transitions, and evaluation artifacts MUST conform to the strict, immutable Pydantic v2 contracts (`C1`–`C10`) defined in `engine/contracts/`.
   - Contracts inherit `StrictContractModel` (`extra="forbid"`, `frozen=True`, `validate_default=True`, `tuple` sequences, `StrictBool` flags, `StrEnum` enums).
   - `engine/contracts/` MUST have zero database, LLM, Plotly, pandas, scipy, or dbt dependencies.

2. **Acyclic Dependency Direction**
   - Dependencies flow strictly inward toward `engine/contracts/`.
   - Leaf engine modules (`engine/terminology/`, `engine/analytics/`, `engine/presentation/`) MUST NOT import one another; only `engine/orchestrator/` coordinates them.
   - Enforced continuously via `[tool.importlinter]` (`uv run lint-imports`) and AST hygiene tests in `tests/architecture/`.

3. **PostgreSQL 4-Schema Isolation & Read-Only Role**
   - PostgreSQL isolates four schemas: `synthea_raw`, `vocab`, `omop_cdm`, and `analytics_mart`.
   - The headless engine executes queries exclusively under `clinicalprism_ro`, restricted to `USAGE` + `SELECT` on `analytics_mart` and `vocab` ONLY (with explicit `REVOKE ALL` on `synthea_raw`, `omop_cdm`, and `public`), `default_transaction_read_only = on`, `statement_timeout = '15s'`, `lock_timeout = '5s'`, conservative `work_mem`, and `search_path = analytics_mart, vocab`.
   - A separate read-only role `clinicalprism_ablation1_ro` adds `SELECT` on `omop_cdm` strictly for **M6 Ablation #1 Arm A** (`search_path = analytics_mart, omop_cdm, vocab`; still `REVOKE ALL` on `synthea_raw` and `public`).

4. **Zero dbt Seed Bloat & Dual-Key Mart Rule**
   - Bulk Synthea CSVs and OMOP vocabularies MUST NEVER be loaded as dbt seeds (`dbt seed` is prohibited for bulk data).
   - Every `analytics_mart` table and `C3 SemanticMetadataCatalog` entry MUST obey the **Dual-Key Mart Rule**: pairing integer `*_concept_id` keys with human-readable `*_name` labels (not raw source codes) alongside explicit grain statements and anti-duplication warnings.

5. **Zero ID Invention & Zero-Data-Invention**
   - **Zero ID Invention**: Every OMOP `concept_id` emitted in `C4 ConceptSetContract` or SQL queries MUST be strictly positive (`> 0`) and grounded against `vocab.concept`. Raw SQL is forbidden inside `C4`.
   - **Zero-Data-Invention**: Every numeric claim in `C9` Block 1 (`narrative`) MUST originate from deterministic `C6`/`C7`/`C8` execution receipts (`numerical_auditor_passed` gate). Under `SMALL_CELL_BLOCKED`, p-values MUST be suppressed (`None`).

6. **Mandatory Glass-Box Telemetry**
   - Every `C9 TriModalResponseEnvelope` MUST carry Block 4 (`telemetry`) linking `trace_id`, latency/token counts, `C4` concept sets, `C5` session cohort state, `C6` SQL safety receipts, and `C2` DQ caveat references.

---

## 2. Prohibited Coupling Matrix

| Module Path | Allowed Internal Imports | Forbidden Internal Imports | Governance Notes |
| :--- | :--- | :--- | :--- |
| `engine/contracts/` | `engine.contracts` only | All other workspace modules (`engine.terminology`, `engine.orchestrator`, `engine.analytics`, `engine.presentation`, `data_platform`, `eval_lab`, `desktop_ui`) | Stdlib + `pydantic` only; verified by AST guard. |
| `engine/terminology/` | `engine.contracts` | `engine.analytics`, `engine.presentation`, `engine.orchestrator`, `data_platform`, `eval_lab`, `desktop_ui` | Strict sibling isolation. |
| `engine/analytics/` | `engine.contracts` | `engine.terminology`, `engine.presentation`, `engine.orchestrator`, `data_platform`, `eval_lab`, `desktop_ui` | Strict sibling isolation. |
| `engine/presentation/` | `engine.contracts` | `engine.terminology`, `engine.analytics`, `engine.orchestrator`, `data_platform`, `eval_lab`, `desktop_ui` | Strict sibling isolation. |
| `engine/orchestrator/` | `engine.contracts`, `engine.terminology`, `engine.analytics`, `engine.presentation` | `data_platform`, `eval_lab`, `desktop_ui` | Sole engine coordination hub. |
| `data_platform/ingest/` | `engine.contracts` | `data_platform.dbt_omop`, `engine.terminology`, `engine.orchestrator`, `engine.analytics`, `engine.presentation`, `eval_lab`, `desktop_ui` | ADR-0001 carve-out: pure contracts only for C1/C2/C3 validation (zero AI runtimes). |
| `data_platform/dbt_omop/` | `engine.contracts` | `data_platform.ingest`, `engine.terminology`, `engine.orchestrator`, `engine.analytics`, `engine.presentation`, `eval_lab`, `desktop_ui` | ADR-0001 carve-out: pure contracts only for C1/C2/C3 validation (zero AI runtimes). |
| `eval_lab/dev/` | `engine.contracts`, `engine.orchestrator`, isolated `engine/*` sub-modules | `eval_lab.holdout`, `data_platform`, `desktop_ui` | ADR-0001 carve-out: isolated `engine/*` imports permitted solely for M6 single-factor ablation arm swaps. |
| `eval_lab/holdout/` | `engine.contracts`, `engine.orchestrator`, isolated `engine/*` sub-modules | `eval_lab.dev`, `data_platform`, `desktop_ui` | Quarantined from search/indexing; isolated `engine/*` imports permitted solely for M6 ablation runner. |
| `desktop_ui/` | `engine.contracts`, `engine.orchestrator` | `engine.terminology`, `engine.analytics`, `engine.presentation`, `data_platform`, `eval_lab` | Thin presentation shell only; zero DB/engine internals. |

---

## 3. Operational & Verification Discipline

- **Plan-Before-Edit**: Design and align on scope, contracts, and verification before creating or modifying workspace files.
- **Single-Milestone Scope Lock**: Work strictly within the active milestone's declared scope. Out-of-scope components (e.g., DB execution, Synthea downloads, LLM calls, UI code during M0) MUST NOT be stubbed prematurely or executed.
- **Verification Receipts Over Verbal Claims**: Every milestone exit gate requires executing exact verification commands via `uv run` and capturing verbatim outputs in `docs/milestone_receipts/<MILESTONE>_receipt.md`.
- **ADR Discipline**: Architectural boundaries, schema isolation decisions, and coupling carve-outs MUST be recorded in `docs/adr/` (starting with `docs/adr/0001-m0-governance-and-contracts.md`).
- **Python & Secret Hygiene**: Always run Python tools via `uv run`; keep `pyproject.toml` and `uv.lock` as the single source of truth; never commit plaintext secrets, tokens, or database passwords.

---

## 4. Strict Holdout Quarantine

- `eval_lab/holdout/` is **quarantined** from agent search, workspace indexing, prompt context, and exemplar retrieval via `.ignore`, `.rgignore`, and `[tool.importlinter]` (`eval_lab.dev` <-> `eval_lab.holdout` independence + forbidden external imports).
- Agents MUST NEVER read, index, mine, or copy benchmark cases from `eval_lab/holdout/` into prompts, few-shot exemplars, terminology rules, or `eval_lab/dev/`.
- Benchmark JSON/YAML definitions under `eval_lab/holdout/` are intentionally **NOT** `.gitignore`d so that the M6 Holdout benchmark suite remains cleanly version-controlled in Git.
