# ADR-0001: Milestone M0 Governance, Dependency Boundaries & Typed Contracts

- **Status**: Accepted (Milestone M0)
- **Date**: 2026-12-01
- **Scope**: Workspace structure, import boundaries, PostgreSQL role isolation spec, and C1–C10 data contracts.

---

## 1. Context

ClinicalPrism is a headless-first clinical analytics and OMOP CDM cohort intelligence platform built over Synthea synthetic EHR data. To prevent circular imports, LLM number invention, accidental exposure of raw landing tables, and data leakage from evaluation holdout benchmarks, Milestone M0 locks the repository governance and strict typed contract skeleton before any database, dbt, LLM, or UI implementation begins.

---

## 2. Decisions

### 2.1 Python Stack & `StrictContractModel` Posture
- **Runtime & Packaging**: Single-root `uv` project targeting Python `>=3.12,<3.13` with Hatchling packaging across `engine`, `data_platform`, `eval_lab`, and `desktop_ui`.
- **Contract Base (`engine/contracts/base.py`)**: All C1–C10 contracts inherit `StrictContractModel(BaseModel)` configured with `ConfigDict(extra="forbid", frozen=True, validate_default=True, allow_inf_nan=False)`, semantic `schema_version = "1.0.0"`, `tuple[T, ...]` sequence fields, `StrEnum` enums, `StrictBool` boolean flags, `StrictInt` integer fields, and `StrictFiniteFloat` numeric fields rejecting `NaN`, `±inf`, `bool`, and string coercion.
- **Zero Heavy Runtime Dependencies in Contracts**: `engine/contracts/` permits only Python stdlib, `pydantic`, and internal `engine.contracts.*` imports (verified via AST test in `tests/architecture/test_import_boundaries.py`).

### 2.2 Acyclic Dependency Direction & Intentional Carve-Outs
Enforced by `[tool.importlinter]` in `pyproject.toml`:
1. `engine/contracts/` has zero dependencies on any other workspace package.
2. Leaf engine packages (`engine/terminology/`, `engine/analytics/`, `engine/presentation/`) are mutually independent and depend only on `engine/contracts/`.
3. `engine/orchestrator/` is the sole internal hub coordinating `terminology`, `analytics`, and `presentation`, and never imports `data_platform`, `eval_lab`, or `desktop_ui`.
4. **Carve-Out 1 (`data_platform/` → `engine/contracts/`)**: `data_platform/ingest/` and `data_platform/dbt_omop/` are mutually independent and are permitted to import **pure `engine/contracts/` only** (zero AI runtimes or other `engine/*` modules) solely to validate and emit `C1 EnvironmentManifest`, `C2 DQAuditSummary`, and `C3 SemanticMetadataCatalog` payloads.
5. **Carve-Out 2 (`eval_lab/` → isolated `engine/*` sub-modules)**: `eval_lab/dev/` and `eval_lab/holdout/` are mutually quarantined (neither may import the other, and nothing outside `eval_lab/` may import either). Within `eval_lab/`, importing `engine/contracts/`, `engine/orchestrator/`, and isolated `engine/*` sub-modules (`terminology`, `analytics`, `presentation`) is permitted **solely for M6 single-factor ablation arm swaps** (`A1`–`A5`).
6. `desktop_ui/` may import only `engine/contracts/` and `engine/orchestrator/`.

### 2.3 PostgreSQL 4-Schema Isolation & Dual Read-Only Roles (`manifests/postgres_readonly_role.sql`)
- Four schemas are strictly separated: `synthea_raw`, `vocab`, `omop_cdm`, and `analytics_mart`.
- **Primary role `clinicalprism_ro`**: Granted `USAGE` + `SELECT` (plus default table privileges) strictly on `analytics_mart` and `vocab` **only** (`REVOKE ALL` on `synthea_raw`, `omop_cdm`, and `public`), with `default_transaction_read_only = on`, `statement_timeout = '15s'`, `lock_timeout = '5s'`, `work_mem = '32MB'`, and `search_path = analytics_mart, vocab`.
- **Ablation role `clinicalprism_ablation1_ro`**: Defined in the same specification strictly for **M6 Ablation #1 Arm A**, adding `USAGE` + `SELECT` on `omop_cdm` (`search_path = analytics_mart, omop_cdm, vocab`; identical read-only timeouts and `work_mem` cap; still `REVOKE ALL` on `synthea_raw` and `public`).

### 2.4 Holdout Quarantine vs. Version Control
- `.ignore` and `.rgignore` govern ripgrep-compatible search and workspace indexing tools to exclude `eval_lab/holdout/` from discovery and exemplar retrieval, while `[tool.importlinter]` (`eval_lab.dev` <-> `eval_lab.holdout` independence and external import bans), `AGENTS.md`, and `eval_lab/holdout/QUARANTINE.md` enforce code-level import boundaries and agent governance quarantine.
- Benchmark JSON/YAML definitions under `eval_lab/holdout/` are intentionally **not** `.gitignore`d so that the M6 Holdout benchmark definitions remain version-controlled in Git, while bulk raw data under `data_platform/raw_data/`, `.env`, and `.venv/` are `.gitignore`d.

---

## 3. Consequences

- Downstream milestones (`M1`–`M6`) can develop `data_platform`, `engine/*`, `eval_lab`, and `desktop_ui` in parallel against verified, immutable C1–C10 interfaces without introducing circular dependencies or runtime coupling into `engine/contracts/`.
- Any future architectural import violation or accidental heavy dependency inside `engine/contracts/` immediately fails `uv run lint-imports` and `uv run pytest -v tests/architecture`.
