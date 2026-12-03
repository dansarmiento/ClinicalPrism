# ADR-0007: Milestone M5B Tri-Modal Presentation & Grounding Engine

- **Status**: Accepted (Milestone M5B — Phase 1 + Phase 2 Verified)
- **Date**: 2026-12-02
- **Scope**: Headless **Tri-Modal Presentation & Grounding Engine** (`engine/presentation/`) and Stage 6 `C9 TriModalResponseEnvelope` orchestrator integration (`engine/orchestrator/types.py`, `engine/orchestrator/graph.py`), delivering pure-Python `C8 DataFrameProfile` profiling, deterministic Data-Shape-to-Chart routing across all 4 `VisualRenderMode`s and all 5 Tier 2 `C7` statistical archetypes, declarative Plotly JSON generation with Clinical Visual Hygiene & programmatic Data-to-Chart Array Fidelity validation, a 3-beat grounded clinical narrator (`PresentationLLMClient` Protocol + deterministic-first builder), and a sign-strict post-synthesis Numerical Consistency Auditor.

---

## 1. Context

Milestone M4 established the 6-stage Control Plane (`engine/orchestrator/`) and Milestone M5A added the deterministic statistical compute tier (`engine/analytics/`) emitting frozen `C7 StatisticalComputeResult` contracts (`docs/adr/0006-m5a-statistical-compute-tier.md`). Milestone M5B implements **Phase 5 (`DOC-05` & `DOC-07`)** — turning raw tabular results, `C7` statistical arrays, `C4` concept sets, `C5` cohort state, `C6` SQL safety receipts, and `C2` data quality caveats into verified `C9 TriModalResponseEnvelope` payloads without modifying any frozen contracts (`engine/contracts/`), `pyproject.toml`, or `uv.lock`.

---

## 2. Architectural Decisions

### 2.1 Zero-Dependency Pure-Python Declarative Plotly Builder
- **Zero New Packages**: `engine/presentation/` imports ONLY Python stdlib, `pydantic`, `engine.contracts`, and `engine.presentation.*`. Zero `plotly`, `pandas`, `numpy`, `scipy`, database drivers (`psycopg`, `sqlalchemy`), LLM SDKs, or dynamic code execution (`eval`, `exec`, `compile`, `__import__`, excluding `re.compile`) are permitted — enforced continuously by `tests/presentation/test_presentation_hygiene_ast.py` and `import-linter`.
- **Declarative JSON Emission (`engine/presentation/plotly_builder.py`)**: Emits library-agnostic `ChartSpec` plus validated Plotly.js v2+ JSON (`{"data": [...], "layout": {...}, "config": {"responsive": true, "displaylogo": false}}`) bound 100% deterministically from Block 2 rows, Top-N `"Other"` sums, or `C7.plotting_arrays`. Arbitrary Python Plotly codegen is strictly excluded from `engine/presentation/` (reserved strictly for `eval_lab/` Ablation #4 Arm A in M6).

### 2.2 Pure-Python DataFrame Profiler (`engine/presentation/profiler.py`)
- Classifies all 7 `ColumnSemanticRole` values (`temporal`, `ordinal_band`, `nominal_categorical`, `continuous_numeric`, `count_or_rate`, `ci_or_bound`, `pathway_flow`) while distinguishing key/identifier columns (`*_concept_id`, `person_id`, `unit_concept_id`) from plottable measures.
- Normalizes PostgreSQL scalars (`Decimal` -> finite `int`/`float`, `date`/`datetime` -> ISO `str`, `NaN`/`±inf` -> `None`) via `sanitize_scalar()` so `C8` and `C9` (`allow_inf_nan=False`) never crash on live database values.
- Detects missing `YYYY-MM` calendar months (`time_series_gap_flag` + `missing_calendar_months`) and enforces strict measurement unit homogeneity via explicit precedence: (1) if the returned SQL table includes `unit_concept_id`, judge homogeneity strictly from the returned numeric measurement rows (honoring SQL `WHERE unit_concept_id = <id>` locks even if `C4.unit_homogeneity_flag` was `False`); (2) if `unit_concept_id` is absent and no continuous measurement columns exist (e.g., pure demographic counts), skip mixed-unit suppression; (3) otherwise check `C5.active_unit_concept_id` before falling back to `C4.unit_homogeneity_flag`.
- Wraps frozen `C8 DataFrameProfile` inside an internal immutable `ProfileAnalysis` carrying extended metadata (resolved unit labels, missing months, small-cell row indices, column sums, top/bottom category summaries) with zero modifications to `engine/contracts/`.

### 2.3 Deterministic Data-Shape-to-Chart Routing & Tier 2 Mapping (`engine/presentation/chart_router.py`)
- **All 4 `VisualRenderMode`s**:
  - `EMPTY_STATE`: short-circuit states (`AMBIGUOUS_CLARIFICATION`, `ZERO_COHORT`, `ABSTAIN_OUT_OF_SCOPE`), `EXECUTION_FAILED`, `EXPLAIN_PRIOR` without new rows, or `0`-row tabular results.
  - `KPI_CARD`: single-row scalar results (`1 <= measure_cols <= 2` or `< wide_metric_threshold`).
  - `TABLE_ONLY`: mixed measurement units (`unit_homogeneous=False`, preventing `silent_unit_mixing`), wide multi-metric tables (`>= 4` non-temporal numeric columns), high-cardinality (`> 12`) non-additive metrics, `> 5` grouped temporal series, or Clinical Visual Hygiene Gate fail-closed degradation.
  - `PLOTLY_CHART`: Tier 1 BI visuals (`BAR`, `LINE`, `HEATMAP`) and all 5 Tier 2 statistical archetypes.
- **Exact `DOC-05` Tier 1 & Remediation Rules**:
  - Categorical bars route to horizontal (`orientation="h"`) whenever `max_label_length > 18` OR `distinct_count > 6`; `ordinal_band` axes (`0-17`..`75+`) always preserve natural ascending order on vertical bars; nominal bars sort descending by metric value.
  - When continuous clinical summaries (`mean_value`, `median_value`) coexist with support `patient_count`, `_select_primary_measure` and Block 1 narrative alignment prioritize the continuous measurement metric (`median` when queried, otherwise `mean_value`) with explicit clinical units (`mmHg`, etc.).
  - When a 2-categorical breakdown has a constant secondary dimension (`distinct_count == 1`, e.g. `gender_name="Female"` after cohort restriction), it collapses cleanly to a 1D `BAR` over the varying dimension rather than falling through to `TABLE_ONLY`.
  - High-cardinality (`> 12`) additive counts route to Top-10 + `"Other (K categories)"` horizontal bars; non-additive metrics degrade to `TABLE_ONLY`.
  - `2 categoricals + 1 measure` (both varying) routes to grouped `BAR` (2–4 sub-groups) or `HEATMAP` (`>= 5x5` matrix with `Viridis`/`Cividis` colorscale).
  - Temporal `LINE` supports both long-format grouped series (`2..5`) and wide-format paired numeric series (`1..4`, `hovermode="x unified"`), inserting explicit `None` breaks with `connectgaps: False` whenever missing `YYYY-MM` months are detected (including directly from `C7.plotting_arrays` `"observed_rate"` even when `analysis is None`).
- **All 5 Tier 2 `C7.plotting_arrays` Archetypes**:
  - **Family 1 (Group Comparison)** -> `ChartType.BOX` (native Plotly precomputed `q1`/`median`/`q3`/`lowerfence`/`upperfence`/`mean` from `"group_median_iqr"`, `"group_whiskers"`, `"group_mean_ci"` with zero raw patient vectors + overlaid `"Mean (95% CI)"` scatter markers).
  - **Family 2 (Categorical Association)** -> `ChartType.FOREST` (`"risk_metrics"` OR/RR + 95% CI with `x = 1.0` null-effect line and log x-axis when all bounds `> 0`) for `2x2`, or `ChartType.BAR` (`"group_proportion_ci"` + Wilson 95% CI) for `R x C` / `SMALL_CELL_BLOCKED`.
  - **Family 3 (Survival)** -> `ChartType.KAPLAN_MEIER` (stepped `"hv"` curves from `"km_survival:<arm>"` + Greenwood 95% CI ribbons + `y = 0.5` line + `"km_median_survival"` annotations + at-risk hover).
  - **Family 4 (Time-Series Trend & Anomaly)** -> `ChartType.LINE` (`"observed_rate"`, `"rolling_mad_baseline"` + MAD envelope, `"sens_trend_line"`, and vermilion anomaly diamond markers with `"robust_z_score"`).
  - **Family 5 (Treatment Pathways)** -> `ChartType.SANKEY` (`"sankey_nodes"` + `"sankey_links_*"`, degrading to `TABLE_ONLY`/`EMPTY_STATE` when all links are pruned below `min_support = 10`).

### 2.4 Clinical Visual Hygiene Gate & Data-to-Chart Array Fidelity (`engine/presentation/hygiene_validator.py`)
Enforces 9 deterministic gates before emitting any `PLOTLY_CHART`, failing closed to `TABLE_ONLY` on any violation:
1. Schema structure (`data`, `layout.title.text`, `config.responsive=True`).
2. Strict JSON finiteness (`json.dumps(..., allow_nan=False)`).
3. Array length parity (including Sankey node index bounds `[0, N-1]`).
4. **Programmatic Data-to-Chart Array Fidelity**: verifies every plotted numeric coordinate (`x` including numeric Kaplan-Meier coordinates, `y`, `z`, precomputed `box` fields with raw `box.y` arrays strictly forbidden, Sankey `link.value`, and reconstructed `error_y`/`error_x` upper/lower bounds) against the authorized source pool.
5. Zero-baseline (`rangemode="tozero"`) on `BAR` numeric axes.
6. Explicit measurement/count/rate unit labels on numeric axes/colorbars.
7. Strict Okabe-Ito discrete / Viridis-Cividis continuous color palettes.
8. Display tick truncation (`<= 32` chars with `"…"`) + untruncated `customdata` hover tooltips.
9. Small-cell (`n < 10`) muted opacity (`<= 0.5`), bar hatch (`"/"`), hover warning, `connectgaps: False` + `None` gap breaks verified specifically on primary data `LINE` traces (not warm-up `None`s in MAD/Sen overlays), and suppression of numeric/verbal p-values in `layout.annotations` under `SMALL_CELL_BLOCKED`.

### 2.5 3-Beat Grounded Narrator & Post-Synthesis Numerical Auditor (`narrator.py`, `numerical_auditor.py`, `llm.py`)
- **Deterministic-First 3-Beat Structure**: `Direct Answer` -> `Key Findings & Caveats` -> `Suggested Follow-Ups`, paired with `@runtime_checkable PresentationLLMClient` (`DETERMINISTIC_ONLY` default; `LLM_WITH_AUDIT_FALLBACK` executes at most **1 bounded repair pass** passing exact `ungrounded_tokens` + `violations`, then fails closed to the deterministic 3-beat builder + `FALLBACK_AUDIT_CAVEAT`).
- **Tightened Sign-Strict & Range-Safe Auditor**:
  - Normalizes Unicode minus (`\u2212` -> `-`), parses Markdown-wrapped signs (`**-0.0687**`) and unit-attached numbers (`90d`, `421pts`, `140mmHg`) cleanly, and verifies numeric/verbal p-value expressions (`p = ...`, `p < ...`, `p-value of ...`).
  - Enforces strictly alphabetic `verbatim_masked_spans` (requiring `any(ch.isalpha() ...)` so pure-numeric/operator UCUM strings like `"100"` or `"10*3"` never enter masked spans; grounded ordinal age bands live separately in `allowed_ordinal_labels`), and gates `\b(?:1st|2nd|3rd)-line\b` to drug/pathway context and `(?:mL/min/)?1.73\s*(?:m2|m²|sq\s*m)` strictly to grounded `unit_concept_id == 9117` / `"1.73"` concept-or-cell context.
  - Builds `AllowedNumericLedger` from full query rows (+ Top-10 `"Other"` sum), `C8` (`share_pct` omitted on single-row tables and excluded from `exact_ints`; `enforced_row_limit` excluded unless `truncated=True`), `C7`, `C4`, `C5`, and `C6`.
  - Enforces exact integer equality, sign-strict decimal-place half-ULP float/`%` matching, ISO date & year-range (`2020-2026`) verification against `C5.date_bounds` and temporal columns, and right-boundary-safe structural masking (`(?![A-Za-z0-9_]|,\d|\.\d)` so `"per 1,000"` never masks `"per 1,000,000"`).
  - Hard `SMALL_CELL_BLOCKED` veto: fails immediately on symbolic or verbal p-value expressions (`"p-value of 0.04"`) and clause-scoped affirmative significance claims (truncating negation lookback at punctuation/concessive clauses and allowing only direct negators).
  - Even deterministic output is self-audited so `C9.narrative.numerical_auditor_passed` is always earned, never hardcoded.

### 2.6 Stage 6 Orchestrator Wiring & `C2` Caveat Synchronization (`engine/orchestrator/`)
- Added `response_envelope: TriModalResponseEnvelope | None = None` to `OrchestratorTurnResult` (`types.py`) and optional `presentation_llm_client` / `presentation_config` kwargs to `ClinicalPrismOrchestrator.__init__` (`graph.py`).
- Executes `assemble_trimodal_response(...)` strictly inside `"stage6_handoff"` on all 3 exit paths (`EXPLAIN_PRIOR`, Phase 3 refusal short-circuits, and Stage 5/5B execution), preserving exact 6-stage `stage_waterfall` names and `0` extra deterministic tokens.
- Matches domain-scoped `C2` `WARN` `DQCaveat` records via both active `C4` domains and queried clinical mart/CDM tables (`_TABLE_TO_DOMAIN`), leaving pure `mart_patient_summary` Person demographic queries clean (`ResponseStatus.SUCCESS`) while auto-attaching `C2` caveats on clinical queries (`ResponseStatus.SUCCESS_WITH_CAVEATS`).
- Synchronizes `OrchestratorTurnResult.status`, `dq_caveat_refs`, `total_latency_ms` (across all 3 exit paths via `model_copy`), and LLM token counts with `response_envelope`, caps `preview_rows` deterministically (`max_preview_rows = 100`), and guards `EXPLAIN_PRIOR` against empty `sql_receipts` (`EXECUTION_FAILED` + `EMPTY_STATE` rather than a `C9` `ValidationError`).

---

## 3. Consequences

- `engine/presentation/` and `engine/orchestrator/` now deliver end-to-end headless `C9 TriModalResponseEnvelope` generation ready for M6 Ablation #4 evaluation (`eval_lab/`) and M7 desktop rendering (`desktop_ui/`).
- All `10/10` `import-linter` architectural contracts remain kept with zero regressions across M0–M5A offline and live PostgreSQL 18 integration suites.
