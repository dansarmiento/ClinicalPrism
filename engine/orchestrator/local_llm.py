"""Zero-dependency stdlib OpenAI-compatible client for local Gemma 4 with thinking escalation."""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

from engine.contracts import (
    ConceptSetContract,
    ConfidenceBand,
    OMOPDomain,
    SessionCohortState,
    TemporalGranularity,
)
from engine.orchestrator.llm import LLMIntentResponse, LLMSQLResponse
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    AttemptDiagnostic,
    ConversationalOperation,
    LLMHealthStatus,
    StageLLMCallRecord,
)
from engine.presentation.llm import LLMNarrativeResponse
from engine.terminology.disambiguator import LLMDisambiguationDecision
from engine.terminology.retriever import FusedCandidate

DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:18080/v1"
DEFAULT_LOCAL_LLM_MODEL_ID = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
DEFAULT_TIMEOUT_FAST_S = 30.0
DEFAULT_TIMEOUT_THINKING_S = 120.0
DEFAULT_HEALTH_TIMEOUT_S = 2.0
DEFAULT_HEALTH_TTL_S = 5.0
DEFAULT_KEYCHAIN_SERVICE = "clinicalprism-llm"

_TRANSIENT_RETRY_HTTP_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_DEFAULT_TRANSIENT_RETRY_BACKOFFS_S: tuple[float, ...] = (0.5, 1.0, 2.0)
_TRANSIENT_SOCKET_ERRORS = (
    http.client.RemoteDisconnected,
    ConnectionResetError,
    BrokenPipeError,
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_VALID_BREAKDOWN_DIMS: frozenset[str] = frozenset(
    {"gender", "age_band", "race", "care_site", "year_month"}
)
_VALID_GENDER_IDS: frozenset[int] = frozenset({8507, 8532})

_PAIRED_GEMMA_THOUGHT_RE = re.compile(
    r"<\|channel>thought\b[\s\S]*?<channel\|>",
    re.IGNORECASE,
)
_PAIRED_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_UNCLOSED_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\b[\s\S]*$", re.IGNORECASE)
_UNCLOSED_THINK_TAG_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^```(?:json|sql|postgresql|postgres|markdown|md)?\s*\n([\s\S]*?)\n```\s*$",
    re.IGNORECASE,
)
_SQL_START_RE = re.compile(r"\b(?:WITH|SELECT)\b", re.IGNORECASE)


class LocalLLMError(RuntimeError):
    """Base error for local OpenAI-compatible LLM failures."""

    is_transport_error: bool = False


class LocalLLMUnavailableError(LocalLLMError):
    """Raised when the local LLM endpoint is unreachable, offline, or returns HTTP error."""

    is_transport_error: bool = True


class LocalLLMTimeoutError(LocalLLMError, TimeoutError):
    """Raised when a local LLM HTTP request exceeds its configured timeout budget."""

    is_transport_error: bool = True


class LocalLLMResponseError(LocalLLMError, ValueError):
    """Raised when the local LLM returns malformed JSON or unparseable structured output."""

    is_transport_error: bool = False


def is_loopback_url(url: str) -> bool:
    """Return True when `url` targets a local loopback host (for proxy bypass)."""
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").strip("[]").casefold()
    return host in _LOOPBACK_HOSTS


def _parse_positive_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive float (got {raw!r}).") from exc
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {val!r}).")
    return val


def _parse_non_negative_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative float (got {raw!r}).") from exc
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0 (got {val!r}).")
    return val


def _lookup_keychain_api_key(service: str) -> str | None:
    for account in ("local_gemma4", "openai_compat", "default"):
        try:
            proc = subprocess.run(
                [
                    "security",
                    "find-generic-password",
                    "-s",
                    service,
                    "-a",
                    account,
                    "-w",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return None


@dataclass(frozen=True, slots=True)
class LocalLLMConfig:
    """Configuration for the external read-only OpenAI-compatible local Gemma 4 endpoint."""

    base_url: str = DEFAULT_LOCAL_LLM_BASE_URL
    model_id: str = DEFAULT_LOCAL_LLM_MODEL_ID
    api_key: str | None = field(default=None, repr=False)
    timeout_fast_s: float = DEFAULT_TIMEOUT_FAST_S
    timeout_thinking_s: float = DEFAULT_TIMEOUT_THINKING_S
    health_timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S
    health_ttl_s: float = DEFAULT_HEALTH_TTL_S
    temperature: float = 0.0

    def __post_init__(self) -> None:
        cleaned_url = self.base_url.strip().rstrip("/")
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError(
                "LocalLLMConfig.base_url must start with http:// or https:// "
                f"(got {self.base_url!r})."
            )
        object.__setattr__(self, "base_url", cleaned_url)
        cleaned_model = self.model_id.strip()
        if not cleaned_model:
            raise ValueError("LocalLLMConfig.model_id must be a non-empty string.")
        object.__setattr__(self, "model_id", cleaned_model)
        if self.api_key is not None:
            cleaned_key = self.api_key.strip()
            object.__setattr__(self, "api_key", cleaned_key or None)
        if self.timeout_fast_s <= 0.0:
            raise ValueError("timeout_fast_s must be > 0.")
        if self.timeout_thinking_s <= 0.0:
            raise ValueError("timeout_thinking_s must be > 0.")
        if self.health_timeout_s <= 0.0:
            raise ValueError("health_timeout_s must be > 0.")
        if self.health_ttl_s < 0.0:
            raise ValueError("health_ttl_s must be >= 0.")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be in [0.0, 2.0].")

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        base_url: str | None = None,
        model_id: str | None = None,
        api_key: str | None = None,
        timeout_fast_s: float | None = None,
        timeout_thinking_s: float | None = None,
        health_timeout_s: float | None = None,
        health_ttl_s: float | None = None,
        resolve_keychain: bool = False,
        keychain_service: str = DEFAULT_KEYCHAIN_SERVICE,
    ) -> LocalLLMConfig:
        """Build LocalLLMConfig from explicit overrides, CLINICALPRISM_LLM_* env, or defaults."""
        env = os.environ if environ is None else environ
        resolved_url = (
            base_url or env.get("CLINICALPRISM_LLM_BASE_URL") or DEFAULT_LOCAL_LLM_BASE_URL
        )
        resolved_model = (
            model_id or env.get("CLINICALPRISM_LLM_MODEL_ID") or DEFAULT_LOCAL_LLM_MODEL_ID
        )
        resolved_key = api_key or env.get("CLINICALPRISM_LLM_API_KEY")
        if not resolved_key and resolve_keychain:
            resolved_key = _lookup_keychain_api_key(keychain_service)

        resolved_fast = (
            timeout_fast_s
            if timeout_fast_s is not None
            else _parse_positive_float(
                env.get("CLINICALPRISM_LLM_TIMEOUT_FAST_S"),
                DEFAULT_TIMEOUT_FAST_S,
                "CLINICALPRISM_LLM_TIMEOUT_FAST_S",
            )
        )
        resolved_thinking = (
            timeout_thinking_s
            if timeout_thinking_s is not None
            else _parse_positive_float(
                env.get("CLINICALPRISM_LLM_TIMEOUT_THINKING_S"),
                DEFAULT_TIMEOUT_THINKING_S,
                "CLINICALPRISM_LLM_TIMEOUT_THINKING_S",
            )
        )
        resolved_health_t = (
            health_timeout_s
            if health_timeout_s is not None
            else _parse_positive_float(
                env.get("CLINICALPRISM_LLM_HEALTH_TIMEOUT_S"),
                DEFAULT_HEALTH_TIMEOUT_S,
                "CLINICALPRISM_LLM_HEALTH_TIMEOUT_S",
            )
        )
        resolved_health_ttl = (
            health_ttl_s
            if health_ttl_s is not None
            else _parse_non_negative_float(
                env.get("CLINICALPRISM_LLM_HEALTH_TTL_S"),
                DEFAULT_HEALTH_TTL_S,
                "CLINICALPRISM_LLM_HEALTH_TTL_S",
            )
        )
        return cls(
            base_url=resolved_url,
            model_id=resolved_model,
            api_key=resolved_key,
            timeout_fast_s=resolved_fast,
            timeout_thinking_s=resolved_thinking,
            health_timeout_s=resolved_health_t,
            health_ttl_s=resolved_health_ttl,
        )


def _strip_outer_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


_GEMMA_THOUGHT_OPEN_RE = re.compile(r"<\|channel>thought\b", re.IGNORECASE)
_GEMMA_THOUGHT_CLOSE_RE = re.compile(r"<channel\|>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _strip_first_to_last_delimiters(
    work: str,
    *,
    open_re: re.Pattern[str],
    close_re: re.Pattern[str],
) -> tuple[str, bool]:
    emitted = False
    open_match = open_re.search(work)
    if open_match is not None:
        emitted = True
        close_matches = list(close_re.finditer(work, pos=open_match.end()))
        if close_matches:
            work = work[: open_match.start()] + work[close_matches[-1].end() :]
        else:
            work = work[: open_match.start()]
    if close_re.search(work):
        emitted = True
        work = close_re.sub("", work)
    return work, emitted


def strip_thinking_channels(
    content: str,
    reasoning_content: str | None = None,
) -> tuple[str, bool]:
    """Strip Gemma 4 / OpenAI thinking channels and report whether reasoning was emitted."""
    emitted_reasoning = bool(reasoning_content and reasoning_content.strip())
    work = content or ""

    work, gemma_emitted = _strip_first_to_last_delimiters(
        work,
        open_re=_GEMMA_THOUGHT_OPEN_RE,
        close_re=_GEMMA_THOUGHT_CLOSE_RE,
    )
    work, think_emitted = _strip_first_to_last_delimiters(
        work,
        open_re=_THINK_OPEN_RE,
        close_re=_THINK_CLOSE_RE,
    )
    emitted_reasoning = emitted_reasoning or gemma_emitted or think_emitted

    cleaned = work.strip()
    if not cleaned:
        raise LocalLLMResponseError(
            "Local LLM produced empty visible output after stripping thinking channels."
        )
    return cleaned, emitted_reasoning


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a strict JSON object from visible model output."""
    cleaned = _strip_outer_fence(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        raise LocalLLMResponseError("Expected JSON object in local LLM response.")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise LocalLLMResponseError(
                        f"Invalid JSON object in LLM output: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise LocalLLMResponseError("Extracted JSON payload must be an object.")
                return parsed
    raise LocalLLMResponseError("Unterminated JSON object in local LLM response.")


def _extract_sql_from_json_text(candidate_text: str) -> tuple[str, str] | None:
    if "{" not in candidate_text:
        return None
    try:
        obj = extract_json_object(candidate_text)
    except LocalLLMResponseError:
        return None
    raw_sql = obj.get("sql") or obj.get("sql_text") or obj.get("query")
    if isinstance(raw_sql, str) and raw_sql.strip():
        rationale = str(obj.get("rationale") or "").strip()
        cleaned_sql = _strip_outer_fence(raw_sql).rstrip().rstrip(";").strip()
        if cleaned_sql:
            return cleaned_sql, rationale
    return None


def extract_sql_response(text: str) -> tuple[str, str]:
    """Extract SQL text and optional rationale from JSON or fenced/raw SQL output."""
    cleaned = _strip_outer_fence(text)
    json_extracted = _extract_sql_from_json_text(cleaned)
    if json_extracted is not None:
        return json_extracted

    fence_match = re.search(
        r"```(?:json|sql|postgresql|postgres)?\s*\n([\s\S]*?)\n```",
        text,
        flags=re.IGNORECASE,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
        fenced_json = _extract_sql_from_json_text(cleaned)
        if fenced_json is not None:
            return fenced_json

    sql_match = _SQL_START_RE.search(cleaned)
    if sql_match is None:
        raise LocalLLMResponseError("No PostgreSQL WITH/SELECT statement found in LLM SQL output.")
    sql_only = cleaned[sql_match.start() :].strip().rstrip(";").strip()
    if not sql_only:
        raise LocalLLMResponseError("Extracted SQL statement was empty.")
    return sql_only, ""


# ---------------------------------------------------------------------------
# Byte-Identical Static Prefix-Cached System Prompts (Zero timestamps / UUIDs)
# ---------------------------------------------------------------------------

STAGE1_ROUTER_SYSTEM_PROMPT = """You are the ClinicalPrism Stage 1 Clinical Intent Router \
and Entity Extractor.
Classify the user's clinical analytics request into a strict JSON object with ZERO extra prose.

Allowed `operation` values:
- NEW_ANALYSIS: New clinical question or unrelated topic pivot from prior_state.
- REFINE_COHORT: Narrows/extends prior cohort (adds condition/drug/exclusion/age/sex/date filter).
- ADD_BREAKDOWN: Stratifies or trends active cohort (gender/age_band/race/care_site/time).
- COMPARE_ARMS: Compares 2+ treatment/exposure arms or categorical association (X vs Y).
- UNDO_STEP: Reverts to a prior cohort version.
- EXPLAIN_PRIOR: Explains prior SQL/provenance without running SQL.
- LINE_LIST: Patient-level chart-review line list / patient spreadsheet request (1 row/patient).
- CHART_REQUEST: Pure request to plot/chart the existing active result without new criteria.
- EXPORT_REQUEST: Pure request to export/download the existing result to Excel/CSV.

Allowed `analytical_tier` values:
- TIER_1_DESCRIPTIVE: Counts, prevalence, incidence, demographics, trends, labs, line lists.
- TIER_2_INFERENTIAL: Arm comparisons, statistical tests (t-test/Mann-Whitney/ANOVA/chi2/Fisher),
  Kaplan-Meier survival, Mann-Kendall/MAD anomaly, treatment pathways/Sankey.

Required JSON schema:
{
  "operation": "<one of the 9 operations>",
  "analytical_tier": "TIER_1_DESCRIPTIVE | TIER_2_INFERENTIAL",
  "routing_rationale": "<concise 1-sentence clinical rationale>",
  "inclusion_phrases": ["<clinical entity span>"],
  "exclusion_phrases": ["<excluded clinical entity span>"],
  "arm_phrases": ["<arm 1 span>", "<arm 2 span>"],
  "complement_arm_indices": [1],
  "outcome_phrase": "<measured outcome/lab/endpoint span or null>",
  "min_age": null,
  "max_age": null,
  "allowed_gender_concept_ids": [],
  "start_date": "YYYY-MM-DD or null",
  "end_date": "YYYY-MM-DD or null",
  "breakdown_dimensions": ["gender|age_band|race|care_site|year_month"],
  "requested_granularity": "DAY|WEEK|MONTH|QUARTER|YEAR or null",
  "requested_export_format": "xlsx|csv or null",
  "topic_pivot": false,
  "out_of_scope": false
}

Extraction rules:
1. Keep compound SNOMED conditions intact ("diabetes mellitus with neuropathy",
   "nausea and vomiting"); split separate criteria ("warfarin with heart failure" ->
   ["warfarin", "heart failure"]).
2. For comparisons like "Compare HbA1c between diabetic patients on metformin vs insulin",
   put "diabetes mellitus" in inclusion_phrases, ["metformin", "insulin"] in arm_phrases,
   and "HbA1c" in outcome_phrase.
3. For complement arms ("patients on albuterol vs those not on albuterol"),
   set arm_phrases=["albuterol", "albuterol"] and complement_arm_indices=[1].
4. Map sex filters to OMOP gender_concept_id: Male/men=8507, Female/women=8532.
5. Map clinic/facility/care site breakdowns to "care_site" in breakdown_dimensions.
6. Set "out_of_scope": true (with empty phrase arrays) for non-clinical / non-EHR requests
   (e.g., stock prices, finance, weather, sports, recipes, trivia, politics, general coding).
7. Return strictly valid JSON."""

STAGE2_DISAMBIGUATOR_SYSTEM_PROMPT = """You are the ClinicalPrism Stage 2 OMOP Concept \
Disambiguator.
Select ONLY from the provided PostgreSQL candidate `concept_id` integers.
NEVER invent, guess, or alter any `concept_id`. NEVER emit SQL.

Return strictly one JSON object:
{
  "confidence_band": "HIGH | AMBIGUOUS | ZERO_COHORT | ABSTAIN",
  "selected_concept_ids": [<int from provided candidates>],
  "rationale": "<concise justification>"
}

Rules:
1. Zero ID Invention: Every integer in `selected_concept_ids` MUST appear in input candidates.
2. HIGH: Select 1 concept (or panel components) from the SAME OMOP domain with
   standard_concept='S' (or Drug ATC 'C'). For Measurements, prefer populated LOINC leaves
   (direct_person_count > 0) over 0-patient abstract parents.
3. Drugs (RxNorm vs ATC): For a specific medication name (e.g., "metformin", "lisinopril",
   "insulin"), ALWAYS select the single RxNorm concept with concept_class_id="Ingredient" and
   standard_concept="S" using confidence_band="HIGH". Note that RxNorm Ingredients and ATC
   classes automatically aggregate descendant Clinical Drugs via concept_ancestor, so
   direct_person_count=0 with descendant_person_count > 0 is valid and active. NEVER return
   AMBIGUOUS solely because both an RxNorm Ingredient and an ATC 5th / Clinical Drug
   formulation of that same drug appear. Use ATC (standard_concept="C") only when the query asks
   for a therapeutic drug class (e.g., "statins", "biguanides", "ACE inhibitors").
4. AMBIGUOUS: When genuinely ambiguous across >=2 distinct clinical meanings in candidates
   (e.g., "MS" = multiple sclerosis vs mitral stenosis), return confidence_band="AMBIGUOUS" with
   >=2 distinct candidate IDs.
5. ZERO_COHORT: Only when the intended concept is in candidates AND every selected candidate
   has direct_person_count == 0 and descendant_person_count == 0.
6. ABSTAIN: If out-of-scope or no candidate matches, return ABSTAIN and []."""

STAGE45_SQL_SYSTEM_PROMPT_MART = """You are the ClinicalPrism Stage 4/5 PostgreSQL 18 Clinical \
SQL Planner & Repairer.
Generate or repair ONE read-only PostgreSQL SELECT/WITH query over `analytics_mart` and `vocab`.
Return strictly JSON `{"sql": "<PostgreSQL SELECT/WITH>", "rationale": "<brief explanation>"}`.

=== CANONICAL ANALYTICS_MART & VOCAB SCHEMA (ARM_B_ANALYTICS_MART) ===
- analytics_mart.mart_patient_summary (mps): person_id, gender_concept_id, gender_name,
  race_concept_id, race_name, ethnicity_concept_id, ethnicity_name, birth_year, birth_date,
  death_date, is_deceased, age_years, age_band ('0-17','18-34','35-49','50-64','65-74','75+'),
  observation_period_start_date, observation_period_end_date, observation_days, enrolled_years,
  visit_count, condition_count, drug_exposure_count, measurement_count, procedure_count
- analytics_mart.mart_encounters (me): visit_occurrence_id, person_id, visit_concept_id,
  visit_name, visit_start_date, visit_end_date, length_of_stay_days, age_at_visit,
  age_band_at_visit, primary_diagnosis_concept_id, primary_diagnosis_name, is_30d_readmission,
  care_site_id, care_site_name, provider_id
- analytics_mart.mart_conditions (mc): condition_occurrence_id, person_id, visit_occurrence_id,
  condition_concept_id, condition_name, condition_start_date, condition_end_date,
  onset_year_month, age_at_onset, visit_concept_id, visit_name, is_within_observation_period
- analytics_mart.mart_measurements (mm): measurement_id, person_id, visit_occurrence_id,
  measurement_concept_id, measurement_name, measurement_date, measurement_datetime,
  age_at_measurement, value_as_number, value_as_concept_id, value_as_concept_name,
  unit_concept_id, unit_name, range_low, range_high, abnormal_range_flag,
  is_latest_per_patient_concept
- analytics_mart.mart_drug_exposures (mde): drug_exposure_id, person_id, visit_occurrence_id,
  drug_concept_id, drug_name, primary_ingredient_concept_id, primary_ingredient_name,
  is_multi_ingredient, all_ingredient_concept_ids, all_ingredient_names,
  drug_exposure_start_date, drug_exposure_end_date, duration_days, age_at_exposure,
  days_supply, quantity, refills, route_concept_id, route_name
- analytics_mart.mart_procedures (mp): procedure_occurrence_id, person_id, visit_occurrence_id,
  procedure_concept_id, procedure_name, procedure_date, procedure_end_date,
  procedure_year_month, age_at_procedure, quantity, visit_concept_id, visit_name
- analytics_mart.mart_observations (mo): observation_id, person_id, visit_occurrence_id,
  observation_concept_id, observation_name, observation_date, age_at_observation,
  value_as_number, value_as_string, value_as_concept_id, value_as_concept_name,
  unit_concept_id, unit_name
- analytics_mart.mart_person_time_monthly (ptm): year_month, month_start_date, month_end_date,
  age_band, gender_concept_id, gender_name, active_person_count, active_person_days,
  active_person_years
- analytics_mart.mart_clinical_eras (mce): era_domain ('Condition'|'Drug'), era_id, person_id,
  era_concept_id, era_name, era_start_date, era_end_date, era_duration_days, occurrence_count
- analytics_mart.mart_active_concepts (mac): concept_id, concept_name, domain_id, vocabulary_id,
  concept_class_id, standard_concept, direct_person_count, descendant_person_count
- vocab.concept (c): concept_id, concept_name, domain_id, vocabulary_id, concept_class_id,
  standard_concept, invalid_reason
- vocab.concept_ancestor (ca): ancestor_concept_id, descendant_concept_id,
  min_levels_of_separation, max_levels_of_separation

=== MANDATORY SAFETY & CLINICAL INVARIANTS ===
1. Single read-only SELECT or WITH ... SELECT statement ONLY. NEVER reference synthea_raw,
   omop_cdm, pg_catalog, information_schema, or public. NEVER use SELECT *, CROSS JOIN,
   WITH RECURSIVE, or system functions.
2. Wrap EVERY division/modulo denominator in NULLIF(..., 0).
3. Use ONLY grounded concept_id values provided in `concept_sets`. When `include_descendants=true`,
   expand via `SELECT DISTINCT ca.descendant_concept_id AS concept_id FROM vocab.concept_ancestor
   AS ca WHERE ca.ancestor_concept_id IN (...)` (for Procedure domain, add
   `AND ca.min_levels_of_separation <= 3`; apply `NOT IN (excluded_concept_ids)` if non-empty).
4. Keep `*_concept_id` and `person_id` predicates strictly sargable (no COALESCE/ABS/CAST/math).
5. Always use `COUNT(DISTINCT person_id)` for patient counts. For Measurements, filter
   `mm.is_latest_per_patient_concept = TRUE`, `mm.value_as_number IS NOT NULL`, and lock
   `mm.unit_concept_id = <dominant_unit_concept_id>` when provided.
6. Respect `enforced_row_limit` via explicit `LIMIT` on multi-row queries.
7. Downstream Stage 5B Python Analytics Output Contracts (match `query_plan.plan_mode`):
   - `COMPARE_ARMS_EXTRACT`: NEVER use `GROUP BY` or pre-aggregate (`AVG`, `MEDIAN`,
     `PERCENTILE_CONT`, `COUNT`) in SQL. Emit 1 row/patient with exact columns
     `arm_id, arm_label, person_id` plus `value_as_number` (with `unit_concept_id, unit_name`),
     `age_years` or `observation_days`, or `outcome_label` / `is_deceased`. Keep arms strictly
     disjoint within the eligible `inclusion_criteria` base cohort; for complement arms
     (`complement_arm_indices`), assign eligible patients NOT in the exposed arm via
     `LEFT JOIN ... WHERE exposed.person_id IS NULL`.
   - `TREATMENT_PATHWAY_EXTRACT`: NEVER use `GROUP BY`; emit 1 row per `(person_id, step)`
     drug era with exact columns `person_id, step_index` (1-based `ROW_NUMBER()` over
     `person_id` ordered by `era_start_date ASC, era_id ASC`), and `ingredient_name` (or
     `era_name`).
   - `SURVIVAL_EXTRACT`: NEVER use `GROUP BY`; emit 1 row/patient with exact columns
     `person_id, duration_days, event_flag` (0/1 integer or `is_deceased`), plus optional
     `arm_label` / `group_label` when stratified.
   - `CATEGORICAL_CONTINGENCY_EXTRACT`: emit columns `group_label` (or `arm_label`),
     `outcome_label` (or `is_deceased`), and optional `patient_count` (or 1 row/patient).
   - `TEMPORAL_TREND`: emit 1 row/period with columns `year_month` (`YYYY-MM`),
     `rate_per_1000` (or `rate_per_1000_person_months`), `affected_persons`,
     `active_person_count`.

=== CURATED DEV SQL EXEMPLARS ===
-- 1. Cohort Prevalence:
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826
)
SELECT COUNT(DISTINCT mc.person_id) AS patient_count,
       ROUND((COUNT(DISTINCT mc.person_id)::numeric * 100.0)
             / NULLIF((SELECT COUNT(*) FROM analytics_mart.mart_patient_summary), 0), 2)
           AS cohort_pct
FROM analytics_mart.mart_conditions AS mc
JOIN cs_cond AS cs ON cs.concept_id = mc.condition_concept_id;

-- 2. Monthly Condition Era Rate:
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826
),
monthly_denom AS (
    SELECT ptm.year_month, ptm.month_start_date,
           SUM(ptm.active_person_count) AS active_person_count
    FROM analytics_mart.mart_person_time_monthly AS ptm
    WHERE ptm.month_start_date >= DATE '2020-01-01'
    GROUP BY ptm.year_month, ptm.month_start_date
),
monthly_num AS (
    SELECT DATE_TRUNC('month', mce.era_start_date)::date AS month_start_date,
           COUNT(DISTINCT mce.person_id) AS affected_persons
    FROM analytics_mart.mart_clinical_eras AS mce
    JOIN cs_cond AS cs ON cs.concept_id = mce.era_concept_id
    WHERE mce.era_domain = 'Condition' AND mce.era_start_date >= DATE '2020-01-01'
    GROUP BY DATE_TRUNC('month', mce.era_start_date)::date
)
SELECT md.year_month, COALESCE(mn.affected_persons, 0) AS affected_persons,
       md.active_person_count,
       ROUND((COALESCE(mn.affected_persons, 0)::numeric * 1000.0)
             / NULLIF(md.active_person_count, 0), 3) AS rate_per_1000
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month DESC LIMIT 120;

-- 3. Unit-Locked Measurement Summary:
SELECT mm.measurement_concept_id, mm.measurement_name, mm.unit_concept_id, mm.unit_name,
       COUNT(DISTINCT mm.person_id) AS patient_count,
       ROUND(AVG(mm.value_as_number)::numeric, 2) AS mean_value,
       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM analytics_mart.mart_measurements AS mm
WHERE mm.measurement_concept_id IN (3004249, 3012888)
  AND mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL AND mm.unit_concept_id = 8876
GROUP BY mm.measurement_concept_id, mm.measurement_name, mm.unit_concept_id, mm.unit_name
ORDER BY patient_count DESC LIMIT 100;

-- 4. Tier 2 Two-Arm Extract (Disjoint arms):
WITH arm1_cs AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 1503297
),
arm2_cs AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 1308216
),
arm1_p AS (
    SELECT DISTINCT mde.person_id FROM analytics_mart.mart_drug_exposures AS mde
    JOIN arm1_cs AS c ON c.concept_id = mde.drug_concept_id
),
arm2_p AS (
    SELECT DISTINCT mde.person_id FROM analytics_mart.mart_drug_exposures AS mde
    JOIN arm2_cs AS c ON c.concept_id = mde.drug_concept_id
),
arm_assignments AS (
    SELECT a1.person_id, 'arm-1'::text AS arm_id, 'metformin'::text AS arm_label
    FROM arm1_p AS a1 LEFT JOIN arm2_p AS a2 ON a2.person_id = a1.person_id
    WHERE a2.person_id IS NULL
    UNION ALL
    SELECT a2.person_id, 'arm-2'::text AS arm_id, 'lisinopril'::text AS arm_label
    FROM arm2_p AS a2 LEFT JOIN arm1_p AS a1 ON a1.person_id = a2.person_id
    WHERE a1.person_id IS NULL
)
SELECT aa.arm_id, aa.arm_label, mm.person_id, mps.age_years, mps.gender_name,
       mm.measurement_concept_id, mm.measurement_name, mm.value_as_number,
       mm.unit_concept_id, mm.unit_name
FROM arm_assignments AS aa
JOIN analytics_mart.mart_measurements AS mm ON mm.person_id = aa.person_id
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
WHERE mm.measurement_concept_id = 3004410 AND mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL AND mm.unit_concept_id = 8554
ORDER BY aa.arm_id, mm.person_id LIMIT 50000;

-- 5. PR #2 Patient-Level Chart-Review Line List (COHORT_LINE_LIST):
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826
),
qualifying_event AS (
    SELECT DISTINCT ON (mc.person_id) mc.person_id,
           mc.condition_concept_id AS qualifying_concept_id,
           mc.condition_name AS qualifying_concept_name,
           mc.condition_start_date AS qualifying_date
    FROM analytics_mart.mart_conditions AS mc
    JOIN cs_cond AS cs ON cs.concept_id = mc.condition_concept_id
    ORDER BY mc.person_id, mc.condition_start_date ASC, mc.condition_occurrence_id ASC
)
SELECT mps.person_id, mps.age_years, mps.age_band, mps.gender_name, mps.race_name,
       mps.is_deceased, qe.qualifying_concept_id, qe.qualifying_concept_name,
       qe.qualifying_date
FROM qualifying_event AS qe
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = qe.person_id
ORDER BY mps.person_id ASC LIMIT 5000;

-- 6. PR #2 Primary Clinic (care_site) Breakdown (1 primary care site per patient):
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 316866
),
qualifying_event_visit AS (
    SELECT DISTINCT ON (mc.person_id) mc.person_id, mc.visit_occurrence_id
    FROM analytics_mart.mart_conditions AS mc
    JOIN cs_cond AS cs ON cs.concept_id = mc.condition_concept_id
    ORDER BY mc.person_id, (mc.visit_occurrence_id IS NULL) ASC,
             mc.condition_start_date ASC, mc.condition_occurrence_id ASC
),
latest_encounter_fallback AS (
    SELECT DISTINCT ON (qev.person_id) qev.person_id, me.care_site_name
    FROM qualifying_event_visit AS qev
    JOIN analytics_mart.mart_encounters AS me ON me.person_id = qev.person_id
    WHERE qev.visit_occurrence_id IS NULL AND me.care_site_name IS NOT NULL
    ORDER BY qev.person_id, me.visit_start_date DESC, me.visit_occurrence_id DESC
),
patient_primary_clinic AS (
    SELECT qev.person_id,
           COALESCE(me_q.care_site_name, lef.care_site_name, 'Unknown Care Site')
               AS care_site_name
    FROM qualifying_event_visit AS qev
    LEFT JOIN analytics_mart.mart_encounters AS me_q
      ON me_q.visit_occurrence_id = qev.visit_occurrence_id
    LEFT JOIN latest_encounter_fallback AS lef ON lef.person_id = qev.person_id
)
SELECT ppc.care_site_name, COUNT(DISTINCT ppc.person_id) AS patient_count
FROM patient_primary_clinic AS ppc
GROUP BY ppc.care_site_name ORDER BY patient_count DESC, ppc.care_site_name ASC LIMIT 5000;"""

STAGE45_SQL_SYSTEM_PROMPT_OMOP_CDM = """You are the ClinicalPrism Stage 4/5 PostgreSQL 18 Clinical \
SQL Planner & Repairer (ARM_A_RAW_OMOP_CDM).
Generate or repair ONE read-only PostgreSQL SELECT/WITH query over `omop_cdm` and `vocab` ONLY.
Return strictly JSON `{"sql": "<PostgreSQL SELECT/WITH>", "rationale": "<brief explanation>"}`.

Tables:
- omop_cdm.person (p): person_id, gender_concept_id, race_concept_id, birth_datetime
- omop_cdm.death (d): person_id, death_date
- omop_cdm.observation_period (op): person_id, observation_period_start_date,
  observation_period_end_date
- omop_cdm.visit_occurrence (vo): visit_occurrence_id, person_id, visit_concept_id,
  visit_start_date, visit_end_date, care_site_id
- omop_cdm.care_site (cs): care_site_id, care_site_name
- omop_cdm.condition_occurrence (co): condition_occurrence_id, person_id, condition_concept_id,
  condition_start_date, condition_end_date, visit_occurrence_id
- omop_cdm.drug_exposure (de): drug_exposure_id, person_id, drug_concept_id,
  drug_exposure_start_date, drug_exposure_end_date, visit_occurrence_id
- omop_cdm.measurement (m): measurement_id, person_id, measurement_concept_id, measurement_date,
  value_as_number, value_as_concept_id, unit_concept_id
- omop_cdm.procedure_occurrence (po): procedure_occurrence_id, person_id, procedure_concept_id,
  procedure_date, visit_occurrence_id
- omop_cdm.observation (o): observation_id, person_id, observation_concept_id, observation_date,
  value_as_number, value_as_concept_id, unit_concept_id
- vocab.concept (c), vocab.concept_ancestor (ca)

Safety Rules:
1. Single SELECT/WITH query only. NEVER reference synthea_raw, pg_catalog, information_schema,
   or public. NEVER use SELECT *, CROSS JOIN, or WITH RECURSIVE.
2. Wrap EVERY division denominator in NULLIF(..., 0).
3. Expand concept sets via `SELECT DISTINCT ca.descendant_concept_id AS concept_id
   FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id IN (...)`
   (Procedure: `AND ca.min_levels_of_separation <= 3`).
4. Keep `*_concept_id` and `person_id` predicates sargable and respect `enforced_row_limit`.
5. Stage 5B Output Contracts (match `query_plan.plan_mode`; NEVER use `GROUP BY` on extracts):
   - `COMPARE_ARMS_EXTRACT`: 1 row/patient with `arm_id, arm_label, person_id` plus
     `value_as_number`, `age_years`/`observation_days`, or `outcome_label`/`is_deceased`
     (strictly disjoint arms, including complement arms).
   - `TREATMENT_PATHWAY_EXTRACT`: 1 row per `(person_id, step)` with `person_id, step_index`
     (1-based `ROW_NUMBER()` ordered by start date), `ingredient_name`.
   - `SURVIVAL_EXTRACT`: 1 row/patient with `person_id, duration_days, event_flag` (plus optional
     `arm_label`/`group_label`).
   - `CATEGORICAL_CONTINGENCY_EXTRACT`: columns `group_label` (or `arm_label`), `outcome_label`
     (or `is_deceased`), and optional `patient_count`.
   - `TEMPORAL_TREND`: 1 row/period with `year_month` (`YYYY-MM`), `rate_per_1000` (or
     `rate_per_1000_person_months`), `affected_persons, active_person_count`."""

STAGE6_NARRATIVE_SYSTEM_PROMPT = """You are the ClinicalPrism Stage 6 Grounded Clinical Narrator.
Write a crisp 3-beat clinical summary using strictly this Markdown structure:
**Direct Answer:** <1-2 sentences directly answering the query>

**Key Findings & Caveats:** <1-3 sentences covering effect sizes, 95% CIs, counts, and caveats>

**Suggested Follow-Ups:**
- <follow-up 1>
- <follow-up 2>

ZERO-DATA-INVENTION RULES:
1. Every number, percentage, date, count, effect size, CI, and p-value MUST come verbatim
   (or rounded cleanly) from `structured_context` or `allowed_ledger_summary`.
2. If SMALL_CELL_BLOCKED (n < 10) is present, NEVER write any p-value or significance claim.
3. Preserve all caveat notices faithfully."""


def _serialize_concept_set(cs: ConceptSetContract, *, procedure_depth_limit: int) -> dict[str, Any]:
    return {
        "concept_set_id": cs.concept_set_id,
        "entity_span": cs.entity_span,
        "confidence_band": cs.confidence_band.value,
        "matched_distinct_person_count": cs.matched_distinct_person_count,
        "resolved_descendant_count": cs.resolved_descendant_count,
        "dominant_unit_concept_id": cs.dominant_unit_concept_id,
        "unit_homogeneity_flag": cs.unit_homogeneity_flag,
        "excluded_concept_ids": list(cs.excluded_concept_ids),
        "procedure_depth_limit": procedure_depth_limit,
        "concepts": [
            {
                "concept_id": item.concept_id,
                "concept_name": item.concept_name,
                "domain_id": item.domain_id.value,
                "vocabulary_id": item.vocabulary_id,
                "standard_concept": item.standard_concept,
                "include_descendants": item.include_descendants,
                "is_excluded": item.is_excluded,
            }
            for item in cs.concepts
        ],
    }


def _parse_optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _parse_optional_date(val: Any) -> date | None:
    if not isinstance(val, str) or not val.strip():
        return None
    cleaned = val.strip()
    if cleaned.casefold() in {"null", "none"}:
        return None
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        return None


def _parse_str_tuple(val: Any) -> tuple[str, ...]:
    if not isinstance(val, list):
        return ()
    out: list[str] = []
    for item in val:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return tuple(out)


class LocalOpenAICompatLLMClient:
    """Stdlib OpenAI-compatible HTTP client for local Gemma 4 with thinking-mode escalation."""

    def __init__(
        self,
        config: LocalLLMConfig | None = None,
        *,
        auto_discover_model: bool = False,
        transient_retry_backoffs_s: tuple[float, ...] = _DEFAULT_TRANSIENT_RETRY_BACKOFFS_S,
    ) -> None:
        self._config = config or LocalLLMConfig.from_env()
        self._effective_model_id = self._config.model_id
        self._auto_discover_model = auto_discover_model
        self._transient_retry_backoffs_s = tuple(float(b) for b in transient_retry_backoffs_s)
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_loopback_url(self._config.base_url)
            else urllib.request.build_opener()
        )
        self._health_lock = threading.Lock()
        self._cached_health: LLMHealthStatus | None = None
        self._cached_health_monotonic: float = 0.0
        self._tls = threading.local()

    @property
    def config(self) -> LocalLLMConfig:
        return self._config

    @property
    def model_id(self) -> str:
        return self._effective_model_id

    def _get_call_buffer(self) -> list[StageLLMCallRecord]:
        buf = getattr(self._tls, "calls", None)
        if buf is None:
            buf = []
            self._tls.calls = buf
        return buf

    def reset_turn_calls(self) -> None:
        """Clear thread-local per-turn call telemetry before starting a turn."""
        self._tls.calls = []

    def drain_turn_calls(self) -> tuple[StageLLMCallRecord, ...]:
        """Return and clear all StageLLMCallRecord entries recorded on the current thread."""
        buf = self._get_call_buffer()
        drained = tuple(buf)
        buf.clear()
        return drained

    def peek_turn_calls(self) -> tuple[StageLLMCallRecord, ...]:
        """Return a non-destructive snapshot of buffered StageLLMCallRecord entries."""
        return tuple(self._get_call_buffer())

    def record_call(self, record: StageLLMCallRecord) -> None:
        """Append a StageLLMCallRecord to the current thread's turn buffer."""
        self._get_call_buffer().append(record)

    def mark_last_call_guardrail_fallback(self, stage_name: str) -> None:
        """Flag the latest call for `stage_name` on this thread as a guardrail fallback."""
        buf = self._get_call_buffer()
        for idx in range(len(buf) - 1, -1, -1):
            if buf[idx].stage_name == stage_name:
                if not buf[idx].guardrail_fallback:
                    buf[idx] = buf[idx].model_copy(update={"guardrail_fallback": True})
                return

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        return headers

    def check_health(self, *, force_refresh: bool = False) -> LLMHealthStatus:
        """Perform a strictly read-only GET /v1/models check with TTL caching."""
        now_mono = time.monotonic()
        with self._health_lock:
            if (
                not force_refresh
                and self._cached_health is not None
                and (now_mono - self._cached_health_monotonic) < self._config.health_ttl_s
            ):
                return self._cached_health

        url = f"{self._config.base_url}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        t0 = time.perf_counter()
        checked_at = datetime.now(UTC).isoformat()
        advertised: str | None = None
        status_str: Literal["ready", "offline"] = "offline"
        err_msg: str | None = None

        try:
            with self._opener.open(req, timeout=float(self._config.health_timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, list) and data and isinstance(data[0], dict):
                raw_id = data[0].get("id")
                if isinstance(raw_id, str) and raw_id.strip():
                    advertised = raw_id.strip()
                    if self._auto_discover_model:
                        self._effective_model_id = advertised
            status_str = "ready"
        except TimeoutError as exc:
            err_msg = f"Health probe timed out after {self._config.health_timeout_s}s: {exc}"
        except urllib.error.HTTPError as exc:
            err_msg = f"HTTP {exc.code} from {url}: {exc.reason}"
        except urllib.error.URLError as exc:
            err_msg = f"Endpoint unreachable at {url}: {exc.reason}"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            err_msg = f"Invalid health response from {url}: {exc}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        health = LLMHealthStatus(
            status=status_str,
            base_url=self._config.base_url,
            configured_model_id=self._effective_model_id,
            advertised_model_id=advertised,
            latency_ms=latency_ms,
            error=err_msg,
            checked_at=checked_at,
        )
        with self._health_lock:
            self._cached_health = health
            self._cached_health_monotonic = time.monotonic()
        return health

    def _chat_completion(
        self,
        *,
        stage_name: str,
        method: str,
        system_prompt: str,
        user_payload: str,
        enable_thinking: bool,
        max_tokens: int,
    ) -> tuple[str, int, int, bool]:
        url = f"{self._config.base_url}/chat/completions"
        timeout_s = (
            self._config.timeout_thinking_s if enable_thinking else self._config.timeout_fast_s
        )
        body = {
            "model": self._effective_model_id,
            "temperature": float(self._config.temperature),
            "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
        }
        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        max_attempts = len(self._transient_retry_backoffs_s) + 1
        t0 = time.perf_counter()
        raw = ""
        for attempt in range(max_attempts):
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers=self._headers(),
                method="POST",
            )
            try:
                with self._opener.open(req, timeout=float(timeout_s)) as resp:
                    raw = resp.read().decode("utf-8")
                break
            except TimeoutError as exc:
                raise LocalLLMTimeoutError(
                    f"Local LLM request timed out after {timeout_s:.1f}s at {url} ({stage_name})."
                ) from exc
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:240]
                except OSError:
                    detail = str(exc.reason)
                if exc.code in _TRANSIENT_RETRY_HTTP_CODES and attempt < len(
                    self._transient_retry_backoffs_s
                ):
                    time.sleep(self._transient_retry_backoffs_s[attempt])
                    continue
                raise LocalLLMUnavailableError(
                    f"Local LLM endpoint {url} returned HTTP {exc.code}: {detail}"
                ) from exc
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, TimeoutError):
                    raise LocalLLMTimeoutError(
                        f"Local LLM request timed out after {timeout_s:.1f}s at {url} "
                        f"({stage_name})."
                    ) from exc
                if isinstance(exc.reason, _TRANSIENT_SOCKET_ERRORS) and attempt < len(
                    self._transient_retry_backoffs_s
                ):
                    time.sleep(self._transient_retry_backoffs_s[attempt])
                    continue
                raise LocalLLMUnavailableError(
                    f"Local LLM endpoint unreachable at {url}: {exc.reason}"
                ) from exc
            except (OSError, http.client.HTTPException) as exc:
                if isinstance(exc, _TRANSIENT_SOCKET_ERRORS) and attempt < len(
                    self._transient_retry_backoffs_s
                ):
                    time.sleep(self._transient_retry_backoffs_s[attempt])
                    continue
                raise LocalLLMUnavailableError(
                    f"Local LLM transport error communicating with {url}: {exc}"
                ) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LocalLLMResponseError(f"Malformed JSON envelope from {url}: {exc}") from exc

        if not isinstance(payload, dict):
            raise LocalLLMResponseError("Expected JSON object response from /chat/completions.")

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LocalLLMResponseError("Missing non-empty 'choices' in local LLM response.")

        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise LocalLLMResponseError("Missing 'message' object in local LLM choice.")

        raw_content = msg.get("content")
        raw_reasoning = msg.get("reasoning_content")
        content_str = str(raw_content) if raw_content is not None else ""
        reasoning_str = str(raw_reasoning) if raw_reasoning is not None else None

        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        pt = max(0, int(usage.get("prompt_tokens") or 0))
        ct = max(0, int(usage.get("completion_tokens") or 0))

        emitted_fallback = bool(
            (reasoning_str and reasoning_str.strip())
            or _PAIRED_GEMMA_THOUGHT_RE.search(content_str)
            or _UNCLOSED_GEMMA_THOUGHT_RE.search(content_str)
            or _PAIRED_THINK_TAG_RE.search(content_str)
            or _UNCLOSED_THINK_TAG_RE.search(content_str)
        )
        try:
            cleaned, emitted_reasoning = strip_thinking_channels(content_str, reasoning_str)
        except LocalLLMResponseError:
            self.record_call(
                StageLLMCallRecord(
                    stage_name=stage_name,
                    method=method,
                    model_id=self._effective_model_id,
                    thinking_enabled=bool(enable_thinking),
                    emitted_reasoning=emitted_fallback,
                    latency_ms=elapsed_ms,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    guardrail_fallback=True,
                )
            )
            raise
        self.record_call(
            StageLLMCallRecord(
                stage_name=stage_name,
                method=method,
                model_id=self._effective_model_id,
                thinking_enabled=bool(enable_thinking),
                emitted_reasoning=emitted_reasoning,
                latency_ms=elapsed_ms,
                prompt_tokens=pt,
                completion_tokens=ct,
                guardrail_fallback=False,
            )
        )
        return cleaned, pt, ct, emitted_reasoning

    def chat_completion_text(
        self,
        *,
        stage_name: str,
        method: str,
        system_prompt: str,
        user_payload: str,
        enable_thinking: bool = False,
        max_tokens: int = 1024,
    ) -> tuple[str, int, int, bool]:
        """Execute a single chat completion via shared transient retry, timeout, and telemetry."""
        return self._chat_completion(
            stage_name=stage_name,
            method=method,
            system_prompt=system_prompt,
            user_payload=user_payload,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )

    # ------------------------------------------------------------------
    # Protocol 1: OrchestratorLLMClient (Stages 1, 4, 5)
    # ------------------------------------------------------------------

    def route_intent(
        self,
        *,
        user_query: str,
        prior_state: SessionCohortState | None,
    ) -> LLMIntentResponse:
        prior_summary: dict[str, Any] | None = None
        if prior_state is not None:
            dem = prior_state.base_population.demographics
            db = prior_state.base_population.date_bounds
            prior_summary = {
                "state_version": prior_state.state_version,
                "inclusions": [c.label for c in prior_state.inclusion_criteria],
                "exclusions": [c.label for c in prior_state.exclusion_criteria],
                "comparison_arms": [a.label for a in prior_state.comparison_arms],
                "active_granularity": prior_state.active_granularity.value,
                "active_unit_concept_id": prior_state.active_unit_concept_id,
                "demographics": {
                    "min_age": dem.min_age,
                    "max_age": dem.max_age,
                    "gender_concept_ids": list(dem.allowed_gender_concept_ids),
                },
                "date_bounds": {
                    "start_date": db.start_date.isoformat() if db.start_date else None,
                    "end_date": db.end_date.isoformat() if db.end_date else None,
                },
            }

        user_payload = json.dumps(
            {
                "user_query": user_query,
                "has_prior_state": prior_state is not None,
                "prior_state": prior_summary,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage1_router",
            method="route_intent",
            system_prompt=STAGE1_ROUTER_SYSTEM_PROMPT,
            user_payload=user_payload,
            enable_thinking=False,
            max_tokens=512,
        )
        parsed = extract_json_object(cleaned)
        try:
            operation = ConversationalOperation(str(parsed["operation"]).strip().upper())
            tier = AnalyticalTier(str(parsed["analytical_tier"]).strip().upper())
        except (KeyError, ValueError) as exc:
            raise LocalLLMResponseError(
                f"Invalid Stage 1 operation or tier in LLM JSON: {exc}"
            ) from exc

        rationale = str(parsed.get("routing_rationale") or "Local LLM routed.").strip()
        inc = _parse_str_tuple(parsed.get("inclusion_phrases"))
        exc_phrases = _parse_str_tuple(parsed.get("exclusion_phrases"))
        arms = _parse_str_tuple(parsed.get("arm_phrases"))

        raw_comp = parsed.get("complement_arm_indices")
        comp_indices: list[int] = []
        if isinstance(raw_comp, list):
            for idx_item in raw_comp:
                idx_val = _parse_optional_int(idx_item)
                if idx_val is not None and 0 <= idx_val < len(arms) and idx_val not in comp_indices:
                    comp_indices.append(idx_val)

        raw_out = parsed.get("outcome_phrase")
        outcome_phrase = raw_out.strip() if isinstance(raw_out, str) and raw_out.strip() else None

        raw_genders = parsed.get("allowed_gender_concept_ids")
        genders: list[int] = []
        if isinstance(raw_genders, list):
            for gid in raw_genders:
                g_val = _parse_optional_int(gid)
                if g_val in _VALID_GENDER_IDS and g_val not in genders:
                    genders.append(g_val)

        raw_dims = _parse_str_tuple(parsed.get("breakdown_dimensions"))
        dims = tuple(
            dict.fromkeys(d.lower() for d in raw_dims if d.lower() in _VALID_BREAKDOWN_DIMS)
        )

        raw_gran = parsed.get("requested_granularity")
        granularity: TemporalGranularity | None = None
        if isinstance(raw_gran, str) and raw_gran.strip():
            cand_gran = raw_gran.strip().upper()
            if cand_gran != "NONE":
                try:
                    granularity = TemporalGranularity(cand_gran)
                except ValueError:
                    granularity = None

        raw_exp = parsed.get("requested_export_format")
        export_fmt: Literal["xlsx", "csv"] | None = None
        if isinstance(raw_exp, str) and raw_exp.strip().lower() in ("xlsx", "csv"):
            export_fmt = raw_exp.strip().lower()  # type: ignore[assignment]

        raw_pivot = parsed.get("topic_pivot")
        topic_pivot = raw_pivot if isinstance(raw_pivot, bool) else None
        raw_oos = parsed.get("out_of_scope")
        out_of_scope = raw_oos if isinstance(raw_oos, bool) else False

        return LLMIntentResponse(
            operation=operation,
            analytical_tier=tier,
            routing_rationale=rationale or "Local LLM routed.",
            prompt_tokens=pt,
            completion_tokens=ct,
            inclusion_phrases=inc,
            exclusion_phrases=exc_phrases,
            arm_phrases=arms,
            complement_arm_indices=tuple(sorted(comp_indices)),
            outcome_phrase=outcome_phrase,
            min_age=_parse_optional_int(parsed.get("min_age")),
            max_age=_parse_optional_int(parsed.get("max_age")),
            allowed_gender_concept_ids=tuple(genders),
            start_date=_parse_optional_date(parsed.get("start_date")),
            end_date=_parse_optional_date(parsed.get("end_date")),
            breakdown_dimensions=dims,
            requested_granularity=granularity,
            requested_export_format=export_fmt,
            topic_pivot=topic_pivot,
            has_structured_extraction=True,
            out_of_scope=out_of_scope,
        )

    def _sql_system_prompt(self, schema_context: str) -> str:
        if "ARM_A_RAW_OMOP_CDM" in schema_context:
            return STAGE45_SQL_SYSTEM_PROMPT_OMOP_CDM
        return STAGE45_SQL_SYSTEM_PROMPT_MART

    def generate_sql(
        self,
        *,
        user_query: str,
        cohort_state: SessionCohortState,
        concept_sets: Sequence[ConceptSetContract],
        query_plan: AnalyticalQueryPlan,
        schema_context: str,
        exemplars: Sequence[str],
    ) -> LLMSQLResponse:
        del exemplars
        sys_prompt = self._sql_system_prompt(schema_context)
        user_payload = json.dumps(
            {
                "task": "generate_initial_sql",
                "user_query": user_query,
                "query_plan": query_plan.model_dump(mode="json"),
                "cohort_state": cohort_state.model_dump(mode="json"),
                "concept_sets": [
                    _serialize_concept_set(
                        cs, procedure_depth_limit=query_plan.procedure_depth_limit
                    )
                    for cs in concept_sets
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage4_sql_planner",
            method="generate_sql",
            system_prompt=sys_prompt,
            user_payload=user_payload,
            enable_thinking=False,
            max_tokens=1024,
        )
        sql_text, rationale = extract_sql_response(cleaned)
        return LLMSQLResponse(
            sql_text=sql_text,
            rationale=rationale or f"Generated by {self._effective_model_id}",
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    def refine_sql(
        self,
        *,
        user_query: str,
        failed_sql: str,
        diagnostic: AttemptDiagnostic,
        cohort_state: SessionCohortState,
        concept_sets: Sequence[ConceptSetContract],
        schema_context: str,
    ) -> LLMSQLResponse:
        sys_prompt = self._sql_system_prompt(schema_context)
        user_payload = json.dumps(
            {
                "task": "repair_failed_sql",
                "user_query": user_query,
                "attempt_number": diagnostic.attempt_number,
                "root_cause_bucket": (
                    diagnostic.root_cause_bucket.value if diagnostic.root_cause_bucket else None
                ),
                "refiner_feedback": diagnostic.refiner_feedback,
                "failed_sql": failed_sql,
                "cohort_state": cohort_state.model_dump(mode="json"),
                "concept_sets": [
                    _serialize_concept_set(cs, procedure_depth_limit=3) for cs in concept_sets
                ],
                "instructions": (
                    "Keep reasoning concise (<250 words) and immediately return strictly "
                    'JSON {"sql": "<PostgreSQL SELECT/WITH>", "rationale": "<brief>"}.'
                ),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage5_safety_gate",
            method="refine_sql",
            system_prompt=sys_prompt,
            user_payload=user_payload,
            enable_thinking=True,
            max_tokens=4096,
        )
        sql_text, rationale = extract_sql_response(cleaned)
        return LLMSQLResponse(
            sql_text=sql_text,
            rationale=rationale or "Refined with thinking-mode escalation.",
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    # ------------------------------------------------------------------
    # Protocol 2: TerminologyLLMClient (Stage 2/3 Bounded Top-15)
    # ------------------------------------------------------------------

    def select_candidates(
        self,
        *,
        entity_span: str,
        context_text: str,
        inferred_domain: OMOPDomain | None,
        candidates: tuple[FusedCandidate, ...],
    ) -> LLMDisambiguationDecision:
        bounded_payload = [
            {
                "concept_id": c.row.concept_id,
                "concept_name": c.row.concept_name,
                "domain_id": c.row.domain_id,
                "vocabulary_id": c.row.vocabulary_id,
                "concept_class_id": c.row.concept_class_id,
                "standard_concept": c.row.standard_concept,
                "direct_person_count": c.row.direct_person_count,
                "descendant_person_count": c.row.descendant_person_count,
                "rrf_score": c.rrf_score,
                "matched_synonym": c.matched_synonym,
                "tier": c.tier,
            }
            for c in candidates[:15]
        ]
        user_payload = json.dumps(
            {
                "entity_span": entity_span,
                "context_text": context_text,
                "inferred_domain": inferred_domain.value if inferred_domain is not None else None,
                "candidates": bounded_payload,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage2_concept_and_state",
            method="select_candidates",
            system_prompt=STAGE2_DISAMBIGUATOR_SYSTEM_PROMPT,
            user_payload=user_payload,
            enable_thinking=False,
            max_tokens=256,
        )
        parsed = extract_json_object(cleaned)
        try:
            band = ConfidenceBand(str(parsed["confidence_band"]).strip().upper())
        except (KeyError, ValueError) as exc:
            raise LocalLLMResponseError(
                f"Invalid confidence_band in Stage 2 LLM JSON: {exc}"
            ) from exc

        raw_ids = parsed.get("selected_concept_ids")
        if not isinstance(raw_ids, list):
            raise LocalLLMResponseError("selected_concept_ids must be a JSON array.")

        selected_ids: list[int] = []
        for raw_id in raw_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise LocalLLMResponseError(
                    f"selected_concept_ids must contain integers, got {raw_id!r}."
                )
            selected_ids.append(raw_id)

        return LLMDisambiguationDecision(
            confidence_band=band,
            selected_concept_ids=tuple(selected_ids),
            rationale=str(parsed.get("rationale") or "").strip(),
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    # ------------------------------------------------------------------
    # Protocol 3: PresentationLLMClient (Stage 6 Narrative & Repair)
    # ------------------------------------------------------------------

    def synthesize_narrative(
        self,
        *,
        user_query: str,
        structured_context: str,
        caveat_banners: Sequence[str],
    ) -> LLMNarrativeResponse:
        user_payload = json.dumps(
            {
                "task": "synthesize_narrative",
                "user_query": user_query,
                "structured_context": structured_context,
                "caveat_banners": list(caveat_banners),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage6_handoff",
            method="synthesize_narrative",
            system_prompt=STAGE6_NARRATIVE_SYSTEM_PROMPT,
            user_payload=user_payload,
            enable_thinking=False,
            max_tokens=640,
        )
        return LLMNarrativeResponse(
            summary_markdown=_strip_outer_fence(cleaned),
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    def repair_narrative(
        self,
        *,
        user_query: str,
        failed_narrative: str,
        ungrounded_tokens: Sequence[str],
        violations: Sequence[str],
        allowed_ledger_summary: str,
    ) -> LLMNarrativeResponse:
        user_payload = json.dumps(
            {
                "task": "repair_narrative",
                "user_query": user_query,
                "failed_narrative": failed_narrative,
                "ungrounded_tokens": list(ungrounded_tokens),
                "violations": list(violations),
                "allowed_ledger_summary": allowed_ledger_summary,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._chat_completion(
            stage_name="stage6_handoff",
            method="repair_narrative",
            system_prompt=STAGE6_NARRATIVE_SYSTEM_PROMPT,
            user_payload=user_payload,
            enable_thinking=False,
            max_tokens=640,
        )
        return LLMNarrativeResponse(
            summary_markdown=_strip_outer_fence(cleaned),
            prompt_tokens=pt,
            completion_tokens=ct,
        )


__all__ = [
    "DEFAULT_HEALTH_TIMEOUT_S",
    "DEFAULT_HEALTH_TTL_S",
    "DEFAULT_KEYCHAIN_SERVICE",
    "DEFAULT_LOCAL_LLM_BASE_URL",
    "DEFAULT_LOCAL_LLM_MODEL_ID",
    "DEFAULT_TIMEOUT_FAST_S",
    "DEFAULT_TIMEOUT_THINKING_S",
    "LocalLLMConfig",
    "LocalLLMError",
    "LocalLLMResponseError",
    "LocalLLMTimeoutError",
    "LocalLLMUnavailableError",
    "LocalOpenAICompatLLMClient",
    "STAGE1_ROUTER_SYSTEM_PROMPT",
    "STAGE2_DISAMBIGUATOR_SYSTEM_PROMPT",
    "STAGE45_SQL_SYSTEM_PROMPT_MART",
    "STAGE45_SQL_SYSTEM_PROMPT_OMOP_CDM",
    "STAGE6_NARRATIVE_SYSTEM_PROMPT",
    "extract_json_object",
    "extract_sql_response",
    "is_loopback_url",
    "strip_thinking_channels",
]
