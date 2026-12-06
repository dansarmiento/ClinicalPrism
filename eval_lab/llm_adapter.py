"""Zero-dependency stdlib HTTP LLM adapter and scripted ablation fault-injection stubs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from engine.contracts import (
    ConceptSetContract,
    SessionCohortState,
    StrictContractModel,
    StrictFiniteFloat,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    AttemptDiagnostic,
    ConversationalOperation,
    LLMIntentResponse,
    LLMSQLResponse,
    LocalLLMConfig,
    LocalOpenAICompatLLMClient,
)
from engine.presentation import LLMNarrativeResponse

_CODE_FENCE_RE = re.compile(r"^```(?:python|sql|json)?\s*\n(.*?)\n```$", re.DOTALL | re.IGNORECASE)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


class LLMProviderConfig(StrictContractModel):
    """Runtime configuration for optional external/local LLM evaluation runs."""

    provider: Literal["none", "openai_compat", "gemini", "local_gemma4"] = "none"
    model_id: str = Field(default="unconfigured", min_length=1)
    base_url: str | None = None
    temperature: StrictFiniteFloat = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: StrictFiniteFloat = Field(default=30.0, gt=0.0)
    keychain_service: str = Field(default="clinicalprism-llm", min_length=1)


def resolve_llm_api_key(
    provider: str,
    *,
    keychain_service: str = "clinicalprism-llm",
) -> str | None:
    """Retrieve API key strictly at runtime from env or macOS Keychain (never plaintext files)."""
    env_candidates: tuple[str, ...] = (
        ("CLINICALPRISM_LLM_API_KEY", "GEMINI_API_KEY")
        if provider == "gemini"
        else ("CLINICALPRISM_LLM_API_KEY", "OPENAI_API_KEY")
    )
    for env_name in env_candidates:
        val = os.environ.get(env_name)
        if val:
            return val.strip()

    for account in (provider, "default"):
        try:
            proc = subprocess.run(
                [
                    "security",
                    "find-generic-password",
                    "-s",
                    keychain_service,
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
class LLMPlotlyCodeResponse:
    """Generated Python Plotly script returned for Ablation #4 Arm A."""

    python_code: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class PlotlyCodegenLLMClient(Protocol):
    """Protocol for generating Python Plotly scripts for Ablation #4 Arm A."""

    @property
    def model_id(self) -> str: ...

    def generate_plotly_python(
        self,
        *,
        user_query: str,
        columns: Sequence[str],
        row_count: int,
        sample_rows: Sequence[dict[str, Any]],
        stat_summary: str,
    ) -> LLMPlotlyCodeResponse: ...


class StdlibHTTPLLMClient:
    """Zero-dependency stdlib urllib adapter implementing Orchestrator, Presentation & A4 LLM."""

    def __init__(self, config: LLMProviderConfig, *, api_key: str | None = None) -> None:
        if config.provider in ("none", "local_gemma4"):
            raise ValueError(
                "StdlibHTTPLLMClient requires provider in {'openai_compat', 'gemini'}."
            )
        self._config = config
        self._api_key = api_key or resolve_llm_api_key(
            config.provider,
            keychain_service=config.keychain_service,
        )
        if not self._api_key and config.provider == "gemini":
            raise RuntimeError(
                "Gemini API key missing from env (GEMINI_API_KEY) and macOS Keychain."
            )

    @property
    def model_id(self) -> str:
        return self._config.model_id

    def _chat_completion(self, *, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if self._config.provider == "gemini":
            base = (self._config.base_url or "https://generativelanguage.googleapis.com").rstrip(
                "/"
            )
            url = (
                f"{base}/v1beta/models/{self._config.model_id}:generateContent?key={self._api_key}"
            )
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": float(self._config.temperature)},
            }
            headers = {"Content-Type": "application/json"}
        else:
            base = (self._config.base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{base}/chat/completions"
            body = {
                "model": self._config.model_id,
                "temperature": float(self._config.temperature),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {"Content-Type": "application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self._config.timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc

        payload = json.loads(raw)
        if self._config.provider == "gemini":
            candidates = payload.get("candidates") or []
            parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
            text = "".join(str(p.get("text", "")) for p in parts)
            usage = payload.get("usageMetadata") or {}
            pt = int(usage.get("promptTokenCount", 0))
            ct = int(usage.get("candidatesTokenCount", 0))
            return text, pt, ct

        choices = payload.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        text = str(msg.get("content", ""))
        usage = payload.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        return text, pt, ct

    def route_intent(
        self,
        *,
        user_query: str,
        prior_state: SessionCohortState | None,
    ) -> LLMIntentResponse:
        sys_p = (
            "Classify the clinical query into JSON with keys: operation "
            "(NEW_ANALYSIS|REFINE_COHORT|ADD_BREAKDOWN|COMPARE_ARMS|UNDO_STEP|EXPLAIN_PRIOR), "
            "analytical_tier (TIER_1_DESCRIPTIVE|TIER_2_INFERENTIAL), routing_rationale."
        )
        usr_p = json.dumps(
            {
                "user_query": user_query,
                "has_prior_state": prior_state is not None,
                "prior_version": prior_state.state_version if prior_state else None,
            }
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        parsed = json.loads(_strip_code_fence(raw))
        return LLMIntentResponse(
            operation=ConversationalOperation(parsed["operation"]),
            analytical_tier=AnalyticalTier(parsed["analytical_tier"]),
            routing_rationale=str(parsed.get("routing_rationale", "LLM classified.")),
            prompt_tokens=pt,
            completion_tokens=ct,
        )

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
        sys_p = (
            "Generate a single read-only PostgreSQL SELECT query matching the schema context "
            "and grounded OMOP concept IDs. Return SQL only."
        )
        usr_p = (
            f"Query: {user_query}\nPlan mode: {query_plan.plan_mode.value}\n"
            f"Row limit: {query_plan.enforced_row_limit}\n"
            f"ConceptSets: {json.dumps([cs.model_dump(mode='json') for cs in concept_sets])}\n"
            f"Schema:\n{schema_context}\n"
            f"Exemplars:\n" + "\n---\n".join(exemplars[:3])
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        return LLMSQLResponse(
            sql_text=_strip_code_fence(raw),
            rationale=f"Generated by {self._config.model_id}",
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
        del cohort_state, concept_sets
        sys_p = "Repair the PostgreSQL SELECT query using the diagnostic feedback. Return SQL only."
        usr_p = (
            f"Query: {user_query}\nFailed SQL:\n{failed_sql}\n"
            f"Feedback: {diagnostic.refiner_feedback}\nSchema:\n{schema_context}"
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        return LLMSQLResponse(
            sql_text=_strip_code_fence(raw),
            rationale="Refined from safety gate diagnostic.",
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    def synthesize_narrative(
        self,
        *,
        user_query: str,
        structured_context: str,
        caveat_banners: Sequence[str],
    ) -> LLMNarrativeResponse:
        sys_p = (
            "Summarize the clinical results strictly using numbers from structured_context. "
            "Include all caveat_banners faithfully."
        )
        usr_p = json.dumps(
            {
                "user_query": user_query,
                "structured_context": structured_context,
                "caveat_banners": list(caveat_banners),
            }
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        return LLMNarrativeResponse(
            summary_markdown=raw.strip(), prompt_tokens=pt, completion_tokens=ct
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
        sys_p = (
            "Rewrite the clinical narrative removing ungrounded numbers and using ONLY "
            "values present in allowed_ledger_summary."
        )
        usr_p = json.dumps(
            {
                "user_query": user_query,
                "failed_narrative": failed_narrative,
                "ungrounded_tokens": list(ungrounded_tokens),
                "violations": list(violations),
                "allowed_ledger_summary": allowed_ledger_summary,
            }
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        return LLMNarrativeResponse(
            summary_markdown=raw.strip(), prompt_tokens=pt, completion_tokens=ct
        )

    def generate_plotly_python(
        self,
        *,
        user_query: str,
        columns: Sequence[str],
        row_count: int,
        sample_rows: Sequence[dict[str, Any]],
        stat_summary: str,
    ) -> LLMPlotlyCodeResponse:
        sys_p = (
            "Write a self-contained Python script using plotly.express or plotly.graph_objects. "
            "Read JSON from PAYLOAD (keys: columns, rows, stats) and print(fig.to_json()). "
            "Return Python code only."
        )
        usr_p = json.dumps(
            {
                "user_query": user_query,
                "columns": list(columns),
                "row_count": row_count,
                "sample_rows": list(sample_rows[:5]),
                "stat_summary": stat_summary,
            }
        )
        raw, pt, ct = self._chat_completion(system_prompt=sys_p, user_prompt=usr_p)
        return LLMPlotlyCodeResponse(
            python_code=_strip_code_fence(raw),
            prompt_tokens=pt,
            completion_tokens=ct,
        )


@dataclass
class ScriptedAblationLLMClient:
    """Hermetic deterministic stub supporting A1/A3/A4 scripted fault-injection stress tests."""

    model_name: str = "scripted-ablation-llm"
    intent_responses: list[LLMIntentResponse] = field(default_factory=list)
    sql_responses: list[LLMSQLResponse] = field(default_factory=list)
    refine_responses: list[LLMSQLResponse] = field(default_factory=list)
    narrative_responses: list[LLMNarrativeResponse] = field(default_factory=list)
    narrative_repair_responses: list[LLMNarrativeResponse] = field(default_factory=list)
    plotly_code_responses: list[LLMPlotlyCodeResponse] = field(default_factory=list)
    seen_diagnostics: list[AttemptDiagnostic] = field(default_factory=list)

    @property
    def model_id(self) -> str:
        return self.model_name

    @staticmethod
    def _pop_or_last(items: list[Any], name: str) -> Any:
        if not items:
            raise RuntimeError(f"ScriptedAblationLLMClient.{name} exhausted.")
        return items.pop(0) if len(items) > 1 else items[0]

    def route_intent(
        self,
        *,
        user_query: str,
        prior_state: SessionCohortState | None,
    ) -> LLMIntentResponse:
        del user_query, prior_state
        return self._pop_or_last(self.intent_responses, "intent_responses")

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
        del user_query, cohort_state, concept_sets, query_plan, schema_context, exemplars
        return self._pop_or_last(self.sql_responses, "sql_responses")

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
        del user_query, failed_sql, cohort_state, concept_sets, schema_context
        self.seen_diagnostics.append(diagnostic)
        return self._pop_or_last(self.refine_responses, "refine_responses")

    def synthesize_narrative(
        self,
        *,
        user_query: str,
        structured_context: str,
        caveat_banners: Sequence[str],
    ) -> LLMNarrativeResponse:
        del user_query, structured_context, caveat_banners
        return self._pop_or_last(self.narrative_responses, "narrative_responses")

    def repair_narrative(
        self,
        *,
        user_query: str,
        failed_narrative: str,
        ungrounded_tokens: Sequence[str],
        violations: Sequence[str],
        allowed_ledger_summary: str,
    ) -> LLMNarrativeResponse:
        del user_query, failed_narrative, ungrounded_tokens, violations, allowed_ledger_summary
        return self._pop_or_last(self.narrative_repair_responses, "narrative_repair_responses")

    def generate_plotly_python(
        self,
        *,
        user_query: str,
        columns: Sequence[str],
        row_count: int,
        sample_rows: Sequence[dict[str, Any]],
        stat_summary: str,
    ) -> LLMPlotlyCodeResponse:
        del user_query, columns, row_count, sample_rows, stat_summary
        return self._pop_or_last(self.plotly_code_responses, "plotly_code_responses")


class LocalGemma4PlotlyCodegenClient:
    """Loopback-safe Plotly codegen wrapper delegating transport/retry/telemetry to local client."""

    def __init__(self, client: LocalOpenAICompatLLMClient) -> None:
        self._client = client

    @property
    def model_id(self) -> str:
        return self._client.model_id

    def generate_plotly_python(
        self,
        *,
        user_query: str,
        columns: Sequence[str],
        row_count: int,
        sample_rows: Sequence[dict[str, Any]],
        stat_summary: str,
    ) -> LLMPlotlyCodeResponse:
        sys_p = (
            "Write a self-contained Python script using plotly.express or plotly.graph_objects. "
            "Read JSON from PAYLOAD (keys: columns, rows, stats) and print(fig.to_json()). "
            "Return Python code only."
        )
        usr_p = json.dumps(
            {
                "user_query": user_query,
                "columns": list(columns),
                "row_count": row_count,
                "sample_rows": list(sample_rows[:5]),
                "stat_summary": stat_summary,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        cleaned, pt, ct, _ = self._client.chat_completion_text(
            stage_name="a4_plotly_codegen",
            method="generate_plotly_python",
            system_prompt=sys_p,
            user_payload=usr_p,
            enable_thinking=False,
            max_tokens=1024,
        )
        return LLMPlotlyCodeResponse(
            python_code=_strip_code_fence(cleaned),
            prompt_tokens=pt,
            completion_tokens=ct,
        )


def build_local_gemma4_llm_client(
    config: LocalLLMConfig | None = None,
    *,
    resolve_keychain: bool = False,
    base_url: str | None = None,
    model_id: str | None = None,
    api_key: str | None = None,
) -> LocalOpenAICompatLLMClient:
    """Build LocalOpenAICompatLLMClient implementing Stage 1/4/5, Stage 2, and Stage 6 protocols."""
    cfg = config or LocalLLMConfig.from_env(
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        resolve_keychain=resolve_keychain,
    )
    return LocalOpenAICompatLLMClient(cfg)


def build_local_gemma4_plotly_client(
    client: LocalOpenAICompatLLMClient,
) -> LocalGemma4PlotlyCodegenClient:
    """Build loopback-safe A4 Arm A Plotly codegen client wrapping LocalOpenAICompatLLMClient."""
    return LocalGemma4PlotlyCodegenClient(client)


__all__ = [
    "LLMPlotlyCodeResponse",
    "LLMProviderConfig",
    "LocalGemma4PlotlyCodegenClient",
    "PlotlyCodegenLLMClient",
    "ScriptedAblationLLMClient",
    "StdlibHTTPLLMClient",
    "build_local_gemma4_llm_client",
    "build_local_gemma4_plotly_client",
    "resolve_llm_api_key",
]
