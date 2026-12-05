"""Pluggable LLM protocol and hermetic test stubs for Milestone M4 orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Protocol, runtime_checkable

from engine.contracts import ConceptSetContract, SessionCohortState, TemporalGranularity
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    AttemptDiagnostic,
    ConversationalOperation,
)


@dataclass(frozen=True, slots=True)
class LLMIntentResponse:
    """Structured Stage 1 intent classification returned by an OrchestratorLLMClient."""

    operation: ConversationalOperation
    analytical_tier: AnalyticalTier
    routing_rationale: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    inclusion_phrases: tuple[str, ...] = ()
    exclusion_phrases: tuple[str, ...] = ()
    arm_phrases: tuple[str, ...] = ()
    complement_arm_indices: tuple[int, ...] = ()
    outcome_phrase: str | None = None
    min_age: int | None = None
    max_age: int | None = None
    allowed_gender_concept_ids: tuple[int, ...] = ()
    start_date: date | None = None
    end_date: date | None = None
    breakdown_dimensions: tuple[str, ...] = ()
    requested_granularity: TemporalGranularity | None = None
    requested_export_format: Literal["xlsx", "csv"] | None = None
    topic_pivot: bool | None = None
    has_structured_extraction: bool = False
    out_of_scope: bool = False


@dataclass(frozen=True, slots=True)
class LLMSQLResponse:
    """Structured Stage 4/5 SQL generation or repair returned by an OrchestratorLLMClient."""

    sql_text: str
    rationale: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class OrchestratorLLMClient(Protocol):
    """Strict pluggable provider protocol for optional routing, SQL gen, and SQL repair."""

    @property
    def model_id(self) -> str: ...

    def route_intent(
        self,
        *,
        user_query: str,
        prior_state: SessionCohortState | None,
    ) -> LLMIntentResponse: ...

    def generate_sql(
        self,
        *,
        user_query: str,
        cohort_state: SessionCohortState,
        concept_sets: Sequence[ConceptSetContract],
        query_plan: AnalyticalQueryPlan,
        schema_context: str,
        exemplars: Sequence[str],
    ) -> LLMSQLResponse: ...

    def refine_sql(
        self,
        *,
        user_query: str,
        failed_sql: str,
        diagnostic: AttemptDiagnostic,
        cohort_state: SessionCohortState,
        concept_sets: Sequence[ConceptSetContract],
        schema_context: str,
    ) -> LLMSQLResponse: ...


@dataclass
class ScriptedOrchestratorLLMClient:
    """Hermetic deterministic stub for offline M4 routing, generation, and retry tests."""

    model_name: str = "scripted-offline-llm"
    intent_responses: list[LLMIntentResponse] = field(default_factory=list)
    sql_responses: list[LLMSQLResponse] = field(default_factory=list)
    refine_responses: list[LLMSQLResponse] = field(default_factory=list)
    route_calls: int = 0
    generate_calls: int = 0
    refine_calls: int = 0
    seen_diagnostics: list[AttemptDiagnostic] = field(default_factory=list)

    @property
    def model_id(self) -> str:
        return self.model_name

    def route_intent(
        self,
        *,
        user_query: str,
        prior_state: SessionCohortState | None,
    ) -> LLMIntentResponse:
        del user_query, prior_state
        self.route_calls += 1
        if not self.intent_responses:
            raise RuntimeError("ScriptedOrchestratorLLMClient.intent_responses exhausted.")
        if len(self.intent_responses) > 1:
            return self.intent_responses.pop(0)
        return self.intent_responses[0]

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
        self.generate_calls += 1
        if not self.sql_responses:
            raise RuntimeError("ScriptedOrchestratorLLMClient.sql_responses exhausted.")
        if len(self.sql_responses) > 1:
            return self.sql_responses.pop(0)
        return self.sql_responses[0]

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
        self.refine_calls += 1
        self.seen_diagnostics.append(diagnostic)
        if not self.refine_responses:
            raise RuntimeError("ScriptedOrchestratorLLMClient.refine_responses exhausted.")
        if len(self.refine_responses) > 1:
            return self.refine_responses.pop(0)
        return self.refine_responses[0]


__all__ = [
    "LLMIntentResponse",
    "LLMSQLResponse",
    "OrchestratorLLMClient",
    "ScriptedOrchestratorLLMClient",
]
