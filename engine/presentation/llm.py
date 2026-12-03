"""Pluggable LLM protocol and hermetic test stubs for Milestone M5B narrative synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class LLMNarrativeResponse:
    """Structured Block 1 clinical narrative returned by a PresentationLLMClient."""

    summary_markdown: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class PresentationLLMClient(Protocol):
    """Strict pluggable provider protocol for optional Block 1 narrative synthesis and repair."""

    @property
    def model_id(self) -> str: ...

    def synthesize_narrative(
        self,
        *,
        user_query: str,
        structured_context: str,
        caveat_banners: Sequence[str],
    ) -> LLMNarrativeResponse: ...

    def repair_narrative(
        self,
        *,
        user_query: str,
        failed_narrative: str,
        ungrounded_tokens: Sequence[str],
        violations: Sequence[str],
        allowed_ledger_summary: str,
    ) -> LLMNarrativeResponse: ...


@dataclass
class ScriptedPresentationLLMClient:
    """Hermetic deterministic stub for offline M5B synthesis, repair, and fallback tests."""

    model_name: str = "scripted-presentation-llm"
    synthesize_responses: list[LLMNarrativeResponse] = field(default_factory=list)
    repair_responses: list[LLMNarrativeResponse] = field(default_factory=list)
    synthesize_calls: int = 0
    repair_calls: int = 0
    seen_ungrounded_tokens: list[tuple[str, ...]] = field(default_factory=list)
    seen_violations: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def model_id(self) -> str:
        return self.model_name

    def synthesize_narrative(
        self,
        *,
        user_query: str,
        structured_context: str,
        caveat_banners: Sequence[str],
    ) -> LLMNarrativeResponse:
        del user_query, structured_context, caveat_banners
        self.synthesize_calls += 1
        if not self.synthesize_responses:
            raise RuntimeError("ScriptedPresentationLLMClient.synthesize_responses exhausted.")
        if len(self.synthesize_responses) > 1:
            return self.synthesize_responses.pop(0)
        return self.synthesize_responses[0]

    def repair_narrative(
        self,
        *,
        user_query: str,
        failed_narrative: str,
        ungrounded_tokens: Sequence[str],
        violations: Sequence[str],
        allowed_ledger_summary: str,
    ) -> LLMNarrativeResponse:
        del user_query, failed_narrative, allowed_ledger_summary
        self.repair_calls += 1
        self.seen_ungrounded_tokens.append(tuple(ungrounded_tokens))
        self.seen_violations.append(tuple(violations))
        if not self.repair_responses:
            raise RuntimeError("ScriptedPresentationLLMClient.repair_responses exhausted.")
        if len(self.repair_responses) > 1:
            return self.repair_responses.pop(0)
        return self.repair_responses[0]


__all__ = [
    "LLMNarrativeResponse",
    "PresentationLLMClient",
    "ScriptedPresentationLLMClient",
]
