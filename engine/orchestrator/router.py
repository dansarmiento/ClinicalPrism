"""Stage 1: Deterministic-first Intent, Analytical Tier & Topic-Pivot Router."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from engine.contracts import ConceptSetContract, SessionCohortState, TemporalGranularity
from engine.orchestrator.llm import OrchestratorLLMClient
from engine.orchestrator.types import (
    AnalyticalTier,
    ConversationalOperation,
    IntentRoutingDecision,
)

# Conversational operation & analytical tier regex cues
_UNDO_RE = re.compile(
    r"\b(?:undo|roll\s*back|revert|restore\s+(?:the\s+)?(?:previous|prior|last)|"
    r"go\s+back\s+to(?:\s+version)?|previous\s+step)\b",
    re.IGNORECASE,
)
_UNDO_VERSION_RE = re.compile(r"\b(?:version|v)\s*(\d+)\b", re.IGNORECASE)
_EXPLAIN_RE = re.compile(
    r"\b(?:explain\s+(?:the\s+)?(?:previous|prior|last)|show\s+(?:the\s+)?sql|"
    r"what\s+(?:sql|query)\s+(?:did\s+you|was)|how\s+was\s+(?:that|this|the\s+last)|"
    r"inspect\s+prior)\b",
    re.IGNORECASE,
)
_EXPLICIT_RESET_RE = re.compile(
    r"\b(?:new\s+analysis|start\s+over|reset\s+(?:cohort|session|analysis)|"
    r"forget\s+(?:previous|prior)|switch\s+to\s+a\s+new)\b",
    re.IGNORECASE,
)
_TIER2_RE = re.compile(
    r"(?:\bvs\.(?=\s|$)|\b(?:compare|versus|vs|p[-\s]?value|statistically\s+significant|"
    r"t[-\s]?test|welch|mann[-\s]?whitney|anova|kruskal|chi[-\s]?square|fisher|"
    r"kaplan[-\s]?meier|survival|time\s+to\s+event|log[-\s]?rank|hazard|"
    r"mann[-\s]?kendall|anomaly|mad\s+anomaly|sankey|pathway|treatment\s+sequence|"
    r"odds\s+ratio|risk\s+ratio)\b)",
    re.IGNORECASE,
)
# Fixed "vs." boundary regex: \bvs\.(?=\s|$) handles period cleanly without trailing \b bug.
_COMPARE_BETWEEN_RE = re.compile(
    r"(?:compare|difference\s+in|evaluate)?\s*(?P<outcome>.+?)\s+\bbetween\b\s+"
    r"(?P<arm_a>.+?)\s+(?:\bvs\.(?=\s|$)|\b(?:vs|versus|and)\b)\s+(?P<arm_b>.+)$",
    re.IGNORECASE,
)
_COMPARE_SIMPLE_VS_RE = re.compile(
    r"^(?:compare\s+)?(?P<arm_a>.+?)\s+(?:\bvs\.(?=\s|$)|\b(?:vs|versus)\b)\s+(?P<arm_b>.+)$",
    re.IGNORECASE,
)
_ARM_COHORT_SPLIT_RE = re.compile(
    r"^(?P<cohort>.+?)\s+(?:who\s+(?:are|were)\s+)?(?:on|taking|prescribed|receiving|"
    r"treated\s+with)\s+(?P<arm>.+)$",
    re.IGNORECASE,
)
_NEGATED_ARM_RE = re.compile(
    r"^(?:those\s+|patients?\s+|individuals?\s+|people\s+|persons?\s+)?"
    r"(?:who\s+(?:are|were)\s+)?(?:not\s+(?:on|taking|receiving|prescribed|treated\s+with|"
    r"diagnosed\s+with|having|with)|without|no)\s+(?P<target>.+)$",
    re.IGNORECASE,
)
_GENERIC_COMPLEMENT_ARM_RE = re.compile(
    r"^(?:unexposed|controls?|non[-\s]?users?|those\s+not\s+on\s+(?:it|them)|"
    r"not\s+taking\s+(?:it|them))$",
    re.IGNORECASE,
)
_MEASUREMENT_FOR_COHORT_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:what\s+is\s+(?:the\s+)?|what\s+are\s+(?:the\s+)?|show\s+(?:me\s+)?(?:the\s+)?|"
    r"calculate\s+(?:the\s+)?|compute\s+(?:the\s+)?)?"
    r"(?:average|mean|median|latest|typical|summary\s+of)\s+"
    r"(?P<outcome>.+?)\s+(?:for|in|among|of)\s+"
    r"(?:(?:female|male|adult|elderly)\s+)?(?:patients?|individuals?|people|persons?)\s+"
    r"(?:with|diagnosed\s+with|having|taking|on|receiving)\s+(?P<cohort>.+)$",
    re.IGNORECASE,
)
_BREAKDOWN_RE = re.compile(
    r"\b(?:break\s*down|breakdown|stratify|group\s+by|"
    r"by\s+(?:gender|sex|age(?:\s*band)?|race|ethnicity|month|quarter|year|week|day)|"
    r"monthly\s+trend|over\s+time|time\s+trend)\b",
    re.IGNORECASE,
)
# Explicit continuation / anaphoric cues ONLY. Standalone demographic/date words (female, male,
# since 2022) are excluded so unrelated new clinical questions cleanly trigger NEW_ANALYSIS.
_REFINE_CUE_RE = re.compile(
    r"\b(?:restrict|narrow|filter|limit\s+to|only\b|among\s+(?:them|those|these)|"
    r"of\s+(?:them|those|these)|in\s+(?:this|that|the)\s+cohort|"
    r"keep\s+(?:only\s+)?|add\s+(?:a\s+)?(?:filter|constraint|criterion)|"
    r"who\s+also|also\s+(?:taking|diagnosed|with|had|have|on)|"
    r"exclude|excluding|without|except)\b",
    re.IGNORECASE,
)
_EXCLUDE_CLAUSE_RE = re.compile(
    r"\b(?:excluding|exclude|without|except)\s+(?P<phrase>[^,.;]+)",
    re.IGNORECASE,
)

# Demographic / temporal modifier extractors
_AGE_GE_RE = re.compile(
    r"\b(?:age|aged)\s*(?:>=|at\s+least|over|above|>\s*=)\s*(\d{1,3})\b|"
    r"\b(?:patients?|adults?|women|men|females?|males?|individuals?|people|persons?)\s+"
    r"(?:over|above|older\s+than)\s+(\d{1,3})\b|"
    r"\bolder\s+than\s+(\d{1,3})\b|\b(\d{1,3})\+\s*(?:years|yrs)\b",
    re.IGNORECASE,
)
_AGE_LE_RE = re.compile(
    r"\b(?:age|aged)\s*(?:<=|under|below|at\s+most|<\s*=)\s*(\d{1,3})\b|"
    r"\b(?:patients?|adults?|women|men|females?|males?|individuals?|people|persons?)\s+"
    r"(?:under|below|younger\s+than)\s+(\d{1,3})\b|"
    r"\byounger\s+than\s+(\d{1,3})\b",
    re.IGNORECASE,
)
_AGE_BETWEEN_RE = re.compile(
    r"\b(?:age|aged)\s*(?:between|from)?\s*(\d{1,3})\s*(?:and|to|-)\s*(\d{1,3})\b",
    re.IGNORECASE,
)
_FEMALE_RE = re.compile(r"\b(?:female|females|women)\b", re.IGNORECASE)
_MALE_RE = re.compile(r"\b(?:male|males|men)\b", re.IGNORECASE)
_DATE_RANGE_YEAR_RE = re.compile(r"\bbetween\s+(20\d{2})\s+(?:and|to)\s+(20\d{2})\b", re.IGNORECASE)
_DATE_SINCE_ISO_RE = re.compile(r"\b(?:since|after|from)\s+(20\d{2}-\d{2}-\d{2})\b", re.IGNORECASE)
_DATE_SINCE_YEAR_RE = re.compile(r"\b(?:since|after|from)\s+(20\d{2})\b", re.IGNORECASE)
_DATE_BEFORE_ISO_RE = re.compile(
    r"\b(?:before|until|through)\s+(20\d{2}-\d{2}-\d{2})\b", re.IGNORECASE
)
_DATE_BEFORE_YEAR_RE = re.compile(r"\b(?:before|until|through)\s+(20\d{2})\b", re.IGNORECASE)

# Conversational wrapper & modifier stripping to yield clean clinical spans for M3 ConceptResolver
_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:show\s+(?:me\s+)?|list\s+|find\s+|get\s+|count\s+|calculate\s+|compute\s+|"
    r"compare\s+|analyze\s+|what\s+is\s+(?:the\s+)?|what\s+are\s+(?:the\s+)?|"
    r"how\s+many\s+|"
    r"restrict\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"filter\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"narrow\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"limit\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"only\s+include\s+|only\s+|"
    r"among\s+(?:them|those|these)\s+)?"
    r"(?:patients?|individuals?|subjects?|people|persons?|cases?|cohort)?\s*"
    r"(?:who\s+(?:also\s+)?|with\s+|having\s+|have\s+|had\s+|are\s+|were\s+|"
    r"diagnosed\s+with\s+|taking\s+|prescribed\s+|receiving\s+|on\s+|underwent\s+|"
    r"undergoing\s+|treated\s+with\s+)?\s*"
    r"(?:a\s+|an\s+|the\s+)?",
    re.IGNORECASE,
)
_MODIFIER_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Denominator and epidemiological phrases MUST be stripped BEFORE generic "persons?"!
    re.compile(
        r"\bper\s+1,?000\s+(?:active\s+)?(?:person[-\s]?years?|patient[-\s]?months?|"
        r"patients?|persons?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bperson[-\s]?years?\b", re.IGNORECASE),
    re.compile(r"\bpatient[-\s]?months?\b", re.IGNORECASE),
    _AGE_BETWEEN_RE,
    _AGE_GE_RE,
    _AGE_LE_RE,
    _DATE_RANGE_YEAR_RE,
    _DATE_SINCE_ISO_RE,
    _DATE_SINCE_YEAR_RE,
    _DATE_BEFORE_ISO_RE,
    _DATE_BEFORE_YEAR_RE,
    re.compile(
        r"\b(?:break\s*down|breakdown|stratify|group)\s+(?:by\s+)?[^,;.]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bby\s+(?:gender|sex|age(?:\s*band)?|race|ethnicity|month|quarter|year|week|day)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:female|females|women|male|males|men)\s*(?:patients?)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:monthly|quarterly|yearly|annual|daily|weekly)\s+"
        r"(?:prevalence|incidence|trend|rate)(?:\s+of)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:monthly|quarterly|yearly|annual|daily|weekly)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnew[-\s]?onset\b", re.IGNORECASE),
    re.compile(
        r"\b(?:drug\s+)?persistence(?:\s+duration)?(?:\s+(?:of|for))?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bduration\s+(?:of|for)\b", re.IGNORECASE),
    re.compile(r"\b(?:30[-\s]?day\s+)?(?:inpatient\s+)?readmission\s+rate\b", re.IGNORECASE),
    re.compile(
        r"\b(?:rate\s+of|prevalence\s+of|incidence\s+of|number\s+of|count\s+of|"
        r"average|mean|median|latest|levels?|values?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:patients?|individuals?|subjects?|people|persons?)\b", re.IGNORECASE),
)

_PURE_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "the",
        "a",
        "an",
        "only",
        "also",
        "who",
        "are",
        "were",
        "have",
        "had",
        "has",
        "taking",
        "diagnosed",
        "underwent",
        "restrict",
        "filter",
        "narrow",
        "limit",
        "show",
        "me",
        "this",
        "that",
        "it",
        "cohort",
        "step",
        "them",
        "those",
        "these",
        "over",
        "time",
        "trend",
        "active",
        "per",
    }
)


@dataclass(frozen=True, slots=True)
class TurnDirective:
    """Structured operational & clinical modifiers extracted during Stage 1."""

    routing: IntentRoutingDecision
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
    is_pure_modifier_turn: bool = False
    topic_pivot_detected: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _canonicalize_clinical_phrase(phrase: str) -> str:
    """Canonicalize bare ambiguous shorthand without touching specialized sub-types."""
    cleaned = phrase.strip()
    if cleaned.casefold() in {"diabetic", "diabetics", "diabetes"}:
        return "diabetes mellitus"
    return cleaned


def _clean_clinical_fragment(text: str) -> str:
    cleaned = text.strip(" \t\n\r?!.,;:")
    for _ in range(3):
        prev = cleaned
        cleaned = _WRAPPER_PREFIX_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
        if cleaned == prev:
            break
    for pat in _MODIFIER_STRIP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r?!.,;:")
    for _ in range(3):
        prev = cleaned
        cleaned = _WRAPPER_PREFIX_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
        if cleaned == prev:
            break
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r?!.,;:")
    tokens = [t.casefold() for t in cleaned.split() if t.strip()]
    if not tokens or all(t in _PURE_FILLER_TOKENS for t in tokens):
        return ""
    return _canonicalize_clinical_phrase(cleaned)


def _extract_demographics_and_dates(
    query: str,
) -> tuple[int | None, int | None, tuple[int, ...], date | None, date | None]:
    min_age: int | None = None
    max_age: int | None = None
    if m := _AGE_BETWEEN_RE.search(query):
        a, b = int(m.group(1)), int(m.group(2))
        min_age, max_age = min(a, b), max(a, b)
    else:
        if m := _AGE_GE_RE.search(query):
            val = next((g for g in m.groups() if g is not None), None)
            if val is not None:
                min_age = int(val)
        if m := _AGE_LE_RE.search(query):
            val = next((g for g in m.groups() if g is not None), None)
            if val is not None:
                max_age = int(val)

    genders: list[int] = []
    if _MALE_RE.search(query):
        genders.append(8507)
    if _FEMALE_RE.search(query):
        genders.append(8532)

    start_date: date | None = None
    end_date: date | None = None
    if m := _DATE_RANGE_YEAR_RE.search(query):
        y1, y2 = int(m.group(1)), int(m.group(2))
        start_date = date(min(y1, y2), 1, 1)
        end_date = date(max(y1, y2), 12, 31)
    else:
        if m := _DATE_SINCE_ISO_RE.search(query):
            start_date = date.fromisoformat(m.group(1))
        elif m := _DATE_SINCE_YEAR_RE.search(query):
            start_date = date(int(m.group(1)), 1, 1)
        if m := _DATE_BEFORE_ISO_RE.search(query):
            end_date = date.fromisoformat(m.group(1))
        elif m := _DATE_BEFORE_YEAR_RE.search(query):
            end_date = date(int(m.group(1)), 12, 31)

    return min_age, max_age, tuple(genders), start_date, end_date


def _extract_breakdown_and_granularity(
    query: str,
) -> tuple[tuple[str, ...], TemporalGranularity | None]:
    dims: list[str] = []
    q_low = query.casefold()
    if re.search(r"\b(?:by|and)\s+(?:gender|sex)\b", q_low):
        dims.append("gender")
    if re.search(r"\b(?:by|and)\s+age(?:\s*band)?\b", q_low):
        dims.append("age_band")
    if re.search(r"\b(?:by|and)\s+race\b", q_low):
        dims.append("race")

    granularity: TemporalGranularity | None = None
    if re.search(r"\b(?:(?:by|and)\s+month|monthly)\b", q_low):
        granularity = TemporalGranularity.MONTH
    elif re.search(r"\b(?:(?:by|and)\s+quarter|quarterly)\b", q_low):
        granularity = TemporalGranularity.QUARTER
    elif re.search(r"\b(?:(?:by|and)\s+year|yearly|annual)\b", q_low):
        granularity = TemporalGranularity.YEAR
    elif re.search(r"\b(?:(?:by|and)\s+week|weekly)\b", q_low):
        granularity = TemporalGranularity.WEEK
    elif re.search(r"\b(?:(?:by|and)\s+day|daily)\b", q_low):
        granularity = TemporalGranularity.DAY
    elif re.search(r"\b(?:over\s+time|time\s+trend)\b", q_low):
        granularity = TemporalGranularity.MONTH

    if granularity is not None and "year_month" not in dims:
        dims.append("year_month")
    return tuple(dims), granularity


def _shares_locked_entity_tokens(
    phrases: tuple[str, ...],
    locked_concept_sets: dict[str, ConceptSetContract],
) -> bool:
    if not phrases or not locked_concept_sets:
        return False
    locked_tokens: set[str] = set()
    for cs in locked_concept_sets.values():
        for tok in re.findall(r"[a-z0-9]+", cs.entity_span.casefold()):
            if len(tok) >= 2:
                locked_tokens.add(tok)
        for item in cs.concepts:
            for tok in re.findall(r"[a-z0-9]+", item.concept_name.casefold()):
                if len(tok) >= 3:
                    locked_tokens.add(tok)
    for phrase in phrases:
        p_tokens = {t for t in re.findall(r"[a-z0-9]+", phrase.casefold()) if len(t) >= 2}
        if p_tokens & locked_tokens:
            return True
    return False


def _decompose_comparison_arm_text(
    raw_arm_a: str,
    raw_arm_b: str,
) -> tuple[list[str], list[str], tuple[int, ...]]:
    """Decompose shared cohort criteria, positive arms, and complement arms."""
    shared_inclusions: list[str] = []
    complement_indices: list[int] = []

    raw_a = raw_arm_a.strip(" \t\n\r?!.,;:")
    raw_b = raw_arm_b.strip(" \t\n\r?!.,;:")

    # Split "<cohort> on <arm>" on arm A (e.g., "diabetic patients on metformin")
    arm_a_clean = ""
    if m_a := _ARM_COHORT_SPLIT_RE.match(raw_a):
        cohort_a = _clean_clinical_fragment(m_a.group("cohort"))
        exposure_a = _clean_clinical_fragment(m_a.group("arm"))
        if cohort_a:
            shared_inclusions.append(cohort_a)
        arm_a_clean = exposure_a
    if not arm_a_clean:
        arm_a_clean = _clean_clinical_fragment(raw_a)

    # Check whether arm B is a negated complement ("those not on albuterol", "unexposed")
    arm_b_clean = ""
    if _GENERIC_COMPLEMENT_ARM_RE.match(raw_b):
        arm_b_clean = arm_a_clean
        if arm_b_clean:
            complement_indices.append(1)
    elif m_neg := _NEGATED_ARM_RE.match(raw_b):
        target_raw = m_neg.group("target").strip(" \t\n\r?!.,;:")
        if target_raw.casefold() in {"it", "them", "this", "that"}:
            arm_b_clean = arm_a_clean
        else:
            arm_b_clean = _clean_clinical_fragment(target_raw) or arm_a_clean
        if arm_b_clean:
            complement_indices.append(1)
    else:
        if m_b := _ARM_COHORT_SPLIT_RE.match(raw_b):
            cohort_b = _clean_clinical_fragment(m_b.group("cohort"))
            exposure_b = _clean_clinical_fragment(m_b.group("arm"))
            if cohort_b and cohort_b not in shared_inclusions:
                shared_inclusions.append(cohort_b)
            arm_b_clean = exposure_b
        if not arm_b_clean:
            arm_b_clean = _clean_clinical_fragment(raw_b)

    arms: list[str] = []
    if arm_a_clean and arm_b_clean:
        arms.extend([arm_a_clean, arm_b_clean])
    return shared_inclusions, arms, tuple(complement_indices)


class IntentTierRouter:
    """Stage 1 router classifying ConversationalOperation, AnalyticalTier & TurnDirective."""

    def __init__(self, llm_client: OrchestratorLLMClient | None = None) -> None:
        self._llm_client = llm_client

    def route(
        self,
        user_query: str,
        *,
        prior_state: SessionCohortState | None = None,
        locked_concept_sets: dict[str, ConceptSetContract] | None = None,
        explicit_operation: ConversationalOperation | None = None,
        requested_undo_version: int | None = None,
    ) -> TurnDirective:
        """Route user turn deterministically, falling back to LLM only when low-confidence."""
        query = re.sub(r"\s+", " ", user_query).strip()
        locked = locked_concept_sets or {}

        min_age, max_age, genders, start_date, end_date = _extract_demographics_and_dates(query)
        dims, granularity = _extract_breakdown_and_granularity(query)
        has_demographic_or_date_mod = any(
            [
                min_age is not None,
                max_age is not None,
                bool(genders),
                start_date is not None,
                end_date is not None,
            ]
        )

        # Tier classification (independent of operation, though COMPARE_ARMS defaults to Tier 2)
        analytical_tier = (
            AnalyticalTier.TIER_2_INFERENTIAL
            if _TIER2_RE.search(query)
            else AnalyticalTier.TIER_1_DESCRIPTIVE
        )

        # Extract comparison arms BEFORE exclusion stripping so "vs. without X" isn't stolen!
        outcome_phrase: str | None = None
        arm_phrases: list[str] = []
        complement_arm_indices: tuple[int, ...] = ()
        inclusion_phrases: list[str] = []
        exclusion_phrases: list[str] = []

        if m := _COMPARE_BETWEEN_RE.search(query):
            shared_inc, arms, comp_idx = _decompose_comparison_arm_text(
                m.group("arm_a"), m.group("arm_b")
            )
            if arms:
                out_clean = _clean_clinical_fragment(m.group("outcome"))
                if out_clean:
                    outcome_phrase = out_clean
                inclusion_phrases.extend(shared_inc)
                arm_phrases.extend(arms)
                complement_arm_indices = comp_idx
        elif m := _COMPARE_SIMPLE_VS_RE.search(query):
            shared_inc, arms, comp_idx = _decompose_comparison_arm_text(
                m.group("arm_a"), m.group("arm_b")
            )
            if arms:
                inclusion_phrases.extend(shared_inc)
                arm_phrases.extend(arms)
                complement_arm_indices = comp_idx

        if not arm_phrases:
            # Extract exclusion clauses before stripping inclusion phrases
            residual = query
            for match in _EXCLUDE_CLAUSE_RE.finditer(query):
                cleaned_exc = _clean_clinical_fragment(match.group("phrase"))
                if cleaned_exc:
                    exclusion_phrases.append(cleaned_exc)
            if exclusion_phrases:
                residual = _EXCLUDE_CLAUSE_RE.sub(" ", query)

            # Multi-entity Cohort + Measurement decomposition
            # e.g., "What is the average blood pressure for patients with diabetes?"
            if m_meas := _MEASUREMENT_FOR_COHORT_RE.match(residual.strip(" ?.")):
                out_clean = _clean_clinical_fragment(m_meas.group("outcome"))
                coh_clean = _clean_clinical_fragment(m_meas.group("cohort"))
                if out_clean and coh_clean:
                    outcome_phrase = out_clean
                    inclusion_phrases.append(coh_clean)

            if not inclusion_phrases and outcome_phrase is None:
                cleaned_inc = _clean_clinical_fragment(residual)
                if cleaned_inc:
                    inclusion_phrases.append(cleaned_inc)

        is_pure_modifier_turn = (
            not inclusion_phrases
            and not exclusion_phrases
            and not arm_phrases
            and outcome_phrase is None
            and (has_demographic_or_date_mod or bool(dims) or granularity is not None)
        )

        # Operation routing
        undo_ver = requested_undo_version
        if undo_ver is None and _UNDO_RE.search(query) and (vm := _UNDO_VERSION_RE.search(query)):
            undo_ver = int(vm.group(1))

        operation: ConversationalOperation
        confidence: float
        rationale: str
        topic_pivot = False
        used_llm = False
        prompt_tokens = 0
        completion_tokens = 0

        if explicit_operation is not None:
            operation = explicit_operation
            confidence = 1.0
            rationale = f"Explicit conversational operation override: {explicit_operation.value}."
        elif _UNDO_RE.search(query):
            operation = ConversationalOperation.UNDO_STEP
            confidence = 0.98
            rationale = "Detected rollback/undo directive."
        elif _EXPLAIN_RE.search(query):
            operation = ConversationalOperation.EXPLAIN_PRIOR
            confidence = 0.98
            rationale = "Detected prior-turn SQL/provenance inspection request."
        elif arm_phrases or re.search(r"\bcompare\b", query, re.IGNORECASE):
            operation = ConversationalOperation.COMPARE_ARMS
            analytical_tier = AnalyticalTier.TIER_2_INFERENTIAL
            confidence = 0.95
            if (
                prior_state is not None
                and inclusion_phrases
                and not _REFINE_CUE_RE.search(query)
                and not _shares_locked_entity_tokens(tuple(inclusion_phrases), locked)
            ):
                topic_pivot = True
            rationale = "Detected multi-arm comparison; routed to Tier 2 inferential extract."
        elif prior_state is None:
            operation = ConversationalOperation.NEW_ANALYSIS
            confidence = 0.96
            rationale = "Initial turn in session; starting NEW_ANALYSIS at state_version=1."
        elif _EXPLICIT_RESET_RE.search(query):
            operation = ConversationalOperation.NEW_ANALYSIS
            topic_pivot = True
            confidence = 0.97
            rationale = "Explicit topic-pivot/reset cue detected."
        elif _BREAKDOWN_RE.search(query) and (
            is_pure_modifier_turn or _shares_locked_entity_tokens(tuple(inclusion_phrases), locked)
        ):
            operation = ConversationalOperation.ADD_BREAKDOWN
            confidence = 0.93
            rationale = (
                f"Detected stratification/temporal breakdown over active cohort "
                f"(dimensions={dims}, granularity={granularity})."
            )
        elif _REFINE_CUE_RE.search(query) or is_pure_modifier_turn:
            operation = ConversationalOperation.REFINE_COHORT
            confidence = 0.92
            rationale = "Detected cohort refinement constraints extending prior C5 state."
        elif _shares_locked_entity_tokens(tuple(inclusion_phrases), locked):
            operation = ConversationalOperation.REFINE_COHORT
            confidence = 0.85
            rationale = "Follow-up query references locked session concept(s)."
        else:
            # Unrelated new clinical entities with zero continuation cues -> Topic-Pivot Reset!
            operation = ConversationalOperation.NEW_ANALYSIS
            topic_pivot = True
            confidence = 0.82 if (inclusion_phrases or outcome_phrase) else 0.55
            rationale = (
                "Topic-pivot reset: introduced new clinical subject disjoint from prior "
                "cohort without refinement or breakdown cues."
            )

        if explicit_operation is None and confidence < 0.70 and self._llm_client is not None:
            llm_resp = self._llm_client.route_intent(
                user_query=query,
                prior_state=prior_state,
            )
            operation = llm_resp.operation
            analytical_tier = llm_resp.analytical_tier
            rationale = f"LLM-assisted routing: {llm_resp.routing_rationale}"
            confidence = 0.85
            used_llm = True
            prompt_tokens = llm_resp.prompt_tokens
            completion_tokens = llm_resp.completion_tokens

        if operation in (
            ConversationalOperation.UNDO_STEP,
            ConversationalOperation.EXPLAIN_PRIOR,
        ):
            # Never pass undo/explain text as clinical phrases
            inclusion_phrases = []
            exclusion_phrases = []
            arm_phrases = []
            complement_arm_indices = ()
            outcome_phrase = None
            is_pure_modifier_turn = False

        decision = IntentRoutingDecision(
            operation=operation,
            analytical_tier=analytical_tier,
            confidence=confidence,
            routing_rationale=rationale,
            requested_granularity=granularity,
            requested_undo_version=undo_ver,
            breakdown_dimensions=dims,
            used_llm=used_llm,
        )
        return TurnDirective(
            routing=decision,
            inclusion_phrases=tuple(inclusion_phrases),
            exclusion_phrases=tuple(exclusion_phrases),
            arm_phrases=tuple(arm_phrases),
            complement_arm_indices=complement_arm_indices,
            outcome_phrase=outcome_phrase,
            min_age=min_age,
            max_age=max_age,
            allowed_gender_concept_ids=genders,
            start_date=start_date,
            end_date=end_date,
            is_pure_modifier_turn=is_pure_modifier_turn,
            topic_pivot_detected=topic_pivot,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


__all__ = [
    "IntentTierRouter",
    "TurnDirective",
]
