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
    r"kaplan[-\s]?meier|survival|time[-\s]?to[-\s]?event|log[-\s]?rank|hazard|"
    r"mann[-\s]?kendall|anomaly|anomalies|mad\s+anomaly|monotonic\s+trend|"
    r"sankey|(?:treatment|drug|medication|therapy|therapeutic|clinical|care)\s+pathways?|"
    r"(?:treatment|drug|medication|therapy|therapeutic|clinical|care)\s+sequences?|"
    r"lines?\s+of\s+therapy|(?:1st|2nd|3rd|first|second|third)[-\s]line|"
    r"odds\s+ratio|risk\s+ratio|relative\s+risk|categorical\s+association|"
    r"association\s+between)\b)",
    re.IGNORECASE,
)
_CATEGORICAL_ASSOC_RE = re.compile(
    r"\b(?:chi[-\s]?square|fisher(?:'s)?\s+exact|odds\s+ratio|"
    r"risk\s+ratio|relative\s+risk|categorical\s+association|association)\b",
    re.IGNORECASE,
)
_MORT_OR_READMIT_RE = re.compile(r"\b(?:mortality|death|deceased|readmissions?)\b", re.IGNORECASE)
_ARM_VS_SPLIT_RE = re.compile(r"\s+(?:\bvs\.(?=\s|$)|\b(?:vs|versus)\b)\s+", re.IGNORECASE)
# Prefer splitting arms on vs./vs/versus before falling back to 'and' so compound cohort
# phrases like "patients with diabetes and hypertension taking metformin vs lisinopril"
# never split on the cohort conjunction "and".
_COMPARE_BETWEEN_VS_RE = re.compile(
    r"(?:compare|difference\s+in|evaluate)?\s*(?P<outcome>.+?)\s+"
    r"\b(?:between|across|among)\b\s+"
    r"(?P<arm_a>.+?)\s+(?:\bvs\.(?=\s|$)|\b(?:vs|versus)\b)\s+(?P<arm_b>.+)$",
    re.IGNORECASE,
)
_COMPARE_BETWEEN_AND_RE = re.compile(
    r"(?:compare|difference\s+in|evaluate)?\s*(?P<outcome>.+?)\s+"
    r"\b(?:between|across|among)\b\s+"
    r"(?P<arm_a>.+?)\s+\band\b\s+(?P<arm_b>.+)$",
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
    r"\b(?:age|aged)\s*(?:>=|at\s+least|over|above|>\s*=)\s*(\d{1,3})(?!,\d)\b|"
    r"\b(?:patients?|adults?|women|men|females?|males?|individuals?|people|persons?)\s+"
    r"(?:over|above|older\s+than)\s+(\d{1,3})(?!,\d)\b|"
    r"\b(?:over|above|older\s+than)\s+(\d{1,3})(?!,\d)(?!\s*(?:mg|ml|mmhg|%|days?|weeks?|months?))\b|"
    r"\b(\d{1,3})\+\s*(?:years|yrs)\b",
    re.IGNORECASE,
)
_AGE_LE_RE = re.compile(
    r"\b(?:age|aged)\s*(?:<=|under|below|at\s+most|<\s*=)\s*(\d{1,3})(?!,\d)\b|"
    r"\b(?:patients?|adults?|women|men|females?|males?|individuals?|people|persons?)\s+"
    r"(?:under|below|younger\s+than)\s+(\d{1,3})(?!,\d)\b|"
    r"\b(?:under|below|younger\s+than)\s+(\d{1,3})(?!,\d)(?!\s*(?:mg|ml|mmhg|%|days?|weeks?|months?))\b",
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
    r"compare\s+|analyze\s+|run\s+|evaluate\s+|perform\s+|detect\s+|"
    r"test\s+|assess\s+|check\s+|examine\s+|"
    r"what\s+is\s+(?:the\s+)?|what\s+are\s+(?:the\s+)?|"
    r"how\s+many\s+|"
    r"restrict\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"filter\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"narrow\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"limit\s+(?:this\s+|that\s+|it\s+|them\s+|the\s+cohort\s+)?to\s+|"
    r"only\s+include\s+|only\s+|"
    r"among\s+(?:them|those|these)\s+)?"
    r"(?:patients?|individuals?|subjects?|people|persons?|cases?|cohort)?\s*"
    r"(?:\b(?:who(?:\s+also)?|also|with|having|have|had|has|are|were|being|"
    r"currently|previously|actively|recently|started|initiated|placed|kept|maintained|"
    r"diagnosed\s+with|take|takes|taking|prescribed|receive|receives|receiving|"
    r"use|uses|using|undergo|undergoes|underwent|undergoing|treated\s+with|"
    r"on|for|of|in)\b\s+)*"
    r"(?:\b(?:a|an|the)\b\s+)?",
    re.IGNORECASE,
)
_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:and|or|on|for|of|in|by|to|from)\s+",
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
    re.compile(r"\b(?:30[-\s]?day\s+)?(?:inpatient\s+)?readmissions?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:kaplan[-\s]?meier|log[-\s]?rank|time[-\s]?to[-\s]?event|"
        r"median\s+survival|survival(?:\s+(?:analysis|curves?|rates?|time))?|"
        r"hazard\s+ratio|mortality(?:\s+rate)?|death\s+rate)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:chi[-\s]?square|fisher(?:'s)?\s+exact|odds\s+ratio|"
        r"relative\s+risk|risk\s+ratio|categorical\s+association|association)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mann[-\s]?kendall(?:\s+(?:trend|test))?|mad\s+anomal(?:y|ies)(?:\s+detection)?|"
        r"anomal(?:y|ies)(?:\s+(?:detection|test|analysis))?|monotonic\s+trend(?:\s+test)?|"
        r"trend\s+(?:and\s+)?anomal(?:y|ies)(?:\s+detection)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:longitudinal\s+)?(?:sankey\s+)?(?:(?:drug|medication|therapy|therapeutic|"
        r"clinical|care)\s+)*treatment\s+(?:pathways?|sequences?)\b|"
        r"\b(?:longitudinal\s+)?(?:sankey\s+)?(?:treatment|drug|medication|therapy|therapeutic|"
        r"clinical|care)\s+(?:pathways?|sequences?)\b|"
        r"\b(?:longitudinal\s+)?sankey(?:\s+(?:diagram|pathways?))?\b|"
        r"\blines?\s+of\s+therapy\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:welch(?:'s)?\s+t[-\s]?test|t[-\s]?test|mann[-\s]?whitney(?:\s+u)?|"
        r"one[-\s]?way\s+anova|anova|kruskal[-\s]?wallis|p[-\s]?value|"
        r"statistically\s+significant)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rate\s+of|prevalence\s+of|incidence\s+of|number\s+of|count\s+of|"
        r"average|mean|median|latest|levels?|values?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:prevalence|incidence)\b", re.IGNORECASE),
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
        "being",
        "have",
        "had",
        "has",
        "currently",
        "previously",
        "actively",
        "recently",
        "started",
        "initiated",
        "placed",
        "kept",
        "maintained",
        "taking",
        "take",
        "takes",
        "prescribed",
        "receiving",
        "receive",
        "receives",
        "using",
        "use",
        "uses",
        "treated",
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
        "test",
        "assess",
        "check",
        "examine",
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
    # Strip demographic/age/statistical modifiers BEFORE wrapper prefixes so phrases like
    # "patients under 30" or "patients over 65" never lose their leading noun before stripping.
    for pat in _MODIFIER_STRIP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r?!.,;:")
    for _ in range(4):
        prev = cleaned
        cleaned = _WRAPPER_PREFIX_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
        cleaned = _LEADING_CONNECTOR_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
        if cleaned == prev:
            break
    for pat in _MODIFIER_STRIP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r?!.,;:")
    for _ in range(4):
        prev = cleaned
        cleaned = _WRAPPER_PREFIX_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
        cleaned = _LEADING_CONNECTOR_RE.sub("", cleaned).strip(" \t\n\r?!.,;:")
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


_CLINICAL_EVENT_SPLIT_RE = re.compile(
    r"\s+\b(?:who\s+(?:also\s+)?(?:had(?:\s+an?)?|developed(?:\s+an?)?|experienced(?:\s+an?)?)|"
    r"had\s+an?|developed(?:\s+an?)?|experienced(?:\s+an?)?)\b\s+",
    re.IGNORECASE,
)
_BOTH_AND_RE = re.compile(r"^\bboth\s+(?P<arm_a>.+?)\s+\band\b\s+(?P<arm_b>.+)$", re.IGNORECASE)
_COND_TO_EXP_SPLIT_RE = re.compile(
    r"\s+(?:,?\s*\bwho\s+(?:are|were)\s+)?(?:\b(?:currently|previously|actively|recently)\s+)?"
    r"\b(?P<prep>on|taking|prescribed|receiving|treated\s+with|using)\b\s+",
    re.IGNORECASE,
)
_ANALYTICAL_ON_HEADS: frozenset[str] = frozenset(
    {
        "trend",
        "trends",
        "anomaly",
        "anomalies",
        "analysis",
        "analyses",
        "test",
        "tests",
        "report",
        "reports",
        "study",
        "studies",
        "data",
        "statistics",
        "rate",
        "rates",
        "effect",
        "effects",
        "impact",
        "impacts",
        "focus",
        "check",
        "checks",
        "detection",
        "monitoring",
        "surveillance",
        "evaluation",
        "assessment",
        "summary",
        "overview",
        "breakdown",
        "review",
        "audit",
    }
)
_ATOMIC_AND_PHRASES_RE = re.compile(
    r"\b(?:nausea\s+and\s+vomiting|signs\s+and\s+symptoms|systolic\s+and\s+diastolic|"
    r"head\s+and\s+neck|acute\s+and\s+chronic|shortness\s+of\s+breath\s+and\s+cough|"
    r"pain\s+and\s+swelling|growth\s+and\s+development|counseling\s+and\s+screening)\b",
    re.IGNORECASE,
)
_COMPOUND_COND_LEFT_RE = re.compile(
    r"\b(?:diabetes|hypertension|disease|disorder|syndrome|failure|asthma|copd|arthritis|"
    r"cancer|carcinoma|pregnancy|dermatitis|migraine|pneumonia|bronchitis|ulcer|colitis|"
    r"hepatitis|nephritis|epilepsy|stroke|cardiomyopathy|anemia)\b",
    re.IGNORECASE,
)
_COMPOUND_QUALIFIER_RIGHT_RE = re.compile(
    r"^(?:neuropath\w*|ketoacidos\w*|nephropath\w*|retinopath\w*|coma|effusion|"
    r"hemorrhage|reduced\s+ejection|preserved\s+ejection|complication\w*|"
    r"manifestation\w*|polyneuropath\w*|ulcer\w*|gangrene|hyperosmolar\w*|"
    r"hypoglycemi\w*|exacerbation|aura)\b",
    re.IGNORECASE,
)


def _split_non_atomic_and(chunk: str) -> list[str]:
    if not re.search(r"\s+\band\b\s+", chunk, flags=re.IGNORECASE):
        return [chunk]
    protected: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        key = f"__ATOMIC_AND_{len(protected)}__"
        protected[key] = match.group(0)
        return key

    masked = _ATOMIC_AND_PHRASES_RE.sub(_mask, chunk)
    raw_parts = re.split(r"\s+\band\b\s+", masked, flags=re.IGNORECASE)
    if len(raw_parts) <= 1:
        return [chunk]
    restored: list[str] = []
    for part in raw_parts:
        for key, orig in protected.items():
            part = part.replace(key, orig)
        cleaned = _clean_clinical_fragment(part)
        if cleaned:
            restored.append(cleaned)
    return restored or [chunk]


def _split_exposure_or_with_pairs(chunk: str) -> list[str]:
    # 1. Condition -> Exposure ("Parkinson disease on levodopa", guarded against "report on X")
    if m_exp := _COND_TO_EXP_SPLIT_RE.search(chunk):
        left_raw = chunk[: m_exp.start()].strip()
        right_raw = chunk[m_exp.end() :].strip()
        left_words = left_raw.split()
        is_analytical_on = (
            m_exp.group("prep").casefold() == "on"
            and left_words
            and left_words[-1].casefold().rstrip(",.;:") in _ANALYTICAL_ON_HEADS
        )
        if not is_analytical_on:
            left = _clean_clinical_fragment(left_raw)
            right = _clean_clinical_fragment(right_raw)
            if left and right:
                out: list[str] = []
                for side in (left, right):
                    out.extend(_split_exposure_or_with_pairs(side))
                return out

    # 2. General X with Y ("warfarin with heart failure"), preserving SNOMED compound conditions
    if m_with := re.search(r"\s+\b(?:with|having|diagnosed\s+with)\b\s+", chunk, re.IGNORECASE):
        left = _clean_clinical_fragment(chunk[: m_with.start()])
        right = _clean_clinical_fragment(chunk[m_with.end() :])
        if left and right:
            is_compound_snomed = bool(
                _COMPOUND_COND_LEFT_RE.search(left) and _COMPOUND_QUALIFIER_RIGHT_RE.match(right)
            )
            if not is_compound_snomed:
                return [*_split_exposure_or_with_pairs(left), *_split_exposure_or_with_pairs(right)]

    return [chunk]


def _split_compound_inclusion_fragment(fragment: str) -> list[str]:
    """Split compound conjunctions, clinical events, and exposure-condition cues cleanly."""
    cleaned_root = _clean_clinical_fragment(fragment)
    if not cleaned_root:
        return []

    raw_chunks: list[str] = []
    if m_both := _BOTH_AND_RE.match(cleaned_root):
        raw_chunks.extend((m_both.group("arm_a"), m_both.group("arm_b")))
    else:
        raw_chunks.append(cleaned_root)

    pieces: list[str] = []
    seen: set[str] = set()
    for chunk in raw_chunks:
        parts = _CLINICAL_EVENT_SPLIT_RE.split(chunk, maxsplit=1)
        if len(parts) == 2:
            left = _clean_clinical_fragment(parts[0])
            right = _clean_clinical_fragment(parts[1])
            sub_candidates = [left, right] if (left and right) else [chunk]
        else:
            sub_candidates = [chunk]

        for sub in sub_candidates:
            for and_part in _split_non_atomic_and(sub):
                for leaf in _split_exposure_or_with_pairs(and_part):
                    cleaned = _clean_clinical_fragment(leaf)
                    if cleaned:
                        k = cleaned.casefold()
                        if k not in seen:
                            seen.add(k)
                            pieces.append(cleaned)
    return pieces


def _split_arm_segments(raw_arm_a: str, raw_arm_b: str) -> list[str]:
    """Expand 2-arm or 3+-arm comparison clauses ('A, B, and C' or 'A vs B vs C')."""
    segments: list[str] = []
    for raw_part in (raw_arm_a, raw_arm_b):
        for vs_chunk in _ARM_VS_SPLIT_RE.split(raw_part.strip()):
            chunk = vs_chunk.strip(" \t\n\r?!.;:")
            if not chunk:
                continue
            if "," in chunk:
                for sub in chunk.split(","):
                    cleaned_sub = sub.strip(" \t\n\r?!.;:")
                    if cleaned_sub:
                        segments.append(cleaned_sub)
            else:
                segments.append(chunk)
    return segments


def _decompose_comparison_arm_text(
    raw_arm_a: str,
    raw_arm_b: str,
) -> tuple[list[str], list[str], tuple[int, ...]]:
    """Decompose shared cohort criteria, 2+ positive arms, and complement arms."""
    shared_inclusions: list[str] = []
    complement_indices: list[int] = []
    arms: list[str] = []

    raw_segments = _split_arm_segments(raw_arm_a, raw_arm_b)
    if len(raw_segments) < 2:
        return shared_inclusions, arms, ()

    for idx, raw_seg in enumerate(raw_segments):
        seg = raw_seg.strip(" \t\n\r?!.,;:")
        if idx > 0 and _GENERIC_COMPLEMENT_ARM_RE.match(seg):
            if arms:
                arms.append(arms[0])
                complement_indices.append(len(arms) - 1)
            continue
        if idx > 0 and (m_neg := _NEGATED_ARM_RE.match(seg)):
            target_raw = m_neg.group("target").strip(" \t\n\r?!.,;:")
            if target_raw.casefold() in {"it", "them", "this", "that"}:
                arm_clean = arms[0] if arms else ""
            else:
                arm_clean = _clean_clinical_fragment(target_raw) or (arms[0] if arms else "")
            if arm_clean:
                arms.append(arm_clean)
                complement_indices.append(len(arms) - 1)
            continue

        arm_clean = ""
        if m_split := _ARM_COHORT_SPLIT_RE.match(seg):
            raw_cohort = m_split.group("cohort")
            # Support compound shared cohort criteria ("diabetes and hypertension")
            for sub_cohort in re.split(r"\s+\band\b\s+", raw_cohort, flags=re.IGNORECASE):
                cohort_part = _clean_clinical_fragment(sub_cohort)
                if cohort_part and cohort_part not in shared_inclusions:
                    shared_inclusions.append(cohort_part)
            arm_clean = _clean_clinical_fragment(m_split.group("arm"))
        if not arm_clean:
            arm_clean = _clean_clinical_fragment(seg)
        if arm_clean:
            arms.append(arm_clean)

    if len(arms) < 2:
        return shared_inclusions, [], ()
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

        matched_between_and = False
        if m := _COMPARE_BETWEEN_VS_RE.search(query):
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
        elif m := _COMPARE_BETWEEN_AND_RE.search(query):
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
                matched_between_and = True
        elif m := _COMPARE_SIMPLE_VS_RE.search(query):
            shared_inc, arms, comp_idx = _decompose_comparison_arm_text(
                m.group("arm_a"), m.group("arm_b")
            )
            if arms:
                inclusion_phrases.extend(shared_inc)
                arm_phrases.extend(arms)
                complement_arm_indices = comp_idx

        # HIGH-03: For categorical "association between X and Y" (2 entities, no explicit
        # outcome_phrase, no mortality/readmission cue), route X (vs Not on X) as exposure
        # and Y as outcome_phrase rather than silently substituting mortality.
        if (
            matched_between_and
            and _CATEGORICAL_ASSOC_RE.search(query)
            and outcome_phrase is None
            and len(arm_phrases) == 2
            and not complement_arm_indices
            and not _MORT_OR_READMIT_RE.search(query)
        ):
            exposure_phrase, target_outcome = arm_phrases[0], arm_phrases[1]
            arm_phrases = [exposure_phrase, exposure_phrase]
            complement_arm_indices = (1,)
            outcome_phrase = target_outcome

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
                for inc_piece in _split_compound_inclusion_fragment(residual):
                    inclusion_phrases.append(inc_piece)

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
