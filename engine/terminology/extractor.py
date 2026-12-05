"""Stage 1: Proximity-based clinical entity extractor, acronym expander, and homonyms."""

from __future__ import annotations

import re
from dataclasses import dataclass

from engine.contracts import OMOPDomain

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"^[\s,.;:!?()\[\]\"']+|[\s,.;:!?()\[\]\"']+$")

# Unambiguous biomedical acronyms & clinical shorthands mapped to (canonical_query, domain, panel)
ACRONYM_EXPANSIONS: dict[str, tuple[str, OMOPDomain | None, str | None]] = {
    "bp": ("blood pressure", OMOPDomain.MEASUREMENT, "blood_pressure"),
    "blood pressure": ("blood pressure", OMOPDomain.MEASUREMENT, "blood_pressure"),
    "sbp": ("Systolic blood pressure", OMOPDomain.MEASUREMENT, None),
    "dbp": ("Diastolic blood pressure", OMOPDomain.MEASUREMENT, None),
    "lipid panel": ("lipid panel", OMOPDomain.MEASUREMENT, "lipid_panel"),
    "cholesterol panel": ("lipid panel", OMOPDomain.MEASUREMENT, "lipid_panel"),
    "lipids": ("lipid panel", OMOPDomain.MEASUREMENT, "lipid_panel"),
    "htn": ("Essential hypertension", OMOPDomain.CONDITION, None),
    "t2dm": ("Type 2 diabetes mellitus", OMOPDomain.CONDITION, None),
    "dm2": ("Type 2 diabetes mellitus", OMOPDomain.CONDITION, None),
    "t2d": ("Type 2 diabetes mellitus", OMOPDomain.CONDITION, None),
    "t1dm": ("Type 1 diabetes mellitus", OMOPDomain.CONDITION, None),
    "dm1": ("Type 1 diabetes mellitus", OMOPDomain.CONDITION, None),
    "t1d": ("Type 1 diabetes mellitus", OMOPDomain.CONDITION, None),
    "a1c": ("Hemoglobin A1c/Hemoglobin.total in Blood", OMOPDomain.MEASUREMENT, None),
    "hba1c": ("Hemoglobin A1c/Hemoglobin.total in Blood", OMOPDomain.MEASUREMENT, None),
    "hemoglobin a1c": ("Hemoglobin A1c/Hemoglobin.total in Blood", OMOPDomain.MEASUREMENT, None),
    "ldl": (
        "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "ldl-c": (
        "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "hdl": (
        "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "hdl-c": (
        "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "total cholesterol": (
        "Cholesterol [Mass/volume] in Serum or Plasma",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "triglycerides": (
        "Triglyceride [Mass/volume] in Serum or Plasma",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "bmi": ("Body mass index (BMI) [Ratio]", OMOPDomain.MEASUREMENT, None),
    "body mass index": ("Body mass index (BMI) [Ratio]", OMOPDomain.MEASUREMENT, None),
    "egfr": (
        "Glomerular filtration rate [Volume Rate/Area] in Serum, Plasma or Blood by "
        "Creatinine-based formula (MDRD)/1.73 sq M",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "gfr": (
        "Glomerular filtration rate [Volume Rate/Area] in Serum, Plasma or Blood by "
        "Creatinine-based formula (MDRD)/1.73 sq M",
        OMOPDomain.MEASUREMENT,
        None,
    ),
    "creatinine": ("Creatinine [Mass/volume] in Blood", OMOPDomain.MEASUREMENT, None),
    "ckd": ("Chronic kidney disease", OMOPDomain.CONDITION, None),
    "copd": ("Chronic obstructive lung disease", OMOPDomain.CONDITION, None),
    "chf": ("Congestive heart failure", OMOPDomain.CONDITION, None),
    "mi": ("Myocardial infarction", OMOPDomain.CONDITION, None),
    "afib": ("Atrial fibrillation", OMOPDomain.CONDITION, None),
    "statin": ("HMG CoA reductase inhibitors", OMOPDomain.DRUG, None),
    "statins": ("HMG CoA reductase inhibitors", OMOPDomain.DRUG, None),
    "opioid": ("OPIOIDS", OMOPDomain.DRUG, None),
    "opioids": ("OPIOIDS", OMOPDomain.DRUG, None),
    "flu shot": (
        "Influenza, split virus, trivalent, injectable, preservative free",
        OMOPDomain.DRUG,
        None,
    ),
    "flu vaccine": (
        "Influenza, split virus, trivalent, injectable, preservative free",
        OMOPDomain.DRUG,
        None,
    ),
    "acei": ("ACE inhibitors, plain", OMOPDomain.DRUG, None),
    "ace inhibitor": ("ACE inhibitors, plain", OMOPDomain.DRUG, None),
    "ace inhibitors": ("ACE inhibitors, plain", OMOPDomain.DRUG, None),
    "arb": ("Angiotensin II receptor blockers (ARBs), plain", OMOPDomain.DRUG, None),
    "arbs": ("Angiotensin II receptor blockers (ARBs), plain", OMOPDomain.DRUG, None),
    "beta blocker": ("Beta blocking agents", OMOPDomain.DRUG, None),
    "beta blockers": ("Beta blocking agents", OMOPDomain.DRUG, None),
}

# H-3: Exact true anticoagulant ATC 4th codes (explicitly excludes B01AC antiplatelets & B01AD)
EXACT_ATC_CLASS_SHORTCUTS: dict[str, tuple[str, ...]] = {
    "anticoagulant": ("B01AA", "B01AB", "B01AE", "B01AF"),
    "anticoagulants": ("B01AA", "B01AB", "B01AE", "B01AF"),
    "blood thinner": ("B01AA", "B01AB", "B01AE", "B01AF"),
    "blood thinners": ("B01AA", "B01AB", "B01AE", "B01AF"),
}

# H-2: Administrative modifier suffixes stripped after recording any domain cue they carry
_ADMIN_SUFFIX_DOMAINS: tuple[tuple[re.Pattern[str], OMOPDomain | None], ...] = (
    (
        re.compile(
            r"\s+\b(prescriptions?|medications?|drugs?|agents?|therapy|therapies|"
            r"treatment|treatments|regimen|regimens)\b$",
            re.IGNORECASE,
        ),
        OMOPDomain.DRUG,
    ),
    (
        re.compile(
            r"\s+\b(tests?|labs?|levels?|readings?|values?|measurements?)\b$",
            re.IGNORECASE,
        ),
        OMOPDomain.MEASUREMENT,
    ),
)

# Clinical homonyms: acronym -> tuple of (candidate_term, domain, context_cue_regex)
# M-7: Removed generic "diagnosed" bias toward Pulmonary Embolism.
HOMONYM_DISAMBIGUATION_RULES: dict[str, tuple[tuple[str, OMOPDomain, re.Pattern[str]], ...]] = {
    "pe": (
        (
            "Pulmonary embolism",
            OMOPDomain.CONDITION,
            re.compile(
                r"\b(anticoagulant\w*|blood thinner\w*|heparin|warfarin|apixaban|rivaroxaban|"
                r"enoxaparin|clot\w*|dvt|thromb\w*|embol\w*|dyspnea|shortness of breath|"
                r"chest pain)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Pre-eclampsia",
            OMOPDomain.CONDITION,
            re.compile(
                r"\b(pregnan\w*|obstetric|maternal|gestation\w*|proteinuria)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Physical examination",
            OMOPDomain.PROCEDURE,
            re.compile(
                r"\b(exam\w*|checkup|underwent|routine visit|physical)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    "ms": (
        (
            "Multiple sclerosis",
            OMOPDomain.CONDITION,
            re.compile(
                r"\b(neurolog\w*|demyelinat\w*|relaps\w*|csf|lesion\w*|mri|sclerosis)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "morphine",
            OMOPDomain.DRUG,
            re.compile(
                r"\b(pain|opioid|analgesic|prescribed|taking|dose|mg|injection|sulfate)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Mitral valve stenosis",
            OMOPDomain.CONDITION,
            re.compile(
                r"\b(valve|mitral|murmur|cardiac|cardiolog\w*|echocardiogram|heart)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    "ra": (
        (
            "Rheumatoid arthritis",
            OMOPDomain.CONDITION,
            re.compile(
                r"\b(joint\w*|arthritis|methotrexate|autoimmune|rheumatolog\w*|dmard\w*)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "Room air",
            OMOPDomain.OBSERVATION,
            re.compile(r"\b(oxygen|spo2|saturation|ventilation|breathing)\b", re.IGNORECASE),
        ),
    ),
    "pd": (
        (
            "Parkinson's disease",
            OMOPDomain.CONDITION,
            re.compile(r"\b(tremor|levodopa|carbidopa|neurolog\w*|dopamine)\b", re.IGNORECASE),
        ),
        (
            "Peritoneal dialysis",
            OMOPDomain.PROCEDURE,
            re.compile(r"\b(dialysis|renal|kidney|esrd|catheter|nephrolog\w*)\b", re.IGNORECASE),
        ),
    ),
    "cp": (
        (
            "Chest pain",
            OMOPDomain.CONDITION,
            re.compile(r"\b(angina|cardiac|ekg|ecg|troponin|emergency|er|heart)\b", re.IGNORECASE),
        ),
        (
            "Cerebral palsy",
            OMOPDomain.CONDITION,
            re.compile(r"\b(pediatric|spastic|congenital|neurodevelop\w*|motor)\b", re.IGNORECASE),
        ),
    ),
}

_HOMONYM_TOKEN_RE = re.compile(r"\b(pe|ms|ra|pd|cp)\b", re.IGNORECASE)

# Analytical/statistical head nouns where "on <condition>" is NOT a drug exposure cue
_ANALYTICAL_ON_NOUNS: frozenset[str] = frozenset(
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
_NON_DRUG_ON_TARGETS_RE = re.compile(
    r"\b(?:hemodialysis|dialysis|hemofiltration|mechanical\s+ventilation|ventilation|"
    r"oxygen(?:\s+therapy)?|ecmo|life\s+support|cpap|bipap)\b",
    re.IGNORECASE,
)
_ON_CUE_RE = re.compile(r"\bon\b", re.IGNORECASE)

_GRAIN_LEVEL_COMPOUND_RE = re.compile(
    r"\b(?:patient|person|cohort|visit|encounter|row|record|clinic|facility|site)"
    r"[-\s]+levels?\b",
    re.IGNORECASE,
)

# Predicate cues scored by token-distance proximity within clause boundaries (H-1)
_PREDICATE_DOMAIN_PATTERNS: tuple[tuple[OMOPDomain, re.Pattern[str]], ...] = (
    (
        OMOPDomain.DRUG,
        re.compile(
            r"\b(prescribed|prescriptions?|taking|treated with|receiving|administered|"
            r"medication\w*|drug\w*|therapy|regimen|dispensed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        OMOPDomain.MEASUREMENT,
        re.compile(
            r"\b(level\w*|lab\w*|test\w*|average|mean|median|reading\w*|"
            r"value\w*|measurement\w*|panel|ratio|concentration|score)\b",
            re.IGNORECASE,
        ),
    ),
    (
        OMOPDomain.PROCEDURE,
        re.compile(
            r"\b(underwent|undergoing|procedure\w*|surgery|surgical|operation|biopsy|"
            r"screening|colonoscopy|imaging|resection|catheterization)\b",
            re.IGNORECASE,
        ),
    ),
    (
        OMOPDomain.OBSERVATION,
        re.compile(
            r"\b(allergic to|allergy|allergies|smoking status|smoker|tobacco|social history)\b",
            re.IGNORECASE,
        ),
    ),
    (
        OMOPDomain.CONDITION,
        re.compile(
            r"\b(diagnosed with|diagnosis of|history of|suffering from|prevalence of|"
            r"incidence of|complication\w*|disorder\w*|disease\w*|patients with|with)\b",
            re.IGNORECASE,
        ),
    ),
)

# Clear non-clinical / out-of-scope domain signals (triggers clean ABSTAIN gate)
_OUT_OF_SCOPE_PATTERN = re.compile(
    r"\b(stock price|share price|market cap|ticker|earnings|bitcoin|crypto|"
    r"weather|forecast|recipe|movie showtime|football score|election result|exchange rate)\b",
    re.IGNORECASE,
)

# Clause/conjunction splitters keeping predicate prefixes attached to the following clause
_CLAUSE_BOUNDARY_RE = re.compile(
    r"\b(?:with|on|taking|prescribed|diagnosed with|who underwent|undergoing|"
    r"receiving|treated with|having|had\s+a|had\s+an|developed|experienced|"
    r"and|or|versus|vs\.?|compared to|for)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(
    r"\b(?:with|on|taking|prescribed|diagnosed with|who underwent|undergoing|"
    r"receiving|treated with|having|had\s+a|had\s+an|developed|experienced|"
    r"and|versus|vs\.?|compared to)\b",
    re.IGNORECASE,
)

_LEAD_NOISE_RE = re.compile(
    r"^(?:show|list|find|get|count|compare|calculate|plot|what is|what are|"
    r"how many|please|can|could|do|does|did|who|are|is|was|were|be|being|been|"
    r"currently|previously|actively|recently|also|those|not|"
    r"patients?|cohort|women|men|adults?|children|individuals?|subjects?|"
    r"smokers?|nonsmokers?|signs?|symptoms?|cases?|controls?|both|have|had|"
    r"adult|pediatric|female|male|the|a|an|of|in|for|on|their|average|mean|median|"
    r"latest|recent|history of|diagnosis of|prevalence of|incidence of|rate of|"
    r"level of|levels of)\b[\s,:-]*",
    re.IGNORECASE,
)

_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+\b(?:(?:are|is)\s+there|do\s+we\s+have|that\s+exist|exist(?:s)?|"
    r"(?:in|across|for)\s+each\s+(?:clinic|care\s+site|facility|hospital|site)|"
    r"(?:by|per)\s+(?:clinic|care\s+site|facility|hospital|site|"
    r"age(?:\s*band)?|sex|gender|race|month|quarter|year)s?)\b.*$|"
    r"\s+\b(?:patients?|individuals?|people|persons?)\b$)",
    re.IGNORECASE,
)

_STOP_NOUNS: frozenset[str] = frozenset(
    {
        "patients",
        "patient",
        "cohort",
        "people",
        "women",
        "men",
        "adults",
        "adult",
        "children",
        "individuals",
        "subjects",
        "smokers",
        "nonsmokers",
        "signs",
        "symptoms",
        "cases",
        "controls",
        "who",
        "are",
        "is",
        "was",
        "were",
        "be",
        "being",
        "been",
        "currently",
        "previously",
        "actively",
        "recently",
        "also",
        "those",
        "not",
        "do",
        "does",
        "did",
        "can",
        "could",
        "please",
    }
)


def _is_analytical_on(text: str, on_start: int) -> bool:
    """Return True when 'on' at `on_start` follows an analytical/statistical noun."""
    prefix_tokens = re.findall(r"[A-Za-z0-9]+", text[:on_start])
    if not prefix_tokens:
        return False
    return prefix_tokens[-1].casefold() in _ANALYTICAL_ON_NOUNS


def _split_clauses_with_offsets(context_text: str) -> list[tuple[int, str]]:
    """Split context_text into (start_offset, clause_text) keeping 'on' analytical uses intact."""
    cut_points: list[int] = [0]
    for m in _CLAUSE_BOUNDARY_RE.finditer(context_text):
        if m.group(0).casefold() == "on" and _is_analytical_on(context_text, m.start()):
            continue
        if m.start() > cut_points[-1]:
            cut_points.append(m.start())
    cut_points.append(len(context_text))
    clauses: list[tuple[int, str]] = []
    for start, end in zip(cut_points[:-1], cut_points[1:], strict=True):
        raw = context_text[start:end]
        stripped = raw.strip()
        if stripped:
            leading_ws = len(raw) - len(raw.lstrip())
            clauses.append((start + leading_ws, stripped))
    return clauses


def _split_sentences_respecting_on(text: str) -> list[str]:
    """Split query text across clause connectors while keeping analytical 'on' intact."""
    parts: list[str] = []
    last = 0
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        if m.group(0).casefold() == "on" and _is_analytical_on(text, m.start()):
            continue
        parts.append(text[last : m.start()])
        last = m.end()
    parts.append(text[last:])
    return parts


@dataclass(frozen=True, slots=True)
class ExtractedEntity:
    """Normalized clinical entity span produced by Stage 1 extraction."""

    raw_span: str
    canonical_query: str
    inferred_domain: OMOPDomain | None
    context_text: str
    is_homonym_ambiguous: bool = False
    homonym_expansions: tuple[tuple[str, OMOPDomain], ...] = ()
    composite_panel_key: str | None = None
    atc_class_codes: tuple[str, ...] = ()
    is_out_of_scope: bool = False


def normalize_phrase(text: str) -> str:
    """Normalize whitespace and surrounding punctuation for deterministic matching/caching."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    cleaned = _PUNCT_STRIP_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _strip_admin_suffix(span: str) -> tuple[str, OMOPDomain | None]:
    """Strip trailing administrative modifiers ('prescriptions', 'therapy', 'levels') safely."""
    current = span
    suffix_domain: OMOPDomain | None = None
    for suffix_re, dom in _ADMIN_SUFFIX_DOMAINS:
        if suffix_re.search(current):
            stripped = normalize_phrase(suffix_re.sub("", current))
            if stripped:
                current = stripped
                suffix_domain = dom
                break
    return current, suffix_domain


def infer_domain_from_context(
    span: str,
    context_text: str,
    explicit_domain: OMOPDomain | None = None,
) -> OMOPDomain | None:
    """Infer target OMOP domain by clause-bounded token proximity (never fixed DRUG priority)."""
    if explicit_domain is not None:
        return explicit_domain

    cleaned_span = normalize_phrase(span)
    lowered_span = cleaned_span.casefold()
    if lowered_span in ACRONYM_EXPANSIONS:
        _, known_domain, _ = ACRONYM_EXPANSIONS[lowered_span]
        if known_domain is not None:
            return known_domain
    if lowered_span in EXACT_ATC_CLASS_SHORTCUTS:
        return OMOPDomain.DRUG

    _, suffix_domain = _strip_admin_suffix(cleaned_span)
    if suffix_domain is not None:
        return suffix_domain

    # Strip grain-level compounds (e.g., "patient-level") so "level" never triggers MEASUREMENT.
    sanitized_context = _GRAIN_LEVEL_COMPOUND_RE.sub(" ", context_text)

    # Find the local clause containing `span` so predicates from adjacent clauses do not bleed over.
    clauses = _split_clauses_with_offsets(sanitized_context)
    target_offset = 0
    target_clause = cleaned_span
    span_re = re.compile(rf"\b{re.escape(cleaned_span)}\b", re.IGNORECASE)
    for offset, clause in clauses:
        if span_re.search(clause):
            target_offset = offset
            target_clause = clause
            break

    span_match = span_re.search(target_clause)
    if span_match is None:
        return None

    # Measure minimum character/token distance from every matched predicate cue in the SAME clause
    span_start, span_end = span_match.span()
    best_distance: int | None = None
    best_domain: OMOPDomain | None = None

    for domain, pattern in _PREDICATE_DOMAIN_PATTERNS:
        for cue in pattern.finditer(target_clause):
            c_start, c_end = cue.span()
            if c_end <= span_start:
                gap = len(target_clause[c_end:span_start].split())
            elif c_start >= span_end:
                gap = len(target_clause[span_end:c_start].split())
            else:
                gap = 0
            # Only bind predicates within 4 tokens in the same clause
            if gap <= 4 and (best_distance is None or gap < best_distance):
                best_distance = gap
                best_domain = domain

    # Evaluate guarded "on <X>" drug cue separately from analytical nouns & non-drug procedures
    if not _NON_DRUG_ON_TARGETS_RE.search(cleaned_span):
        for on_cue in _ON_CUE_RE.finditer(target_clause):
            c_start, c_end = on_cue.span()
            if c_end > span_start:
                continue
            gap = len(target_clause[c_end:span_start].split())
            if (
                gap <= 4
                and not _is_analytical_on(sanitized_context, target_offset + c_start)
                and (best_distance is None or gap < best_distance)
            ):
                best_distance = gap
                best_domain = OMOPDomain.DRUG

    return best_domain


def analyze_entity_span(
    span: str,
    *,
    context_text: str | None = None,
    domain_hint: OMOPDomain | None = None,
) -> ExtractedEntity:
    """Expand acronyms, resolve context-disambiguated homonyms, and infer domain for one span."""
    raw_clean = normalize_phrase(span)
    ctx = normalize_phrase(context_text) if context_text is not None else raw_clean

    if not raw_clean:
        return ExtractedEntity(
            raw_span="",
            canonical_query="",
            inferred_domain=domain_hint,
            context_text=ctx,
            is_out_of_scope=True,
        )

    if _OUT_OF_SCOPE_PATTERN.search(raw_clean) or _OUT_OF_SCOPE_PATTERN.search(ctx):
        return ExtractedEntity(
            raw_span=raw_clean,
            canonical_query=raw_clean,
            inferred_domain=domain_hint,
            context_text=ctx,
            is_out_of_scope=True,
        )

    # 1. Strip administrative suffixes ("opioid prescriptions" -> "opioid", "statin therapy")
    stripped_core, suffix_domain = _strip_admin_suffix(raw_clean)
    core_lowered = stripped_core.casefold()
    is_direct_lookup = (
        core_lowered in ACRONYM_EXPANSIONS
        or core_lowered in EXACT_ATC_CLASS_SHORTCUTS
        or core_lowered in HOMONYM_DISAMBIGUATION_RULES
    )
    if not is_direct_lookup:
        edge_cleaned = _strip_edge_noise(raw_clean)
        if edge_cleaned and edge_cleaned != raw_clean:
            raw_clean = edge_cleaned
            stripped_core, suffix_domain = _strip_admin_suffix(raw_clean)
            core_lowered = stripped_core.casefold()

    # 2. Exact or embedded clinical homonym check (e.g., "PE" or "PE during pregnancy")
    homonym_key: str | None = None
    if core_lowered in HOMONYM_DISAMBIGUATION_RULES:
        homonym_key = core_lowered
    else:
        token_match = _HOMONYM_TOKEN_RE.search(stripped_core)
        if token_match and len(stripped_core.split()) <= 5:
            homonym_key = token_match.group(1).casefold()

    if homonym_key is not None:
        rules = HOMONYM_DISAMBIGUATION_RULES[homonym_key]
        matched_rules = [
            (term, dom)
            for term, dom, cue_re in rules
            if cue_re.search(ctx) and (domain_hint is None or domain_hint == dom)
        ]
        if len(matched_rules) == 1:
            resolved_term, resolved_dom = matched_rules[0]
            return ExtractedEntity(
                raw_span=raw_clean,
                canonical_query=resolved_term,
                inferred_domain=domain_hint or resolved_dom,
                context_text=ctx,
                is_homonym_ambiguous=False,
            )

        if domain_hint is not None:
            dom_matches = [(term, dom) for term, dom, _ in rules if dom == domain_hint]
            if len(dom_matches) == 1:
                resolved_term, resolved_dom = dom_matches[0]
                return ExtractedEntity(
                    raw_span=raw_clean,
                    canonical_query=resolved_term,
                    inferred_domain=resolved_dom,
                    context_text=ctx,
                    is_homonym_ambiguous=False,
                )

        # Bare or unresolved homonym (never mark long clinical phrases ambiguous if not bare/cued)
        if core_lowered == homonym_key:
            return ExtractedEntity(
                raw_span=raw_clean,
                canonical_query=raw_clean,
                inferred_domain=domain_hint,
                context_text=ctx,
                is_homonym_ambiguous=True,
                homonym_expansions=tuple((term, dom) for term, dom, _ in rules),
            )

    # 3. Exact true anticoagulant ATC class shortcut (H-3)
    if core_lowered in EXACT_ATC_CLASS_SHORTCUTS:
        return ExtractedEntity(
            raw_span=raw_clean,
            canonical_query=stripped_core,
            inferred_domain=domain_hint or OMOPDomain.DRUG,
            context_text=ctx,
            atc_class_codes=EXACT_ATC_CLASS_SHORTCUTS[core_lowered],
        )

    # 4. Exact acronym / clinical shorthand expansion
    if core_lowered in ACRONYM_EXPANSIONS:
        canonical_query, known_domain, panel_key = ACRONYM_EXPANSIONS[core_lowered]
        return ExtractedEntity(
            raw_span=raw_clean,
            canonical_query=canonical_query,
            inferred_domain=domain_hint or known_domain or suffix_domain,
            context_text=ctx,
            composite_panel_key=panel_key,
        )

    # 5. Inline acronym replacement inside multi-word phrases (e.g., "elevated A1C", "HTN")
    tokens = stripped_core.split()
    expanded_tokens: list[str] = []
    inferred_from_token: OMOPDomain | None = None
    panel_key: str | None = None
    for tok in tokens:
        tok_low = tok.casefold()
        if tok_low in ACRONYM_EXPANSIONS and len(tok_low) <= 6:
            exp_text, exp_dom, exp_panel = ACRONYM_EXPANSIONS[tok_low]
            expanded_tokens.append(exp_text)
            if inferred_from_token is None and exp_dom is not None:
                inferred_from_token = exp_dom
            if panel_key is None and exp_panel is not None:
                panel_key = exp_panel
        else:
            expanded_tokens.append(tok)

    canonical_query = " ".join(expanded_tokens)
    inferred_domain = infer_domain_from_context(
        raw_clean,
        ctx,
        explicit_domain=domain_hint or suffix_domain or inferred_from_token,
    )
    return ExtractedEntity(
        raw_span=raw_clean,
        canonical_query=canonical_query,
        inferred_domain=inferred_domain,
        context_text=ctx,
        composite_panel_key=panel_key,
    )


def _strip_leading_noise(fragment: str) -> str:
    current = normalize_phrase(fragment)
    while current:
        updated = _LEAD_NOISE_RE.sub("", current).strip()
        updated = normalize_phrase(updated)
        if updated == current:
            break
        current = updated
    return current


def _strip_edge_noise(fragment: str) -> str:
    current = normalize_phrase(fragment)
    for _ in range(4):
        prev = current
        current = _strip_leading_noise(current)
        if not current:
            break
        updated = normalize_phrase(_TRAILING_NOISE_RE.sub("", current))
        if updated and updated.casefold() not in _STOP_NOUNS:
            current = updated
        if current == prev:
            break
    return current


def extract_clinical_entities(
    query_text: str,
    *,
    domain_hint: OMOPDomain | None = None,
) -> tuple[ExtractedEntity, ...]:
    """Extract one or more clinical entity spans from a natural-language query or direct phrase."""
    cleaned_query = normalize_phrase(query_text)
    if not cleaned_query:
        return ()

    if _OUT_OF_SCOPE_PATTERN.search(cleaned_query):
        return (
            ExtractedEntity(
                raw_span=cleaned_query,
                canonical_query=cleaned_query,
                inferred_domain=domain_hint,
                context_text=cleaned_query,
                is_out_of_scope=True,
            ),
        )

    stripped_core, _ = _strip_admin_suffix(cleaned_query)
    lowered = stripped_core.casefold()
    raw_parts = _split_sentences_respecting_on(cleaned_query)
    # Direct acronym, homonym, ATC shortcut, or concise clinical phrase without active clause splits
    if (
        lowered in ACRONYM_EXPANSIONS
        or lowered in EXACT_ATC_CLASS_SHORTCUTS
        or lowered in HOMONYM_DISAMBIGUATION_RULES
        or len(raw_parts) <= 1
    ):
        stripped = _strip_edge_noise(cleaned_query) or cleaned_query
        return (
            analyze_entity_span(
                stripped,
                context_text=cleaned_query,
                domain_hint=domain_hint,
            ),
        )
    entities: list[ExtractedEntity] = []
    seen_spans: set[str] = set()
    for part in raw_parts:
        candidate = _strip_edge_noise(part)
        if not candidate or candidate.casefold() in _STOP_NOUNS:
            continue
        key = candidate.casefold()
        if key in seen_spans:
            continue
        seen_spans.add(key)
        entities.append(
            analyze_entity_span(
                candidate,
                context_text=cleaned_query,
                domain_hint=domain_hint,
            )
        )

    if not entities:
        return (
            analyze_entity_span(
                cleaned_query,
                context_text=cleaned_query,
                domain_hint=domain_hint,
            ),
        )
    return tuple(entities)
