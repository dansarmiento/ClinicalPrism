"""Subsystem 4b: Post-Synthesis Deterministic Numerical Consistency Auditor."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from engine.contracts import (
    ConceptSetContract,
    OMOPDomain,
    SessionCohortState,
    SQLSafetyExecutionReceipt,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)
from engine.presentation.types import (
    ChartRoutingDecision,
    NumericalAuditReport,
    PresentationConfig,
    ProfileAnalysis,
)

_P_EXPR_RE = re.compile(
    r"\bp(?:-value)?\s*(?:(<=|>=|<|>|=|≤|≥|:)|(?:of|is|was|equals?)\b)\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?!\w)",
    re.IGNORECASE,
)
_P_SMALL_CELL_RE = re.compile(
    r"\bp(?:-value)?\s*(?:(?:<=|>=|<|>|=|≤|≥|:)|(?:of|is|was|equals?)\b)\s*"
    r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?",
    re.IGNORECASE,
)
_SIGNIFICANCE_CLAIM_RE = re.compile(
    r"\b(?:statistically\s+significant(?:ly)?|"
    r"statistical\s+significance|"
    r"significant\s+(?:difference|association|trend|increase|decrease|elevation|reduction)|"
    r"significantly\s+(?:higher|lower|greater|less|different|associated)|"
    r"difference\b[^.;,]{0,40}\b(?:was|is|were|are)\s+(?:statistically\s+)?significant)\b",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[,;:.!?]|\b(?:although|though|while|but|yet|however|despite)\b",
    re.IGNORECASE,
)
_DIRECT_NEGATION_TAIL_RE = re.compile(
    r"(?:\b(?:not|never|neither)\s+(?:(?:"
    r"reach(?:ed|es|ing)?|show(?:ed|n|s|ing)?|demonstrate(?:d|s)?|exhibit(?:ed|s)?|"
    r"observe(?:d|s)?|find|found|achieve(?:d|s)?|yield(?:ed|s)?|indicate(?:d|s)?|"
    r"reveal(?:ed|s)?|detect(?:ed)?|establish(?:ed)?|provide|have|has|had|"
    r"be|is|was|were|any|a|an|the)\s+){0,3}"
    r"|\bno\s+(?:(?:reach(?:ed)?|show(?:n)?|any|clear|evidence\s+of)\s+)?"
    r"|\bnon-?)\s*$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_YM_DATE_RE = re.compile(r"\b(\d{4})-(0[1-9]|1[0-2])\b")
_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–—]\s*((?:19|20)\d{2})\b")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-])?"
    r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?(%)?(?![0-9_])"
)


@dataclass(frozen=True, slots=True)
class AllowedNumericLedger:
    """Authoritative ground-truth numeric, date, and structural span ledger."""

    exact_ints: frozenset[int]
    all_floats: tuple[float, ...]
    p_values: tuple[float, ...]
    small_cell_blocked: bool
    allowed_iso_dates: frozenset[str]
    allowed_year_months: frozenset[str]
    allowed_years: frozenset[int]
    verbatim_masked_spans: tuple[str, ...]
    allowed_ordinal_labels: tuple[str, ...]
    has_ci: bool
    has_readmission_30d: bool
    has_pathway: bool
    has_drug_pathway_context: bool
    has_egfr_bsa_context: bool
    has_2x2: bool
    has_top_n: bool
    top_n_val: int
    state_version: int | None

    def summary_text(self) -> str:
        """Compact summary of authorized values for bounded LLM repair prompts."""
        ints_preview = ", ".join(str(x) for x in sorted(self.exact_ints)[:30])
        floats_preview = ", ".join(f"{x:.6g}" for x in sorted(set(self.all_floats))[:30])
        p_preview = (
            "SUPPRESSED (SMALL_CELL_BLOCKED)"
            if self.small_cell_blocked
            else ", ".join(f"{p:.6g}" for p in self.p_values)
        )
        return (
            f"exact_ints=[{ints_preview}]; "
            f"floats=[{floats_preview}]; "
            f"p_values=[{p_preview}]; "
            f"years={sorted(self.allowed_years)}"
        )


def _add_temporal_strings(
    raw_items: Sequence[str],
    iso_dates: set[str],
    year_months: set[str],
    years: set[int],
) -> None:
    for item in raw_items:
        text = item.strip()
        if not text:
            continue
        for m in _ISO_DATE_RE.finditer(text):
            iso_dates.add(m.group(0))
            year_months.add(f"{m.group(1)}-{m.group(2)}")
            years.add(int(m.group(1)))
        for m in _YM_DATE_RE.finditer(text):
            year_months.add(m.group(0))
            years.add(int(m.group(1)))
        if re.fullmatch(r"(?:19|20)\d{2}", text):
            years.add(int(text))


def build_allowed_ledger(
    *,
    analysis: ProfileAnalysis | None,
    decision: ChartRoutingDecision | None,
    statistical_results: Sequence[StatisticalComputeResult],
    concept_sets: Sequence[ConceptSetContract],
    cohort_state: SessionCohortState | None,
    sql_receipts: Sequence[SQLSafetyExecutionReceipt],
    user_query: str = "",
    plan_mode_hint: str | None = None,
    config: PresentationConfig | None = None,
) -> AllowedNumericLedger:
    """Build deterministic AllowedNumericLedger strictly from grounded artifacts."""
    cfg = config or PresentationConfig()
    exact_ints: set[int] = set()
    floats_set: set[float] = set()
    p_values: list[float] = []
    iso_dates: set[str] = set()
    year_months: set[str] = set()
    years: set[int] = set()
    masked_spans: set[str] = set()
    ordinal_labels: set[str] = set()
    grounded_unit_ids: set[int] = set()
    saw_173_in_cells = False

    def _add_num(val: int | float | None) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, int):
            exact_ints.add(val)
            floats_set.add(float(val))
            return
        fv = float(val)
        if math.isfinite(fv):
            floats_set.add(fv)
            if fv.is_integer():
                exact_ints.add(int(fv))

    if analysis is not None:
        prof = analysis.profile
        exact_ints.update({prof.row_count, prof.column_count})
        if prof.homogeneous_unit_concept_id is not None:
            grounded_unit_ids.add(prof.homogeneous_unit_concept_id)
        for col in prof.columns:
            exact_ints.update({col.null_count, col.distinct_count})
            _add_num(col.null_rate)
            if col.unit_concept_id is not None:
                exact_ints.add(col.unit_concept_id)
                grounded_unit_ids.add(col.unit_concept_id)
            if any(ch.isalpha() for ch in col.name) and any(ch.isdigit() for ch in col.name):
                masked_spans.add(col.name)
                masked_spans.add(col.name.replace("_", " "))
        for unit_lbl in analysis.unit_labels_by_column.values():
            if unit_lbl.casefold() in {"per 1,000", "per 100"} or (
                any(ch.isalpha() for ch in unit_lbl) and any(ch.isdigit() for ch in unit_lbl)
            ):
                masked_spans.add(unit_lbl)
        if (
            analysis.resolved_unit_label
            and any(ch.isalpha() for ch in analysis.resolved_unit_label)
            and any(ch.isdigit() for ch in analysis.resolved_unit_label)
        ):
            masked_spans.add(analysis.resolved_unit_label)
        for dig in prof.pre_computed_numeric_digest:
            _add_num(dig.min_value)
            _add_num(dig.max_value)
            _add_num(dig.delta)
            if dig.share_pct is not None:
                fv_pct = float(dig.share_pct)
                if math.isfinite(fv_pct):
                    floats_set.add(fv_pct)
        for row in analysis.normalized_rows:
            for item in row:
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    _add_num(item)
                elif isinstance(item, str) and item.strip():
                    s = item.strip()
                    if "1.73" in s:
                        saw_173_in_cells = True
                    if any(ch.isalpha() for ch in s):
                        masked_spans.add(s)
                    elif re.fullmatch(r"(?:\d+\s*[-–]\s*\d+|\d+\+)", s):
                        ordinal_labels.add(s)
        for c_sum in analysis.column_sums.values():
            _add_num(c_sum)
        for cat_sum in analysis.category_summaries:
            _add_num(cat_sum.top_value)
            _add_num(cat_sum.bottom_value)
            _add_num(cat_sum.total_sum)
        _add_temporal_strings(analysis.temporal_values, iso_dates, year_months, years)
        _add_temporal_strings(analysis.missing_calendar_months, iso_dates, year_months, years)

    if decision is not None and decision.top_n_binned:
        _add_num(decision.other_bucket_sum)
        if decision.other_bucket_count > 0:
            exact_ints.add(decision.other_bucket_count)

    for stat in statistical_results:
        group_n_sum = 0
        for g in stat.group_summaries:
            exact_ints.add(g.n)
            group_n_sum += g.n
            for num in (g.median, g.iqr, g.mean, g.sd):
                _add_num(num)
            g_lbl = g.group_label.strip()
            if any(ch.isalpha() for ch in g_lbl):
                masked_spans.add(g_lbl)
            elif re.fullmatch(r"(?:\d+\s*[-–]\s*\d+|\d+\+)", g_lbl):
                ordinal_labels.add(g_lbl)
        exact_ints.add(group_n_sum)
        exact_ints.add(len(stat.group_summaries))
        _add_num(stat.test_statistic)
        if stat.effect_size is not None:
            _add_num(stat.effect_size.value)
        if stat.ci_95 is not None:
            _add_num(stat.ci_95.lower)
            _add_num(stat.ci_95.upper)
        if stat.raw_p_value is not None:
            _add_num(stat.raw_p_value)
            p_values.append(float(stat.raw_p_value))
        if stat.fdr_adjusted_p_value is not None:
            _add_num(stat.fdr_adjusted_p_value)
            p_values.append(float(stat.fdr_adjusted_p_value))
        for pa in stat.plotting_arrays:
            for xv in pa.x_values:
                if isinstance(xv, (int, float)) and not isinstance(xv, bool):
                    _add_num(xv)
                elif isinstance(xv, str) and xv.strip():
                    _add_temporal_strings((xv,), iso_dates, year_months, years)
                    if any(ch.isalpha() for ch in xv):
                        masked_spans.add(xv.strip())
            for arr in (pa.y_values, pa.lower_ci, pa.upper_ci):
                for item in arr:
                    _add_num(item)

    for cs in concept_sets:
        exact_ints.add(cs.matched_distinct_person_count)
        exact_ints.add(cs.resolved_descendant_count)
        if cs.dominant_unit_concept_id is not None:
            exact_ints.add(cs.dominant_unit_concept_id)
            grounded_unit_ids.add(cs.dominant_unit_concept_id)
        for cid in cs.excluded_concept_ids:
            exact_ints.add(cid)
        if any(ch.isalpha() for ch in cs.entity_span):
            masked_spans.add(cs.entity_span.strip())
        for item in cs.concepts:
            exact_ints.add(item.concept_id)
            if any(ch.isalpha() for ch in item.concept_name):
                masked_spans.add(item.concept_name.strip())

    state_version: int | None = None
    if cohort_state is not None:
        state_version = cohort_state.state_version
        exact_ints.add(cohort_state.state_version)
        exact_ints.add(len(cohort_state.inclusion_criteria))
        exact_ints.add(len(cohort_state.exclusion_criteria))
        exact_ints.add(len(cohort_state.comparison_arms))
        if cohort_state.parent_version is not None:
            exact_ints.add(cohort_state.parent_version)
        if cohort_state.active_unit_concept_id is not None:
            exact_ints.add(cohort_state.active_unit_concept_id)
            grounded_unit_ids.add(cohort_state.active_unit_concept_id)
        demo = cohort_state.base_population.demographics
        if demo.min_age is not None:
            exact_ints.add(demo.min_age)
        if demo.max_age is not None:
            exact_ints.add(demo.max_age)
        bounds = cohort_state.base_population.date_bounds
        if bounds.start_date is not None:
            s_iso = bounds.start_date.isoformat()
            iso_dates.add(s_iso)
            year_months.add(s_iso[:7])
            years.add(bounds.start_date.year)
        if bounds.end_date is not None:
            e_iso = bounds.end_date.isoformat()
            iso_dates.add(e_iso)
            year_months.add(e_iso[:7])
            years.add(bounds.end_date.year)
        if cohort_state.index_event_anchor is not None:
            exact_ints.add(cohort_state.index_event_anchor.lookback_days)
            exact_ints.add(cohort_state.index_event_anchor.followup_days)
        for crit in (*cohort_state.inclusion_criteria, *cohort_state.exclusion_criteria):
            if any(ch.isalpha() for ch in crit.label):
                masked_spans.add(crit.label.strip())
        for arm in cohort_state.comparison_arms:
            if any(ch.isalpha() for ch in arm.label):
                masked_spans.add(arm.label.strip())

    exact_ints.add(len(sql_receipts))
    include_row_limit = analysis is not None and analysis.profile.truncated
    for rcpt in sql_receipts:
        exact_ints.add(rcpt.row_count)
        if include_row_limit:
            exact_ints.add(rcpt.enforced_row_limit)
        exact_ints.add(rcpt.attempt_number)

    small_cell_blocked = any(
        StatGuardrail.SMALL_CELL_BLOCKED in s.guardrails for s in statistical_results
    )
    has_ci = any(
        s.ci_95 is not None or any(bool(pa.lower_ci) for pa in s.plotting_arrays)
        for s in statistical_results
    )
    has_readmission_30d = (
        "readmission" in user_query.casefold()
        or "30-day" in user_query.casefold()
        or plan_mode_hint == "READMISSION_RATE"
    )
    has_pathway = any(s.test_family == StatTestFamily.SANKEY_PATHWAY for s in statistical_results)
    has_drug_c4 = any(
        item.domain_id == OMOPDomain.DRUG and not item.is_excluded
        for cs in concept_sets
        for item in cs.concepts
    )
    has_drug_pathway_context = (
        has_pathway
        or has_drug_c4
        or (plan_mode_hint is not None and "pathway" in plan_mode_hint.casefold())
        or "pathway" in user_query.casefold()
    )
    has_egfr_bsa_context = (
        9117 in grounded_unit_ids
        or saw_173_in_cells
        or any(
            "1.73" in item.concept_name
            for cs in concept_sets
            for item in cs.concepts
            if not item.is_excluded
        )
        or any("1.73" in cs.entity_span for cs in concept_sets)
        or (
            analysis is not None
            and (
                (
                    analysis.resolved_unit_label is not None
                    and "1.73" in analysis.resolved_unit_label
                )
                or any("1.73" in u for u in analysis.unit_labels_by_column.values())
            )
        )
    )
    has_2x2 = any(
        pa.series_name == "risk_metrics" for s in statistical_results for pa in s.plotting_arrays
    )
    has_top_n = bool(decision is not None and decision.top_n_binned)

    return AllowedNumericLedger(
        exact_ints=frozenset(exact_ints),
        all_floats=tuple(sorted(floats_set)),
        p_values=tuple(p_values),
        small_cell_blocked=small_cell_blocked,
        allowed_iso_dates=frozenset(iso_dates),
        allowed_year_months=frozenset(year_months),
        allowed_years=frozenset(years),
        verbatim_masked_spans=tuple(sorted(masked_spans, key=len, reverse=True)),
        allowed_ordinal_labels=tuple(sorted(ordinal_labels, key=len, reverse=True)),
        has_ci=has_ci,
        has_readmission_30d=has_readmission_30d,
        has_pathway=has_pathway,
        has_drug_pathway_context=has_drug_pathway_context,
        has_egfr_bsa_context=has_egfr_bsa_context,
        has_2x2=has_2x2,
        has_top_n=has_top_n,
        top_n_val=cfg.top_n_categories,
        state_version=state_version,
    )


def _same_sign(a: float, b: float) -> bool:
    if a == 0.0 or b == 0.0:
        return math.isclose(a, b, abs_tol=1e-12)
    return (a < 0.0) == (b < 0.0)


def _matches_float_with_tol(val: float, tol: float, candidates: Sequence[float]) -> bool:
    for c in candidates:
        if not _same_sign(val, c):
            continue
        if abs(val - c) <= tol:
            return True
    return False


def _mask_minimal_structural_tokens(text: str, ledger: AllowedNumericLedger) -> str:
    masked = text
    for span in ledger.verbatim_masked_spans:
        escaped = re.escape(span)
        masked = re.sub(
            rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_]|,\d|\.\d)",
            lambda m: " " * len(m.group(0)),
            masked,
            flags=re.IGNORECASE,
        )
    for ord_lbl in ledger.allowed_ordinal_labels:
        escaped_ord = re.escape(ord_lbl)
        masked = re.sub(
            rf"(?<![A-Za-z0-9_.+-]){escaped_ord}(?![A-Za-z0-9_.,+\-])",
            lambda m: " " * len(m.group(0)),
            masked,
            flags=re.IGNORECASE,
        )

    patterns: list[str] = [
        r"\bn\s*<\s*10\b",
        r"\bn\s*<\s*30\b",
        r"\bOMOP\s+CDM\s+v5\.4\b",
    ]
    if ledger.has_ci:
        patterns.append(r"\b95%\s*(?:CI|confidence\s+interval|Wilson\s+CI|Greenwood\s+CI)\b")
    if ledger.has_readmission_30d:
        patterns.append(r"\b30-day\b")
    if ledger.has_pathway:
        patterns.append(r"\bL[123]:")
    if ledger.has_drug_pathway_context:
        patterns.append(r"\b(?:1st|2nd|3rd)-line\b")
    if ledger.has_egfr_bsa_context:
        patterns.append(r"(?<![A-Za-z0-9_.])(?:mL/min/)?1\.73\s*(?:m2|m²|sq\s*m)(?![A-Za-z0-9_])")
    if ledger.has_2x2:
        patterns.append(r"\b2\s*[x×]\s*2\b")
    if ledger.has_top_n:
        patterns.append(rf"\bTop-{ledger.top_n_val}\b")
    if ledger.state_version is not None:
        patterns.append(rf"\bv{ledger.state_version}\b")

    for pat in patterns:
        masked = re.sub(pat, lambda m: " " * len(m.group(0)), masked, flags=re.IGNORECASE)
    return masked


def _clause_tail_before_match(text: str, start_idx: int) -> str:
    raw_prefix = text[max(0, start_idx - 60) : start_idx]
    last_boundary_end = 0
    for b_match in _CLAUSE_BOUNDARY_RE.finditer(raw_prefix):
        last_boundary_end = b_match.end()
    return raw_prefix[last_boundary_end:]


def audit_narrative_numbers(
    summary_markdown: str,
    ledger: AllowedNumericLedger,
) -> NumericalAuditReport:
    """Deterministically verify every number, sign, date, and p-value in Block 1 prose."""
    text = summary_markdown.replace("\u2212", "-")
    extracted: list[str] = []
    ungrounded: list[str] = []
    violations: list[str] = []

    # 1. Hard SMALL_CELL_BLOCKED veto on p-value expressions & affirmative significance claims
    if ledger.small_cell_blocked:
        for m in _P_SMALL_CELL_RE.finditer(text):
            tok = m.group(0).strip()
            extracted.append(tok)
            ungrounded.append(tok)
            violations.append(
                f"SMALL_CELL_BLOCKED violation: prose cited suppressed p-value '{tok}'."
            )
        for m in _SIGNIFICANCE_CLAIM_RE.finditer(text):
            clause_prefix = _clause_tail_before_match(text, m.start())
            if not _DIRECT_NEGATION_TAIL_RE.search(clause_prefix):
                claim = m.group(0).strip()
                ungrounded.append(claim)
                violations.append(
                    f"SMALL_CELL_BLOCKED violation: prose made significance claim '{claim}'."
                )

    work = _mask_minimal_structural_tokens(text, ledger)

    # 2. Extract and verify p-value expressions (e.g., p < 0.001, p = 0.014, p-value of 0.04)
    def _handle_p_match(match: re.Match[str]) -> str:
        raw_expr = match.group(0).strip()
        raw_op = match.group(1)
        op = "=" if raw_op in (None, ":") else {"≤": "<=", "≥": ">="}.get(raw_op, raw_op)
        val_str = match.group(2)
        extracted.append(raw_expr)
        val = float(val_str)
        if ledger.small_cell_blocked:
            if raw_expr not in ungrounded:
                ungrounded.append(raw_expr)
            return " " * len(match.group(0))
        if not ledger.p_values:
            ungrounded.append(raw_expr)
            violations.append(f"Ungrounded p-value expression '{raw_expr}': no C7 p-value exists.")
            return " " * len(match.group(0))
        if op == "<":
            ok = any(0.0 <= pv < val for pv in ledger.p_values)
        elif op == "<=":
            ok = any(0.0 <= pv <= val for pv in ledger.p_values)
        elif op == ">":
            ok = any(pv > val for pv in ledger.p_values)
        elif op == ">=":
            ok = any(pv >= val for pv in ledger.p_values)
        else:
            frac = val_str.split(".")[1] if "." in val_str and "e" not in val_str.lower() else ""
            d = len(frac)
            if "e" in val_str.lower():
                mant, exp_s = val_str.lower().split("e")
                m_frac = len(mant.split(".")[1]) if "." in mant else 0
                d = max(0, m_frac - int(exp_s))
            tol = 0.5 * (10.0 ** (-d)) + 1e-9
            ok = _matches_float_with_tol(val, tol, ledger.p_values)
        if not ok:
            ungrounded.append(raw_expr)
            violations.append(
                f"Ungrounded p-value expression '{raw_expr}' against C7 p-values {ledger.p_values}."
            )
        return " " * len(match.group(0))

    work = _P_EXPR_RE.sub(_handle_p_match, work)

    # 3. Extract and verify ISO dates, YYYY-MM, and YYYY-YYYY ranges
    def _handle_iso_date(match: re.Match[str]) -> str:
        tok = match.group(0)
        extracted.append(tok)
        if tok not in ledger.allowed_iso_dates:
            ungrounded.append(tok)
            violations.append(f"Ungrounded ISO date '{tok}'.")
        return " " * len(tok)

    work = _ISO_DATE_RE.sub(_handle_iso_date, work)

    def _handle_ym_date(match: re.Match[str]) -> str:
        tok = match.group(0)
        extracted.append(tok)
        if tok not in ledger.allowed_year_months:
            ungrounded.append(tok)
            violations.append(f"Ungrounded calendar month '{tok}'.")
        return " " * len(tok)

    work = _YM_DATE_RE.sub(_handle_ym_date, work)

    def _handle_year_range(match: re.Match[str]) -> str:
        y1_s, y2_s = match.group(1), match.group(2)
        y1, y2 = int(y1_s), int(y2_s)
        extracted.extend((y1_s, y2_s))
        for ys, yv in ((y1_s, y1), (y2_s, y2)):
            if yv not in ledger.allowed_years and yv not in ledger.exact_ints:
                ungrounded.append(ys)
                violations.append(f"Ungrounded year '{ys}' in range '{match.group(0)}'.")
        return " " * len(match.group(0))

    work = _YEAR_RANGE_RE.sub(_handle_year_range, work)

    # 4. Extract and verify all remaining numeric tokens (sign-strict, exact ints, half-ULP floats)
    for m in _NUMERIC_TOKEN_RE.finditer(work):
        sign_s = m.group(1) or ""
        int_s = m.group(2).replace(",", "")
        frac_s = m.group(3)
        exp_s = m.group(4)
        pct_s = m.group(5) or ""
        raw_tok = m.group(0).strip()
        extracted.append(raw_tok)

        num_str = f"{sign_s}{int_s}"
        if frac_s is not None:
            num_str += f".{frac_s}"
        if exp_s is not None:
            num_str += f"e{exp_s}"

        val = float(num_str)
        if not math.isfinite(val):
            ungrounded.append(raw_tok)
            violations.append(f"Non-finite numeric token '{raw_tok}'.")
            continue

        # Effective decimal places for half-ULP tolerance
        d = len(frac_s) if frac_s is not None else 0
        if exp_s is not None:
            d = max(0, d - int(exp_s))

        if pct_s == "%":
            tol_direct = 0.5 * (10.0 ** (-d)) + 1e-7
            tol_prop = 0.5 * (10.0 ** (-(d + 2))) + 1e-9
            matched = _matches_float_with_tol(val, tol_direct, ledger.all_floats) or (
                _matches_float_with_tol(
                    val / 100.0,
                    tol_prop,
                    [f for f in ledger.all_floats if -1.0 <= f <= 1.0],
                )
            )
            if not matched and d == 0 and val.is_integer():
                matched = int(val) in ledger.exact_ints
        elif frac_s is None and exp_s is None:
            # Plain integer token: exact equality against exact_ints or allowed_years
            iv = int(val)
            matched = (iv in ledger.exact_ints) or (sign_s == "" and iv in ledger.allowed_years)
        else:
            tol = 0.5 * (10.0 ** (-d)) + 1e-7
            matched = _matches_float_with_tol(val, tol, ledger.all_floats)
            if not matched and val.is_integer():
                matched = int(val) in ledger.exact_ints

        if not matched:
            ungrounded.append(raw_tok)
            violations.append(f"Ungrounded numeric token '{raw_tok}'.")

    return NumericalAuditReport(
        passed=(len(violations) == 0),
        extracted_tokens=tuple(extracted),
        ungrounded_tokens=tuple(dict.fromkeys(ungrounded)),
        violations=tuple(violations),
    )


__all__ = [
    "AllowedNumericLedger",
    "audit_narrative_numbers",
    "build_allowed_ledger",
]
