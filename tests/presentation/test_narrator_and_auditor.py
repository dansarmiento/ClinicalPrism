"""Unit tests for Subsystem 4: 3-Beat Grounded Narrator & Numerical Consistency Auditor."""

from __future__ import annotations

from datetime import date

import pytest

from engine.contracts import (
    DateWindow,
    GroundedConceptItem,
    GroupSummaryStats,
    OMOPDomain,
    ResponseStatus,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
)
from engine.presentation import (
    FALLBACK_AUDIT_CAVEAT,
    LLMNarrativeResponse,
    NarrativeSynthesisMode,
    PresentationConfig,
    PresentationRequest,
    ScriptedPresentationLLMClient,
    assemble_trimodal_response,
    audit_narrative_numbers,
    build_allowed_ledger,
    profile_tabular_result,
)
from tests.contracts.fixtures import DUMMY_HASH, make_c4, make_c5, make_c6, make_c7


def _ledger_fixture(*, small_cell_blocked: bool = False):
    c5 = make_c5().model_copy(
        update={
            "base_population": make_c5().base_population.model_copy(
                update={
                    "date_bounds": DateWindow(
                        start_date=date(2020, 1, 1), end_date=date(2026, 12, 1)
                    )
                }
            )
        }
    )
    c7 = StatisticalComputeResult(
        compute_id="stat-aud",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.WELCH_T_TEST,
        parametric_assumption_rationale="Welch",
        group_summaries=(
            GroupSummaryStats(group_label="Metformin", n=420, mean=7.2, sd=0.8),
            GroupSummaryStats(
                group_label="Control",
                n=8 if small_cell_blocked else 380,
                mean=7.7,
                sd=0.95,
            ),
        ),
        test_statistic=None if small_cell_blocked else -8.02,
        effect_size=(None if small_cell_blocked else {"metric_name": "cohens_d", "value": -0.0687}),
        ci_95=None if small_cell_blocked else {"lower": -0.215, "upper": 0.078},
        raw_p_value=None if small_cell_blocked else 0.0143,
        fdr_adjusted_p_value=None if small_cell_blocked else 0.0002,
        guardrails=(
            (StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL)
            if small_cell_blocked
            else (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)
        ),
    )
    analysis = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_name", "patient_count", "proportion"),
        rows=(("Type 2 diabetes mellitus", 11804, 0.1254),),
        concept_sets=(make_c4(),),
        cohort_state=c5,
    )
    return build_allowed_ledger(
        analysis=analysis,
        decision=None,
        statistical_results=(c7,),
        concept_sets=(make_c4(),),
        cohort_state=c5,
        sql_receipts=(make_c6().model_copy(update={"enforced_row_limit": 5000}),),
        user_query="30-day readmission for Type 2 diabetes mellitus",
    )


def test_auditor_accepts_grounded_formats_dates_sci_notation_and_percentages() -> None:
    ledger = _ledger_fixture(small_cell_blocked=False)
    prose = (
        "Among 11,804 patients with Type 2 diabetes mellitus during 2020-2026 "
        "(proportion 12.5%), Metformin (n=420) vs Control (n=380) showed effect "
        "-0.0687 (95% CI [-0.215, 0.078]), raw p = 1.43e-02, FDR p < 0.001."
    )
    rep = audit_narrative_numbers(prose, ledger)
    assert rep.passed is True, rep.violations


@pytest.mark.parametrize(
    "bad_prose",
    [
        "Metformin arm had 421 patients.",  # off-by-1 integer
        "Effect size was +0.0687 in the cohort.",  # sign flip (+ vs -)
        "There were 10 patients in the subgroup.",  # 10 not masked by n < 10
        "Readmission occurred in 30% of patients.",  # 30% not masked by 30-day
        "Observed cohort spanned 2019-2026.",  # 2019 outside 2020-2026
        "Result was statistically significant (p < 0.0001).",  # p = 0.0002 is NOT < 0.0001
        "Mean HbA1c reached 8.4%.",  # hallucinated decimal
    ],
)
def test_auditor_rejects_ungrounded_numbers_sign_flips_and_bad_p_bounds(bad_prose: str) -> None:
    ledger = _ledger_fixture(small_cell_blocked=False)
    rep = audit_narrative_numbers(bad_prose, ledger)
    assert rep.passed is False
    assert rep.ungrounded_tokens


def test_auditor_enforces_hard_small_cell_blocked_veto() -> None:
    ledger = _ledger_fixture(small_cell_blocked=True)

    assert audit_narrative_numbers(
        "Control arm had n=8 (n < 10; p-value suppressed).", ledger
    ).passed
    assert not audit_narrative_numbers("Control arm had n=8 with p = 0.03.", ledger).passed
    assert not audit_narrative_numbers("Control arm had n=8 with p < 0.05.", ledger).passed
    assert not audit_narrative_numbers(
        "Control arm had n=8 showing a statistically significant difference.", ledger
    ).passed


def test_auditor_allows_per_1000_column_names_without_whitelisting_bare_1000() -> None:
    """Schema column names like incidence_per_1000_py mask cleanly while bare 1000 still fails."""
    analysis = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("incident_cases", "total_person_years", "incidence_per_1000_py"),
        rows=((120, 40000.0, 3.0),),
    )
    ledger = build_allowed_ledger(
        analysis=analysis,
        decision=None,
        statistical_results=(),
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6().model_copy(update={"enforced_row_limit": 5000}),),
        user_query="What is the new-onset incidence per 1,000 person-years?",
    )
    ok_prose = (
        "Returned incident cases=120; total person years=40,000; "
        "incidence per 1000 py=3 (per 1,000)."
    )
    assert audit_narrative_numbers(ok_prose, ledger).passed is True
    assert audit_narrative_numbers("There were 1000 incident cases.", ledger).passed is False


def test_narrator_deterministic_three_beats_and_llm_repair_and_fallback() -> None:
    c7 = make_c7()
    base_req = PresentationRequest(
        response_id="resp-n",
        trace_id="trace-n",
        session_id="sess-n",
        turn_index=0,
        user_query="Compare HbA1c between Metformin and Sulfonylurea",
        status=ResponseStatus.SUCCESS,
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6().model_copy(update={"enforced_row_limit": 5000}),),
        statistical_results=(c7,),
        config=PresentationConfig(narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK),
    )

    # 1. Clean grounded LLM narrative passes without repair
    llm_ok = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown=(
                    "Metformin (n=420, mean 7.2) had lower HbA1c than Sulfonylurea "
                    "(n=380, mean 7.7), Cohen's d -0.57 (95% CI [-0.71, -0.43]), p < 0.001."
                ),
                prompt_tokens=100,
                completion_tokens=40,
            )
        ]
    )
    res_ok = assemble_trimodal_response(base_req, llm_client=llm_ok)
    assert res_ok.envelope.narrative.numerical_auditor_passed is True
    assert llm_ok.synthesize_calls == 1
    assert llm_ok.repair_calls == 0
    assert res_ok.used_deterministic_fallback is False
    assert res_ok.envelope.telemetry.prompt_tokens == 100

    # 2. Ungrounded initial LLM -> 1-pass repair succeeds
    llm_repaired = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown="Metformin had 999 patients with mean HbA1c 7.2.",
                prompt_tokens=100,
                completion_tokens=30,
            )
        ],
        repair_responses=[
            LLMNarrativeResponse(
                summary_markdown=(
                    "Metformin (n=420) showed mean HbA1c 7.2 vs Sulfonylurea (n=380, 7.7)."
                ),
                prompt_tokens=80,
                completion_tokens=25,
            )
        ],
    )
    res_rep = assemble_trimodal_response(base_req, llm_client=llm_repaired)
    assert res_rep.envelope.narrative.numerical_auditor_passed is True
    assert llm_repaired.repair_calls == 1
    assert "999" in llm_repaired.seen_ungrounded_tokens[0]
    assert res_rep.used_deterministic_fallback is False
    assert res_rep.envelope.telemetry.prompt_tokens == 180

    # 3. Failed repair -> fail-closed deterministic fallback + caveat banner
    llm_fail = ScriptedPresentationLLMClient(
        synthesize_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort included 999 patients.",
                prompt_tokens=90,
                completion_tokens=20,
            )
        ],
        repair_responses=[
            LLMNarrativeResponse(
                summary_markdown="Cohort still had 888 patients.",
                prompt_tokens=70,
                completion_tokens=20,
            )
        ],
    )
    res_fb = assemble_trimodal_response(base_req, llm_client=llm_fail)
    assert res_fb.used_deterministic_fallback is True
    assert res_fb.envelope.narrative.numerical_auditor_passed is True
    assert FALLBACK_AUDIT_CAVEAT in res_fb.envelope.narrative.caveat_banners
    assert "**Direct Answer:**" in res_fb.envelope.narrative.summary_markdown
    assert "**Key Findings & Caveats:**" in res_fb.envelope.narrative.summary_markdown
    assert "**Suggested Follow-Ups:**" in res_fb.envelope.narrative.summary_markdown


def test_auditor_remediation_small_cell_clause_scoping_signs_units_and_ledger_hygiene() -> None:
    """Prove fixes for CRITICAL-01, CRITICAL-02, and CRITICAL-03."""
    # CRITICAL-01: SMALL_CELL_BLOCKED verbal p-values & clause-scoped significance claims
    blocked_ledger = _ledger_fixture(small_cell_blocked=True)
    # Force an integer/float like 0.04 to test verbal p-value veto even if present
    ledger_with_p_val = build_allowed_ledger(
        analysis=profile_tabular_result(
            query_hash=DUMMY_HASH,
            column_names=("condition_name", "patient_count"),
            rows=(("Type 2 diabetes mellitus", 42), ("Hypertension", 8)),
        ),
        decision=None,
        statistical_results=(
            StatisticalComputeResult(
                compute_id="stat-sc",
                query_hash=DUMMY_HASH,
                test_family=StatTestFamily.WELCH_T_TEST,
                parametric_assumption_rationale="Welch",
                group_summaries=(
                    GroupSummaryStats(group_label="Metformin", n=42, mean=0.04),
                    GroupSummaryStats(group_label="Furosemide", n=8, mean=7.7),
                ),
                guardrails=(
                    StatGuardrail.SMALL_CELL_BLOCKED,
                    StatGuardrail.OBSERVATIONAL_NON_CAUSAL,
                ),
            ),
        ),
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6().model_copy(update={"enforced_row_limit": 5000}),),
    )
    assert not audit_narrative_numbers(
        "Observed p-value of 0.04 between arms.", ledger_with_p_val
    ).passed
    for bad_sig in (
        "With no missing data, arms showed a statistically significant difference.",
        "With no missing data arms showed a statistically significant difference.",
        "Although p-values are suppressed, a significant difference was observed.",
        "The difference between Metformin and Control was significant.",
        "Findings achieved statistical significance.",
    ):
        rep_sig = audit_narrative_numbers(bad_sig, blocked_ledger)
        assert rep_sig.passed is False, f"Expected veto for: {bad_sig}"

    for ok_neg in (
        "There was no statistically significant difference between arms.",
        "Results were not statistically significant.",
        "Comparison did not reach statistical significance.",
        "Hypothesis testing is omitted; no statistically significant difference is claimed.",
        "Control arm (n=8): non-significant difference noted (p-value suppressed).",
    ):
        rep_ok = audit_narrative_numbers(ok_neg, blocked_ledger)
        assert rep_ok.passed is True, (
            f"False positive on negated claim '{ok_neg}': {rep_ok.violations}"
        )

    # CRITICAL-02: markdown signs, Unicode minus, unit-attached nums, & verbal/strict p-values
    open_ledger = _ledger_fixture(small_cell_blocked=False)
    assert audit_narrative_numbers('Effect was **-0.0687** ("−0.0687").', open_ledger).passed
    assert not audit_narrative_numbers("Effect was **+0.0687**.", open_ledger).passed
    assert not audit_narrative_numbers("Effect was 0.0687.", open_ledger).passed
    assert not audit_narrative_numbers("Follow-up lasted 90d.", open_ledger).passed
    assert not audit_narrative_numbers("Subgroup reached 421pts.", open_ledger).passed
    assert not audit_narrative_numbers("Mean SBP was 140mmHg.", open_ledger).passed
    assert audit_narrative_numbers("Metformin had 420pts.", open_ledger).passed
    assert audit_narrative_numbers("Raw p-value = 0.0143.", open_ledger).passed
    assert not audit_narrative_numbers("Result had p-value < 0.0002.", open_ledger).passed
    single_p_ledger = build_allowed_ledger(
        analysis=profile_tabular_result(
            query_hash=DUMMY_HASH,
            column_names=("condition_name", "patient_count"),
            rows=(("Hypertension", 42), ("Diabetes", 38)),
        ),
        decision=None,
        statistical_results=(
            StatisticalComputeResult(
                compute_id="stat-p04",
                query_hash=DUMMY_HASH,
                test_family=StatTestFamily.WELCH_T_TEST,
                parametric_assumption_rationale="Welch",
                group_summaries=(
                    GroupSummaryStats(group_label="Arm A", n=42, mean=7.2, sd=0.8),
                    GroupSummaryStats(group_label="Arm B", n=38, mean=7.6, sd=0.9),
                ),
                test_statistic=-2.09,
                effect_size={"metric_name": "cohens_d", "value": -0.47},
                ci_95={"lower": -0.92, "upper": -0.02},
                raw_p_value=0.04,
                guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
            ),
        ),
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
    )
    assert audit_narrative_numbers("Result had p-value = 0.04.", single_p_ledger).passed
    assert audit_narrative_numbers("Result had p-value < 0.05.", single_p_ledger).passed
    assert not audit_narrative_numbers("Result had p-value < 0.01.", single_p_ledger).passed
    assert not audit_narrative_numbers("Result had p-value < 0.04.", single_p_ledger).passed

    # CRITICAL-03: per-1,000 denominator masking, single-row share_pct omission, untruncated limit
    rate_analysis = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("incident_cases", "incidence_per_1000_py"),
        rows=((120, 3.0),),
    )
    assert rate_analysis.profile.pre_computed_numeric_digest[0].share_pct is None
    rate_ledger = build_allowed_ledger(
        analysis=rate_analysis,
        decision=None,
        statistical_results=(),
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6().model_copy(update={"enforced_row_limit": 5000}),),
    )
    assert not audit_narrative_numbers("Rate was 3 per 1,000,000.", rate_ledger).passed
    assert not audit_narrative_numbers("Rate was 3 per 100.", rate_ledger).passed
    assert not audit_narrative_numbers("Cohort had 100 patients.", rate_ledger).passed
    assert not audit_narrative_numbers("Cohort had 5,000 patients.", rate_ledger).passed

    # Multi-row additive table still grounds 50% in floats without adding share_pct=50 to exact_ints
    two_row = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("age_band", "patient_count"),
        rows=(("0-17", 5), ("18-34", 5)),
    )
    two_ledger = build_allowed_ledger(
        analysis=two_row,
        decision=None,
        statistical_results=(),
        concept_sets=(make_c4(),),
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
    )
    assert audit_narrative_numbers("Top share reached 50%.", two_ledger).passed
    assert not audit_narrative_numbers("Hospital admitted 50 patients.", two_ledger).passed


def test_auditor_ucum_alpha_guard_and_gated_pathway_egfr_tokens() -> None:
    """Prove CRITICAL-NEW-01 (pure-numeric UCUM guard) & HIGH-NEW-01 (pathway/eGFR gates)."""
    # CRITICAL-NEW-01: pure-numeric / operator-only unit_source_value ('100', '10*3') never masks
    num_unit_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_source_value", "patient_count"),
        rows=(("Arm A", "100", 42), ("Arm B", "100", 38)),
    )
    num_unit_ledger = build_allowed_ledger(
        analysis=num_unit_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(),
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
    )
    assert all(any(ch.isalpha() for ch in span) for span in num_unit_ledger.verbatim_masked_spans)
    assert "100" not in num_unit_ledger.verbatim_masked_spans
    assert not audit_narrative_numbers("Arm A enrolled 100 patients.", num_unit_ledger).passed

    op_unit_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_source_value", "patient_count"),
        rows=(("Arm A", "10*3", 42), ("Arm B", "10*3", 38)),
    )
    op_unit_ledger = build_allowed_ledger(
        analysis=op_unit_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(),
        cohort_state=make_c5(),
        sql_receipts=(make_c6(),),
    )
    assert "10*3" not in op_unit_ledger.verbatim_masked_spans
    assert not audit_narrative_numbers("Lab scale used 10*3 threshold.", op_unit_ledger).passed

    # HIGH-NEW-01a: 1st/2nd/3rd-line allowed ONLY when pathway/drug context is grounded
    c4_drug = make_c4().model_copy(
        update={
            "entity_span": "metformin",
            "concepts": (
                GroundedConceptItem(
                    concept_id=1503297,
                    concept_name="Metformin",
                    domain_id=OMOPDomain.DRUG,
                    vocabulary_id="RxNorm",
                    standard_concept="S",
                    include_descendants=True,
                    include_mapped=False,
                    is_excluded=False,
                ),
            ),
        }
    )
    c5_v4 = make_c5().model_copy(
        update={
            "state_version": 4,
            "inclusion_criteria": (),
            "exclusion_criteria": (),
            "comparison_arms": (),
        }
    )
    four_row_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("cohort_label", "patient_count", "median_days", "readmit_pct"),
        rows=(
            ("Metformin cohort", 42, 95, 12.5),
            ("Sulfonylurea cohort", 38, 110, 14.0),
            ("Insulin cohort", 30, 130, 18.0),
            ("GLP1 cohort", 25, 105, 11.0),
            ("SGLT2 cohort", 20, 98, 10.5),
        ),
    )
    drug_ledger = build_allowed_ledger(
        analysis=four_row_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(c4_drug,),
        cohort_state=c5_v4,
        sql_receipts=(make_c6(),),
    )
    assert 2 not in drug_ledger.exact_ints
    assert 3 not in drug_ledger.exact_ints
    assert audit_narrative_numbers(
        "Cohort compared 1st-line Metformin (42) vs 2nd-line Insulin (30) and 3rd-line SGLT2 (20).",
        drug_ledger,
    ).passed

    non_pathway_ledger = build_allowed_ledger(
        analysis=four_row_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(),
        cohort_state=c5_v4,
        sql_receipts=(make_c6(),),
    )
    assert not audit_narrative_numbers(
        "Cohort evaluated 2nd-line therapy.", non_pathway_ledger
    ).passed
    assert not audit_narrative_numbers(
        "Cohort evaluated 3rd-line therapy.", non_pathway_ledger
    ).passed
    assert not audit_narrative_numbers("Observed bare 1.73 value.", non_pathway_ledger).passed
    assert not audit_narrative_numbers("Mean HbA1c was 1.73m2.", non_pathway_ledger).passed
    assert not audit_narrative_numbers("Follow-up lasted 90d.", non_pathway_ledger).passed
    assert not audit_narrative_numbers("Subgroup reached 421pts.", non_pathway_ledger).passed
    assert not audit_narrative_numbers("Mean SBP was 140mmHg.", non_pathway_ledger).passed

    # HIGH-NEW-01b: grounded eGFR 1.73m2 variants allowed; bare 1.73 still fails
    egfr_c4 = make_c4().model_copy(
        update={
            "entity_span": "eGFR",
            "dominant_unit_concept_id": 8795,
            "concepts": (
                GroundedConceptItem(
                    concept_id=46236952,
                    concept_name="Glomerular filtration rate/1.73 sq M.predicted",
                    domain_id=OMOPDomain.MEASUREMENT,
                    vocabulary_id="LOINC",
                    standard_concept="S",
                    include_descendants=True,
                    include_mapped=False,
                    is_excluded=False,
                ),
            ),
        }
    )
    egfr_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("gender_name", "unit_concept_id", "mean_value"),
        rows=(("FEMALE", 8795, 74.2), ("MALE", 8795, 78.6)),
        concept_sets=(egfr_c4,),
    )
    egfr_ledger = build_allowed_ledger(
        analysis=egfr_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(egfr_c4,),
        cohort_state=c5_v4,
        sql_receipts=(make_c6(),),
    )
    assert audit_narrative_numbers(
        "Mean eGFR was 78.6 mL/min/1.73 m2 (per 1.73m2; 1.73 sq M; mL/min/1.73 m²).",
        egfr_ledger,
    ).passed
    assert not audit_narrative_numbers("Ratio was 1.73 across arms.", egfr_ledger).passed

    unit_9117_prof = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("gender_name", "unit_concept_id", "mean_value"),
        rows=(("FEMALE", 9117, 74.2), ("MALE", 9117, 78.6)),
    )
    unit_9117_ledger = build_allowed_ledger(
        analysis=unit_9117_prof,
        decision=None,
        statistical_results=(),
        concept_sets=(),
        cohort_state=c5_v4,
        sql_receipts=(make_c6(),),
    )
    assert audit_narrative_numbers(
        "Mean eGFR was 78.6 mL/min/1.73 m2.",
        unit_9117_ledger,
    ).passed


def test_pr2_kpi_cleanup_line_list_chart_guidance_and_export_confirm_auditor() -> None:
    """PR #2 Guardrail 2: 1-row KPI, line list (small/mid/truncated), chart & export pass audit."""
    # 1. 1-row KPI omits 'spans X to X (delta=0)' boilerplate while passing auditor
    kpi_res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-kpi-pr2",
            trace_id="trace-kpi-pr2",
            session_id="s-kpi-pr2",
            turn_index=0,
            user_query="How many diabetes patients are there?",
            status=ResponseStatus.SUCCESS,
            column_names=("patient_count", "cohort_pct"),
            rows=((819, 6.94),),
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 1}),),
            plan_mode_hint="COHORT_PREVALENCE",
        )
    )
    assert kpi_res.numerical_audit.passed is True
    assert kpi_res.envelope.narrative.numerical_auditor_passed is True
    assert "delta=0" not in kpi_res.envelope.narrative.summary_markdown
    assert "spans" not in kpi_res.envelope.narrative.summary_markdown

    # 2. Small-cohort COHORT_LINE_LIST (1 <= n < 10)
    ll_cols = ("person_id", "age_years", "age_band", "gender_name", "qualifying_date")
    small_rows = tuple((i, 55, "50-64", "FEMALE", "2024-01-01") for i in range(1, 6))
    small_res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ll-small",
            trace_id="trace-ll-small",
            session_id="s-ll",
            turn_index=1,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            column_names=ll_cols,
            rows=small_rows,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 5}),),
            plan_mode_hint="COHORT_LINE_LIST",
        )
    )
    assert small_res.numerical_audit.passed is True
    assert small_res.envelope.narrative.numerical_auditor_passed is True
    assert "5,000" not in small_res.envelope.narrative.summary_markdown
    assert "100" not in small_res.envelope.narrative.summary_markdown

    # 3. Mid-size COHORT_LINE_LIST (n=819)
    mid_rows = tuple((i, 60, "50-64", "MALE", "2024-02-01") for i in range(1, 820))
    mid_res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ll-mid",
            trace_id="trace-ll-mid",
            session_id="s-ll",
            turn_index=2,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            column_names=ll_cols,
            rows=mid_rows,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 819}),),
            plan_mode_hint="COHORT_LINE_LIST",
        )
    )
    assert mid_res.numerical_audit.passed is True
    assert mid_res.envelope.narrative.numerical_auditor_passed is True
    assert "819" in mid_res.envelope.narrative.summary_markdown

    # 4. Truncated COHORT_LINE_LIST (n=5000, truncated=True)
    trunc_rows = tuple((i, 60, "50-64", "MALE", "2024-02-01") for i in range(1, 5001))
    trunc_res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ll-trunc",
            trace_id="trace-ll-trunc",
            session_id="s-ll",
            turn_index=3,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            column_names=ll_cols,
            rows=trunc_rows,
            truncated=True,
            enforced_row_limit=5000,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(
                make_c6().model_copy(update={"row_count": 5000, "enforced_row_limit": 5000}),
            ),
            plan_mode_hint="COHORT_LINE_LIST",
        )
    )
    assert trunc_res.numerical_audit.passed is True
    assert trunc_res.envelope.narrative.numerical_auditor_passed is True
    assert "5,000" in trunc_res.envelope.narrative.summary_markdown

    # 5. CHART_REQUEST (on KPI and on chart) & EXPORT_REQUEST
    cg_kpi = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-cg-kpi",
            trace_id="trace-cg-kpi",
            session_id="s-cg",
            turn_index=1,
            user_query="Make a chart of this",
            status=ResponseStatus.SUCCESS,
            column_names=("patient_count", "cohort_pct"),
            rows=((819, 6.94),),
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 1}),),
            plan_mode_hint="COHORT_PREVALENCE",
            readonly_action_kind="chart_guidance",
        )
    )
    assert cg_kpi.numerical_audit.passed is True
    assert cg_kpi.envelope.narrative.numerical_auditor_passed is True

    cg_chart = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-cg-chart",
            trace_id="trace-cg-chart",
            session_id="s-cg",
            turn_index=2,
            user_query="Make a chart of this",
            status=ResponseStatus.SUCCESS,
            column_names=("age_band", "patient_count"),
            rows=(("50-64", 400), ("65-74", 419)),
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 2}),),
            plan_mode_hint="DEMOGRAPHIC_BREAKDOWN",
            readonly_action_kind="chart_guidance",
        )
    )
    assert cg_chart.numerical_audit.passed is True
    assert cg_chart.envelope.narrative.numerical_auditor_passed is True

    exp_res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-exp",
            trace_id="trace-exp",
            session_id="s-exp",
            turn_index=2,
            user_query="Export this table to Excel",
            status=ResponseStatus.SUCCESS,
            column_names=ll_cols,
            rows=mid_rows,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 819}),),
            plan_mode_hint="COHORT_LINE_LIST",
            readonly_action_kind="export_confirm",
            requested_export_format="xlsx",
        )
    )
    assert exp_res.numerical_audit.passed is True
    assert exp_res.envelope.narrative.numerical_auditor_passed is True
