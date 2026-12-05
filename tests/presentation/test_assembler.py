"""Unit tests for Subsystem 5: Unified C9 TriModalResponseEnvelope Assembler."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from engine.contracts import (
    ResponseStatus,
    TriModalResponseEnvelope,
    VisualRenderMode,
)
from engine.presentation import (
    LINE_LIST_GOVERNANCE_BANNER,
    PresentationConfig,
    PresentationRequest,
    assemble_trimodal_response,
)
from tests.contracts.fixtures import DUMMY_HASH, make_c2, make_c4, make_c5, make_c6


def test_assembler_plain_success_and_json_roundtrip() -> None:
    """Pure demographic query with zero caveats emits plain ResponseStatus.SUCCESS."""
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ok",
            trace_id="trace-ok",
            session_id="sess-ok",
            turn_index=0,
            user_query="Show patient count by age band",
            status=ResponseStatus.SUCCESS,
            column_names=("age_band", "patient_count"),
            rows=(("0-17", 2400), ("18-34", 3100), ("35-49", 2800)),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
        )
    )
    env = res.envelope
    assert env.status == ResponseStatus.SUCCESS
    assert env.narrative.numerical_auditor_passed is True
    assert env.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    assert TriModalResponseEnvelope.model_validate_json(env.model_dump_json()) == env


def test_assembler_success_with_caveats_via_c2_and_mixed_units() -> None:
    """C2 caveats and mixed units elevate status to SUCCESS_WITH_CAVEATS."""
    c2 = make_c2()
    res_dq = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-dq",
            trace_id="trace-dq",
            session_id="sess-dq",
            turn_index=0,
            user_query="Count patients with Type 2 diabetes",
            status=ResponseStatus.SUCCESS,
            column_names=("patient_count",),
            rows=((819,),),
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            dq_caveats=c2.caveats,
        )
    )
    assert res_dq.envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert res_dq.envelope.visual.render_mode == VisualRenderMode.KPI_CARD
    assert res_dq.envelope.telemetry.dq_caveat_refs == ("dq-cav-meas-01",)
    assert res_dq.envelope.narrative.numerical_auditor_passed is True

    # Mixed units -> TABLE_ONLY + SUCCESS_WITH_CAVEATS
    res_mixed = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-mix",
            trace_id="trace-mix",
            session_id="sess-mix",
            turn_index=1,
            user_query="Compare measurement values",
            status=ResponseStatus.SUCCESS,
            column_names=("arm_label", "unit_concept_id", "mean_value"),
            rows=(("Arm A", 8840, 120.0), ("Arm B", 8753, 6.7)),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
        )
    )
    assert res_mixed.envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert res_mixed.envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY


@pytest.mark.parametrize(
    "status",
    [
        ResponseStatus.AMBIGUOUS_CLARIFICATION,
        ResponseStatus.ZERO_COHORT,
        ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        ResponseStatus.EXECUTION_FAILED,
    ],
)
def test_assembler_short_circuit_and_failed_statuses(status: ResponseStatus) -> None:
    """Short-circuit and failed statuses emit valid C9 envelopes with EMPTY_STATE."""
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id=f"resp-{status.value}",
            trace_id=f"trace-{status.value}",
            session_id="sess-sc",
            turn_index=0,
            user_query="test short circuit",
            status=status,
            concept_sets=(make_c4(),) if status != ResponseStatus.ABSTAIN_OUT_OF_SCOPE else (),
            short_circuit_reason=f"Triggered {status.value}",
        )
    )
    env = res.envelope
    assert env.status == status
    assert env.visual.render_mode == VisualRenderMode.EMPTY_STATE
    assert env.narrative.numerical_auditor_passed is True
    assert TriModalResponseEnvelope.model_validate_json(env.model_dump_json()) == env


def test_assembler_explain_prior_valid_and_empty_receipts_guard() -> None:
    """EXPLAIN_PRIOR succeeds with prior receipts and cleanly downgrades if sql_receipts empty."""
    res_valid = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ep-ok",
            trace_id="trace-ep-ok",
            session_id="sess-ep",
            turn_index=1,
            user_query="Explain the prior cohort",
            status=ResponseStatus.SUCCESS,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            is_explain_prior=True,
        )
    )
    assert res_valid.envelope.status == ResponseStatus.SUCCESS
    assert res_valid.envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE
    assert res_valid.envelope.narrative.numerical_auditor_passed is True

    # Empty sql_receipts must NOT raise C9 ValidationError
    res_empty_rcpt = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ep-bad",
            trace_id="trace-ep-bad",
            session_id="sess-ep",
            turn_index=1,
            user_query="Explain the prior cohort",
            status=ResponseStatus.SUCCESS,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(),
            is_explain_prior=True,
        )
    )
    assert res_empty_rcpt.envelope.status == ResponseStatus.EXECUTION_FAILED
    assert res_empty_rcpt.envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE


def test_assembler_caps_preview_rows_and_sanitizes_pg_types() -> None:
    """500-row result with Decimal/date/datetime/NaN caps cleanly to max_preview_rows=100."""
    rows = tuple(
        (
            i,
            date(2024, 1, 1),
            datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
            Decimal("7.25"),
            float("nan") if i % 10 == 0 else 120.5,
        )
        for i in range(500)
    )
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-cap",
            trace_id="trace-cap",
            session_id="sess-cap",
            turn_index=0,
            user_query="Extract patient rows",
            status=ResponseStatus.SUCCESS,
            column_names=("person_id", "index_date", "created_at", "hba1c", "systolic_bp"),
            rows=rows,
            truncated=True,
            enforced_row_limit=500,
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"query_hash": DUMMY_HASH}),),
            config=PresentationConfig(max_preview_rows=100),
        )
    )
    env = res.envelope
    assert env.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert len(env.structured_evidence.preview_rows) == 100
    assert env.structured_evidence.dataframe_profile is not None
    assert env.structured_evidence.dataframe_profile.row_count == 500
    assert env.structured_evidence.preview_rows[0]["index_date"] == "2024-01-01"
    assert env.structured_evidence.preview_rows[0]["hba1c"] == 7.25
    assert env.structured_evidence.preview_rows[0]["systolic_bp"] is None
    assert TriModalResponseEnvelope.model_validate_json(env.model_dump_json()) == env


def test_pr2_line_list_governance_and_small_cohort_banners() -> None:
    """PR #2: COHORT_LINE_LIST emits mandatory governance and small-cohort banners."""
    from engine.presentation import LINE_LIST_GOVERNANCE_BANNER, LINE_LIST_SMALL_COHORT_BANNER

    rows = tuple((i, 58, "50-64", "FEMALE") for i in range(1, 6))
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ll-gov",
            trace_id="trace-ll-gov",
            session_id="sess-ll-gov",
            turn_index=0,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            column_names=("person_id", "age_years", "age_band", "gender_name"),
            rows=rows,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 5}),),
            plan_mode_hint="COHORT_LINE_LIST",
        )
    )
    assert res.envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert res.envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
    assert LINE_LIST_GOVERNANCE_BANNER in res.envelope.narrative.caveat_banners
    assert LINE_LIST_SMALL_COHORT_BANNER in res.envelope.narrative.caveat_banners
    assert res.envelope.narrative.numerical_auditor_passed is True


def test_assembler_line_list_governance_banner_suppressed_on_zero_rows() -> None:
    """LOW-02: COHORT_LINE_LIST with 0 rows (EMPTY_STATE) never emits governance banner."""
    res = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-ll-empty",
            trace_id="trace-ll-empty",
            session_id="sess-ll-empty",
            turn_index=0,
            user_query="Give me a spreadsheet for chart review",
            status=ResponseStatus.SUCCESS,
            column_names=("person_id", "gender_name"),
            rows=(),
            cohort_state=make_c5(),
            sql_receipts=(make_c6().model_copy(update={"row_count": 0}),),
            plan_mode_hint="COHORT_LINE_LIST",
        )
    )
    assert res.envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE
    assert LINE_LIST_GOVERNANCE_BANNER not in res.envelope.narrative.caveat_banners
