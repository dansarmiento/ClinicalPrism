"""Unit tests for Subsystem 1: Zero-pandas DataFrame Profiler (C8 + ProfileAnalysis)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from engine.contracts import (
    ChartType,
    ColumnSemanticRole,
    DataFrameProfile,
    ResponseStatus,
    VisualRenderMode,
)
from engine.presentation import (
    PresentationRequest,
    profile_tabular_result,
    route_visual,
    sanitize_scalar,
)
from tests.contracts.fixtures import DUMMY_HASH, make_c4, make_c5, make_c6


def test_sanitize_scalar_normalizes_pg_types_and_non_finite_floats() -> None:
    """Decimal, date, datetime, bool, and NaN/inf sanitize cleanly without crashing C8/C9."""
    assert sanitize_scalar(None) is None
    assert sanitize_scalar(True) is True
    assert sanitize_scalar(False) is False
    assert sanitize_scalar(42) == 42
    assert sanitize_scalar(Decimal("12.00")) == 12
    assert isinstance(sanitize_scalar(Decimal("12.00")), int)
    assert sanitize_scalar(Decimal("7.25")) == 7.25
    assert sanitize_scalar(Decimal("NaN")) is None
    assert sanitize_scalar(Decimal("Infinity")) is None
    assert sanitize_scalar(float("nan")) is None
    assert sanitize_scalar(float("inf")) is None
    assert sanitize_scalar(float("-inf")) is None
    assert sanitize_scalar(date(2025, 3, 15)) == "2025-03-15"
    assert sanitize_scalar(datetime(2025, 3, 15, 8, 30, tzinfo=UTC)) == "2025-03-15T08:30:00+00:00"


def test_profiler_classifies_all_seven_semantic_roles_and_c8_roundtrip() -> None:
    """Profiler classifies all 7 ColumnSemanticRole values and validates C8 JSON roundtrip."""
    cols = (
        "year_month",
        "age_band",
        "condition_name",
        "mean_hba1c",
        "patient_count",
        "ci_lower",
        "pathway_step",
    )
    rows = (
        ("2024-01", "18-34", "Type 2 diabetes mellitus", Decimal("7.2"), 45, 6.9, "L1: Metformin"),
        ("2024-02", "35-49", "Essential hypertension", Decimal("7.8"), 5, 7.3, "L2: Glipizide"),
    )
    analysis = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=cols,
        rows=rows,
    )
    roles = {c.name: c.semantic_role for c in analysis.profile.columns}
    assert roles == {
        "year_month": ColumnSemanticRole.TEMPORAL,
        "age_band": ColumnSemanticRole.ORDINAL_BAND,
        "condition_name": ColumnSemanticRole.NOMINAL_CATEGORICAL,
        "mean_hba1c": ColumnSemanticRole.CONTINUOUS_NUMERIC,
        "patient_count": ColumnSemanticRole.COUNT_OR_RATE,
        "ci_lower": ColumnSemanticRole.CI_OR_BOUND,
        "pathway_step": ColumnSemanticRole.PATHWAY_FLOW,
    }
    assert analysis.profile.row_count == 2
    assert analysis.profile.column_count == 7
    assert analysis.small_cell_row_indices == (1,)
    assert analysis.small_cell_labels == ("35-49",)

    roundtripped = DataFrameProfile.model_validate_json(analysis.profile.model_dump_json())
    assert roundtripped == analysis.profile


def test_profiler_detects_missing_calendar_months_and_chronological_delta() -> None:
    """Missing YYYY-MM months set time_series_gap_flag=True and list exact missing months."""
    analysis = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("year_month", "visit_count"),
        rows=(
            ("2024-01", 100),
            ("2024-02", 120),
            ("2024-04", 90),
        ),
    )
    assert analysis.profile.time_series_gap_flag is True
    assert analysis.missing_calendar_months == ("2024-03",)
    digest = analysis.profile.pre_computed_numeric_digest[0]
    assert digest.min_value == 90.0
    assert digest.max_value == 120.0
    assert digest.delta == -10.0  # Chronological 2024-04 (90) - 2024-01 (100)
    assert digest.share_pct is not None


def test_profiler_strict_unit_homogeneity_checks() -> None:
    """Single unit passes; >1 distinct units or non-null+NULL mix fails unit_homogeneous."""
    homogeneous = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_hba1c"),
        rows=(("Metformin", 8554, 7.1), ("Sulfonylurea", 8554, 7.7)),
        cohort_state=make_c5(),
    )
    assert homogeneous.profile.unit_homogeneity_checked is True
    assert homogeneous.profile.unit_homogeneous is True
    assert homogeneous.profile.homogeneous_unit_concept_id == 8554
    assert homogeneous.resolved_unit_label == "%"

    mixed_ids = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_value"),
        rows=(("Arm A", 8840, 120.0), ("Arm B", 8753, 6.7)),
    )
    assert mixed_ids.profile.unit_homogeneity_checked is True
    assert mixed_ids.profile.unit_homogeneous is False
    assert mixed_ids.profile.homogeneous_unit_concept_id is None

    mixed_with_null = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_value"),
        rows=(("Arm A", 8840, 120.0), ("Arm B", None, 6.7)),
    )
    assert mixed_with_null.profile.unit_homogeneity_checked is True
    assert mixed_with_null.profile.unit_homogeneous is False
    assert mixed_with_null.profile.homogeneous_unit_concept_id is None

    c4_bad = make_c4().model_copy(update={"unit_homogeneity_flag": False})
    from_c4 = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "mean_value"),
        rows=(("Arm A", 120.0), ("Arm B", 6.7)),
        concept_sets=(c4_bad,),
    )
    assert from_c4.profile.unit_homogeneity_checked is True
    assert from_c4.profile.unit_homogeneous is False


def test_profiler_handles_zero_row_and_single_row_shapes() -> None:
    """Zero-row and scalar single-row tables produce valid C8 profiles."""
    empty = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("condition_name", "patient_count"),
        rows=(),
    )
    assert empty.profile.row_count == 0
    assert empty.profile.column_count == 2
    assert empty.profile.columns[0].null_rate == 0.0

    scalar = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("patient_count",),
        rows=((11804,),),
    )
    assert scalar.profile.row_count == 1
    assert scalar.profile.pre_computed_numeric_digest[0].min_value == 11804.0
    assert scalar.profile.pre_computed_numeric_digest[0].delta == 0.0


def test_profiler_unit_homogeneity_precedence_table_then_c5_then_c4() -> None:
    """Prove MEDIUM-NEW-01 evaluation precedence across SQL rows, C5, and C4."""
    c4_inhomog = make_c4().model_copy(
        update={
            "entity_span": "eGFR",
            "unit_homogeneity_flag": False,
            "dominant_unit_concept_id": 8795,
        }
    )

    # 1. Returned SQL table locked to unit_concept_id=8795 honors SQL lock despite C4 flag=False
    sql_locked = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("measurement_name", "unit_concept_id", "mean_value"),
        rows=(("eGFR", 8795, 76.4),),
        concept_sets=(c4_inhomog,),
        cohort_state=make_c5(),
    )
    assert sql_locked.profile.unit_homogeneity_checked is True
    assert sql_locked.profile.unit_homogeneous is True
    assert sql_locked.profile.homogeneous_unit_concept_id == 8795

    # 2. Pure patient_count breakdown under inhomogeneous C4 does NOT degrade to TABLE_ONLY
    demo_breakdown = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("gender_name", "patient_count"),
        rows=(("FEMALE", 422), ("MALE", 397)),
        concept_sets=(c4_inhomog,),
        cohort_state=make_c5(),
    )
    assert demo_breakdown.profile.unit_homogeneity_checked is False
    assert demo_breakdown.profile.unit_homogeneous is True
    dec_bar = route_visual(
        demo_breakdown,
        PresentationRequest(
            response_id="resp-demo",
            trace_id="trace-demo",
            session_id="sess-demo",
            turn_index=0,
            user_query="What is the average eGFR by gender for patients with diabetes?",
            status=ResponseStatus.SUCCESS,
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
        ),
    )
    assert dec_bar.render_mode == VisualRenderMode.PLOTLY_CHART
    assert dec_bar.chart_type == ChartType.BAR

    # 3. Continuous measurement without unit_concept_id column honors C5 active_unit_concept_id
    c5_locked = make_c5().model_copy(update={"active_unit_concept_id": 8795})
    c5_priority = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "mean_value"),
        rows=(("Arm A", 74.2), ("Arm B", 78.6)),
        concept_sets=(c4_inhomog,),
        cohort_state=c5_locked,
    )
    assert c5_priority.profile.unit_homogeneity_checked is True
    assert c5_priority.profile.unit_homogeneous is True
    assert c5_priority.profile.homogeneous_unit_concept_id == 8795

    # 4. Multi-unit rows & non-null/NULL mix still return unit_homogeneous=False -> TABLE_ONLY
    multi_unit = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_value"),
        rows=(("Arm A", 8554, 7.1), ("Arm B", 8840, 120.0)),
        concept_sets=(c4_inhomog,),
        cohort_state=c5_locked,
    )
    assert multi_unit.profile.unit_homogeneous is False
    dec_mix = route_visual(
        multi_unit,
        PresentationRequest(
            response_id="resp-mix",
            trace_id="trace-mix",
            session_id="sess-mix",
            turn_index=0,
            user_query="test",
            status=ResponseStatus.SUCCESS,
            cohort_state=c5_locked,
            sql_receipts=(make_c6(),),
        ),
    )
    assert dec_mix.render_mode == VisualRenderMode.TABLE_ONLY
    assert any("Mixed or missing measurement units" in msg for msg in dec_mix.caveat_messages)

    null_mix = profile_tabular_result(
        query_hash=DUMMY_HASH,
        column_names=("arm_label", "unit_concept_id", "mean_value"),
        rows=(("Arm A", 8554, 7.1), ("Arm B", None, 120.0)),
        concept_sets=(c4_inhomog,),
    )
    assert null_mix.profile.unit_homogeneous is False
