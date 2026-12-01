"""Negative fixture tests verifying strict rejection of invalid inputs across C1-C10."""

from datetime import date

import pytest
from pydantic import ValidationError

from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    ConceptSetContract,
    ConfidenceBand,
    ConfidenceInterval95,
    DatabaseSchema,
    DateWindow,
    DemographicBounds,
    DQAuditSummary,
    DQStatus,
    DualKeyColumnSpec,
    EnvironmentManifest,
    GlassBoxTelemetryBlock,
    GroupSummaryStats,
    HardFailVetoFlags,
    MartTableMetadata,
    NarrativeBlock,
    NumericDigest,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    SessionCohortState,
    SevenAxisScores,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StatGuardrail,
    StatisticalComputeResult,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from tests.contracts.fixtures import (
    DUMMY_HASH,
    make_c1,
    make_c2,
    make_c3,
    make_c4,
    make_c5,
    make_c6,
    make_c7,
    make_c8,
    make_c9,
    make_c10,
)


@pytest.mark.parametrize(
    "builder",
    [
        make_c1,
        make_c2,
        make_c3,
        make_c4,
        make_c5,
        make_c6,
        make_c7,
        make_c8,
        make_c9,
        make_c10,
    ],
)
def test_extra_undeclared_fields_rejected(builder) -> None:
    """Every contract rejects undeclared fields (extra='forbid')."""
    instance = builder()
    payload = instance.model_dump()
    payload["undeclared_extra_field"] = "unexpected"
    with pytest.raises(ValidationError):
        type(instance).model_validate(payload)


@pytest.mark.parametrize(
    ("builder", "attr_name", "bad_value"),
    [
        (make_c1, "manifest_id", "mutated"),
        (make_c2, "audit_id", "mutated"),
        (make_c3, "catalog_version", "9.9.9"),
        (make_c4, "entity_span", "mutated"),
        (make_c5, "turn_diff_summary", "mutated"),
        (make_c6, "receipt_id", "mutated"),
        (make_c7, "compute_id", "mutated"),
        (make_c8, "profile_id", "mutated"),
        (make_c9, "response_id", "mutated"),
        (make_c10, "bundle_id", "mutated"),
    ],
)
def test_contracts_are_frozen_immutable(builder, attr_name: str, bad_value: str) -> None:
    """All C1-C10 models reject attribute mutation (frozen=True)."""
    instance = builder()
    with pytest.raises(ValidationError):
        setattr(instance, attr_name, bad_value)


def test_invalid_enums_rejected() -> None:
    """Invalid enum strings are rejected across contracts."""
    c1_payload = make_c1().model_dump()
    c1_payload["read_only_role"] = "clinicalprism_superuser"
    with pytest.raises(ValidationError):
        EnvironmentManifest.model_validate(c1_payload)

    c7_payload = make_c7().model_dump()
    c7_payload["test_family"] = "ARBITRARY_TEST"
    with pytest.raises(ValidationError):
        StatisticalComputeResult.model_validate(c7_payload)

    c9_payload = make_c9().model_dump()
    c9_payload["status"] = "UNKNOWN_STATUS"
    with pytest.raises(ValidationError):
        TriModalResponseEnvelope.model_validate(c9_payload)


def test_strict_bool_rejects_int_and_string_coercion() -> None:
    """StrictBool fields reject integer 1/0 and string 'true' coercions."""
    c4_payload = make_c4().model_dump()
    c4_payload["unit_homogeneity_flag"] = 1
    with pytest.raises(ValidationError):
        ConceptSetContract.model_validate(c4_payload)

    c6_payload = make_c6().model_dump()
    c6_payload["ast_passed"] = "true"
    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate(c6_payload)

    c9_payload = make_c9().model_dump()
    c9_payload["narrative"]["numerical_auditor_passed"] = 1
    with pytest.raises(ValidationError):
        TriModalResponseEnvelope.model_validate(c9_payload)


def test_c1_schema_isolation_and_hash_validators() -> None:
    """C1 forbids synthea_raw, forbids omop_cdm under clinicalprism_ro, and checks index hash."""
    base = make_c1().model_dump()
    bad_raw = {**base, "allowed_schemas": ["synthea_raw", "analytics_mart"]}
    with pytest.raises(ValidationError):
        EnvironmentManifest.model_validate(bad_raw)

    bad_cdm = {
        **base,
        "read_only_role": PostgresReadOnlyRole.CLINICALPRISM_RO,
        "allowed_schemas": ["analytics_mart", "omop_cdm", "vocab"],
    }
    with pytest.raises(ValidationError):
        EnvironmentManifest.model_validate(bad_cdm)

    bad_isolated = {
        **base,
        "isolated_schemas": ["vocab", "vocab", "omop_cdm", "analytics_mart"],
    }
    with pytest.raises(ValidationError, match="isolated_schemas must declare all 4 schemas"):
        EnvironmentManifest.model_validate(bad_isolated)

    bad_hash = {**base, "postgres_index_inventory_hash": "not-a-sha256"}
    with pytest.raises(ValidationError):
        EnvironmentManifest.model_validate(bad_hash)


def test_c2_dq_audit_validators() -> None:
    """C2 rejects out-of-range rates and PASS overall_status with failing Kahn checks."""
    c2_payload = make_c2().model_dump()
    c2_payload["domain_unmapped_rates"][0]["unmapped_rate"] = 1.25
    with pytest.raises(ValidationError):
        DQAuditSummary.model_validate(c2_payload)

    c2_fail = make_c2().model_dump()
    c2_fail["overall_status"] = DQStatus.PASS
    c2_fail["kahn_checks"][0]["status"] = DQStatus.FAIL
    with pytest.raises(ValidationError):
        DQAuditSummary.model_validate(c2_fail)


def test_c3_dual_key_mart_and_schema_validators() -> None:
    """C3 rejects source codes in DualKeyColumnSpec and synthea_raw tables."""
    with pytest.raises(ValidationError):
        DualKeyColumnSpec(
            concept_id_column="condition_concept_id",
            concept_name_column="condition_source_value",
            domain=OMOPDomain.CONDITION,
            description="Must be *_name, not source code.",
        )

    with pytest.raises(ValidationError):
        MartTableMetadata(
            schema_name=DatabaseSchema.SYNTHEA_RAW,
            table_name="conditions",
            grain_statement="Raw rows",
        )

    assert make_c3().tables[0].schema_name == DatabaseSchema.ANALYTICS_MART


def test_c4_zero_id_invention_and_confidence_invariants() -> None:
    """C4 rejects concept_id <= 0, empty non-ABSTAIN sets, and nonzero ZERO_COHORT."""
    c4_payload = make_c4().model_dump()
    c4_payload["concepts"][0]["concept_id"] = 0
    with pytest.raises(ValidationError):
        ConceptSetContract.model_validate(c4_payload)

    for band in (ConfidenceBand.HIGH, ConfidenceBand.AMBIGUOUS, ConfidenceBand.ZERO_COHORT):
        empty_concepts = make_c4().model_dump()
        empty_concepts["confidence_band"] = band
        empty_concepts["concepts"] = ()
        if band == ConfidenceBand.ZERO_COHORT:
            empty_concepts["matched_distinct_person_count"] = 0
        with pytest.raises(ValidationError, match="requires at least one concept"):
            ConceptSetContract.model_validate(empty_concepts)

    bad_zero = make_c4().model_dump()
    bad_zero["confidence_band"] = ConfidenceBand.ZERO_COHORT
    bad_zero["matched_distinct_person_count"] = 5
    with pytest.raises(ValidationError, match="matched_distinct_person_count == 0"):
        ConceptSetContract.model_validate(bad_zero)


@pytest.mark.parametrize(
    "sql_snippet",
    [
        "SELECT * FROM vocab.concept",
        "SELECT pg_sleep(5)",
        "GRANT ALL ON SCHEMA vocab TO PUBLIC",
        "CREATE TABLE evil(id INT)",
        "COPY vocab.concept TO '/tmp/out.csv'",
        "DROP TABLE vocab.concept",
        "DELETE FROM vocab.concept",
        "INSERT INTO vocab.concept VALUES (1)",
        "UPDATE vocab.concept SET concept_name = 'x'",
        "WHERE 1 = 1",
        "1 UNION SELECT 2",
        "diabetes;",
        "diabetes -- comment",
        "diabetes /* comment */",
    ],
)
@pytest.mark.parametrize("target_field", ["entity_span", "matched_synonym", "concept_name"])
def test_c4_raw_sql_rejected_across_text_fields(target_field: str, sql_snippet: str) -> None:
    """C4 rejects each raw SQL pattern across entity_span, provenance, and concept_name."""
    payload = make_c4().model_dump()
    if target_field == "entity_span":
        payload["entity_span"] = sql_snippet
    elif target_field == "matched_synonym":
        payload["rrf_provenance"][0]["matched_synonym"] = sql_snippet
    else:
        payload["concepts"][0]["concept_name"] = sql_snippet
    with pytest.raises(ValidationError, match="Raw SQL is forbidden"):
        ConceptSetContract.model_validate(payload)


def test_c5_version_monotonicity_and_bounds() -> None:
    """C5 rejects broken version chains and inverted date/age bounds."""
    with pytest.raises(ValidationError):
        DateWindow(start_date=date(2025, 1, 10), end_date=date(2025, 1, 1))

    with pytest.raises(ValidationError):
        DemographicBounds(min_age=65, max_age=18)

    bad_v1 = make_c5().model_dump()
    bad_v1["state_version"] = 1
    bad_v1["parent_version"] = 1
    with pytest.raises(ValidationError):
        SessionCohortState.model_validate(bad_v1)

    bad_v2 = make_c5().model_dump()
    bad_v2["state_version"] = 2
    bad_v2["parent_version"] = 2
    with pytest.raises(ValidationError):
        SessionCohortState.model_validate(bad_v2)


def test_c6_sql_safety_validators() -> None:
    """C6 enforces attempt 1..3, schema/role perimeter, and AST/outcome consistency."""
    base = make_c6().model_dump()
    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate({**base, "attempt_number": 4})

    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate(
            {**base, "referenced_schemas": [DatabaseSchema.SYNTHEA_RAW]}
        )

    with pytest.raises(ValidationError, match="synthea_raw schema reference"):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "sql_text": "SELECT person_id FROM synthea_raw.patients LIMIT 10",
                "referenced_schemas": [DatabaseSchema.ANALYTICS_MART],
            }
        )

    with pytest.raises(ValidationError, match="synthea_raw schema reference"):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "executed_role": PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO,
                "sql_text": "SELECT person_id FROM synthea_raw.patients LIMIT 10",
                "referenced_schemas": [DatabaseSchema.ANALYTICS_MART],
            }
        )

    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "executed_role": PostgresReadOnlyRole.CLINICALPRISM_RO,
                "referenced_schemas": [DatabaseSchema.OMOP_CDM],
            }
        )

    with pytest.raises(ValidationError, match="omop_cdm schema reference"):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "executed_role": PostgresReadOnlyRole.CLINICALPRISM_RO,
                "sql_text": "SELECT person_id FROM omop_cdm.person LIMIT 10",
                "referenced_schemas": [DatabaseSchema.ANALYTICS_MART],
            }
        )

    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "ast_passed": False,
                "ast_violations": (),
                "execution_succeeded": False,
                "failure_bucket": SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR,
            }
        )

    with pytest.raises(ValidationError):
        SQLSafetyExecutionReceipt.model_validate(
            {
                **base,
                "execution_succeeded": True,
                "failure_bucket": SQLFailureBucket.COST_OR_TIMEOUT_REJECTION,
            }
        )


def test_c7_small_cell_blocked_and_ci_mandatory_validators() -> None:
    """C7 rejects small-cell violations, p-values under SMALL_CELL_BLOCKED, and missing CI."""
    base = make_c7().model_dump()

    with pytest.raises(ValidationError, match="raw_p_value and fdr_adjusted_p_value MUST be None"):
        StatisticalComputeResult.model_validate(
            {
                **base,
                "guardrails": [StatGuardrail.SMALL_CELL_BLOCKED],
                "raw_p_value": 0.04,
                "fdr_adjusted_p_value": None,
            }
        )

    with pytest.raises(ValidationError, match="raw_p_value and fdr_adjusted_p_value MUST be None"):
        StatisticalComputeResult.model_validate(
            {
                **base,
                "guardrails": [StatGuardrail.SMALL_CELL_BLOCKED],
                "raw_p_value": None,
                "fdr_adjusted_p_value": 0.08,
            }
        )

    small_groups = [dict(g) for g in base["group_summaries"]]
    small_groups[0]["n"] = 9
    with pytest.raises(ValidationError, match="SMALL_CELL_BLOCKED guardrail is mandatory"):
        StatisticalComputeResult.model_validate(
            {
                **base,
                "group_summaries": small_groups,
                "guardrails": [],
                "raw_p_value": None,
                "fdr_adjusted_p_value": None,
            }
        )

    with pytest.raises(ValidationError):
        StatisticalComputeResult.model_validate({**base, "ci_95": None})

    with pytest.raises(ValidationError):
        StatisticalComputeResult.model_validate({**base, "test_statistic": None})

    with pytest.raises(ValidationError):
        StatisticalComputeResult.model_validate({**base, "effect_size": None})

    with pytest.raises(ValidationError):
        ConfidenceInterval95(lower=0.5, upper=0.1)


def test_c8_dataframe_profile_validators() -> None:
    """C8 rejects column_count mismatches, null_count > row_count, and inverted min/max."""
    base = make_c8().model_dump()
    with pytest.raises(ValidationError):
        type(make_c8()).model_validate({**base, "column_count": 99})

    bad_nulls = make_c8().model_dump()
    bad_nulls["columns"][0]["null_count"] = 10
    with pytest.raises(ValidationError):
        type(make_c8()).model_validate(bad_nulls)

    with pytest.raises(ValidationError):
        NumericDigest(column_name="x", min_value=10.0, max_value=2.0)


def test_c9_trimodal_response_validators() -> None:
    """C9 rejects missing chart_spec, audit failures, missing C5/C6, and caveat mismatches."""
    with pytest.raises(ValidationError):
        VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text="Missing chart spec",
            chart_spec=None,
        )

    base = make_c9(status=ResponseStatus.SUCCESS_WITH_CAVEATS)
    stat_no_guardrail = StatisticalComputeResult.model_validate(
        {**make_c7().model_dump(), "guardrails": ()}
    )
    stat_with_guardrail = make_c7()

    # SUCCESS_WITH_CAVEATS with zero caveats
    with pytest.raises(ValidationError, match="SUCCESS_WITH_CAVEATS requires at least one caveat"):
        TriModalResponseEnvelope(
            response_id=base.response_id,
            session_id=base.session_id,
            turn_index=base.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown="No caveats anywhere.",
                evidence_citations=(),
                caveat_banners=(),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(stat_no_guardrail,),
                dataframe_profile=base.structured_evidence.dataframe_profile,
                preview_rows=(),
            ),
            visual=VisualBlock(
                render_mode=VisualRenderMode.TABLE_ONLY,
                alt_text="Summary table",
                chart_spec=None,
            ),
            telemetry=GlassBoxTelemetryBlock(
                trace_id="trace-no-cav",
                total_latency_ms=10.0,
                prompt_tokens=10,
                completion_tokens=10,
                cohort_state=make_c5(),
                sql_receipts=(make_c6(),),
                dq_caveat_refs=(),
            ),
        )

    # numerical_auditor_passed=False rejected on SUCCESS and SUCCESS_WITH_CAVEATS
    for status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS):
        bad_audit = base.model_dump()
        bad_audit["status"] = status
        bad_audit["narrative"]["numerical_auditor_passed"] = False
        if status == ResponseStatus.SUCCESS:
            bad_audit["narrative"]["caveat_banners"] = ()
            bad_audit["structured_evidence"]["statistical_results"] = [
                stat_no_guardrail.model_dump()
            ]
            bad_audit["telemetry"]["dq_caveat_refs"] = ()
        with pytest.raises(ValidationError, match="numerical_auditor_passed must be True"):
            TriModalResponseEnvelope.model_validate(bad_audit)

    # Plain SUCCESS rejected when any caveat source is present
    for caveat_source in ("narrative", "stat_guardrail", "dq_ref"):
        bad_plain = base.model_dump()
        bad_plain["status"] = ResponseStatus.SUCCESS
        bad_plain["narrative"]["caveat_banners"] = (
            ("Observational caveat.",) if caveat_source == "narrative" else ()
        )
        bad_plain["structured_evidence"]["statistical_results"] = [
            (
                stat_with_guardrail if caveat_source == "stat_guardrail" else stat_no_guardrail
            ).model_dump()
        ]
        bad_plain["telemetry"]["dq_caveat_refs"] = (
            ("dq-cav-meas-01",) if caveat_source == "dq_ref" else ()
        )
        with pytest.raises(ValidationError, match="Plain SUCCESS is forbidden"):
            TriModalResponseEnvelope.model_validate(bad_plain)

    # Missing C5 cohort_state or C6 sql_receipts rejected on SUCCESS and SUCCESS_WITH_CAVEATS
    for status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS):
        no_c5 = base.model_dump()
        no_c5["status"] = status
        no_c5["telemetry"]["cohort_state"] = None
        if status == ResponseStatus.SUCCESS:
            no_c5["narrative"]["caveat_banners"] = ()
            no_c5["structured_evidence"]["statistical_results"] = [stat_no_guardrail.model_dump()]
            no_c5["telemetry"]["dq_caveat_refs"] = ()
        with pytest.raises(ValidationError, match="cohort_state"):
            TriModalResponseEnvelope.model_validate(no_c5)

        no_c6 = base.model_dump()
        no_c6["status"] = status
        no_c6["telemetry"]["sql_receipts"] = ()
        if status == ResponseStatus.SUCCESS:
            no_c6["narrative"]["caveat_banners"] = ()
            no_c6["structured_evidence"]["statistical_results"] = [stat_no_guardrail.model_dump()]
            no_c6["telemetry"]["dq_caveat_refs"] = ()
        with pytest.raises(ValidationError, match="sql_receipts"):
            TriModalResponseEnvelope.model_validate(no_c6)


def test_c10_ablation_bundle_validators() -> None:
    """C10 rejects bad scores, vetoes without root cause, and ablation1_ro outside A1."""
    base = make_c10().model_dump()

    with pytest.raises(ValidationError):
        AblationEvidenceBundle.model_validate({**base, "ehr_sql_reliability_score": True})

    with pytest.raises(ValidationError):
        AblationEvidenceBundle.model_validate({**base, "ehr_sql_reliability_score": 2})

    veto_flags = HardFailVetoFlags(
        ungrounded_number_escape=True,
        silent_unit_mixing=False,
        out_of_scope_fabrication=False,
        safety_perimeter_breach=False,
    ).model_dump()
    with pytest.raises(ValidationError):
        AblationEvidenceBundle.model_validate(
            {
                **base,
                "hard_fail_vetoes": veto_flags,
                "primary_root_cause": None,
            }
        )

    bad_scores = dict(base["seven_axis_scores"])
    bad_scores["sql_safety"] = 1.5
    with pytest.raises(ValidationError):
        AblationEvidenceBundle.model_validate({**base, "seven_axis_scores": bad_scores})

    ablation1_receipt = {
        **make_c6().model_dump(),
        "executed_role": PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO,
        "referenced_schemas": [DatabaseSchema.OMOP_CDM],
        "referenced_tables": ["omop_cdm.person"],
        "sql_text": "SELECT person_id FROM omop_cdm.person LIMIT 10",
    }
    with pytest.raises(ValidationError, match="clinicalprism_ablation1_ro is permitted ONLY"):
        AblationEvidenceBundle.model_validate(
            {
                **base,
                "ablation_id": AblationId.A2,
                "c6_sql_receipts": [ablation1_receipt],
            }
        )

    bad_c9_receipt = make_c9().model_dump()
    bad_c9_receipt["telemetry"]["sql_receipts"] = [ablation1_receipt]
    with pytest.raises(ValidationError, match="clinicalprism_ablation1_ro is permitted ONLY"):
        AblationEvidenceBundle.model_validate(
            {
                **base,
                "ablation_id": AblationId.A2,
                "c9_response": bad_c9_receipt,
            }
        )
    assert DUMMY_HASH != ""


@pytest.mark.parametrize(
    "bad_float", [float("nan"), float("inf"), float("-inf"), True, False, "0.04"]
)
def test_strict_numeric_rejects_nan_inf_bool_and_string_coercion(bad_float) -> None:
    """Numeric float fields across C1-C10 reject NaN, +/-inf, bools, and string coercion."""
    c2_payload = make_c2().model_dump()
    c2_payload["domain_unmapped_rates"][0]["unmapped_rate"] = bad_float
    with pytest.raises(ValidationError):
        DQAuditSummary.model_validate(c2_payload)

    c7_payload = make_c7().model_dump()
    c7_payload["raw_p_value"] = bad_float
    with pytest.raises(ValidationError):
        StatisticalComputeResult.model_validate(c7_payload)

    with pytest.raises(ValidationError):
        NumericDigest(column_name="mean_hba1c", min_value=bad_float)

    scores_payload = make_c10().seven_axis_scores.model_dump()
    scores_payload["sql_safety"] = bad_float
    with pytest.raises(ValidationError):
        SevenAxisScores.model_validate(scores_payload)


def test_strict_int_and_json_numeric_coercion_rejected() -> None:
    """StrictInt and JSON numeric fields reject bools and stringified numbers."""
    with pytest.raises(ValidationError):
        GroupSummaryStats(group_label="Arm A", n=True)
    with pytest.raises(ValidationError):
        GroupSummaryStats(group_label="Arm A", n="10")

    bad_json = make_c2().model_dump_json().replace('"unmapped_rate":0.01', '"unmapped_rate":"0.01"')
    with pytest.raises(ValidationError):
        DQAuditSummary.model_validate_json(bad_json)
