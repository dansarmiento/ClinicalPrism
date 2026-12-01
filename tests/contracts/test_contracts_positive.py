"""Positive fixture tests verifying all C1-C10 contracts and JSON round-trips."""

from pathlib import Path

import pytest

from engine.contracts import (
    AblationEvidenceBundle,
    ConceptSetContract,
    ConfidenceBand,
    DatabaseSchema,
    DQAuditSummary,
    EnvironmentManifest,
    GlassBoxTelemetryBlock,
    NarrativeBlock,
    PostgresReadOnlyRole,
    ResponseStatus,
    SemanticMetadataCatalog,
    SessionCohortState,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StatGuardrail,
    StatisticalComputeResult,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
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

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("builder", "model_cls"),
    [
        (make_c1, EnvironmentManifest),
        (make_c2, DQAuditSummary),
        (make_c3, SemanticMetadataCatalog),
        (make_c4, ConceptSetContract),
        (make_c5, SessionCohortState),
        (make_c6, SQLSafetyExecutionReceipt),
        (make_c7, StatisticalComputeResult),
        (make_c8, object),
        (make_c9, TriModalResponseEnvelope),
        (make_c10, AblationEvidenceBundle),
    ],
)
def test_all_contracts_json_roundtrip(builder, model_cls) -> None:
    """Every contract serializes and round-trips identically through JSON."""
    instance = builder()
    cls = type(instance) if model_cls is object else model_cls
    roundtripped = cls.model_validate_json(instance.model_dump_json())
    assert roundtripped == instance
    assert roundtripped.schema_version == "1.0.0"


def test_c1_template_manifest_validates() -> None:
    """The checked-in C1 EnvironmentManifest JSON template validates cleanly."""
    template_path = REPO_ROOT / "manifests" / "environment_manifest.template.json"
    manifest = EnvironmentManifest.model_validate_json(template_path.read_text(encoding="utf-8"))
    assert manifest.omop_cdm_version == "5.4"
    assert manifest.read_only_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert manifest.allowed_schemas == (DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB)


def test_c4_abstain_allows_empty_concepts() -> None:
    """C4 permits an empty concepts tuple when confidence_band == ABSTAIN."""
    contract = ConceptSetContract(
        concept_set_id="cs-abstain-001",
        entity_span="unrecognized proprietary biomarker xyz",
        confidence_band=ConfidenceBand.ABSTAIN,
        concepts=(),
        resolved_descendant_count=0,
        matched_distinct_person_count=0,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(),
    )
    assert contract.concepts == ()


def test_c6_layer1_blocked_and_ablation1_omop_cdm_allowed() -> None:
    """C6 supports Layer 1 AST rejections without explain_plan and ablation1_ro on omop_cdm."""
    blocked = SQLSafetyExecutionReceipt(
        receipt_id="sql-rcpt-l1-block",
        attempt_number=1,
        sql_text="DROP TABLE analytics_mart.mart_patient_summary;",
        query_hash=DUMMY_HASH,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        referenced_tables=("analytics_mart.mart_patient_summary",),
        ast_passed=False,
        ast_violations=("Mutation statement DROP is forbidden.",),
        explain_plan=None,
        cohort_sanity_status="SKIPPED",
        failure_bucket=SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR,
        execution_succeeded=False,
        enforced_row_limit=1000,
        row_count=0,
        elapsed_ms=1.2,
    )
    assert blocked.explain_plan is None

    ablation_receipt = SQLSafetyExecutionReceipt.model_validate(
        {
            **make_c6().model_dump(),
            "sql_text": "SELECT person_id FROM omop_cdm.person LIMIT 10",
            "executed_role": PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO,
            "referenced_schemas": (DatabaseSchema.OMOP_CDM,),
            "referenced_tables": ("omop_cdm.person",),
        }
    )
    assert ablation_receipt.executed_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO


def test_c7_small_cell_blocked_without_p_values() -> None:
    """C7 accepts SMALL_CELL_BLOCKED when both p-values are suppressed (None)."""
    base = make_c7()
    suppressed = StatisticalComputeResult(
        compute_id=base.compute_id,
        query_hash=base.query_hash,
        test_family=base.test_family,
        parametric_assumption_rationale=base.parametric_assumption_rationale,
        group_summaries=base.group_summaries,
        test_statistic=None,
        effect_size=None,
        ci_95=None,
        raw_p_value=None,
        fdr_adjusted_p_value=None,
        plotting_arrays=(),
        guardrails=(StatGuardrail.SMALL_CELL_BLOCKED,),
    )
    assert suppressed.raw_p_value is None
    assert suppressed.fdr_adjusted_p_value is None


@pytest.mark.parametrize("caveat_source", ["narrative", "stat_guardrail", "dq_ref"])
def test_c9_success_with_caveats_accepts_any_caveat_source(caveat_source: str) -> None:
    """C9 SUCCESS_WITH_CAVEATS passes when any one of the 3 caveat sources is present."""
    base = make_c9(status=ResponseStatus.SUCCESS_WITH_CAVEATS)
    stat_no_guardrail = StatisticalComputeResult.model_validate(
        {**make_c7().model_dump(), "guardrails": ()}
    )
    stat_with_guardrail = StatisticalComputeResult.model_validate(
        {**make_c7().model_dump(), "guardrails": (StatGuardrail.OBSERVATIONAL_NON_CAUSAL,)}
    )

    narrative = NarrativeBlock(
        summary_markdown=base.narrative.summary_markdown,
        evidence_citations=base.narrative.evidence_citations,
        caveat_banners=("Caveat banner present.",) if caveat_source == "narrative" else (),
        numerical_auditor_passed=True,
    )
    structured = StructuredEvidenceBlock(
        statistical_results=(
            stat_with_guardrail if caveat_source == "stat_guardrail" else stat_no_guardrail,
        ),
        dataframe_profile=base.structured_evidence.dataframe_profile,
        preview_rows=base.structured_evidence.preview_rows,
    )
    telemetry = GlassBoxTelemetryBlock(
        trace_id=base.telemetry.trace_id,
        total_latency_ms=base.telemetry.total_latency_ms,
        prompt_tokens=base.telemetry.prompt_tokens,
        completion_tokens=base.telemetry.completion_tokens,
        concept_sets=base.telemetry.concept_sets,
        cohort_state=base.telemetry.cohort_state,
        sql_receipts=base.telemetry.sql_receipts,
        dq_caveat_refs=("dq-cav-meas-01",) if caveat_source == "dq_ref" else (),
    )

    envelope = TriModalResponseEnvelope(
        response_id=base.response_id,
        session_id=base.session_id,
        turn_index=base.turn_index,
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        narrative=narrative,
        structured_evidence=structured,
        visual=base.visual,
        telemetry=telemetry,
    )
    assert envelope.status == ResponseStatus.SUCCESS_WITH_CAVEATS


def test_c4_allows_clinical_substrings_like_malunion_and_selectin() -> None:
    """C4 SQL-rejection regex must not false-positive on words like malunion or selectin."""
    base = make_c4().model_dump()
    base["entity_span"] = "Malunion of fracture and P-selectin expression"
    base["concepts"][0]["concept_name"] = "Malunion of fracture and P-selectin"
    base["rrf_provenance"][0]["matched_synonym"] = "P-selectin glycoprotein malunion"
    contract = ConceptSetContract.model_validate(base)
    assert "malunion" in contract.entity_span.lower()
    assert "selectin" in contract.concepts[0].concept_name.lower()


def test_c9_plain_success_allows_empty_c4_and_dq_refs_with_c5_and_c6() -> None:
    """C9 plain SUCCESS passes with zero caveats, C5+C6 present, and empty C4/DQ refs."""
    base = make_c9(status=ResponseStatus.SUCCESS_WITH_CAVEATS)
    stat_no_guardrail = StatisticalComputeResult.model_validate(
        {**make_c7().model_dump(), "guardrails": ()}
    )
    envelope = TriModalResponseEnvelope(
        response_id=base.response_id,
        session_id=base.session_id,
        turn_index=base.turn_index,
        status=ResponseStatus.SUCCESS,
        narrative=NarrativeBlock(
            summary_markdown="Cohort demographic distribution across 10,000 persons.",
            evidence_citations=("sql-rcpt-001",),
            caveat_banners=(),
            numerical_auditor_passed=True,
        ),
        structured_evidence=StructuredEvidenceBlock(
            statistical_results=(stat_no_guardrail,),
            dataframe_profile=base.structured_evidence.dataframe_profile,
            preview_rows=base.structured_evidence.preview_rows,
        ),
        visual=base.visual,
        telemetry=GlassBoxTelemetryBlock(
            trace_id="trace-demo-001",
            total_latency_ms=85.0,
            prompt_tokens=200,
            completion_tokens=80,
            concept_sets=(),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            dq_caveat_refs=(),
        ),
    )
    assert envelope.status == ResponseStatus.SUCCESS
