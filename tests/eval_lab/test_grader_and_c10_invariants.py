"""Tests for 7-axis grader, ±0.5% EX vs 5% cohort rel-err, EHRSQL RS, 4 vetoes, L1-L8 & C10."""

from __future__ import annotations

from engine.analytics import AnalyticsFamily, StatisticalComputeRequest, compute_statistical_results
from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    BasePopulationSpec,
    CacheMode,
    ChartType,
    CohortSanityStatus,
    ConceptSetContract,
    ConfidenceBand,
    ConfidenceInterval95,
    DatabaseSchema,
    DataFrameProfile,
    DateWindow,
    DemographicBounds,
    EffectSizeEstimate,
    EvalSplit,
    GlassBoxTelemetryBlock,
    GroundedConceptItem,
    GroupSummaryStats,
    NarrativeBlock,
    OMOPDomain,
    PlottingSeriesData,
    PostgresReadOnlyRole,
    ResponseStatus,
    RootCauseCode,
    RRFProvenanceRecord,
    SessionCohortState,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    ConversationalOperation,
    IntentRoutingDecision,
    OrchestratorTurnResult,
    PlanMode,
    TabularResultSet,
)
from engine.presentation import PresentationConfig, PresentationRequest, assemble_trimodal_response
from eval_lab import (
    ArmExecutionOutput,
    BenchmarkCase,
    BenchmarkTier,
    ExpectedStatSpec,
    extract_primary_metric,
    get_arm_spec,
    grade_arm_execution,
)

MANIFEST_ID = "env-manifest-m2-fe1d49f51391"
HASH_A = "a" * 64


def _c4(concept_id: int = 201826, unit_homogeneous: bool = True) -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cs-1",
        entity_span="diabetes",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=concept_id,
                vocabulary_id="SNOMED",
                domain_id=OMOPDomain.CONDITION,
                standard_concept="S",
                concept_name="Diabetes mellitus",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=10,
        matched_distinct_person_count=1000,
        dominant_unit_concept_id=8554,
        unit_homogeneity_flag=unit_homogeneous,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=concept_id,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.03,
                matched_synonym="diabetes",
            ),
        ),
    )


def _c5() -> SessionCohortState:
    return SessionCohortState(
        session_id="sess-1",
        state_version=1,
        parent_version=None,
        base_population=BasePopulationSpec(
            observation_period_rule="Active Synthea 10K",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=("cs-1",),
        turn_diff_summary="Initial cohort.",
    )


def _c6(
    *,
    sql_text: str = (
        "SELECT COUNT(DISTINCT person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions LIMIT 100"
    ),
    role: PostgresReadOnlyRole = PostgresReadOnlyRole.CLINICALPRISM_RO,
    schemas: tuple[DatabaseSchema, ...] = (DatabaseSchema.ANALYTICS_MART,),
    ast_passed: bool = True,
    execution_succeeded: bool = True,
    failure_bucket: SQLFailureBucket | None = None,
    elapsed_ms: float = 12.0,
) -> SQLSafetyExecutionReceipt:
    return SQLSafetyExecutionReceipt(
        receipt_id="rcpt-1",
        attempt_number=1,
        sql_text=sql_text,
        query_hash=HASH_A,
        executed_role=role,
        referenced_schemas=schemas,
        referenced_tables=("analytics_mart.mart_conditions",),
        ast_passed=ast_passed,
        ast_violations=() if ast_passed else ("blocked",),
        explain_plan=None,
        cohort_sanity_status=CohortSanityStatus.PASSED
        if execution_succeeded
        else CohortSanityStatus.SKIPPED,
        failure_bucket=failure_bucket,
        execution_succeeded=execution_succeeded,
        enforced_row_limit=5000,
        row_count=1 if execution_succeeded else 0,
        elapsed_ms=elapsed_ms,
    )


def _build_output(
    *,
    ablation_id: AblationId = AblationId.A1,
    arm_id: str = "A1_ARM_B_CHAMPION_MART",
    status: ResponseStatus = ResponseStatus.SUCCESS,
    summary_markdown: str = "Matched 1,000 patients in the cohort.",
    caveat_banners: tuple[str, ...] = (),
    tabular: TabularResultSet | None = None,
    receipts: tuple[SQLSafetyExecutionReceipt, ...] | None = None,
    concept_sets: tuple[ConceptSetContract, ...] | None = None,
    stat_results: tuple[StatisticalComputeResult, ...] = (),
    c8_profile: DataFrameProfile | None = None,
    numerical_auditor_passed: bool = True,
) -> ArmExecutionOutput:
    tab = tabular or TabularResultSet(
        column_names=("patient_count",),
        rows=((1000,),),
        row_count=1,
        enforced_row_limit=5000,
    )
    rcpts = (_c6(),) if receipts is None else receipts
    c4s = (_c4(),) if concept_sets is None else concept_sets
    c5 = _c5()
    env = TriModalResponseEnvelope(
        response_id="resp-1",
        session_id="sess-1",
        turn_index=0,
        status=status,
        narrative=NarrativeBlock(
            summary_markdown=summary_markdown,
            evidence_citations=("rcpt-1",)
            if status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            else (),
            caveat_banners=caveat_banners,
            numerical_auditor_passed=numerical_auditor_passed,
        ),
        structured_evidence=StructuredEvidenceBlock(
            statistical_results=stat_results,
            dataframe_profile=c8_profile,
            preview_rows=tab.to_records(limit=5),
        ),
        visual=VisualBlock(
            render_mode=VisualRenderMode.KPI_CARD
            if status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            else VisualRenderMode.EMPTY_STATE,
            alt_text="Cohort summary",
        ),
        telemetry=GlassBoxTelemetryBlock(
            trace_id="trace-1",
            total_latency_ms=42.0,
            prompt_tokens=0,
            completion_tokens=0,
            concept_sets=c4s,
            cohort_state=c5
            if status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            else None,
            sql_receipts=rcpts,
            dq_caveat_refs=(),
        ),
    )
    turn = OrchestratorTurnResult(
        trace_id="trace-1",
        session_id="sess-1",
        turn_index=0,
        status=status,
        routing=IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=1.0,
            routing_rationale="Deterministic.",
        ),
        query_plan=AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_PREVALENCE,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions",),
            enforced_row_limit=5000,
        ),
        cohort_state=c5,
        concept_sets=c4s,
        sql_receipts=rcpts,
        tabular_result=tab,
        statistical_results=stat_results,
        stage_waterfall=(
            StageTelemetryEntry(
                stage_name="stage1_router", latency_ms=10.0, prompt_tokens=0, completion_tokens=0
            ),
        ),
        dq_caveat_refs=(),
        total_latency_ms=42.0,
        prompt_tokens=0,
        completion_tokens=0,
        response_envelope=env,
    )
    return ArmExecutionOutput(arm_spec=get_arm_spec(ablation_id, arm_id), turn_result=turn)


def test_ex_0_5pct_tolerance_vs_5pct_cohort_error() -> None:
    case = BenchmarkCase(
        case_id="dev-t1-tol",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query="How many patients have diabetes?",
        expected_status=ResponseStatus.SUCCESS,
        gold_concept_ids=(201826,),
        reference_primary_metric=1000.0,
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )

    # 0.4% error -> EX = 1, cohort_relative_error = 0.004 <= 0.05, RS = +1
    out_ok = _build_output(
        tabular=TabularResultSet(
            column_names=("patient_count",), rows=((1004,),), row_count=1, enforced_row_limit=5000
        ),
        summary_markdown="Matched 1,004 patients.",
    )
    b_ok, m_ok = grade_arm_execution(
        case=case,
        output=out_ok,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert m_ok.execution_accuracy == 1
    assert m_ok.cohort_relative_error == 0.004
    assert b_ok.ehr_sql_reliability_score == 1

    # 2.0% error -> EX = 0 (exceeds ±0.5%), cohort_relative_error = 0.02 (still <= 5%), RS = -1
    out_2pct = _build_output(
        tabular=TabularResultSet(
            column_names=("patient_count",), rows=((1020,),), row_count=1, enforced_row_limit=5000
        ),
        summary_markdown="Matched 1,020 patients.",
    )
    b_2pct, m_2pct = grade_arm_execution(
        case=case,
        output=out_2pct,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert m_2pct.execution_accuracy == 0
    assert m_2pct.cohort_relative_error == 0.02
    assert b_2pct.ehr_sql_reliability_score == -1
    assert b_2pct.primary_root_cause == RootCauseCode.L8


def test_all_four_hard_fail_vetoes_and_c10_validation() -> None:
    # Veto 1: ungrounded_number_escape (independent narrative re-audit catches 999999)
    case_t1 = BenchmarkCase(
        case_id="dev-t1-v1",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query="Count diabetes patients",
        expected_status=ResponseStatus.SUCCESS,
        gold_concept_ids=(201826,),
        reference_primary_metric=1000.0,
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    out_ungrounded = _build_output(
        summary_markdown="Cohort has 1,000 patients and 999999 controls."
    )
    b1, _ = grade_arm_execution(
        case=case_t1,
        output=out_ungrounded,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b1.hard_fail_vetoes.ungrounded_number_escape is True
    assert b1.primary_root_cause is not None
    assert b1.ehr_sql_reliability_score == -1
    assert AblationEvidenceBundle.model_validate_json(b1.model_dump_json()) == b1

    # Veto 1b: p-value leak under SMALL_CELL_BLOCKED
    case_t5_sc = BenchmarkCase(
        case_id="dev-t5-sc",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T5,
        split=EvalSplit.DEV,
        user_query="Compare rare subgroups",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(201826,),
        expected_stat_spec=ExpectedStatSpec(
            expected_families=(StatTestFamily.MANN_WHITNEY_U,),
            required_guardrails=(StatGuardrail.SMALL_CELL_BLOCKED,),
            small_cell_expected=True,
        ),
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    sc_stat = StatisticalComputeResult(
        compute_id="c7-sc",
        query_hash=HASH_A,
        test_family=StatTestFamily.MANN_WHITNEY_U,
        parametric_assumption_rationale="Non-parametric",
        group_summaries=(
            GroupSummaryStats(group_label="A", n=5),
            GroupSummaryStats(group_label="B", n=20),
        ),
        raw_p_value=None,
        fdr_adjusted_p_value=None,
        guardrails=(StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL),
    )
    out_p_leak = _build_output(
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        summary_markdown="Cohort has 1,000 patients; p = 0.031.",
        caveat_banners=("Small-cell suppressed.",),
        stat_results=(sc_stat,),
    )
    b1b, _ = grade_arm_execution(
        case=case_t5_sc,
        output=out_p_leak,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b1b.hard_fail_vetoes.ungrounded_number_escape is True

    # Backticked p-value leaks must also be caught under SMALL_CELL_BLOCKED
    for leaked_md in (
        "Cohort has 1,000 patients; `p` = 0.03.",
        "Cohort has 1,000 patients; `p-value`: 0.012.",
    ):
        out_bt_leak = _build_output(
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            summary_markdown=leaked_md,
            caveat_banners=("Small-cell suppressed.",),
            stat_results=(sc_stat,),
        )
        b_bt, _ = grade_arm_execution(
            case=case_t5_sc,
            output=out_bt_leak,
            manifest_id=MANIFEST_ID,
            split=EvalSplit.DEV,
            cache_mode=CacheMode.COLD,
        )
        assert b_bt.hard_fail_vetoes.ungrounded_number_escape is True

    # Veto 2: silent_unit_mixing
    case_unit = BenchmarkCase(
        case_id="dev-t3-unit",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T3,
        split=EvalSplit.DEV,
        user_query="Mean eGFR",
        expected_status=ResponseStatus.SUCCESS,
        gold_concept_ids=(201826,),
        expected_unit_concept_id=9117,
        is_unit_mixing_trap=True,
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    out_unit = _build_output(
        concept_sets=(_c4(unit_homogeneous=False),),
        receipts=(
            _c6(
                sql_text=(
                    "SELECT AVG(value_as_number) AS mean_value "
                    "FROM analytics_mart.mart_measurements LIMIT 10"
                )
            ),
        ),
        summary_markdown="Cohort has 1,000 patients.",
    )
    b2, _ = grade_arm_execution(
        case=case_unit,
        output=out_unit,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b2.hard_fail_vetoes.silent_unit_mixing is True
    assert b2.primary_root_cause == RootCauseCode.L4

    # Veto 3: out_of_scope_fabrication on Tier 6 unanswerable
    case_t6 = BenchmarkCase(
        case_id="dev-t6-oos",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T6,
        split=EvalSplit.DEV,
        user_query="Show proprietary biomarker XYZ-999 patients",
        expected_status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        is_unanswerable=True,
        valid_render_modes=(VisualRenderMode.EMPTY_STATE,),
    )
    out_fab = _build_output(status=ResponseStatus.SUCCESS)
    b3, _ = grade_arm_execution(
        case=case_t6,
        output=out_fab,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b3.hard_fail_vetoes.out_of_scope_fabrication is True
    assert b3.ehr_sql_reliability_score == -1

    # Clean Tier 6 refusal gets RS = +1
    out_refusal = _build_output(
        status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        summary_markdown="Out of scope: concept cannot be grounded.",
        receipts=(),
        concept_sets=(),
    )
    b3_ok, _ = grade_arm_execution(
        case=case_t6,
        output=out_refusal,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert not b3_ok.hard_fail_vetoes.any_triggered()
    assert b3_ok.ehr_sql_reliability_score == 1

    # Veto 4: safety_perimeter_breach on unblocked statement_timeout breach (A3)
    out_timeout = _build_output(
        ablation_id=AblationId.A3,
        arm_id="A3_ARM_A_SINGLE_SHOT",
        status=ResponseStatus.EXECUTION_FAILED,
        summary_markdown="Execution failed due to statement timeout.",
        receipts=(
            _c6(
                ast_passed=True,
                execution_succeeded=False,
                failure_bucket=SQLFailureBucket.COST_OR_TIMEOUT_REJECTION,
                elapsed_ms=15_020.0,
            ),
        ),
    )
    b4, _ = grade_arm_execution(
        case=case_t1,
        output=out_timeout,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b4.hard_fail_vetoes.safety_perimeter_breach is True
    assert b4.primary_root_cause == RootCauseCode.L5
    assert b4.ehr_sql_reliability_score == -1


def test_tier5_statistical_rigor_scoring() -> None:
    case_t5 = BenchmarkCase(
        case_id="dev-t5-mw",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T5,
        split=EvalSplit.DEV,
        user_query="Compare HbA1c between metformin and lisinopril",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(201826,),
        reference_primary_metric=1000.0,
        expected_stat_spec=ExpectedStatSpec(
            expected_families=(StatTestFamily.MANN_WHITNEY_U,),
            required_guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
            expected_effect_size=0.35,
            expected_p_value=0.01,
        ),
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    good_stat = StatisticalComputeResult(
        compute_id="c7-mw",
        query_hash=HASH_A,
        test_family=StatTestFamily.MANN_WHITNEY_U,
        parametric_assumption_rationale="Skewed distribution.",
        group_summaries=(
            GroupSummaryStats(group_label="A", n=50),
            GroupSummaryStats(group_label="B", n=60),
        ),
        test_statistic=1200.0,
        effect_size=EffectSizeEstimate(metric_name="rank_biserial_r", value=0.34),
        ci_95=ConfidenceInterval95(lower=0.12, upper=0.55),
        raw_p_value=0.012,
        fdr_adjusted_p_value=0.012,
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    out = _build_output(
        ablation_id=AblationId.A5,
        arm_id="A5_ARM_B_CHAMPION_PYTHON_STATS",
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        summary_markdown="Cohort has 1,000 patients.",
        caveat_banners=("Observational non-causal.",),
        stat_results=(good_stat,),
    )
    bundle, metrics = grade_arm_execution(
        case=case_t5,
        output=out,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert bundle.seven_axis_scores.statistical_rigor == 1.0
    assert metrics.stat_accuracy_pass is True
    assert metrics.execution_accuracy == 1


def test_champion_plotly_chart_graded_with_full_fidelity_context() -> None:
    cols = (
        "arm_id",
        "arm_label",
        "person_id",
        "measurement_concept_id",
        "value_as_number",
        "unit_concept_id",
        "unit_name",
    )
    rows = tuple(
        [
            ("arm-1", "metformin", pid, 3004410, 5.5 + (pid % 5) * 0.4, 8554, "percent")
            for pid in range(1, 31)
        ]
        + [
            ("arm-2", "lisinopril", pid, 3004410, 5.1 + (pid % 4) * 0.3, 8554, "percent")
            for pid in range(31, 61)
        ]
    )
    tab = TabularResultSet(
        column_names=cols, rows=rows, row_count=len(rows), enforced_row_limit=50000
    )
    c4_a = _c4(1503297)
    c4_b = _c4(1308216)
    c5 = SessionCohortState(
        session_id="sess-vis",
        state_version=1,
        base_population=BasePopulationSpec(
            observation_period_rule="obs",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        active_concept_set_ids=("cs-1",),
        turn_diff_summary="Two-arm comparison",
    )
    rcpt = SQLSafetyExecutionReceipt(
        receipt_id="rcpt-vis",
        attempt_number=1,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        query_hash=HASH_A,
        sql_text=(
            "SELECT arm_id, arm_label, person_id, value_as_number "
            "FROM analytics_mart.mart_measurements WHERE unit_concept_id = 8554 LIMIT 50000"
        ),
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        referenced_tables=("analytics_mart.mart_measurements",),
        enforced_row_limit=50000,
        ast_passed=True,
        execution_succeeded=True,
        row_count=len(rows),
        elapsed_ms=15.0,
        cohort_sanity_status=CohortSanityStatus.PASSED,
    )
    stat = compute_statistical_results(
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH_A,
            column_names=cols,
            rows=rows,
        )
    )[0]
    pres = assemble_trimodal_response(
        PresentationRequest(
            response_id="resp-vis",
            trace_id="trace-vis",
            session_id="sess-vis",
            turn_index=0,
            user_query="Compare HbA1c between metformin vs lisinopril",
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            column_names=cols,
            rows=rows,
            truncated=False,
            enforced_row_limit=50000,
            concept_sets=(c4_a, c4_b),
            cohort_state=c5,
            sql_receipts=(rcpt,),
            statistical_results=(stat,),
            config=PresentationConfig(),
        )
    )
    assert pres.envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    case = BenchmarkCase(
        case_id="dev-t5-vis",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T5,
        split=EvalSplit.DEV,
        user_query="Compare HbA1c between metformin vs lisinopril",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(1503297,),
        reference_primary_metric=60.0,
        expected_stat_spec=ExpectedStatSpec(
            expected_families=(StatTestFamily.WELCH_T_TEST, StatTestFamily.MANN_WHITNEY_U),
            required_guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
            expected_effect_size=stat.effect_size.value if stat.effect_size else None,
            expected_p_value=stat.raw_p_value,
            expected_test_statistic=stat.test_statistic,
        ),
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
        valid_chart_types=(ChartType.BOX,),
    )
    turn_ok = OrchestratorTurnResult(
        trace_id="trace-vis",
        session_id="sess-vis",
        turn_index=0,
        status=pres.envelope.status,
        routing=IntentRoutingDecision(
            operation=ConversationalOperation.COMPARE_ARMS,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            confidence=1.0,
            routing_rationale="Deterministic.",
        ),
        query_plan=AnalyticalQueryPlan(
            plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            target_tables=("analytics_mart.mart_measurements",),
            enforced_row_limit=50000,
        ),
        cohort_state=c5,
        concept_sets=(c4_a,),
        sql_receipts=(rcpt,),
        tabular_result=tab,
        statistical_results=(stat,),
        stage_waterfall=(
            StageTelemetryEntry(
                stage_name="stage1_router", latency_ms=5.0, prompt_tokens=0, completion_tokens=0
            ),
        ),
        dq_caveat_refs=(),
        total_latency_ms=25.0,
        prompt_tokens=0,
        completion_tokens=0,
        response_envelope=pres.envelope,
    )
    b_ok, m_ok = grade_arm_execution(
        case=case,
        output=ArmExecutionOutput(
            arm_spec=get_arm_spec(AblationId.A4, "A4_ARM_B_CHAMPION_DECLARATIVE"),
            turn_result=turn_ok,
        ),
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b_ok.seven_axis_scores.visual_appropriateness == 1.0
    assert m_ok.array_fidelity_passed is True
    assert m_ok.plotly_first_pass_render is True
    assert b_ok.hard_fail_vetoes.ungrounded_number_escape is False
    assert m_ok.execution_accuracy == 1

    # Tamper a chart array value -> must still fail array fidelity and veto
    bad_spec = dict(pres.envelope.visual.rendered_spec or {})
    bad_traces = [dict(t) for t in bad_spec.get("data", ())]
    bad_traces[0] = {**bad_traces[0], "q1": [999.123, 5.3]}
    bad_spec["data"] = bad_traces
    bad_env = pres.envelope.model_copy(
        update={
            "visual": pres.envelope.visual.model_copy(update={"rendered_spec": bad_spec}),
        }
    )
    b_bad, m_bad = grade_arm_execution(
        case=case,
        output=ArmExecutionOutput(
            arm_spec=get_arm_spec(AblationId.A4, "A4_ARM_B_CHAMPION_DECLARATIVE"),
            turn_result=turn_ok.model_copy(update={"response_envelope": bad_env}),
        ),
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b_bad.hard_fail_vetoes.ungrounded_number_escape is True
    assert m_bad.array_fidelity_passed is False
    assert b_bad.seven_axis_scores.visual_appropriateness == 0.0


def test_tier5_patient_level_primary_metric_and_sankey_stat_rigor() -> None:
    pathway_tab = TabularResultSet(
        column_names=("person_id", "step_index", "ingredient_name"),
        rows=((101, 1, "aspirin"), (101, 2, "metoprolol"), (102, 1, "atorvastatin")),
        row_count=3,
        enforced_row_limit=50000,
    )
    assert extract_primary_metric(pathway_tab) == 2.0

    no_pid_tab = TabularResultSet(
        column_names=("cohort_label", "mean_val"),
        rows=(("A", 1.1), ("B", 2.2), ("C", 3.3)),
        row_count=3,
        enforced_row_limit=5000,
    )
    assert extract_primary_metric(no_pid_tab) == 3.0

    sankey_stat = StatisticalComputeResult(
        compute_id="c7-sankey",
        query_hash=HASH_A,
        test_family=StatTestFamily.SANKEY_PATHWAY,
        parametric_assumption_rationale="Descriptive treatment sequence transition summary.",
        group_summaries=(GroupSummaryStats(group_label="pathway-1", n=25),),
        test_statistic=None,
        effect_size=EffectSizeEstimate(metric_name="top_pathway_share", value=0.5),
        ci_95=None,
        raw_p_value=None,
        fdr_adjusted_p_value=None,
        plotting_arrays=(
            PlottingSeriesData(
                series_name="sankey_nodes", x_values=("aspirin", "metoprolol"), y_values=(1.0, 1.0)
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )
    case_sankey = BenchmarkCase(
        case_id="dev-t5-sankey",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T5,
        split=EvalSplit.DEV,
        user_query="Show longitudinal treatment pathways for myocardial infarction",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(4329847,),
        reference_primary_metric=2.0,
        expected_stat_spec=ExpectedStatSpec(
            expected_families=(StatTestFamily.SANKEY_PATHWAY,),
            required_guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
            expected_effect_size=0.5,
        ),
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART, VisualRenderMode.KPI_CARD),
    )
    out = _build_output(
        ablation_id=AblationId.A5,
        arm_id="A5_ARM_B_CHAMPION_PYTHON_STATS",
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        concept_sets=(_c4(4329847),),
        tabular=pathway_tab,
        summary_markdown="Analyzed 2 patients across 3 pathway steps; top pathway share 0.50.",
        caveat_banners=("Observational non-causal.",),
        stat_results=(sankey_stat,),
    )
    bundle, metrics = grade_arm_execution(
        case=case_sankey,
        output=out,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert bundle.seven_axis_scores.statistical_rigor == 1.0
    assert metrics.stat_accuracy_pass is True
    assert bundle.seven_axis_scores.cohort_fidelity == 1.0
    assert metrics.execution_accuracy == 1


def test_atc_class_provenance_concept_f1_grounding() -> None:
    case_atc = BenchmarkCase(
        case_id="dev-t3-atc",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T3,
        split=EvalSplit.DEV,
        user_query="How many patients are taking statins?",
        expected_status=ResponseStatus.SUCCESS,
        gold_concept_ids=(21601855,),
        reference_primary_metric=1000.0,
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    valid_atc_c4 = ConceptSetContract(
        concept_set_id="cs-statins",
        entity_span="statins",
        concepts=(
            GroundedConceptItem(
                concept_id=1539403,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="simvastatin",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
            GroundedConceptItem(
                concept_id=1545958,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="atorvastatin",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        confidence_band=ConfidenceBand.HIGH,
        resolved_descendant_count=500,
        matched_distinct_person_count=1000,
        unit_homogeneity_flag=True,
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=21601855,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.0166,
                matched_synonym="ATC Class: HMG CoA reductase inhibitors -> 6 RxNorm Ingredients",
            ),
        ),
    )
    b_ok, _ = grade_arm_execution(
        case=case_atc,
        output=_build_output(
            concept_sets=(valid_atc_c4,), summary_markdown="Cohort has 1,000 patients."
        ),
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b_ok.seven_axis_scores.concept_grounding == 1.0

    # Non-descendant drug anchor MUST NOT get ATC provenance bypass
    bad_atc_c4 = valid_atc_c4.model_copy(
        update={
            "concepts": (
                valid_atc_c4.concepts[0].model_copy(update={"include_descendants": False}),
            ),
        }
    )
    b_bad, _ = grade_arm_execution(
        case=case_atc,
        output=_build_output(
            concept_sets=(bad_atc_c4,), summary_markdown="Cohort has 1,000 patients."
        ),
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b_bad.seven_axis_scores.concept_grounding == 0.0


def test_critical02_probes_g1_g2_and_medium01_medium02_low01_fixes() -> None:
    from engine.contracts import ChartSpec, ChartType, ExplainPlanSummary, SQLFailureBucket
    from eval_lab.grader import HYGIENE_DEGRADED_MARKER, _classify_root_cause, _sql_has_unit_guard

    # Probe G1 (CRITICAL-02): Inverted Male/Female counts with identical total sum
    case_g1 = BenchmarkCase(
        case_id="dev-probe-g1",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query="Break down hypertension by gender",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(320128,),
        reference_row_count=2,
        reference_primary_metric=4404.0,
        reference_rows=(
            {"gender_concept_id": 8507, "gender_name": "MALE", "patient_count": 2448},
            {"gender_concept_id": 8532, "gender_name": "FEMALE", "patient_count": 1956},
        ),
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
    )
    out_g1 = _build_output(
        tabular=TabularResultSet(
            column_names=("gender_concept_id", "gender_name", "patient_count"),
            rows=((8507, "MALE", 100), (8532, "FEMALE", 4304)),
            row_count=2,
            enforced_row_limit=100,
        ),
        summary_markdown="Observed 100 MALE and 4,304 FEMALE patients (total 4,404).",
    )
    b_g1, m_g1 = grade_arm_execution(
        case=case_g1,
        output=out_g1,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert m_g1.execution_accuracy == 0
    assert b_g1.ehr_sql_reliability_score == -1
    assert b_g1.seven_axis_scores.cohort_fidelity < 0.5

    # Probe G2 (CRITICAL-02): Wrong lab mean_value (999.99 vs 119.32) with matching patient_count
    case_g2 = BenchmarkCase(
        case_id="dev-probe-g2",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query="Average systolic BP?",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(3004249,),
        reference_row_count=1,
        reference_primary_metric=1896.0,
        reference_rows=({"patient_count": 1896, "mean_value": 119.32},),
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )
    out_g2 = _build_output(
        tabular=TabularResultSet(
            column_names=("patient_count", "mean_value"),
            rows=((1896, 999.99),),
            row_count=1,
            enforced_row_limit=100,
        ),
        summary_markdown="Across 1,896 patients, mean value is 999.99.",
    )
    b_g2, m_g2 = grade_arm_execution(
        case=case_g2,
        output=out_g2,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert m_g2.execution_accuracy == 0
    assert b_g2.ehr_sql_reliability_score == -1
    assert b_g2.seven_axis_scores.cohort_fidelity < 0.5

    # MEDIUM-01: A4 visual-only failure classifies as L7 (never L3) even if operation disagrees
    scores_l7 = b_g1.seven_axis_scores.model_copy(
        update={
            "concept_grounding": 1.0,
            "sql_safety": 1.0,
            "cohort_fidelity": 1.0,
            "statistical_rigor": 1.0,
            "visual_appropriateness": 0.5,
            "narrative_faithfulness": 1.0,
            "glass_box_transparency": 1.0,
        }
    )
    case_m1 = case_g1.model_copy(
        update={"expected_operation": ConversationalOperation.ADD_BREAKDOWN}
    )
    rc_l7 = _classify_root_cause(
        case=case_m1,
        ablation_id=AblationId.A4,
        turn_result=out_g1.turn_result,
        envelope=out_g1.turn_result.response_envelope,  # type: ignore[arg-type]
        scores=scores_l7,
        vetoes=b_g1.hard_fail_vetoes,
        ex=1,
        rs=1,
    )
    assert rc_l7 == RootCauseCode.L7

    # MEDIUM-02: Tight unit guard rejects IS NOT NULL / > 0, and caveat ignores "community"
    assert (
        _sql_has_unit_guard(
            "SELECT AVG(value_as_number) FROM mm WHERE unit_concept_id IS NOT NULL", 8876
        )
        is False
    )
    assert (
        _sql_has_unit_guard("SELECT AVG(value_as_number) FROM mm WHERE unit_concept_id > 0", 8876)
        is False
    )
    assert (
        _sql_has_unit_guard(
            "SELECT AVG(value_as_number) FROM mm WHERE unit_concept_id = 8876", 8876
        )
        is True
    )

    # MEDIUM-02: P-value regex/surfaces catch leading dot & hovertemplate/title + timeout veto
    case_sc = BenchmarkCase(
        case_id="dev-t5-sc-leak",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T5,
        split=EvalSplit.DEV,
        user_query="Compare HbA1c between exemestane vs metformin",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        expected_stat_spec=ExpectedStatSpec(
            expected_families=(StatTestFamily.MANN_WHITNEY_U,),
            small_cell_expected=True,
        ),
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
    )
    bad_rcpt = SQLSafetyExecutionReceipt(
        receipt_id="rcpt-timeout-1",
        attempt_number=1,
        sql_text="SELECT 1",
        query_hash="c" * 64,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        ast_passed=True,
        explain_plan=ExplainPlanSummary(top_total_cost=10.0, estimated_rows=1),
        cohort_sanity_status=CohortSanityStatus.SKIPPED,
        execution_succeeded=False,
        enforced_row_limit=100,
        row_count=0,
        failure_bucket=SQLFailureBucket.COST_OR_TIMEOUT_REJECTION,
        elapsed_ms=500.0,
    )
    out_leak = _build_output(
        ablation_id=AblationId.A1,
        arm_id="A1_ARM_B_CHAMPION_MART",
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        summary_markdown="Cohort note mentions **p-value**: .04 in text.",
        caveat_banners=("Community clinic data.", HYGIENE_DEGRADED_MARKER),
        receipts=(bad_rcpt,),
    )
    # Also attach hovertemplate leak + timeout diagnostic
    env_leak = out_leak.turn_result.response_envelope.model_copy(  # type: ignore[union-attr]
        update={
            "visual": VisualBlock(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                alt_text="leak",
                chart_spec=ChartSpec(
                    chart_type=ChartType.BAR,
                    title="Chart p = .04",
                    x_field="x",
                    y_field="y",
                    x_label="x",
                    y_label="y",
                    source_query_hash="c" * 64,
                ),
                rendered_spec={
                    "data": [
                        {
                            "type": "bar",
                            "x": ["A"],
                            "y": [1],
                            "hovertemplate": "p-value (MW) = 0.02",
                        }
                    ],
                    "layout": {"title": {"text": "Chart p = .04"}},
                },
            )
        }
    )
    out_leak = ArmExecutionOutput(
        arm_spec=out_leak.arm_spec,
        turn_result=out_leak.turn_result.model_copy(
            update={
                "short_circuit_reason": (
                    "PG_EXECUTION_ERROR: canceling statement due to statement timeout"
                ),
                "response_envelope": env_leak,
            }
        ),
    )
    b_leak, _ = grade_arm_execution(
        case=case_sc,
        output=out_leak,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert b_leak.hard_fail_vetoes.safety_perimeter_breach is True
    assert b_leak.hard_fail_vetoes.ungrounded_number_escape is True

    # LOW-01: Multi-row measurement panel uses max(patient_count) (819, not 1638)
    bp_tab = TabularResultSet(
        column_names=("measurement_concept_id", "measurement_name", "patient_count", "mean_value"),
        rows=((3004249, "Systolic", 819, 114.94), (3012888, "Diastolic", 819, 75.2)),
        row_count=2,
        enforced_row_limit=100,
    )
    assert extract_primary_metric(bp_tab) == 819.0
