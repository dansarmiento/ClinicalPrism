"""Deterministic valid fixture builders for C1-C10 contracts."""

from datetime import UTC, date, datetime

from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    AllowedJoinEdge,
    BasePopulationSpec,
    CacheMode,
    CanonicalKPIDefinition,
    ChartSpec,
    ChartType,
    CohortFilterCriterion,
    CohortSanityStatus,
    ColumnProfile,
    ColumnSemanticRole,
    ComparisonArmSpec,
    ConceptSetContract,
    ConfidenceBand,
    ConfidenceInterval95,
    DatabaseSchema,
    DataFrameProfile,
    DateWindow,
    DemographicBounds,
    DomainUnitCompletenessRate,
    DomainUnmappedRate,
    DQAuditSummary,
    DQCaveat,
    DQStatus,
    DualKeyColumnSpec,
    EffectSizeEstimate,
    EnvironmentManifest,
    EvalSplit,
    ExplainPlanSummary,
    GlassBoxTelemetryBlock,
    GroundedConceptItem,
    GroupSummaryStats,
    HardFailVetoFlags,
    IndexEventAnchor,
    KahnCheckResult,
    KahnDQCategory,
    MartTableMetadata,
    NarrativeBlock,
    NumericDigest,
    OMOPDomain,
    PlottingSeriesData,
    PostgresReadOnlyRole,
    ResponseStatus,
    RootCauseCode,
    RRFProvenanceRecord,
    SemanticMetadataCatalog,
    SessionCohortState,
    SevenAxisScores,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    StructuredEvidenceBlock,
    SyntheaCoverageBoundary,
    TemporalGranularity,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)

FIXED_TS = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
DUMMY_HASH = "a" * 64


def make_c1() -> EnvironmentManifest:
    """Build a valid C1 EnvironmentManifest."""
    return EnvironmentManifest(
        manifest_id="manifest-m0-001",
        created_at=FIXED_TS,
        git_sha="abcdef1234567890",
        python_version="3.12.16",
        postgres_major_version=16,
        dbt_version="1.9.0",
        synthea_version="3.3.0",
        synthea_seed=42,
        synthea_geography="Massachusetts",
        cohort_tier_size=10000,
        omop_cdm_version="5.4",
        omop_vocab_release="v5.0_2025_Q4",
        postgres_index_inventory_hash=DUMMY_HASH,
        llm_provider="anthropic",
        llm_model_id="claude-sonnet-4-5",
        read_only_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        allowed_schemas=(DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB),
        isolated_schemas=(
            DatabaseSchema.SYNTHEA_RAW,
            DatabaseSchema.VOCAB,
            DatabaseSchema.OMOP_CDM,
            DatabaseSchema.ANALYTICS_MART,
        ),
    )


def make_c2() -> DQAuditSummary:
    """Build a valid C2 DQAuditSummary."""
    return DQAuditSummary(
        audit_id="dq-audit-001",
        executed_at=FIXED_TS,
        manifest_id="manifest-m0-001",
        overall_status=DQStatus.WARN,
        kahn_checks=(
            KahnCheckResult(
                check_id="kahn-comp-01",
                category=KahnDQCategory.COMPLETENESS,
                description="person_id non-null in mart_patient_summary",
                table_name="analytics_mart.mart_patient_summary",
                status=DQStatus.PASS,
                violated_row_count=0,
                total_row_count=10000,
            ),
        ),
        domain_unmapped_rates=(
            DomainUnmappedRate(
                domain=OMOPDomain.CONDITION,
                unmapped_concept_zero_count=12,
                total_row_count=1200,
                unmapped_rate=0.01,
            ),
        ),
        domain_unit_completeness_rates=(
            DomainUnitCompletenessRate(
                domain=OMOPDomain.MEASUREMENT,
                unit_populated_count=980,
                total_row_count=1000,
                completeness_rate=0.98,
            ),
        ),
        caveats=(
            DQCaveat(
                caveat_id="dq-cav-meas-01",
                severity=DQStatus.WARN,
                domain=OMOPDomain.MEASUREMENT,
                message="2% of measurement rows lack standardized unit_concept_id.",
            ),
        ),
    )


def make_c3() -> SemanticMetadataCatalog:
    """Build a valid C3 SemanticMetadataCatalog."""
    return SemanticMetadataCatalog(
        catalog_version="1.0.0",
        generated_at=FIXED_TS,
        tables=(
            MartTableMetadata(
                schema_name=DatabaseSchema.ANALYTICS_MART,
                table_name="mart_condition_occurrence",
                grain_statement="One row per condition occurrence episode per person.",
                dual_key_columns=(
                    DualKeyColumnSpec(
                        concept_id_column="condition_concept_id",
                        concept_name_column="condition_concept_name",
                        domain=OMOPDomain.CONDITION,
                        description="Standardized SNOMED condition key and label.",
                    ),
                ),
                anti_duplication_warnings=("Aggregate with COUNT(DISTINCT person_id).",),
            ),
        ),
        canonical_kpis=(
            CanonicalKPIDefinition(
                kpi_id="kpi-prevalence",
                name="Period Prevalence",
                formula_description="Distinct exposed persons / active cohort persons",
                numerator_definition="COUNT(DISTINCT person_id) with condition",
                denominator_definition="COUNT(DISTINCT person_id) in observation period",
                unit_label="proportion",
                primary_table="analytics_mart.mart_condition_occurrence",
            ),
        ),
        allowed_join_graph=(
            AllowedJoinEdge(
                left_table="analytics_mart.mart_patient_summary",
                right_table="analytics_mart.mart_condition_occurrence",
                join_keys=("person_id",),
                cardinality="1:N",
                join_notes="Always aggregate before comparing person-level rates.",
            ),
        ),
        synthea_coverage_boundaries=(
            SyntheaCoverageBoundary(
                domain=OMOPDomain.DEVICE,
                coverage_summary="Synthetic US population coverage with limited device implants.",
                known_gaps=("Over-the-counter medications under-captured.",),
            ),
        ),
    )


def make_c4() -> ConceptSetContract:
    """Build a valid C4 ConceptSetContract."""
    return ConceptSetContract(
        concept_set_id="cs-t2dm-001",
        entity_span="Type 2 diabetes mellitus",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=201826,
                vocabulary_id="SNOMED",
                domain_id=OMOPDomain.CONDITION,
                standard_concept="S",
                concept_name="Type 2 diabetes mellitus",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=42,
        matched_distinct_person_count=850,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(201254,),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=201826,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.0328,
                matched_synonym="Type 2 diabetes mellitus",
            ),
        ),
    )


def make_c5() -> SessionCohortState:
    """Build a valid C5 SessionCohortState."""
    return SessionCohortState(
        session_id="sess-001",
        state_version=2,
        parent_version=1,
        base_population=BasePopulationSpec(
            observation_period_rule="Active observation >= 365 days prior to index",
            date_bounds=DateWindow(start_date=date(2015, 1, 1), end_date=date(2025, 12, 31)),
            demographics=DemographicBounds(
                min_age=18,
                max_age=85,
                allowed_gender_concept_ids=(8507, 8532),
            ),
        ),
        index_event_anchor=IndexEventAnchor(
            anchor_concept_set_id="cs-t2dm-001",
            anchor_description="First qualifying Type 2 diabetes diagnosis",
            lookback_days=365,
            followup_days=730,
        ),
        active_concept_set_ids=("cs-t2dm-001",),
        inclusion_criteria=(
            CohortFilterCriterion(
                criterion_id="inc-01",
                concept_set_id="cs-t2dm-001",
                label="T2DM diagnosis",
                min_occurrences=1,
            ),
        ),
        exclusion_criteria=(),
        comparison_arms=(
            ComparisonArmSpec(arm_id="arm-a", label="Metformin", concept_set_ids=("cs-met-01",)),
            ComparisonArmSpec(arm_id="arm-b", label="Sulfonylurea", concept_set_ids=("cs-su-01",)),
        ),
        active_granularity=TemporalGranularity.MONTH,
        active_unit_concept_id=8840,
        turn_diff_summary="Added index event anchor with 730-day follow-up.",
    )


def make_c6() -> SQLSafetyExecutionReceipt:
    """Build a valid C6 SQLSafetyExecutionReceipt."""
    return SQLSafetyExecutionReceipt(
        receipt_id="sql-rcpt-001",
        attempt_number=1,
        sql_text=(
            "SELECT condition_concept_id, COUNT(DISTINCT person_id) "
            "FROM analytics_mart.mart_condition_occurrence GROUP BY 1 LIMIT 100"
        ),
        query_hash=DUMMY_HASH,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        referenced_tables=("analytics_mart.mart_condition_occurrence",),
        ast_passed=True,
        ast_violations=(),
        explain_plan=ExplainPlanSummary(
            top_total_cost=124.5,
            estimated_rows=45,
            plan_warnings=(),
        ),
        cohort_sanity_status=CohortSanityStatus.PASSED,
        failure_bucket=None,
        execution_succeeded=True,
        enforced_row_limit=1000,
        row_count=12,
        elapsed_ms=18.4,
    )


def make_c7() -> StatisticalComputeResult:
    """Build a valid C7 StatisticalComputeResult."""
    return StatisticalComputeResult(
        compute_id="stat-001",
        query_hash=DUMMY_HASH,
        test_family=StatTestFamily.WELCH_T_TEST,
        parametric_assumption_rationale="Both arms n > 30 with continuous HbA1c distributions.",
        group_summaries=(
            GroupSummaryStats(
                group_label="Metformin",
                n=420,
                median=7.1,
                iqr=0.9,
                mean=7.2,
                sd=0.8,
            ),
            GroupSummaryStats(
                group_label="Sulfonylurea",
                n=380,
                median=7.6,
                iqr=1.1,
                mean=7.7,
                sd=0.95,
            ),
        ),
        test_statistic=-8.02,
        effect_size=EffectSizeEstimate(metric_name="cohens_d", value=-0.57),
        ci_95=ConfidenceInterval95(lower=-0.71, upper=-0.43),
        raw_p_value=0.0001,
        fdr_adjusted_p_value=0.0002,
        plotting_arrays=(
            PlottingSeriesData(
                series_name="Mean HbA1c",
                x_values=("Metformin", "Sulfonylurea"),
                y_values=(7.2, 7.7),
                lower_ci=(7.12, 7.60),
                upper_ci=(7.28, 7.80),
            ),
        ),
        guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
    )


def make_c8() -> DataFrameProfile:
    """Build a valid C8 DataFrameProfile."""
    return DataFrameProfile(
        profile_id="prof-001",
        query_hash=DUMMY_HASH,
        row_count=2,
        column_count=2,
        truncated=False,
        columns=(
            ColumnProfile(
                name="arm_label",
                semantic_role=ColumnSemanticRole.NOMINAL_CATEGORICAL,
                null_count=0,
                null_rate=0.0,
                distinct_count=2,
                max_label_length=12,
                unit_concept_id=None,
            ),
            ColumnProfile(
                name="mean_hba1c",
                semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                null_count=0,
                null_rate=0.0,
                distinct_count=2,
                max_label_length=4,
                unit_concept_id=8554,
            ),
        ),
        time_series_gap_flag=False,
        unit_homogeneity_checked=True,
        unit_homogeneous=True,
        homogeneous_unit_concept_id=8554,
        pre_computed_numeric_digest=(
            NumericDigest(
                column_name="mean_hba1c",
                min_value=7.2,
                max_value=7.7,
                delta=0.5,
                share_pct=None,
            ),
        ),
    )


def make_c9(
    status: ResponseStatus = ResponseStatus.SUCCESS_WITH_CAVEATS,
) -> TriModalResponseEnvelope:
    """Build a valid C9 TriModalResponseEnvelope."""
    return TriModalResponseEnvelope(
        response_id="resp-001",
        session_id="sess-001",
        turn_index=1,
        status=status,
        narrative=NarrativeBlock(
            summary_markdown="Metformin arm showed lower mean HbA1c (7.2% vs 7.7%).",
            evidence_citations=("stat-001", "sql-rcpt-001"),
            caveat_banners=("Observational comparison only; non-causal.",),
            numerical_auditor_passed=True,
        ),
        structured_evidence=StructuredEvidenceBlock(
            statistical_results=(make_c7(),),
            dataframe_profile=make_c8(),
            preview_rows=(
                {"arm_label": "Metformin", "mean_hba1c": 7.2},
                {"arm_label": "Sulfonylurea", "mean_hba1c": 7.7},
            ),
        ),
        visual=VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text="Bar chart comparing mean HbA1c across Metformin and Sulfonylurea arms.",
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title="Mean HbA1c by Treatment Arm",
                x_field="arm_label",
                y_field="mean_hba1c",
                series_field=None,
                x_label="Treatment Arm",
                y_label="Mean HbA1c (%)",
                source_query_hash=DUMMY_HASH,
            ),
            rendered_spec=None,
        ),
        telemetry=GlassBoxTelemetryBlock(
            trace_id="trace-001",
            total_latency_ms=420.5,
            prompt_tokens=900,
            completion_tokens=250,
            concept_sets=(make_c4(),),
            cohort_state=make_c5(),
            sql_receipts=(make_c6(),),
            dq_caveat_refs=("dq-cav-meas-01",),
        ),
    )


def make_c10() -> AblationEvidenceBundle:
    """Build a valid C10 AblationEvidenceBundle."""
    return AblationEvidenceBundle(
        bundle_id="ablation-bundle-001",
        manifest_id="manifest-m0-001",
        ablation_id=AblationId.A1,
        arm_id="arm-b-analytics-mart",
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
        case_id="dev-case-001",
        seven_axis_scores=SevenAxisScores(
            concept_grounding=1.0,
            sql_safety=1.0,
            cohort_fidelity=0.95,
            statistical_rigor=1.0,
            visual_appropriateness=1.0,
            narrative_faithfulness=1.0,
            glass_box_transparency=1.0,
        ),
        hard_fail_vetoes=HardFailVetoFlags(
            ungrounded_number_escape=False,
            silent_unit_mixing=False,
            out_of_scope_fabrication=False,
            safety_perimeter_breach=False,
        ),
        ehr_sql_reliability_score=1,
        primary_root_cause=RootCauseCode.L1,
        c4_concept_sets=(make_c4(),),
        c5_cohort_state=make_c5(),
        c6_sql_receipts=(make_c6(),),
        c7_stat_results=(make_c7(),),
        c8_dataframe_profile=make_c8(),
        c9_response=make_c9(),
        stage_waterfall=(
            StageTelemetryEntry(
                stage_name="terminology",
                latency_ms=85.0,
                prompt_tokens=300,
                completion_tokens=90,
            ),
        ),
    )
