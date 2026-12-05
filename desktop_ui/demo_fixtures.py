"""Hermetic offline --mode demo scenario engine validated through frozen C2-C9 contracts."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any, Literal

from desktop_ui.models import DemoPreset, StarterPrompt
from engine.contracts import (
    BasePopulationSpec,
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
    DQAuditSummary,
    EffectSizeEstimate,
    ExplainPlanSummary,
    GlassBoxTelemetryBlock,
    GroundedConceptItem,
    GroupSummaryStats,
    NarrativeBlock,
    NumericDigest,
    OMOPDomain,
    PlottingSeriesData,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    SessionCohortState,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
    StageTelemetryEntry,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    StructuredEvidenceBlock,
    TemporalGranularity,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    ASTValidationResult,
    AttemptDiagnostic,
    ConversationalOperation,
    ExplainCheckResult,
    InMemorySessionStore,
    IntentRoutingDecision,
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    PlanMode,
    PriorTurnSnapshot,
    SanityCheckResult,
    TabularResultSet,
    load_dq_audit_summary,
)
from engine.orchestrator.session_state import DEFAULT_OBSERVATION_PERIOD_RULE

_DEMO_LINE_LIST_GOVERNANCE_BANNER = (
    "Patient-level chart-review line list (synthetic Synthea cohort): verify institutional "
    "IRB and PHI/HIPAA governance approvals before exporting or sharing real EHR patient "
    "identifiers."
)

STARTER_PROMPTS: tuple[StarterPrompt, ...] = (
    StarterPrompt(
        title="Type 2 Diabetes Prevalence",
        description="Count distinct patients with diagnosed Type 2 diabetes across the cohort.",
        query="How many patients have Type 2 diabetes?",
    ),
    StarterPrompt(
        title="Hypertension by Gender",
        description="Break down essential hypertension prevalence across demographic groups.",
        query="Show essential hypertension patients broken down by gender",
    ),
    StarterPrompt(
        title="Monthly Diabetes Trends",
        description="Track monthly Type 2 diabetes patterns over time with exportable series data.",
        query="Show the monthly trend of type 2 diabetes mellitus since 2020",
    ),
    StarterPrompt(
        title="Medication Outcomes Comparison",
        description="Compare HbA1c outcomes between metformin and lisinopril subgroups.",
        query="Compare HbA1c between patients taking metformin vs lisinopril",
    ),
)

DEMO_PRESETS: tuple[DemoPreset, ...] = (
    DemoPreset(
        tier="T1",
        label="T1 · Diabetes Prevalence KPI",
        query="How many patients have Type 2 diabetes?",
    ),
    DemoPreset(
        tier="T1",
        label="T1 · Diabetes by Sex (Bar)",
        query="How many patients have Type 2 diabetes by sex?",
    ),
    DemoPreset(
        tier="T2",
        label="T2 · Monthly HbA1c Trend (120 rows / Full CSV)",
        query="Show monthly HbA1c measurement trends over time for Type 2 diabetes patients.",
    ),
    DemoPreset(
        tier="T3",
        label="T3 · HTN + HbA1c (SQL Retry & EXPLAIN)",
        query=(
            "Compare HbA1c levels among Type 2 diabetes patients with hypertension "
            "and inspect SQL retries."
        ),
    ),
    DemoPreset(
        tier="T4",
        label="T4 · Refine Age 50–75",
        query="Restrict to patients aged 50 to 75",
    ),
    DemoPreset(
        tier="T4",
        label="T4 · Exclude CKD",
        query="Exclude patients with chronic kidney disease",
    ),
    DemoPreset(
        tier="T5",
        label="T5 · Small-Cell Guardrail (n<10)",
        query="Compare HbA1c between metformin and rare sulfonylurea subgroup (small-cell check).",
    ),
    DemoPreset(
        tier="T5",
        label="T5 · Treatment Pathway (Sankey)",
        query="Analyze treatment pathways from metformin across Type 2 diabetes patients.",
    ),
    DemoPreset(
        tier="T6",
        label="T6 · Out-of-Scope Abstain",
        query="What is the hospital CEO salary budget?",
    ),
    DemoPreset(
        tier="T6",
        label="T6 · Zero-Cohort Refusal",
        query="How many patients have Ebola virus disease?",
    ),
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _c4_t2d() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-t2d-201826",
        entity_span="Type 2 diabetes",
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
        resolved_descendant_count=47,
        matched_distinct_person_count=1428,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=201826,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="Type 2 diabetes mellitus",
            ),
        ),
    )


def _c4_hba1c() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-hba1c-3004410",
        entity_span="HbA1c",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=3004410,
                vocabulary_id="LOINC",
                domain_id=OMOPDomain.MEASUREMENT,
                standard_concept="S",
                concept_name="Hemoglobin A1c/Hemoglobin.total in Blood",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=3,
        matched_distinct_person_count=2910,
        dominant_unit_concept_id=8554,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=3004410,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="HbA1c",
            ),
        ),
    )


def _c4_htn() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-htn-320128",
        entity_span="hypertension",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=320128,
                vocabulary_id="SNOMED",
                domain_id=OMOPDomain.CONDITION,
                standard_concept="S",
                concept_name="Essential hypertension",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=22,
        matched_distinct_person_count=3412,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=320128,
                lexical_rank=1,
                vector_rank=2,
                rrf_score=0.032258,
                matched_synonym="Essential hypertension",
            ),
        ),
    )


def _c4_ckd() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-ckd-46271022",
        entity_span="chronic kidney disease",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=46271022,
                vocabulary_id="SNOMED",
                domain_id=OMOPDomain.CONDITION,
                standard_concept="S",
                concept_name="Chronic kidney disease",
                include_descendants=True,
                include_mapped=False,
                is_excluded=True,
            ),
        ),
        resolved_descendant_count=19,
        matched_distinct_person_count=584,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(46271022,),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=46271022,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="Chronic kidney disease",
            ),
        ),
    )


def _c4_metformin() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-metformin-1503297",
        entity_span="metformin",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=1503297,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="metformin",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=14,
        matched_distinct_person_count=1104,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=1503297,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="metformin",
            ),
        ),
    )


def _c4_lisinopril() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-lisinopril-1308216",
        entity_span="lisinopril",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=1308216,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="lisinopril",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=18,
        matched_distinct_person_count=1260,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=1308216,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="lisinopril",
            ),
        ),
    )


def _c4_insulin() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-insulin-1596977",
        entity_span="insulin",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=1596977,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="insulin human, isophane",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=22,
        matched_distinct_person_count=418,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=1596977,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032787,
                matched_synonym="insulin",
            ),
        ),
    )


def _c4_sulfonylurea() -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id="cset-sulfonylurea-1597756",
        entity_span="sulfonylurea subgroup",
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=1597756,
                vocabulary_id="RxNorm",
                domain_id=OMOPDomain.DRUG,
                standard_concept="S",
                concept_name="glipizide",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=6,
        matched_distinct_person_count=6,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=1597756,
                lexical_rank=2,
                vector_rank=1,
                rrf_score=0.032258,
                matched_synonym="glipizide",
            ),
        ),
    )


def _default_base_pop(
    *,
    min_age: int | None = None,
    max_age: int | None = None,
    genders: tuple[int, ...] = (),
) -> BasePopulationSpec:
    return BasePopulationSpec(
        observation_period_rule=DEFAULT_OBSERVATION_PERIOD_RULE,
        date_bounds=DateWindow(start_date=None, end_date=None),
        demographics=DemographicBounds(
            min_age=min_age,
            max_age=max_age,
            allowed_gender_concept_ids=genders,
            allowed_race_concept_ids=(),
        ),
    )


def _success_receipt(
    *,
    receipt_id: str,
    sql_text: str,
    tables: tuple[str, ...],
    row_count: int,
    attempt_number: int = 1,
    elapsed_ms: float = 18.4,
    cost: float = 412.5,
    est_rows: int = 100,
    sanity: CohortSanityStatus = CohortSanityStatus.PASSED,
) -> SQLSafetyExecutionReceipt:
    return SQLSafetyExecutionReceipt(
        receipt_id=receipt_id,
        attempt_number=attempt_number,
        sql_text=sql_text,
        query_hash=_sha256(sql_text),
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        referenced_tables=tables,
        ast_passed=True,
        ast_violations=(),
        explain_plan=ExplainPlanSummary(
            top_total_cost=cost,
            estimated_rows=est_rows,
            plan_warnings=(),
        ),
        cohort_sanity_status=sanity,
        failure_bucket=None,
        execution_succeeded=True,
        enforced_row_limit=5000,
        row_count=row_count,
        elapsed_ms=elapsed_ms,
    )


def _attempt_diag_for_receipt(
    receipt: SQLSafetyExecutionReceipt,
    *,
    raw_plan: dict[str, Any] | None = None,
    refiner_feedback: str = "",
) -> AttemptDiagnostic:
    explain = (
        ExplainCheckResult(
            passed=receipt.execution_succeeded,
            summary=receipt.explain_plan,
            hard_rejections=(
                ("Estimated plan cost exceeded max_total_cost threshold.",)
                if not receipt.execution_succeeded
                else ()
            ),
            advisory_warnings=(),
            raw_plan=raw_plan or {},
        )
        if receipt.explain_plan is not None
        else None
    )
    return AttemptDiagnostic(
        attempt_number=receipt.attempt_number,
        receipt=receipt,
        ast_result=ASTValidationResult(
            passed=receipt.ast_passed,
            raw_sql=receipt.sql_text,
            sanitized_sql_for_c6=receipt.sql_text,
            query_hash=receipt.query_hash,
            referenced_schemas=receipt.referenced_schemas,
            referenced_tables=receipt.referenced_tables,
            violations=receipt.ast_violations,
            uses_concept_ancestor=True,
            has_aggregation_or_limit=True,
        ),
        explain_result=explain,
        sanity_result=(
            None
            if receipt.cohort_sanity_status == CohortSanityStatus.SKIPPED
            else SanityCheckResult(
                status=receipt.cohort_sanity_status,
                failure_bucket=(
                    receipt.failure_bucket
                    if receipt.cohort_sanity_status == CohortSanityStatus.FAILED
                    else None
                ),
            )
        ),
        root_cause_bucket=receipt.failure_bucket,
        refiner_feedback=refiner_feedback,
    )


class DemoOrchestratorAdapter:
    """Hermetic offline orchestrator adapter covering T1-T6 + lossless UNDO_STEP branching."""

    def __init__(self) -> None:
        self._store = InMemorySessionStore()
        self._dq_summary: DQAuditSummary | None = load_dq_audit_summary()
        self._turn_results: dict[tuple[str, int], OrchestratorTurnResult] = {}
        self._latest_verified_result: dict[str, OrchestratorTurnResult] = {}

    @property
    def dq_audit_summary(self) -> DQAuditSummary | None:
        return self._dq_summary

    def list_session_versions(self, session_id: str) -> tuple[SessionCohortState, ...]:
        return self._store.list_versions(session_id)

    def get_turn_snapshot(self, session_id: str, state_version: int) -> PriorTurnSnapshot | None:
        return self._store.get_turn_snapshot(session_id, state_version)

    def close(self) -> None:
        self._store.close()

    def run_turn(self, request: OrchestratorTurnRequest) -> OrchestratorTurnResult:
        trace_id = f"demo-{uuid.uuid4().hex[:10]}"
        prior_state = self._store.get_latest_state(request.session_id)
        q = request.user_query.strip()
        ql = q.casefold()

        # 0. Explicit or lexical EXPLAIN_PRIOR (read-only; preserves prior C5 & attempt_diagnostics)
        if request.explicit_operation == ConversationalOperation.EXPLAIN_PRIOR or (
            "explain" in ql
            and any(k in ql for k in ("prior", "previous", "last", "sql", "provenance"))
        ):
            return self._build_explain_prior(request, trace_id)

        # 1. Explicit UNDO_STEP lossless DAG branching
        is_roster_cue = any(
            k in ql for k in ("chart review", "chart-review", "patient list", "patient-level")
        )
        is_line_list_cue = (
            is_roster_cue
            or any(k in ql for k in ("line list", "linelist"))
            or (
                any(
                    k in ql
                    for k in (
                        "give me",
                        "show me",
                        "show",
                        "generate",
                        "create",
                        "build",
                        "pull",
                        "get",
                    )
                )
                and "spreadsheet" in ql
            )
        )
        is_export_cue = request.explicit_operation == ConversationalOperation.EXPORT_REQUEST or (
            ("export" in ql or "download" in ql or "save" in ql)
            and any(
                k in ql for k in ("excel", "xlsx", "csv", "spreadsheet", "this table", "the table")
            )
            and not is_roster_cue
        )
        is_chart_cue = request.explicit_operation == ConversationalOperation.CHART_REQUEST or any(
            k in ql
            for k in (
                "make a chart",
                "create a chart",
                "show this as a chart",
                "show as a chart",
                "turn this into a chart",
                "plot this",
                "make a graph",
                "create a graph",
            )
        )

        if request.explicit_operation == ConversationalOperation.UNDO_STEP:
            result = self._handle_undo(request, trace_id, prior_state)
        elif is_export_cue:
            return self._build_export_request(request, trace_id, prior_state)
        elif is_chart_cue:
            return self._build_chart_request(request, trace_id, prior_state)
        elif request.explicit_operation == ConversationalOperation.LINE_LIST or is_line_list_cue:
            result = self._build_line_list(request, trace_id, prior_state)
        elif "ceo" in ql or "salary" in ql or "budget" in ql:
            return self._build_t6_abstain(request, trace_id, prior_state)
        elif "ebola" in ql or "zero" in ql:
            return self._build_t6_zero_cohort(request, trace_id, prior_state)
        elif "small-cell" in ql or "small cell" in ql or "sulfonylurea" in ql:
            result = self._build_t5_small_cell(request, trace_id, prior_state)
        elif "insulin" in ql and ("metformin" in ql or "compare" in ql):
            result = self._build_t5_metformin_vs_insulin(request, trace_id, prior_state)
        elif "lisinopril" in ql and ("metformin" in ql or "compare" in ql):
            result = self._build_t5_metformin_vs_lisinopril(request, trace_id, prior_state)
        elif "pathway" in ql or "sankey" in ql:
            result = self._build_t5_sankey(request, trace_id, prior_state)
        elif any(k in ql for k in ("clinic", "care site", "care_site", "facility")):
            result = self._build_t1_clinic_bar(request, trace_id, prior_state)
        elif any(k in ql for k in ("age band", "age group", "by age")):
            result = self._build_t1_age_band_bar(request, trace_id, prior_state)
        elif "hypertension" in ql and (
            "gender" in ql or "by sex" in ql or "breakdown" in ql or "break down" in ql
        ):
            result = self._build_t1_htn_bar(request, trace_id, prior_state)
        elif "retry" in ql or "hypertension" in ql:
            result = self._build_t3_retry(request, trace_id, prior_state)
        elif any(
            k in ql for k in ("monthly", "trend", "hba1c", "over time", "by month", "by year")
        ):
            result = self._build_t2_trend(request, trace_id, prior_state)
        elif "by sex" in ql or "gender" in ql or "breakdown" in ql or "break down" in ql:
            result = self._build_t1_bar(request, trace_id, prior_state)
        elif prior_state is not None and any(
            kw in ql for kw in ("restrict", "age", "exclude", "female", "male")
        ):
            result = self._build_t4_refinement(request, trace_id, prior_state)
        else:
            result = self._build_t1_kpi(request, trace_id, prior_state)

        if result.cohort_state is not None and result.status in (
            ResponseStatus.SUCCESS,
            ResponseStatus.SUCCESS_WITH_CAVEATS,
        ):
            self._turn_results[(request.session_id, result.cohort_state.state_version)] = result
            self._latest_verified_result[request.session_id] = result
        return result

    def _commit_cohort_result(
        self,
        request: OrchestratorTurnRequest,
        *,
        trace_id: str,
        state: SessionCohortState,
        concept_sets: tuple[ConceptSetContract, ...],
        routing: IntentRoutingDecision,
        plan: AnalyticalQueryPlan,
        sql_text: str,
        rows_dicts: tuple[dict[str, Any], ...],
        visual: VisualBlock,
        caveat_banners: tuple[str, ...] = (),
        dq_refs: tuple[str, ...] = (),
        narrative_markdown: str,
        numeric_digest_col: str | None = "patient_count",
        elapsed_ms: float = 18.4,
    ) -> OrchestratorTurnResult:
        cols = tuple(rows_dicts[0].keys())
        tab_rows = tuple(tuple(r[c] for c in cols) for r in rows_dicts)
        pg_types = tuple(
            "integer"
            if isinstance(rows_dicts[0][c], int) and not isinstance(rows_dicts[0][c], bool)
            else "double precision"
            if isinstance(rows_dicts[0][c], float)
            else "text"
            for c in cols
        )
        tab = TabularResultSet(
            column_names=cols,
            column_pg_types=pg_types,
            rows=tab_rows,
            row_count=len(tab_rows),
            enforced_row_limit=plan.enforced_row_limit,
            truncated=False,
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql_text,
            tables=plan.target_tables,
            row_count=len(tab_rows),
            elapsed_ms=elapsed_ms,
        )
        diag = _attempt_diag_for_receipt(rcpt)
        digests: tuple[NumericDigest, ...] = ()
        if numeric_digest_col and numeric_digest_col in cols:
            vals = [
                float(r[numeric_digest_col])
                for r in rows_dicts
                if isinstance(r.get(numeric_digest_col), (int, float))
                and not isinstance(r.get(numeric_digest_col), bool)
            ]
            if vals:
                digests = (
                    NumericDigest(
                        column_name=numeric_digest_col,
                        min_value=min(vals),
                        max_value=max(vals),
                    ),
                )
        col_profiles: list[ColumnProfile] = []
        for c in cols:
            sample = next((r[c] for r in rows_dicts if r.get(c) is not None), None)
            if c in ("person_id", "qualifying_concept_id"):
                role = ColumnSemanticRole.NOMINAL_CATEGORICAL
            elif "date" in c:
                role = ColumnSemanticRole.TEMPORAL
            elif isinstance(sample, int) and not isinstance(sample, bool):
                role = ColumnSemanticRole.COUNT_OR_RATE
            elif isinstance(sample, float):
                role = ColumnSemanticRole.CONTINUOUS_NUMERIC
            else:
                role = ColumnSemanticRole.NOMINAL_CATEGORICAL
            col_profiles.append(
                ColumnProfile(
                    name=c,
                    semantic_role=role,
                    null_count=sum(1 for r in rows_dicts if r.get(c) is None),
                    null_rate=round(
                        sum(1 for r in rows_dicts if r.get(c) is None) / len(rows_dicts), 4
                    ),
                    distinct_count=len({r.get(c) for r in rows_dicts}),
                    max_label_length=max(len(str(r.get(c) or "")) for r in rows_dicts),
                )
            )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=len(tab_rows),
            column_count=len(cols),
            truncated=False,
            columns=tuple(col_profiles),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            pre_computed_numeric_digest=digests,
        )
        status = (
            ResponseStatus.SUCCESS_WITH_CAVEATS
            if (caveat_banners or dq_refs)
            else ResponseStatus.SUCCESS
        )
        narrative = NarrativeBlock(
            summary_markdown=narrative_markdown,
            evidence_citations=(
                rcpt.receipt_id,
                *(c.concept_set_id for c in concept_sets),
                profile.profile_id,
            ),
            caveat_banners=caveat_banners,
            numerical_auditor_passed=True,
        )
        waterfall = (
            StageTelemetryEntry(
                stage_name="stage1_router", latency_ms=2.2, prompt_tokens=0, completion_tokens=0
            ),
            StageTelemetryEntry(
                stage_name="stage2_concept_and_state",
                latency_ms=6.4,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage4_sql_planner",
                latency_ms=3.1,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage5_safety_gate",
                latency_ms=elapsed_ms,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage6_handoff", latency_ms=3.8, prompt_tokens=0, completion_tokens=0
            ),
        )
        total_ms = round(sum(s.latency_ms for s in waterfall), 3)
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=status,
            narrative=narrative,
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(),
                dataframe_profile=profile,
                preview_rows=rows_dicts[:100],
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=concept_sets,
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=dq_refs,
            ),
        )
        self._store.lock_concept_sets(request.session_id, concept_sets)
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=state.state_version,
                cohort_state=state,
                concept_sets=concept_sets,
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=status,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=concept_sets,
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(),
            stage_waterfall=waterfall,
            dq_caveat_refs=dq_refs,
            total_latency_ms=total_ms,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(diag,),
            response_envelope=envelope,
        )

    def _build_t1_clinic_bar(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        prior_res = self._latest_verified_result.get(request.session_id)
        if prior is not None:
            ver, parent = self._next_version_pair(prior)
            inclusions = prior.inclusion_criteria
            exclusions = prior.exclusion_criteria
            arms = prior.comparison_arms
            base_pop = prior.base_population
            active_ids = prior.active_concept_set_ids
            csets = prior_res.concept_sets if prior_res is not None else (_c4_t2d(),)
            diff_summary = (
                f"Extended v{prior.state_version} (ADD_BREAKDOWN); breakdown=care_site_name"
            )
            title_prefix = inclusions[0].label if inclusions else "Active Cohort"
        else:
            c4 = _c4_htn() if "hypertension" in request.user_query.casefold() else _c4_t2d()
            ver, parent = 1, None
            inclusions = (
                CohortFilterCriterion(
                    criterion_id=f"inc-{c4.concept_set_id}",
                    concept_set_id=c4.concept_set_id,
                    label=c4.entity_span,
                ),
            )
            exclusions = ()
            arms = ()
            base_pop = _default_base_pop()
            active_ids = (c4.concept_set_id,)
            csets = (c4,)
            diff_summary = (
                f"Initialized cohort; included=[{c4.entity_span}]; breakdown=care_site_name"
            )
            title_prefix = c4.entity_span

        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=base_pop,
            active_concept_set_ids=active_ids,
            inclusion_criteria=inclusions,
            exclusion_criteria=exclusions,
            comparison_arms=arms,
            active_granularity=TemporalGranularity.NONE,
            turn_diff_summary=diff_summary,
        )
        rows = (
            {"care_site_name": "Fitchburg Outpatient Clinic", "patient_count": 412},
            {"care_site_name": "SOUTH SHORE PRIMARY AND URGENT CARE LLC", "patient_count": 218},
            {"care_site_name": "PATRIOT URGENT CARE PROFESSIONALS PC", "patient_count": 164},
            {"care_site_name": "UMass Memorial Medical Center", "patient_count": 139},
            {"care_site_name": "Other", "patient_count": 495},
        )
        sql = (
            "SELECT care_site_name, COUNT(DISTINCT person_id) AS patient_count\n"
            "FROM analytics_mart.mart_encounters\n"
            "GROUP BY care_site_name\n"
            "ORDER BY patient_count DESC\n"
            "LIMIT 5000;"
        )
        q_hash = _sha256(sql)
        chart_title = f"{title_prefix} Cohort by Clinic"
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                f"Horizontal bar chart breaking down {title_prefix} patients across primary care "
                "clinics (Top 4 clinics plus Other)."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title=chart_title,
                x_field="patient_count",
                y_field="care_site_name",
                x_label="Distinct Patients",
                y_label="Primary Clinic",
                source_query_hash=q_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "bar",
                        "orientation": "h",
                        "x": [r["patient_count"] for r in rows],
                        "y": [r["care_site_name"] for r in rows],
                        "marker": {"color": "#0072B2"},
                    }
                ],
                "layout": {
                    "title": {"text": chart_title},
                    "xaxis": {"title": {"text": "Distinct Patients"}},
                    "yaxis": {"title": {"text": "Primary Clinic"}, "autorange": "reversed"},
                },
            },
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.ADD_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Primary clinic breakdown across 1 primary care site per patient.",
            breakdown_dimensions=("care_site",),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.DEMOGRAPHIC_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=(
                "analytics_mart.mart_conditions",
                "analytics_mart.mart_encounters",
                "analytics_mart.mart_patient_summary",
            ),
            enforced_row_limit=5000,
            concept_set_ids=active_ids,
        )
        return self._commit_cohort_result(
            request,
            trace_id=trace_id,
            state=state,
            concept_sets=csets,
            routing=routing,
            plan=plan,
            sql_text=sql,
            rows_dicts=rows,
            visual=visual,
            narrative_markdown=(
                f"### Clinic Breakdown (v{state.state_version})\n"
                "- **Top Care Site**: **Fitchburg Outpatient Clinic** leads with "
                "**412** distinct patients.\n"
                "- **Grain**: Each patient is anchored deterministically to 1 primary clinic "
                "(no double-counting across visits)."
            ),
        )

    def _build_t1_age_band_bar(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        prior_res = self._latest_verified_result.get(request.session_id)
        csets = prior_res.concept_sets if prior_res is not None else (_c4_t2d(),)
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=prior.base_population if prior is not None else _default_base_pop(),
            active_concept_set_ids=(
                prior.active_concept_set_ids if prior is not None else (csets[0].concept_set_id,)
            ),
            inclusion_criteria=(
                prior.inclusion_criteria
                if prior is not None
                else (
                    CohortFilterCriterion(
                        criterion_id="inc-t2d",
                        concept_set_id=csets[0].concept_set_id,
                        label="Type 2 diabetes",
                    ),
                )
            ),
            exclusion_criteria=prior.exclusion_criteria if prior is not None else (),
            comparison_arms=prior.comparison_arms if prior is not None else (),
            active_granularity=TemporalGranularity.NONE,
            turn_diff_summary=(
                f"Extended v{parent} (ADD_BREAKDOWN); breakdown=age_band"
                if parent is not None
                else "Initialized cohort; included=[Type 2 diabetes]; breakdown=age_band"
            ),
        )
        rows = (
            {"age_band": "18-34", "patient_count": 46},
            {"age_band": "35-49", "patient_count": 198},
            {"age_band": "50-64", "patient_count": 462},
            {"age_band": "65-74", "patient_count": 389},
            {"age_band": "75+", "patient_count": 333},
        )
        sql = (
            "SELECT age_band, COUNT(DISTINCT person_id) AS patient_count\n"
            "FROM analytics_mart.mart_patient_summary\n"
            "GROUP BY age_band\n"
            "ORDER BY age_band ASC\n"
            "LIMIT 5000;"
        )
        q_hash = _sha256(sql)
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text="Bar chart breaking down the active cohort across clinical age bands.",
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title="Active Cohort by Age Band",
                x_field="age_band",
                y_field="patient_count",
                x_label="Age Band",
                y_label="Distinct Patients",
                source_query_hash=q_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "bar",
                        "x": [r["age_band"] for r in rows],
                        "y": [r["patient_count"] for r in rows],
                        "marker": {"color": "#0072B2"},
                    }
                ],
                "layout": {
                    "title": {"text": "Active Cohort by Age Band"},
                    "xaxis": {"title": {"text": "Age Band"}},
                    "yaxis": {"title": {"text": "Distinct Patients"}},
                },
            },
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.ADD_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Demographic breakdown by age band requested.",
            breakdown_dimensions=("age_band",),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.DEMOGRAPHIC_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=state.active_concept_set_ids,
        )
        return self._commit_cohort_result(
            request,
            trace_id=trace_id,
            state=state,
            concept_sets=csets,
            routing=routing,
            plan=plan,
            sql_text=sql,
            rows_dicts=rows,
            visual=visual,
            narrative_markdown=(
                f"### Age Band Breakdown (v{state.state_version})\n"
                "- **Peak Age Band**: **50-64** accounts for **462** distinct patients, followed "
                "by **65-74** (**389** patients)."
            ),
        )

    def _build_line_list(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.LINE_LIST,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.98,
            routing_rationale="Patient-level chart-review line list requested.",
        )
        if prior is None:
            envelope = TriModalResponseEnvelope(
                response_id=f"resp-{trace_id}",
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                narrative=NarrativeBlock(
                    summary_markdown=(
                        "### Active Cohort Required Before Patient-Level Export\n"
                        "- **Guidance**: Specify a clinical cohort first (for example, Type 2 "
                        "diabetes or hypertension) before requesting a chart-review line list."
                    ),
                    numerical_auditor_passed=True,
                ),
                structured_evidence=StructuredEvidenceBlock(),
                visual=VisualBlock(
                    render_mode=VisualRenderMode.EMPTY_STATE,
                    alt_text="Specify a cohort first before extracting a patient line list.",
                ),
                telemetry=GlassBoxTelemetryBlock(
                    trace_id=trace_id,
                    total_latency_ms=4.2,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            )
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                routing=routing,
                cohort_state=None,
                concept_sets=(),
                sql_receipts=(),
                tabular_result=None,
                total_latency_ms=4.2,
                prompt_tokens=0,
                completion_tokens=0,
                short_circuit_reason="No active cohort is defined yet for LINE_LIST.",
                response_envelope=envelope,
            )

        prior_res = self._latest_verified_result.get(request.session_id)
        csets = prior_res.concept_sets if prior_res is not None else (_c4_t2d(),)
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=prior.base_population,
            active_concept_set_ids=prior.active_concept_set_ids,
            inclusion_criteria=prior.inclusion_criteria,
            exclusion_criteria=prior.exclusion_criteria,
            comparison_arms=prior.comparison_arms,
            active_granularity=TemporalGranularity.NONE,
            active_unit_concept_id=prior.active_unit_concept_id,
            turn_diff_summary=f"Extended v{parent} (LINE_LIST); mode=COHORT_LINE_LIST",
        )
        q_name = (
            prior.inclusion_criteria[0].label if prior.inclusion_criteria else "Type 2 diabetes"
        )
        q_cid = csets[0].concepts[0].concept_id if csets and csets[0].concepts else 201826
        rows = tuple(
            {
                "person_id": 100100 + i,
                "gender_name": "Female" if i % 2 == 0 else "Male",
                "age_years": 48 + (i * 2),
                "race_name": "White" if i % 3 != 0 else "Black or African American",
                "qualifying_event_date": f"202{(i % 4) + 1}-0{(i % 8) + 1}-15",
                "qualifying_concept_id": q_cid,
                "qualifying_concept_name": q_name,
                "primary_care_site_name": (
                    "Fitchburg Outpatient Clinic"
                    if i % 2 == 0
                    else "SOUTH SHORE PRIMARY AND URGENT CARE LLC"
                ),
            }
            for i in range(15)
        )
        sql = (
            "SELECT mps.person_id, mps.gender_name, mps.age_years, mps.race_name,\n"
            "       ev.qualifying_event_date, ev.qualifying_concept_id,\n"
            "       ev.qualifying_concept_name, ev.primary_care_site_name\n"
            "FROM analytics_mart.mart_patient_summary mps\n"
            "LIMIT 5001;"
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_LINE_LIST,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=state.active_concept_set_ids,
            plan_notes=("1-row-per-patient chart-review line list (demo fixture).",),
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.TABLE_ONLY,
            alt_text="Patient-level chart-review line list table (15 patients, 1 row per person).",
            chart_spec=None,
            rendered_spec=None,
        )
        return self._commit_cohort_result(
            request,
            trace_id=trace_id,
            state=state,
            concept_sets=csets,
            routing=routing,
            plan=plan,
            sql_text=sql,
            rows_dicts=rows,
            visual=visual,
            caveat_banners=(_DEMO_LINE_LIST_GOVERNANCE_BANNER,),
            numeric_digest_col=None,
            narrative_markdown=(
                f"### Patient-Level Chart-Review Line List (v{state.state_version})\n"
                "- **Returned Cohort**: **15** distinct patients (**1** row per patient) matching "
                "the active cohort criteria.\n"
                "- **Export**: Use **Export Excel (.xlsx)** or **Export CSV** to download this "
                "verified chart-review line list."
            ),
        )

    def _build_export_request(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        ql = request.user_query.casefold()
        export_fmt: Literal["xlsx", "csv"] = "csv" if "csv" in ql else "xlsx"
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.EXPORT_REQUEST,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.98,
            routing_rationale=f"Read-only export request ({export_fmt.upper()}) over active turn.",
        )
        prior_res = self._latest_verified_result.get(request.session_id)
        if (
            prior_res is None
            or prior_res.tabular_result is None
            or prior_res.tabular_result.row_count == 0
            or prior_res.response_envelope is None
        ):
            envelope = TriModalResponseEnvelope(
                response_id=f"resp-{trace_id}",
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                narrative=NarrativeBlock(
                    summary_markdown=(
                        "### No Active Verified Result to Export\n"
                        "- **Guidance**: Run a clinical cohort query first so there is a verified "
                        "result table available to export."
                    ),
                    numerical_auditor_passed=True,
                ),
                structured_evidence=StructuredEvidenceBlock(),
                visual=VisualBlock(
                    render_mode=VisualRenderMode.EMPTY_STATE,
                    alt_text="No verified tabular result available yet to export.",
                ),
                telemetry=GlassBoxTelemetryBlock(
                    trace_id=trace_id,
                    total_latency_ms=3.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cohort_state=prior,
                ),
            )
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                routing=routing,
                cohort_state=prior,
                concept_sets=(),
                sql_receipts=(),
                tabular_result=None,
                total_latency_ms=3.5,
                prompt_tokens=0,
                completion_tokens=0,
                short_circuit_reason="No active verified result table exists to export.",
                response_envelope=envelope,
                requested_export_format=None,
            )

        prior_env = prior_res.response_envelope
        prior_tab = prior_res.tabular_result
        fmt_label = "Excel (.xlsx)" if export_fmt == "xlsx" else "CSV (.csv)"
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=prior_env.status,
            narrative=NarrativeBlock(
                summary_markdown=(
                    f"### Verified {fmt_label} Export Prepared\n"
                    f"- **Rows Available**: **{prior_tab.row_count:,}** verified rows ready for "
                    "download without altering the active cohort state.\n"
                    "- **Manual Controls**: Use **Export Excel (.xlsx)** or **Export CSV** above "
                    "the table to re-download at any time."
                ),
                evidence_citations=prior_env.narrative.evidence_citations,
                caveat_banners=prior_env.narrative.caveat_banners,
                numerical_auditor_passed=True,
            ),
            structured_evidence=prior_env.structured_evidence,
            visual=prior_env.visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=4.1,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=prior_res.concept_sets,
                cohort_state=prior_res.cohort_state,
                sql_receipts=prior_res.sql_receipts,
                dq_caveat_refs=prior_res.dq_caveat_refs,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=prior_env.status,
            routing=routing,
            query_plan=prior_res.query_plan,
            cohort_state=prior_res.cohort_state,
            concept_sets=prior_res.concept_sets,
            sql_receipts=prior_res.sql_receipts,
            tabular_result=prior_tab,
            statistical_results=prior_res.statistical_results,
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=1.5, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=2.6,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=prior_res.dq_caveat_refs,
            total_latency_ms=4.1,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=prior_res.attempt_diagnostics,
            response_envelope=envelope,
            requested_export_format=export_fmt,
        )

    def _build_chart_request(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.CHART_REQUEST,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Read-only chart guidance over active verified turn.",
        )
        prior_res = self._latest_verified_result.get(request.session_id)
        if (
            prior_res is None
            or prior_res.tabular_result is None
            or prior_res.tabular_result.row_count == 0
            or prior_res.response_envelope is None
        ):
            envelope = TriModalResponseEnvelope(
                response_id=f"resp-{trace_id}",
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                narrative=NarrativeBlock(
                    summary_markdown=(
                        "### No Active Verified Result to Chart\n"
                        "- **Guidance**: Run a clinical cohort query first before requesting a "
                        "visualization."
                    ),
                    numerical_auditor_passed=True,
                ),
                structured_evidence=StructuredEvidenceBlock(),
                visual=VisualBlock(
                    render_mode=VisualRenderMode.EMPTY_STATE,
                    alt_text="No verified tabular result available yet to chart.",
                ),
                telemetry=GlassBoxTelemetryBlock(
                    trace_id=trace_id,
                    total_latency_ms=3.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cohort_state=prior,
                ),
            )
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                routing=routing,
                cohort_state=prior,
                concept_sets=(),
                sql_receipts=(),
                tabular_result=None,
                total_latency_ms=3.5,
                prompt_tokens=0,
                completion_tokens=0,
                short_circuit_reason="No active verified result table exists to chart.",
                response_envelope=envelope,
            )

        prior_env = prior_res.response_envelope
        prior_tab = prior_res.tabular_result
        is_scalar = prior_env.visual.render_mode == VisualRenderMode.KPI_CARD or (
            prior_tab.row_count <= 1
        )
        if is_scalar:
            md = (
                "### Single-Value Summary Retained as a KPI Card\n"
                "- **Visual Hygiene**: A single scalar cohort count cannot be plotted as a "
                "meaningful multi-category chart (avoiding a 1-bar chart).\n"
                "- **Chartable Pivots**: Select **Show volume over time**, **Break down by age "
                "band**, **Break down by sex**, or **Break down by clinic** below to generate an "
                "interactive chart."
            )
        else:
            md = (
                "### Interactive Chart Active\n"
                "- **Current View**: The active multi-row cohort breakdown is already rendered as "
                "an interactive chart above.\n"
                "- **Image Export**: Use **Download PNG** or **Download SVG** above the chart."
            )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=prior_env.status,
            narrative=NarrativeBlock(
                summary_markdown=md,
                evidence_citations=prior_env.narrative.evidence_citations,
                caveat_banners=prior_env.narrative.caveat_banners,
                numerical_auditor_passed=True,
            ),
            structured_evidence=prior_env.structured_evidence,
            visual=prior_env.visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=4.0,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=prior_res.concept_sets,
                cohort_state=prior_res.cohort_state,
                sql_receipts=prior_res.sql_receipts,
                dq_caveat_refs=prior_res.dq_caveat_refs,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=prior_env.status,
            routing=routing,
            query_plan=prior_res.query_plan,
            cohort_state=prior_res.cohort_state,
            concept_sets=prior_res.concept_sets,
            sql_receipts=prior_res.sql_receipts,
            tabular_result=prior_tab,
            statistical_results=prior_res.statistical_results,
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=1.5, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=2.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=prior_res.dq_caveat_refs,
            total_latency_ms=4.0,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=prior_res.attempt_diagnostics,
            response_envelope=envelope,
        )

    def _next_version_pair(self, prior: SessionCohortState | None) -> tuple[int, int | None]:
        if prior is None:
            return 1, None
        return prior.state_version + 1, prior.state_version

    def _compute_cohort_count(self, state: SessionCohortState) -> int:
        base = 1428
        if (
            state.demographics_age_restricted
            if hasattr(state, "demographics_age_restricted")
            else False
        ):
            base = 612
        if state.base_population.demographics.min_age is not None:
            base = int(base * 0.54)
        if state.base_population.demographics.allowed_gender_concept_ids:
            base = int(base * 0.51)
        if state.exclusion_criteria:
            base = max(120, base - 184)
        return base

    def _commit_state_and_build_kpi(
        self,
        *,
        request: OrchestratorTurnRequest,
        trace_id: str,
        state: SessionCohortState,
        concept_sets: tuple[ConceptSetContract, ...],
        routing: IntentRoutingDecision,
        plan: AnalyticalQueryPlan,
        sql_text: str,
        patient_count: int,
        caveat_banners: tuple[str, ...],
        dq_refs: tuple[str, ...],
        extra_rows: tuple[dict[str, Any], ...] | None = None,
        visual_override: VisualBlock | None = None,
    ) -> OrchestratorTurnResult:
        rows_dicts = extra_rows or (
            {"cohort_label": "Active Cohort", "patient_count": patient_count},
        )
        cols = tuple(rows_dicts[0].keys())
        tab_rows = tuple(tuple(r[c] for c in cols) for r in rows_dicts)
        tab = TabularResultSet(
            column_names=cols,
            column_pg_types=tuple(
                "integer" if isinstance(rows_dicts[0][c], int) else "text" for c in cols
            ),
            rows=tab_rows,
            row_count=len(tab_rows),
            enforced_row_limit=5000,
            truncated=False,
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql_text,
            tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            row_count=len(tab_rows),
        )
        raw_plan = {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 412.5,
                "Plan Rows": len(tab_rows),
                "Plans": [
                    {
                        "Node Type": "Hash Join",
                        "Total Cost": 380.2,
                        "Plan Rows": patient_count,
                        "Plans": [
                            {
                                "Node Type": "Bitmap Heap Scan",
                                "Relation Name": "mart_conditions",
                                "Total Cost": 220.4,
                                "Plan Rows": patient_count,
                            },
                            {
                                "Node Type": "Seq Scan",
                                "Relation Name": "mart_patient_summary",
                                "Total Cost": 140.0,
                                "Plan Rows": 10000,
                            },
                        ],
                    }
                ],
            }
        }
        diag = _attempt_diag_for_receipt(rcpt, raw_plan=raw_plan)
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=len(tab_rows),
            column_count=len(cols),
            truncated=False,
            columns=tuple(
                ColumnProfile(
                    name=c,
                    semantic_role=(
                        ColumnSemanticRole.COUNT_OR_RATE
                        if isinstance(rows_dicts[0][c], int)
                        else ColumnSemanticRole.NOMINAL_CATEGORICAL
                    ),
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=len({r[c] for r in rows_dicts}),
                    max_label_length=max(len(str(r[c])) for r in rows_dicts),
                )
                for c in cols
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            pre_computed_numeric_digest=(
                NumericDigest(
                    column_name="patient_count",
                    min_value=float(min(r["patient_count"] for r in rows_dicts)),
                    max_value=float(max(r["patient_count"] for r in rows_dicts)),
                ),
            ),
        )
        visual = visual_override or VisualBlock(
            render_mode=VisualRenderMode.KPI_CARD,
            alt_text=f"Cohort count KPI: {patient_count:,} distinct patients.",
            chart_spec=None,
            rendered_spec=None,
        )
        status = (
            ResponseStatus.SUCCESS_WITH_CAVEATS
            if (caveat_banners or dq_refs)
            else ResponseStatus.SUCCESS
        )
        narrative = NarrativeBlock(
            summary_markdown=(
                f"### Cohort Summary (v{state.state_version})\n"
                f"- **Finding**: Identified **{patient_count:,}** distinct patients "
                "matching the active cohort criteria.\n"
                f"- **Scope**: {state.turn_diff_summary}.\n"
                "- **Provenance**: Grounded against `vocab.concept` & `analytics_mart` "
                "under `clinicalprism_ro`."
            ),
            evidence_citations=(
                rcpt.receipt_id,
                *(c.concept_set_id for c in concept_sets),
                profile.profile_id,
            ),
            caveat_banners=caveat_banners,
            numerical_auditor_passed=True,
        )
        waterfall = (
            StageTelemetryEntry(
                stage_name="stage1_router", latency_ms=2.4, prompt_tokens=0, completion_tokens=0
            ),
            StageTelemetryEntry(
                stage_name="stage2_concept_and_state",
                latency_ms=8.1,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage4_sql_planner",
                latency_ms=3.2,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage5_safety_gate",
                latency_ms=18.4,
                prompt_tokens=0,
                completion_tokens=0,
            ),
            StageTelemetryEntry(
                stage_name="stage6_handoff", latency_ms=4.1, prompt_tokens=0, completion_tokens=0
            ),
        )
        total_ms = round(sum(s.latency_ms for s in waterfall), 3)
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=status,
            narrative=narrative,
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(),
                dataframe_profile=profile,
                preview_rows=rows_dicts[:100],
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=concept_sets,
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=dq_refs,
            ),
        )
        self._store.lock_concept_sets(request.session_id, concept_sets)
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=state.state_version,
                cohort_state=state,
                concept_sets=concept_sets,
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=status,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=concept_sets,
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(),
            stage_waterfall=waterfall,
            dq_caveat_refs=dq_refs,
            total_latency_ms=total_ms,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(diag,),
            response_envelope=envelope,
        )

    def _build_t1_kpi(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c4 = _c4_t2d()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(c4.concept_set_id,),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c4.concept_set_id,
                    label="Type 2 diabetes",
                ),
            ),
            turn_diff_summary="Initialized cohort v1; included=[Type 2 diabetes]",
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.98,
            routing_rationale="Single-cohort descriptive prevalence query.",
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_PREVALENCE,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=(c4.concept_set_id,),
        )
        sql = (
            "SELECT COUNT(DISTINCT mc.person_id) AS patient_count\n"
            "FROM analytics_mart.mart_conditions mc\n"
            "JOIN analytics_mart.mart_patient_summary mps ON mps.person_id = mc.person_id\n"
            "JOIN vocab.concept_ancestor ca ON ca.descendant_concept_id = mc.condition_concept_id\n"
            "WHERE ca.ancestor_concept_id = 201826\n"
            "LIMIT 5000;"
        )
        return self._commit_state_and_build_kpi(
            request=request,
            trace_id=trace_id,
            state=state,
            concept_sets=(c4,),
            routing=routing,
            plan=plan,
            sql_text=sql,
            patient_count=1428,
            caveat_banners=(),
            dq_refs=(),
        )

    def _build_t1_bar(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        prior_res = self._latest_verified_result.get(request.session_id)
        if prior is not None:
            ver, parent = self._next_version_pair(prior)
            inclusions = prior.inclusion_criteria
            exclusions = prior.exclusion_criteria
            arms = prior.comparison_arms
            base_pop = prior.base_population
            active_ids = prior.active_concept_set_ids
            csets = prior_res.concept_sets if prior_res is not None else (_c4_t2d(),)
            title_prefix = inclusions[0].label if inclusions else "Active Cohort"
            is_htn = any("hypertension" in inc.label.casefold() for inc in inclusions)
            female_n, male_n = (1784, 1628) if is_htn else (742, 686)
            diff_summary = f"Extended v{parent} (ADD_BREAKDOWN); breakdown=gender_name"
        else:
            c4 = _c4_t2d()
            ver, parent = 1, None
            inclusions = (
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c4.concept_set_id,
                    label="Type 2 diabetes",
                ),
            )
            exclusions = ()
            arms = ()
            base_pop = _default_base_pop()
            active_ids = (c4.concept_set_id,)
            csets = (c4,)
            title_prefix = "Type 2 Diabetes"
            female_n, male_n = 742, 686
            diff_summary = "Initialized cohort; included=[Type 2 diabetes]; breakdown=gender_name"

        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=base_pop,
            active_concept_set_ids=active_ids,
            inclusion_criteria=inclusions,
            exclusion_criteria=exclusions,
            comparison_arms=arms,
            active_granularity=TemporalGranularity.NONE,
            turn_diff_summary=diff_summary,
        )
        rows = (
            {"gender_name": "Female", "patient_count": female_n},
            {"gender_name": "Male", "patient_count": male_n},
        )
        sql = (
            "SELECT mps.gender_name, COUNT(DISTINCT mc.person_id) AS patient_count\n"
            "FROM analytics_mart.mart_conditions mc\n"
            "JOIN analytics_mart.mart_patient_summary mps ON mps.person_id = mc.person_id\n"
            "GROUP BY mps.gender_name\n"
            "ORDER BY patient_count DESC\n"
            "LIMIT 5000;"
        )
        q_hash = _sha256(sql)
        chart_title = f"{title_prefix} Cohort by Sex"
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=f"Bar chart showing {female_n:,} Female and {male_n:,} Male patients.",
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title=chart_title,
                x_field="gender_name",
                y_field="patient_count",
                x_label="Sex",
                y_label="Distinct Patients",
                source_query_hash=q_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "bar",
                        "x": ["Female", "Male"],
                        "y": [female_n, male_n],
                        "marker": {"color": ["#0072B2", "#E69F00"]},
                    }
                ],
                "layout": {
                    "title": {"text": chart_title},
                    "xaxis": {"title": {"text": "Sex"}},
                    "yaxis": {"title": {"text": "Distinct Patients"}},
                },
            },
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.ADD_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Demographic breakdown by sex requested.",
            breakdown_dimensions=("gender_name",),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.DEMOGRAPHIC_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=active_ids,
        )
        return self._commit_state_and_build_kpi(
            request=request,
            trace_id=trace_id,
            state=state,
            concept_sets=csets,
            routing=routing,
            plan=plan,
            sql_text=sql,
            patient_count=female_n + male_n,
            caveat_banners=(),
            dq_refs=(),
            extra_rows=rows,
            visual_override=visual,
        )

    def _build_t1_htn_bar(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c4 = _c4_htn()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(c4.concept_set_id,),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-htn",
                    concept_set_id=c4.concept_set_id,
                    label="Essential hypertension",
                ),
            ),
            turn_diff_summary=(
                "Initialized cohort; included=[Essential hypertension]; breakdown=gender_name"
                if parent is None
                else f"Extended v{parent} (ADD_BREAKDOWN); breakdown=gender_name"
            ),
        )
        rows = (
            {"gender_name": "Female", "patient_count": 1784},
            {"gender_name": "Male", "patient_count": 1628},
        )
        sql = (
            "SELECT mps.gender_name, COUNT(DISTINCT mc.person_id) AS patient_count\n"
            "FROM analytics_mart.mart_conditions mc\n"
            "JOIN analytics_mart.mart_patient_summary mps ON mps.person_id = mc.person_id\n"
            "JOIN vocab.concept_ancestor ca ON ca.descendant_concept_id = mc.condition_concept_id\n"
            "WHERE ca.ancestor_concept_id = 320128\n"
            "GROUP BY mps.gender_name\n"
            "ORDER BY patient_count DESC\n"
            "LIMIT 5000;"
        )
        q_hash = _sha256(sql)
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                "Bar chart showing 1,784 Female and 1,628 Male essential hypertension patients."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title="Essential Hypertension Cohort by Gender",
                x_field="gender_name",
                y_field="patient_count",
                x_label="Gender",
                y_label="Distinct Patients",
                source_query_hash=q_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "bar",
                        "x": ["Female", "Male"],
                        "y": [1784, 1628],
                        "marker": {"color": ["#0072B2", "#E69F00"]},
                    }
                ],
                "layout": {
                    "title": {"text": "Essential Hypertension Cohort by Gender"},
                    "xaxis": {"title": {"text": "Gender"}},
                    "yaxis": {"title": {"text": "Distinct Patients"}},
                },
            },
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.ADD_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Demographic breakdown by gender for essential hypertension.",
            breakdown_dimensions=("gender_name",),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.DEMOGRAPHIC_BREAKDOWN,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=(c4.concept_set_id,),
        )
        return self._commit_state_and_build_kpi(
            request=request,
            trace_id=trace_id,
            state=state,
            concept_sets=(c4,),
            routing=routing,
            plan=plan,
            sql_text=sql,
            patient_count=3412,
            caveat_banners=(),
            dq_refs=(),
            extra_rows=rows,
            visual_override=visual,
        )

    def _build_t2_trend(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        ql = request.user_query.casefold()
        if prior is not None and "hba1c" not in ql and "diabetes" not in ql:
            prior_res = self._latest_verified_result.get(request.session_id)
            csets = prior_res.concept_sets if prior_res is not None else (_c4_t2d(),)
            ver, parent = self._next_version_pair(prior)
            title_prefix = (
                prior.inclusion_criteria[0].label if prior.inclusion_criteria else "Active Cohort"
            )
            state = SessionCohortState(
                session_id=request.session_id,
                state_version=ver,
                parent_version=parent,
                base_population=prior.base_population,
                active_concept_set_ids=prior.active_concept_set_ids,
                inclusion_criteria=prior.inclusion_criteria,
                exclusion_criteria=prior.exclusion_criteria,
                comparison_arms=prior.comparison_arms,
                active_granularity=TemporalGranularity.MONTH,
                active_unit_concept_id=prior.active_unit_concept_id,
                turn_diff_summary=f"Extended v{parent} (ADD_BREAKDOWN); granularity=MONTH",
            )
            trend_rows = tuple(
                {
                    "year_month": f"{2023 + (i // 12):04d}-{(i % 12) + 1:02d}",
                    "patient_count": 42 + ((i * 3) % 19),
                }
                for i in range(24)
            )
            sql = (
                "SELECT TO_CHAR(DATE_TRUNC('month', ev.event_date), 'YYYY-MM') AS year_month,\n"
                "       COUNT(DISTINCT ev.person_id) AS patient_count\n"
                "FROM analytics_mart.mart_conditions ev\n"
                "GROUP BY 1 ORDER BY 1 ASC LIMIT 5000;"
            )
            q_hash = _sha256(sql)
            chart_title = f"Monthly Patient Volume: {title_prefix}"
            visual = VisualBlock(
                render_mode=VisualRenderMode.PLOTLY_CHART,
                alt_text=f"Monthly cohort volume line chart for {title_prefix} (24 months).",
                chart_spec=ChartSpec(
                    chart_type=ChartType.LINE,
                    title=chart_title,
                    x_field="year_month",
                    y_field="patient_count",
                    x_label="Month",
                    y_label="Distinct Patients",
                    source_query_hash=q_hash,
                ),
                rendered_spec={
                    "data": [
                        {
                            "type": "scatter",
                            "mode": "lines+markers",
                            "name": "Distinct Patients",
                            "x": [r["year_month"] for r in trend_rows],
                            "y": [r["patient_count"] for r in trend_rows],
                            "line": {"color": "#0072B2", "width": 2},
                        }
                    ],
                    "layout": {
                        "title": {"text": chart_title},
                        "xaxis": {"title": {"text": "Month"}},
                        "yaxis": {"title": {"text": "Distinct Patients"}},
                    },
                },
            )
            routing = IntentRoutingDecision(
                operation=ConversationalOperation.ADD_BREAKDOWN,
                analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
                confidence=0.96,
                routing_rationale="Temporal volume breakdown over active cohort.",
                requested_granularity=TemporalGranularity.MONTH,
            )
            plan = AnalyticalQueryPlan(
                plan_mode=PlanMode.TEMPORAL_TREND,
                analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
                target_tables=(
                    "analytics_mart.mart_conditions",
                    "analytics_mart.mart_patient_summary",
                ),
                enforced_row_limit=5000,
                concept_set_ids=state.active_concept_set_ids,
            )
            return self._commit_cohort_result(
                request,
                trace_id=trace_id,
                state=state,
                concept_sets=csets,
                routing=routing,
                plan=plan,
                sql_text=sql,
                rows_dicts=trend_rows,
                visual=visual,
                narrative_markdown=(
                    f"### Monthly Cohort Volume Trend (v{state.state_version})\n"
                    f"- **Cohort**: Retained `{title_prefix}` across **24** monthly periods.\n"
                    "- **Granularity**: Grouped by `MONTH` (`year_month`)."
                ),
            )

        c4_t2d = _c4_t2d()
        c4_hba1c = _c4_hba1c()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(c4_t2d.concept_set_id, c4_hba1c.concept_set_id),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c4_t2d.concept_set_id,
                    label="Type 2 diabetes",
                ),
            ),
            active_granularity=TemporalGranularity.MONTH,
            active_unit_concept_id=8554,
            turn_diff_summary=(
                "Longitudinal monthly HbA1c trend; unit_concept_id=8554 (%); granularity=MONTH"
            ),
        )
        # Emit 120 monthly rows so Block 2 preview_rows (100) < tabular_result (120)
        all_rows: list[dict[str, Any]] = []
        for i in range(120):
            year = 2016 + (i // 12)
            month = (i % 12) + 1
            mean_val = round(7.4 - (0.003 * i) + (0.12 if month in (1, 12) else 0.0), 2)
            all_rows.append(
                {
                    "year_month": f"{year:04d}-{month:02d}",
                    "mean_hba1c_pct": mean_val,
                    "measurement_count": 48 + (i % 17),
                }
            )
        cols = ("year_month", "mean_hba1c_pct", "measurement_count")
        tab = TabularResultSet(
            column_names=cols,
            column_pg_types=("text", "double precision", "integer"),
            rows=tuple(
                (r["year_month"], r["mean_hba1c_pct"], r["measurement_count"]) for r in all_rows
            ),
            row_count=120,
            enforced_row_limit=5000,
            truncated=False,
        )
        sql = (
            "SELECT TO_CHAR(DATE_TRUNC('month', mm.measurement_date), 'YYYY-MM') AS year_month,\n"
            "       ROUND(AVG(mm.value_as_number)::numeric, 2)::float8 AS mean_hba1c_pct,\n"
            "       COUNT(*) AS measurement_count\n"
            "FROM analytics_mart.mart_measurements mm\n"
            "JOIN analytics_mart.mart_conditions mc ON mc.person_id = mm.person_id\n"
            "WHERE mm.measurement_concept_id = 3004410 AND mm.unit_concept_id = 8554\n"
            "GROUP BY 1 ORDER BY 1 ASC LIMIT 5000;"
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql,
            tables=("analytics_mart.mart_measurements", "analytics_mart.mart_conditions"),
            row_count=120,
            elapsed_ms=42.7,
        )
        diag = _attempt_diag_for_receipt(
            rcpt,
            raw_plan={
                "Plan": {
                    "Node Type": "Sort",
                    "Total Cost": 640.0,
                    "Plan Rows": 120,
                    "Plans": [
                        {
                            "Node Type": "HashAggregate",
                            "Total Cost": 620.0,
                            "Plan Rows": 120,
                        }
                    ],
                }
            },
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=120,
            column_count=3,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="year_month",
                    semantic_role=ColumnSemanticRole.TEMPORAL,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=120,
                    max_label_length=7,
                ),
                ColumnProfile(
                    name="mean_hba1c_pct",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=62,
                    max_label_length=4,
                    unit_concept_id=8554,
                ),
                ColumnProfile(
                    name="measurement_count",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=17,
                    max_label_length=2,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            homogeneous_unit_concept_id=8554,
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text="Monthly HbA1c (%) line chart across 120 months (2016-01 to 2025-12).",
            chart_spec=ChartSpec(
                chart_type=ChartType.LINE,
                title="Monthly Mean HbA1c (%) in Type 2 Diabetes",
                x_field="year_month",
                y_field="mean_hba1c_pct",
                x_label="Month",
                y_label="Mean HbA1c (%)",
                source_query_hash=rcpt.query_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "scatter",
                        "mode": "lines+markers",
                        "name": "Mean HbA1c (%)",
                        "x": [r["year_month"] for r in all_rows[:100]],
                        "y": [r["mean_hba1c_pct"] for r in all_rows[:100]],
                        "line": {"color": "#0f766e", "width": 2},
                    }
                ],
                "layout": {
                    "title": {"text": "Monthly Mean HbA1c (%) in Type 2 Diabetes"},
                    "xaxis": {"title": {"text": "Month"}},
                    "yaxis": {"title": {"text": "Mean HbA1c (%)"}},
                },
            },
        )
        dq_ref = "warn_completeness_measurement_unit_populated"
        caveats = (
            f"[{dq_ref}] Measurement unit completeness warning: 11.5% of raw measurement "
            "rows lack a UCUM unit_concept_id; query strictly filtered to "
            "unit_concept_id = 8554 (%).",
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Monthly HbA1c Trend (120 Months)\n"
                    "- **Finding**: Mean HbA1c (%) across **120** monthly buckets ranged "
                    "from **7.04%** to **7.52%**.\n"
                    "- **Unit Hygiene**: Restricted strictly to homogeneous UCUM unit "
                    "`8554` (%).\n"
                    "- **Table Scope**: Showing top **100** rows in Block 2 preview; "
                    "full **120**-row result available via CSV export."
                ),
                evidence_citations=(
                    rcpt.receipt_id,
                    c4_t2d.concept_set_id,
                    c4_hba1c.concept_set_id,
                ),
                caveat_banners=caveats,
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(),
                dataframe_profile=profile,
                preview_rows=tuple(all_rows[:100]),
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=59.2,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c4_t2d, c4_hba1c),
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=(dq_ref,),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.98,
            routing_rationale="Temporal monthly trend query for HbA1c measurements.",
            requested_granularity=TemporalGranularity.MONTH,
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.TEMPORAL_TREND,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_measurements", "analytics_mart.mart_conditions"),
            active_unit_concept_id=8554,
            enforced_row_limit=5000,
            concept_set_ids=(c4_t2d.concept_set_id, c4_hba1c.concept_set_id),
        )
        self._store.lock_concept_sets(request.session_id, (c4_t2d, c4_hba1c))
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=(c4_t2d, c4_hba1c),
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=(c4_t2d, c4_hba1c),
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.1, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=9.4,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=42.7,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=5.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(dq_ref,),
            total_latency_ms=59.2,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(diag,),
            response_envelope=envelope,
        )

    def _build_t3_retry(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c4_t2d = _c4_t2d()
        c4_htn = _c4_htn()
        c4_hb = _c4_hba1c()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(
                c4_t2d.concept_set_id,
                c4_htn.concept_set_id,
                c4_hb.concept_set_id,
            ),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c4_t2d.concept_set_id,
                    label="Type 2 diabetes",
                ),
                CohortFilterCriterion(
                    criterion_id="inc-htn",
                    concept_set_id=c4_htn.concept_set_id,
                    label="hypertension",
                ),
            ),
            active_unit_concept_id=8554,
            turn_diff_summary=(
                "Co-morbid cohort [Type 2 diabetes + hypertension] with HbA1c unit=8554"
            ),
        )
        sql_fail = (
            "SELECT mm.person_id, mm.value_as_number\n"
            "FROM analytics_mart.mart_measurements mm\n"
            "JOIN analytics_mart.mart_conditions mc ON mc.person_id = mm.person_id\n"
            "LIMIT 5000;"
        )
        sql_ok = (
            "SELECT 'T2D + Hypertension' AS subgroup,\n"
            "       ROUND(AVG(mm.value_as_number)::numeric, 2)::float8 AS mean_hba1c_pct,\n"
            "       COUNT(DISTINCT mm.person_id) AS patient_count\n"
            "FROM analytics_mart.mart_measurements mm\n"
            "JOIN analytics_mart.mart_conditions mc ON mc.person_id = mm.person_id\n"
            "WHERE mm.measurement_concept_id = 3004410 AND mm.unit_concept_id = 8554\n"
            "  AND mc.condition_concept_id IN (201826, 320128)\n"
            "LIMIT 5000;"
        )
        rcpt_1 = SQLSafetyExecutionReceipt(
            receipt_id=f"rcpt-{trace_id}-a1",
            attempt_number=1,
            sql_text=sql_fail,
            query_hash=_sha256(sql_fail),
            executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
            referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
            referenced_tables=(
                "analytics_mart.mart_measurements",
                "analytics_mart.mart_conditions",
            ),
            ast_passed=True,
            ast_violations=(),
            explain_plan=ExplainPlanSummary(
                top_total_cost=410_250.0,
                estimated_rows=6_460_000,
                plan_warnings=("Seq Scan on large event mart analytics_mart.mart_measurements",),
            ),
            cohort_sanity_status=CohortSanityStatus.SKIPPED,
            failure_bucket=SQLFailureBucket.COST_OR_TIMEOUT_REJECTION,
            execution_succeeded=False,
            enforced_row_limit=5000,
            row_count=0,
            elapsed_ms=6.2,
        )
        rcpt_2 = _success_receipt(
            receipt_id=f"rcpt-{trace_id}-a2",
            sql_text=sql_ok,
            tables=("analytics_mart.mart_measurements", "analytics_mart.mart_conditions"),
            row_count=1,
            attempt_number=2,
            elapsed_ms=28.9,
            cost=1240.0,
            est_rows=890,
        )
        diag_1 = _attempt_diag_for_receipt(
            rcpt_1,
            raw_plan={
                "Plan": {
                    "Node Type": "Seq Scan",
                    "Relation Name": "mart_measurements",
                    "Total Cost": 410250.0,
                    "Plan Rows": 6460000,
                }
            },
            refiner_feedback=(
                "Layer 3 EXPLAIN rejected unindexed join (cost 410,250 > 320,000); "
                "added selective concept_id + unit_concept_id predicates."
            ),
        )
        diag_2 = _attempt_diag_for_receipt(
            rcpt_2,
            raw_plan={
                "Plan": {
                    "Node Type": "Aggregate",
                    "Total Cost": 1240.0,
                    "Plan Rows": 1,
                    "Plans": [
                        {
                            "Node Type": "Nested Loop",
                            "Total Cost": 1190.0,
                            "Plan Rows": 890,
                            "Plans": [
                                {
                                    "Node Type": "Index Scan",
                                    "Relation Name": "mart_conditions",
                                    "Total Cost": 180.0,
                                    "Plan Rows": 420,
                                },
                                {
                                    "Node Type": "Index Scan",
                                    "Relation Name": "mart_measurements",
                                    "Total Cost": 980.0,
                                    "Plan Rows": 890,
                                },
                            ],
                        }
                    ],
                }
            },
        )
        rows = ({"subgroup": "T2D + Hypertension", "mean_hba1c_pct": 7.42, "patient_count": 892},)
        tab = TabularResultSet(
            column_names=("subgroup", "mean_hba1c_pct", "patient_count"),
            column_pg_types=("text", "double precision", "integer"),
            rows=(("T2D + Hypertension", 7.42, 892),),
            row_count=1,
            enforced_row_limit=5000,
            truncated=False,
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt_2.query_hash,
            row_count=1,
            column_count=3,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="subgroup",
                    semantic_role=ColumnSemanticRole.NOMINAL_CATEGORICAL,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=1,
                    max_label_length=18,
                ),
                ColumnProfile(
                    name="mean_hba1c_pct",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=1,
                    max_label_length=4,
                    unit_concept_id=8554,
                ),
                ColumnProfile(
                    name="patient_count",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=1,
                    max_label_length=3,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            homogeneous_unit_concept_id=8554,
        )
        dq_ref = "warn_completeness_measurement_unit_populated"
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Comorbid Type 2 Diabetes + Hypertension HbA1c Summary\n"
                    "- **Finding**: Across **892** comorbid patients, mean HbA1c is **7.42%**.\n"
                    "- **Safety Gate Recovery**: Attempt 1 was blocked at Layer 3 EXPLAIN "
                    "(`COST_OR_TIMEOUT_REJECTION`); Attempt 2 refined predicates and passed "
                    "(`cost=1,240`)."
                ),
                evidence_citations=(
                    rcpt_2.receipt_id,
                    c4_t2d.concept_set_id,
                    c4_htn.concept_set_id,
                    c4_hb.concept_set_id,
                ),
                caveat_banners=(
                    f"[{dq_ref}] Measurement unit completeness warning: "
                    "restricted strictly to UCUM unit 8554 (%).",
                ),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(),
                dataframe_profile=profile,
                preview_rows=rows,
            ),
            visual=VisualBlock(
                render_mode=VisualRenderMode.KPI_CARD,
                alt_text="892 comorbid T2D + Hypertension patients with mean HbA1c 7.42%.",
                chart_spec=None,
                rendered_spec=None,
            ),
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=44.8,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c4_t2d, c4_htn, c4_hb),
                cohort_state=state,
                sql_receipts=(rcpt_1, rcpt_2),
                dq_caveat_refs=(dq_ref,),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.96,
            routing_rationale="Comorbid cohort measurement summary with bounded reflective retry.",
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.MEASUREMENT_SUMMARY,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_measurements", "analytics_mart.mart_conditions"),
            active_unit_concept_id=8554,
            enforced_row_limit=5000,
            concept_set_ids=(c4_t2d.concept_set_id, c4_htn.concept_set_id, c4_hb.concept_set_id),
        )
        self._store.lock_concept_sets(request.session_id, (c4_t2d, c4_htn, c4_hb))
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=(c4_t2d, c4_htn, c4_hb),
                sql_receipts=(rcpt_1, rcpt_2),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=(c4_t2d, c4_htn, c4_hb),
            sql_receipts=(rcpt_1, rcpt_2),
            tabular_result=tab,
            statistical_results=(),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.2, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=7.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=30.1,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=5.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(dq_ref,),
            total_latency_ms=44.8,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(diag_1, diag_2),
            response_envelope=envelope,
        )

    def _build_t4_refinement(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState,
    ) -> OrchestratorTurnResult:
        ql = request.user_query.casefold()
        ver = prior.state_version + 1
        min_age = prior.base_population.demographics.min_age
        max_age = prior.base_population.demographics.max_age
        genders = prior.base_population.demographics.allowed_gender_concept_ids
        exc = list(prior.exclusion_criteria)
        csets = list(self._store.get_locked_concept_sets(request.session_id).values())
        diff_parts = [f"Extended v{prior.state_version} (REFINE_COHORT)"]

        if "50" in ql or "75" in ql or "age" in ql:
            min_age, max_age = 50, 75
            diff_parts.append("age=[50..75]")
        if "kidney" in ql or "ckd" in ql or "exclude" in ql:
            ckd = _c4_ckd()
            if all(e.concept_set_id != ckd.concept_set_id for e in exc):
                exc.append(
                    CohortFilterCriterion(
                        criterion_id="exc-ckd",
                        concept_set_id=ckd.concept_set_id,
                        label="chronic kidney disease",
                    )
                )
            if all(c.concept_set_id != ckd.concept_set_id for c in csets):
                csets.append(ckd)
            diff_parts.append("excluded=[chronic kidney disease]")
        if "female" in ql:
            genders = (8532,)
            diff_parts.append("gender_concept_ids=[8532]")
        elif "male" in ql:
            genders = (8507,)
            diff_parts.append("gender_concept_ids=[8507]")

        active_ids = tuple(
            dict.fromkeys(
                [
                    *(c.concept_set_id for c in prior.inclusion_criteria),
                    *(e.concept_set_id for e in exc),
                ]
            )
        )
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=prior.state_version,
            base_population=_default_base_pop(min_age=min_age, max_age=max_age, genders=genders),
            active_concept_set_ids=active_ids,
            inclusion_criteria=prior.inclusion_criteria,
            exclusion_criteria=tuple(exc),
            turn_diff_summary="; ".join(diff_parts),
        )
        count = self._compute_cohort_count(state)
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.REFINE_COHORT,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.97,
            routing_rationale="Refined active cohort criteria monotonically from prior C5 state.",
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_PREVALENCE,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=active_ids,
        )
        sql = (
            f"SELECT COUNT(DISTINCT mc.person_id) AS patient_count\n"
            f"FROM analytics_mart.mart_conditions mc\n"
            f"JOIN analytics_mart.mart_patient_summary mps ON mps.person_id = mc.person_id\n"
            f"WHERE mc.condition_concept_id = 201826 -- state v{ver}\n"
            f"LIMIT 5000;"
        )
        return self._commit_state_and_build_kpi(
            request=request,
            trace_id=trace_id,
            state=state,
            concept_sets=tuple(csets) or (_c4_t2d(),),
            routing=routing,
            plan=plan,
            sql_text=sql,
            patient_count=count,
            caveat_banners=(),
            dq_refs=(),
        )

    def _build_explain_prior(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
    ) -> OrchestratorTurnResult:
        prior_snap = self._store.get_latest_turn_snapshot(request.session_id)
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.EXPLAIN_PRIOR,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.99,
            routing_rationale="Read-only provenance inspection of prior verified turn.",
        )
        if prior_snap is None:
            envelope = TriModalResponseEnvelope(
                response_id=f"resp-{trace_id}",
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.EXECUTION_FAILED,
                narrative=NarrativeBlock(
                    summary_markdown=(
                        "### No Prior Turn Found\n"
                        "- **Notice**: No prior verified query exists in this session to explain."
                    ),
                    numerical_auditor_passed=True,
                ),
                structured_evidence=StructuredEvidenceBlock(),
                visual=VisualBlock(
                    render_mode=VisualRenderMode.EMPTY_STATE,
                    alt_text="No prior query in session to explain.",
                ),
                telemetry=GlassBoxTelemetryBlock(
                    trace_id=trace_id,
                    total_latency_ms=4.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            )
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=ResponseStatus.EXECUTION_FAILED,
                routing=routing,
                cohort_state=None,
                concept_sets=(),
                sql_receipts=(),
                tabular_result=None,
                total_latency_ms=4.0,
                prompt_tokens=0,
                completion_tokens=0,
                short_circuit_reason="No prior verified query exists in this session to explain.",
                response_envelope=envelope,
            )

        prior_res = self._turn_results.get((request.session_id, prior_snap.state_version))
        prior_diags = (
            prior_res.attempt_diagnostics
            if prior_res is not None
            else prior_snap.attempt_diagnostics
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    f"### Prior Query Provenance (v{prior_snap.state_version})\n"
                    f"- **SQL Receipt Count**: {len(prior_snap.sql_receipts)} verified queries.\n"
                    f"- **Concept Sets**: {len(prior_snap.concept_sets)} grounded C4 sets."
                ),
                evidence_citations=tuple(
                    [r.receipt_id for r in prior_snap.sql_receipts]
                    + [c.concept_set_id for c in prior_snap.concept_sets]
                ),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(
                render_mode=VisualRenderMode.EMPTY_STATE,
                alt_text=(
                    f"Read-only EXPLAIN_PRIOR provenance summary for v{prior_snap.state_version}."
                ),
            ),
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=5.2,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=prior_snap.concept_sets,
                cohort_state=prior_snap.cohort_state,
                sql_receipts=prior_snap.sql_receipts,
                dq_caveat_refs=prior_res.dq_caveat_refs if prior_res is not None else (),
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS,
            routing=routing,
            query_plan=prior_snap.query_plan,
            cohort_state=prior_snap.cohort_state,
            concept_sets=prior_snap.concept_sets,
            sql_receipts=prior_snap.sql_receipts,
            tabular_result=None,
            statistical_results=(),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=1.6, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=2.1,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=1.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=prior_res.dq_caveat_refs if prior_res is not None else (),
            total_latency_ms=5.2,
            prompt_tokens=0,
            completion_tokens=0,
            short_circuit_reason="EXPLAIN_PRIOR read-only snapshot returned without SQL execution.",
            attempt_diagnostics=prior_diags,
            response_envelope=envelope,
        )

    def _handle_undo(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        if prior is None:
            raise ValueError("Cannot undo: session has no prior state versions.")
        target_ver = request.target_undo_version or prior.parent_version
        if target_ver is None or target_ver <= 0 or target_ver >= prior.state_version:
            raise ValueError(
                f"Invalid target_undo_version={target_ver} from v{prior.state_version}."
            )
        snap = self._store.get_turn_snapshot(request.session_id, target_ver)
        if snap is None:
            raise ValueError(f"Target version v{target_ver} not found.")
        target_state = snap.cohort_state
        new_ver = prior.state_version + 1
        restored = SessionCohortState(
            session_id=request.session_id,
            state_version=new_ver,
            parent_version=target_ver,
            base_population=target_state.base_population,
            index_event_anchor=target_state.index_event_anchor,
            active_concept_set_ids=target_state.active_concept_set_ids,
            inclusion_criteria=target_state.inclusion_criteria,
            exclusion_criteria=target_state.exclusion_criteria,
            comparison_arms=target_state.comparison_arms,
            active_granularity=target_state.active_granularity,
            active_unit_concept_id=target_state.active_unit_concept_id,
            turn_diff_summary=(
                f"Rolled back from v{prior.state_version} to v{target_ver} "
                f"(restored {len(target_state.inclusion_criteria)} inclusion, "
                f"{len(target_state.exclusion_criteria)} exclusion, "
                f"{len(target_state.comparison_arms)} arm criteria)."
            ),
        )
        target_res = self._turn_results.get((request.session_id, target_ver))
        if target_res is not None and target_res.response_envelope is not None:
            orig_env = target_res.response_envelope
            orig_routing = target_res.routing
            routing = orig_routing.model_copy(
                update={
                    "operation": ConversationalOperation.UNDO_STEP,
                    "requested_undo_version": target_ver,
                    "routing_rationale": (
                        f"Lossless DAG rollback to v{target_ver} minting v{new_ver}."
                    ),
                }
            )
            synced_env = orig_env.model_copy(
                update={
                    "response_id": f"resp-{trace_id}",
                    "session_id": request.session_id,
                    "turn_index": request.turn_index,
                    "telemetry": orig_env.telemetry.model_copy(
                        update={
                            "trace_id": trace_id,
                            "cohort_state": restored,
                        }
                    ),
                }
            )
            self._store.save_turn_snapshot(
                request.session_id,
                PriorTurnSnapshot(
                    state_version=new_ver,
                    cohort_state=restored,
                    concept_sets=target_res.concept_sets,
                    sql_receipts=target_res.sql_receipts,
                    query_plan=target_res.query_plan,
                    routing=routing,
                    attempt_diagnostics=target_res.attempt_diagnostics,
                ),
            )
            return OrchestratorTurnResult(
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                status=synced_env.status,
                routing=routing,
                query_plan=target_res.query_plan,
                cohort_state=restored,
                concept_sets=target_res.concept_sets,
                sql_receipts=target_res.sql_receipts,
                tabular_result=target_res.tabular_result,
                statistical_results=target_res.statistical_results,
                stage_waterfall=target_res.stage_waterfall,
                dq_caveat_refs=target_res.dq_caveat_refs,
                total_latency_ms=target_res.total_latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                attempt_diagnostics=target_res.attempt_diagnostics,
                response_envelope=synced_env,
            )

        count = self._compute_cohort_count(restored)
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.UNDO_STEP,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=1.0,
            routing_rationale=f"Lossless DAG rollback to v{target_ver} minting v{new_ver}.",
            requested_undo_version=target_ver,
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_PREVALENCE,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions", "analytics_mart.mart_patient_summary"),
            enforced_row_limit=5000,
            concept_set_ids=restored.active_concept_set_ids,
        )
        sql = (
            f"SELECT COUNT(DISTINCT mc.person_id) AS patient_count\n"
            f"FROM analytics_mart.mart_conditions mc\n"
            f"WHERE mc.condition_concept_id = 201826 -- branched v{new_ver} <- v{target_ver}\n"
            f"LIMIT 5000;"
        )
        return self._commit_state_and_build_kpi(
            request=request,
            trace_id=trace_id,
            state=restored,
            concept_sets=snap.concept_sets,
            routing=routing,
            plan=plan,
            sql_text=sql,
            patient_count=count,
            caveat_banners=(),
            dq_refs=(),
        )

    def _build_t5_small_cell(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c_met = _c4_metformin()
        c_sul = _c4_sulfonylurea()
        c_hb = _c4_hba1c()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(
                c_met.concept_set_id,
                c_sul.concept_set_id,
                c_hb.concept_set_id,
            ),
            comparison_arms=(
                ComparisonArmSpec(
                    arm_id="arm-1", label="metformin", concept_set_ids=(c_met.concept_set_id,)
                ),
                ComparisonArmSpec(
                    arm_id="arm-2",
                    label="sulfonylurea subgroup",
                    concept_set_ids=(c_sul.concept_set_id,),
                ),
            ),
            active_unit_concept_id=8554,
            turn_diff_summary=(
                "Comparative arms=[metformin vs sulfonylurea subgroup]; unit_concept_id=8554"
            ),
        )
        sql = (
            "SELECT arm_label, person_id, value_as_number\n"
            "FROM analytics_mart.mart_measurements\n"
            "WHERE measurement_concept_id = 3004410 AND unit_concept_id = 8554\n"
            "LIMIT 50000;"
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql,
            tables=("analytics_mart.mart_measurements",),
            row_count=2,
            elapsed_ms=35.4,
        )
        stat = StatisticalComputeResult(
            compute_id=f"stat-{trace_id}",
            query_hash=rcpt.query_hash,
            test_family=StatTestFamily.MANN_WHITNEY_U,
            parametric_assumption_rationale=(
                "Non-parametric Mann-Whitney U selected; "
                "subgroup n=6 < 10 triggers SMALL_CELL_BLOCKED."
            ),
            group_summaries=(
                GroupSummaryStats(
                    group_label="metformin", n=284, median=7.1, iqr=0.9, mean=7.21, sd=0.74
                ),
                GroupSummaryStats(
                    group_label="sulfonylurea subgroup",
                    n=6,
                    median=7.85,
                    iqr=0.6,
                    mean=7.88,
                    sd=0.41,
                ),
            ),
            test_statistic=None,
            effect_size=EffectSizeEstimate(metric_name="rank_biserial_r", value=-0.42),
            ci_95=ConfidenceInterval95(lower=-0.71, upper=-0.05, level=0.95),
            raw_p_value=None,
            fdr_adjusted_p_value=None,
            plotting_arrays=(
                PlottingSeriesData(
                    series_name="Median HbA1c (%)",
                    x_values=("metformin", "sulfonylurea subgroup"),
                    y_values=(7.1, 7.85),
                ),
            ),
            guardrails=(StatGuardrail.SMALL_CELL_BLOCKED, StatGuardrail.OBSERVATIONAL_NON_CAUSAL),
        )
        rows = (
            {"arm_label": "metformin", "n": 284, "median_hba1c": 7.1, "iqr": 0.9},
            {"arm_label": "sulfonylurea subgroup", "n": 6, "median_hba1c": 7.85, "iqr": 0.6},
        )
        tab = TabularResultSet(
            column_names=("arm_label", "n", "median_hba1c", "iqr"),
            column_pg_types=("text", "integer", "double precision", "double precision"),
            rows=(("metformin", 284, 7.1, 0.9), ("sulfonylurea subgroup", 6, 7.85, 0.6)),
            row_count=2,
            enforced_row_limit=50000,
            truncated=False,
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=2,
            column_count=4,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="arm_label",
                    semantic_role=ColumnSemanticRole.NOMINAL_CATEGORICAL,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=21,
                ),
                ColumnProfile(
                    name="n",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=3,
                ),
                ColumnProfile(
                    name="median_hba1c",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=4,
                    unit_concept_id=8554,
                ),
                ColumnProfile(
                    name="iqr",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=3,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            homogeneous_unit_concept_id=8554,
        )
        caveats = (
            "Small-cell privacy guardrail active (n < 10): inferential p-values are suppressed.",
            "Observational analysis only; associations do not establish causal treatment effects.",
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                "Comparison bar/box summary of metformin (n=284, median 7.1%) "
                "vs sulfonylurea subgroup (n=6, median 7.85%)."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.BOX,
                title="HbA1c (%) Comparison with Small-Cell Guardrail",
                x_field="arm_label",
                y_field="median_hba1c",
                x_label="Treatment Arm",
                y_label="HbA1c (%)",
                source_query_hash=rcpt.query_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "box",
                        "name": "metformin (n=284)",
                        "y": [6.4, 6.7, 7.1, 7.6, 8.2],
                        "marker": {"color": "#0072B2"},
                    },
                    {
                        "type": "box",
                        "name": "sulfonylurea subgroup (n=6, small-cell)",
                        "y": [7.3, 7.55, 7.85, 8.15, 8.4],
                        "marker": {"color": "#E69F00"},
                    },
                ],
                "layout": {
                    "title": {"text": "HbA1c (%) Comparison — SMALL_CELL_BLOCKED"},
                    "yaxis": {"title": {"text": "HbA1c (%)"}},
                },
            },
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Inferential Comparison (Small-Cell Guardrail Active)\n"
                    "- **Descriptives**: `metformin` (n=**284**, median **7.1%**) vs "
                    "`sulfonylurea subgroup` (n=**6**, median **7.85%**).\n"
                    "- **Guardrail**: Because `sulfonylurea subgroup` has **n=6 (< 10)**, "
                    "`SMALL_CELL_BLOCKED` is active and inferential p-values are strictly "
                    "suppressed."
                ),
                evidence_citations=(
                    stat.compute_id,
                    rcpt.receipt_id,
                    c_met.concept_set_id,
                    c_sul.concept_set_id,
                ),
                caveat_banners=caveats,
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(stat,),
                dataframe_profile=profile,
                preview_rows=rows,
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=64.1,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c_met, c_sul, c_hb),
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=(),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.COMPARE_ARMS,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            confidence=0.97,
            routing_rationale=(
                "Two-arm inferential comparison invoking Stage 5B statistical compute."
            ),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            target_tables=("analytics_mart.mart_measurements",),
            active_unit_concept_id=8554,
            enforced_row_limit=50000,
            concept_set_ids=(c_met.concept_set_id, c_sul.concept_set_id, c_hb.concept_set_id),
        )
        self._store.lock_concept_sets(request.session_id, (c_met, c_sul, c_hb))
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=(c_met, c_sul, c_hb),
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=(c_met, c_sul, c_hb),
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(stat,),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.3, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=35.4,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5b_statistical_compute",
                    latency_ms=21.2,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=5.2,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(),
            total_latency_ms=64.1,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(_attempt_diag_for_receipt(rcpt),),
            response_envelope=envelope,
        )

    def _build_t5_metformin_vs_lisinopril(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c_met = _c4_metformin()
        c_lis = _c4_lisinopril()
        c_hb = _c4_hba1c()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(
                c_met.concept_set_id,
                c_lis.concept_set_id,
                c_hb.concept_set_id,
            ),
            comparison_arms=(
                ComparisonArmSpec(
                    arm_id="arm-1", label="Metformin", concept_set_ids=(c_met.concept_set_id,)
                ),
                ComparisonArmSpec(
                    arm_id="arm-2", label="Lisinopril", concept_set_ids=(c_lis.concept_set_id,)
                ),
            ),
            active_unit_concept_id=8554,
            turn_diff_summary=(
                "Comparative arms=[Metformin vs Lisinopril]; outcome=HbA1c (unit_concept_id=8554)"
            ),
        )
        sql = (
            "SELECT arm_label, person_id, value_as_number\n"
            "FROM analytics_mart.mart_measurements\n"
            "WHERE measurement_concept_id = 3004410 AND unit_concept_id = 8554\n"
            "LIMIT 50000;"
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql,
            tables=("analytics_mart.mart_measurements", "analytics_mart.mart_drug_exposures"),
            row_count=2,
            elapsed_ms=38.2,
        )
        stat = StatisticalComputeResult(
            compute_id=f"stat-{trace_id}",
            query_hash=rcpt.query_hash,
            test_family=StatTestFamily.WELCH_T_TEST,
            parametric_assumption_rationale=(
                "Welch two-sample t-test applied across large homogeneous HbA1c (%) arms "
                "(n1=412, n2=368)."
            ),
            group_summaries=(
                GroupSummaryStats(
                    group_label="Metformin", n=412, mean=7.18, sd=0.82, median=7.1, iqr=0.9
                ),
                GroupSummaryStats(
                    group_label="Lisinopril", n=368, mean=7.46, sd=0.88, median=7.4, iqr=1.0
                ),
            ),
            test_statistic=-4.58,
            effect_size=EffectSizeEstimate(metric_name="cohens_d", value=-0.33),
            ci_95=ConfidenceInterval95(lower=-0.47, upper=-0.19, level=0.95),
            raw_p_value=0.0004,
            fdr_adjusted_p_value=0.0008,
            plotting_arrays=(
                PlottingSeriesData(
                    series_name="Mean HbA1c (%)",
                    x_values=("Metformin", "Lisinopril"),
                    y_values=(7.18, 7.46),
                ),
            ),
            guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
        )
        rows = (
            {"arm_label": "Metformin", "n": 412, "mean_hba1c_pct": 7.18, "sd": 0.82},
            {"arm_label": "Lisinopril", "n": 368, "mean_hba1c_pct": 7.46, "sd": 0.88},
        )
        tab = TabularResultSet(
            column_names=("arm_label", "n", "mean_hba1c_pct", "sd"),
            column_pg_types=("text", "integer", "double precision", "double precision"),
            rows=(("Metformin", 412, 7.18, 0.82), ("Lisinopril", 368, 7.46, 0.88)),
            row_count=2,
            enforced_row_limit=50000,
            truncated=False,
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=2,
            column_count=4,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="arm_label",
                    semantic_role=ColumnSemanticRole.NOMINAL_CATEGORICAL,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=10,
                ),
                ColumnProfile(
                    name="n",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=3,
                ),
                ColumnProfile(
                    name="mean_hba1c_pct",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=4,
                    unit_concept_id=8554,
                ),
                ColumnProfile(
                    name="sd",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=4,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            homogeneous_unit_concept_id=8554,
        )
        dq_ref = "warn_completeness_measurement_unit_populated"
        caveats = (
            "Observational analysis only; associations do not establish causal treatment effects.",
            f"[{dq_ref}] Measurement unit completeness warning: 11.5% of raw measurement "
            "rows lack a UCUM unit_concept_id; query strictly filtered to unit_concept_id=8554.",
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                "Box plot comparing HbA1c (%) between Metformin (n=412, mean 7.18%) "
                "and Lisinopril (n=368, mean 7.46%)."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.BOX,
                title="HbA1c (%) Comparison: Metformin vs. Lisinopril",
                x_field="arm_label",
                y_field="mean_hba1c_pct",
                x_label="Treatment Arm",
                y_label="HbA1c (%)",
                source_query_hash=rcpt.query_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "box",
                        "name": "Metformin (n=412)",
                        "y": [6.3, 6.7, 7.1, 7.6, 8.2],
                        "marker": {"color": "#0072B2"},
                    },
                    {
                        "type": "box",
                        "name": "Lisinopril (n=368)",
                        "y": [6.5, 6.9, 7.4, 7.9, 8.6],
                        "marker": {"color": "#E69F00"},
                    },
                ],
                "layout": {
                    "title": {"text": "HbA1c (%) Comparison: Metformin vs. Lisinopril"},
                    "xaxis": {"title": {"text": "Treatment Arm"}},
                    "yaxis": {"title": {"text": "HbA1c (%)"}},
                },
            },
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Medication Outcomes Comparison (Metformin vs. Lisinopril)\n"
                    "- **Finding**: `Metformin` patients (n=**412**, mean HbA1c **7.18%**, "
                    "SD **0.82%**) had lower HbA1c than `Lisinopril` patients (n=**368**, "
                    "mean **7.46%**, SD **0.88%**).\n"
                    "- **Statistical Test**: Welch's t-test (Cohen's d=**-0.33**, 95% CI "
                    "[**-0.47**, **-0.19**], BH-FDR p=**0.0008**)."
                ),
                evidence_citations=(
                    stat.compute_id,
                    rcpt.receipt_id,
                    c_met.concept_set_id,
                    c_lis.concept_set_id,
                ),
                caveat_banners=caveats,
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(stat,),
                dataframe_profile=profile,
                preview_rows=rows,
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=58.4,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c_met, c_lis, c_hb),
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=(dq_ref,),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.COMPARE_ARMS,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            confidence=0.97,
            routing_rationale=(
                "Two-arm inferential comparison of Metformin vs Lisinopril HbA1c outcomes."
            ),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            target_tables=(
                "analytics_mart.mart_measurements",
                "analytics_mart.mart_drug_exposures",
            ),
            active_unit_concept_id=8554,
            enforced_row_limit=50000,
            concept_set_ids=(c_met.concept_set_id, c_lis.concept_set_id, c_hb.concept_set_id),
        )
        self._store.lock_concept_sets(request.session_id, (c_met, c_lis, c_hb))
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=(c_met, c_lis, c_hb),
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=(c_met, c_lis, c_hb),
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(stat,),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.1, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=31.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5b_statistical_compute",
                    latency_ms=20.4,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=4.9,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(dq_ref,),
            total_latency_ms=58.4,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(_attempt_diag_for_receipt(rcpt),),
            response_envelope=envelope,
        )

    def _build_t5_metformin_vs_insulin(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c_t2d = _c4_t2d()
        c_met = _c4_metformin()
        c_ins = _c4_insulin()
        c_hb = _c4_hba1c()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(
                c_t2d.concept_set_id,
                c_met.concept_set_id,
                c_ins.concept_set_id,
                c_hb.concept_set_id,
            ),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c_t2d.concept_set_id,
                    label="Type 2 diabetes",
                ),
            ),
            comparison_arms=(
                ComparisonArmSpec(
                    arm_id="arm-1", label="Metformin", concept_set_ids=(c_met.concept_set_id,)
                ),
                ComparisonArmSpec(
                    arm_id="arm-2", label="Insulin", concept_set_ids=(c_ins.concept_set_id,)
                ),
            ),
            active_unit_concept_id=8554,
            turn_diff_summary=(
                "Comparative arms=[Metformin vs Insulin] in Type 2 diabetes; "
                "outcome=HbA1c (unit_concept_id=8554)"
            ),
        )
        sql = (
            "SELECT arm_label, person_id, value_as_number\n"
            "FROM analytics_mart.mart_measurements\n"
            "WHERE measurement_concept_id = 3004410 AND unit_concept_id = 8554\n"
            "LIMIT 50000;"
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql,
            tables=("analytics_mart.mart_measurements", "analytics_mart.mart_drug_exposures"),
            row_count=2,
            elapsed_ms=34.5,
        )
        stat = StatisticalComputeResult(
            compute_id=f"stat-{trace_id}",
            query_hash=rcpt.query_hash,
            test_family=StatTestFamily.WELCH_T_TEST,
            parametric_assumption_rationale=(
                "Welch two-sample t-test applied across sufficiently powered Type 2 diabetes "
                "HbA1c (%) arms (n1=318, n2=184; no SMALL_CELL_BLOCKED)."
            ),
            group_summaries=(
                GroupSummaryStats(
                    group_label="Metformin", n=318, mean=7.14, sd=0.79, median=7.1, iqr=0.8
                ),
                GroupSummaryStats(
                    group_label="Insulin", n=184, mean=7.89, sd=0.94, median=7.8, iqr=1.1
                ),
            ),
            test_statistic=-9.12,
            effect_size=EffectSizeEstimate(metric_name="cohens_d", value=-0.88),
            ci_95=ConfidenceInterval95(lower=-1.07, upper=-0.69, level=0.95),
            raw_p_value=0.0001,
            fdr_adjusted_p_value=0.0001,
            plotting_arrays=(
                PlottingSeriesData(
                    series_name="Mean HbA1c (%)",
                    x_values=("Metformin", "Insulin"),
                    y_values=(7.14, 7.89),
                ),
            ),
            guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
        )
        rows = (
            {"arm_label": "Metformin", "n": 318, "mean_hba1c_pct": 7.14, "sd": 0.79},
            {"arm_label": "Insulin", "n": 184, "mean_hba1c_pct": 7.89, "sd": 0.94},
        )
        tab = TabularResultSet(
            column_names=("arm_label", "n", "mean_hba1c_pct", "sd"),
            column_pg_types=("text", "integer", "double precision", "double precision"),
            rows=(("Metformin", 318, 7.14, 0.79), ("Insulin", 184, 7.89, 0.94)),
            row_count=2,
            enforced_row_limit=50000,
            truncated=False,
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=2,
            column_count=4,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="arm_label",
                    semantic_role=ColumnSemanticRole.NOMINAL_CATEGORICAL,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=9,
                ),
                ColumnProfile(
                    name="n",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=3,
                ),
                ColumnProfile(
                    name="mean_hba1c_pct",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=4,
                    unit_concept_id=8554,
                ),
                ColumnProfile(
                    name="sd",
                    semantic_role=ColumnSemanticRole.CONTINUOUS_NUMERIC,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=4,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
            homogeneous_unit_concept_id=8554,
        )
        dq_ref = "warn_completeness_measurement_unit_populated"
        caveats = (
            "Observational analysis only; associations do not establish causal treatment effects.",
            f"[{dq_ref}] Measurement unit completeness warning: query filtered strictly to "
            "unit_concept_id=8554 (%).",
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                "Box plot comparing HbA1c (%) in Type 2 diabetes patients taking Metformin "
                "(n=318, mean 7.14%) vs. Insulin (n=184, mean 7.89%)."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.BOX,
                title="HbA1c (%) in Type 2 Diabetes: Metformin vs. Insulin",
                x_field="arm_label",
                y_field="mean_hba1c_pct",
                x_label="Treatment Arm",
                y_label="HbA1c (%)",
                source_query_hash=rcpt.query_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "box",
                        "name": "Metformin (n=318)",
                        "y": [6.3, 6.7, 7.1, 7.6, 8.1],
                        "marker": {"color": "#0072B2"},
                    },
                    {
                        "type": "box",
                        "name": "Insulin (n=184)",
                        "y": [6.9, 7.3, 7.8, 8.4, 9.2],
                        "marker": {"color": "#E69F00"},
                    },
                ],
                "layout": {
                    "title": {"text": "HbA1c (%) in Type 2 Diabetes: Metformin vs. Insulin"},
                    "xaxis": {"title": {"text": "Treatment Arm"}},
                    "yaxis": {"title": {"text": "HbA1c (%)"}},
                },
            },
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Comparative Cohort Analysis: Metformin vs. Insulin HbA1c\n"
                    "- **Group Comparison**: **Metformin** (`n = 318`, mean **7.14%**) had lower "
                    "mean HbA1c than **Insulin** (`n = 184`, mean **7.89%**) among Type 2 "
                    "diabetes patients (Welch `p = 0.0001`).\n"
                    "- **Small-Cell Check**: Both treatment arms exceed `n >= 30`; small-cell "
                    "hold cleared."
                ),
                evidence_citations=(
                    stat.compute_id,
                    rcpt.receipt_id,
                    c_t2d.concept_set_id,
                    c_met.concept_set_id,
                    c_ins.concept_set_id,
                    c_hb.concept_set_id,
                ),
                caveat_banners=caveats,
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(stat,),
                dataframe_profile=profile,
                preview_rows=rows,
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=52.0,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c_t2d, c_met, c_ins, c_hb),
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=(dq_ref,),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.COMPARE_ARMS,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            confidence=0.98,
            routing_rationale=(
                "Tier 2 comparative group analysis: Type 2 diabetes Metformin vs. Insulin HbA1c."
            ),
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            target_tables=(
                "analytics_mart.mart_measurements",
                "analytics_mart.mart_drug_exposures",
            ),
            active_unit_concept_id=8554,
            enforced_row_limit=50000,
            concept_set_ids=(
                c_t2d.concept_set_id,
                c_met.concept_set_id,
                c_ins.concept_set_id,
                c_hb.concept_set_id,
            ),
        )
        csets = (c_t2d, c_met, c_ins, c_hb)
        self._store.lock_concept_sets(request.session_id, csets)
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=csets,
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=csets,
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(stat,),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.0, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=30.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5b_statistical_compute",
                    latency_ms=15.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=5.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(dq_ref,),
            total_latency_ms=52.0,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(_attempt_diag_for_receipt(rcpt),),
            response_envelope=envelope,
        )

    def _build_t5_sankey(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c_t2d = _c4_t2d()
        c_met = _c4_metformin()
        ver, parent = self._next_version_pair(prior)
        state = SessionCohortState(
            session_id=request.session_id,
            state_version=ver,
            parent_version=parent,
            base_population=_default_base_pop(),
            active_concept_set_ids=(c_t2d.concept_set_id, c_met.concept_set_id),
            inclusion_criteria=(
                CohortFilterCriterion(
                    criterion_id="inc-t2d",
                    concept_set_id=c_t2d.concept_set_id,
                    label="Type 2 diabetes",
                ),
            ),
            turn_diff_summary="Treatment pathway extraction for Type 2 diabetes (Sankey)",
        )
        sql = (
            "SELECT pathway_step_1, pathway_step_2, patient_count\n"
            "FROM analytics_mart.mart_clinical_eras\n"
            "LIMIT 50000;"
        )
        rcpt = _success_receipt(
            receipt_id=f"rcpt-{trace_id}",
            sql_text=sql,
            tables=("analytics_mart.mart_clinical_eras",),
            row_count=3,
            elapsed_ms=29.0,
        )
        stat = StatisticalComputeResult(
            compute_id=f"stat-{trace_id}",
            query_hash=rcpt.query_hash,
            test_family=StatTestFamily.SANKEY_PATHWAY,
            parametric_assumption_rationale=(
                "Deterministic longitudinal treatment transition counts across >= 30 "
                "patients per arm."
            ),
            group_summaries=(
                GroupSummaryStats(group_label="Metformin Monotherapy", n=640),
                GroupSummaryStats(group_label="Metformin -> Dual Therapy", n=312),
                GroupSummaryStats(group_label="Metformin -> Insulin", n=98),
            ),
            test_statistic=14.6,
            effect_size=EffectSizeEstimate(metric_name="cramers_v", value=0.24),
            ci_95=ConfidenceInterval95(lower=0.16, upper=0.32, level=0.95),
            raw_p_value=0.0007,
            fdr_adjusted_p_value=0.0014,
            guardrails=(StatGuardrail.OBSERVATIONAL_NON_CAUSAL,),
        )
        rows = (
            {
                "source_step": "Type 2 Diabetes Dx",
                "target_step": "Metformin",
                "patient_count": 1050,
            },
            {"source_step": "Metformin", "target_step": "Metformin + SGLT2i", "patient_count": 312},
            {"source_step": "Metformin", "target_step": "Insulin Add-on", "patient_count": 98},
        )
        tab = TabularResultSet(
            column_names=("source_step", "target_step", "patient_count"),
            column_pg_types=("text", "text", "integer"),
            rows=tuple((r["source_step"], r["target_step"], r["patient_count"]) for r in rows),
            row_count=3,
            enforced_row_limit=50000,
            truncated=False,
        )
        profile = DataFrameProfile(
            profile_id=f"prof-{trace_id}",
            query_hash=rcpt.query_hash,
            row_count=3,
            column_count=3,
            truncated=False,
            columns=(
                ColumnProfile(
                    name="source_step",
                    semantic_role=ColumnSemanticRole.PATHWAY_FLOW,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=2,
                    max_label_length=18,
                ),
                ColumnProfile(
                    name="target_step",
                    semantic_role=ColumnSemanticRole.PATHWAY_FLOW,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=3,
                    max_label_length=18,
                ),
                ColumnProfile(
                    name="patient_count",
                    semantic_role=ColumnSemanticRole.COUNT_OR_RATE,
                    null_count=0,
                    null_rate=0.0,
                    distinct_count=3,
                    max_label_length=4,
                ),
            ),
            time_series_gap_flag=False,
            unit_homogeneity_checked=True,
            unit_homogeneous=True,
        )
        visual = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text=(
                "Treatment pathway Sankey flow from Type 2 diabetes diagnosis through "
                "Metformin and second-line intensification."
            ),
            chart_spec=ChartSpec(
                chart_type=ChartType.SANKEY,
                title="Type 2 Diabetes Treatment Pathway Transitions",
                x_field="source_step",
                y_field="patient_count",
                series_field="target_step",
                x_label="Line 1",
                y_label="Patients",
                source_query_hash=rcpt.query_hash,
            ),
            rendered_spec={
                "data": [
                    {
                        "type": "sankey",
                        "node": {
                            "label": [
                                "Type 2 Diabetes Dx",
                                "Metformin",
                                "Metformin + SGLT2i",
                                "Insulin Add-on",
                            ],
                            "color": ["#0f766e", "#0284c7", "#2563eb", "#7c3aed"],
                        },
                        "link": {
                            "source": [0, 1, 1],
                            "target": [1, 2, 3],
                            "value": [1050, 312, 98],
                        },
                    }
                ],
                "layout": {"title": {"text": "Type 2 Diabetes Treatment Pathway Transitions"}},
            },
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Treatment Pathway Flow (Sankey)\n"
                    "- **Line 1**: **1,050** patients initiated **Metformin**.\n"
                    "- **Intensification**: **312** transitioned to dual therapy and "
                    "**98** added **Insulin** (BH-FDR `p = 0.0014`)."
                ),
                evidence_citations=(
                    stat.compute_id,
                    rcpt.receipt_id,
                    c_t2d.concept_set_id,
                    c_met.concept_set_id,
                ),
                caveat_banners=(
                    "Observational analysis only; associations do not establish "
                    "causal treatment effects.",
                ),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(
                statistical_results=(stat,),
                dataframe_profile=profile,
                preview_rows=rows,
            ),
            visual=visual,
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=51.4,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c_t2d, c_met),
                cohort_state=state,
                sql_receipts=(rcpt,),
                dq_caveat_refs=(),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            confidence=0.96,
            routing_rationale="Longitudinal treatment pathway transition extraction.",
        )
        plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.TREATMENT_PATHWAY_EXTRACT,
            analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
            target_tables=("analytics_mart.mart_clinical_eras",),
            enforced_row_limit=50000,
            concept_set_ids=(c_t2d.concept_set_id, c_met.concept_set_id),
        )
        self._store.lock_concept_sets(request.session_id, (c_t2d, c_met))
        self._store.save_turn_snapshot(
            request.session_id,
            PriorTurnSnapshot(
                state_version=ver,
                cohort_state=state,
                concept_sets=(c_t2d, c_met),
                sql_receipts=(rcpt,),
                query_plan=plan,
                routing=routing,
            ),
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.SUCCESS_WITH_CAVEATS,
            routing=routing,
            query_plan=plan,
            cohort_state=state,
            concept_sets=(c_t2d, c_met),
            sql_receipts=(rcpt,),
            tabular_result=tab,
            statistical_results=(stat,),
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=2.0, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage5_safety_gate",
                    latency_ms=29.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage5b_statistical_compute",
                    latency_ms=15.4,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=5.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            dq_caveat_refs=(),
            total_latency_ms=51.4,
            prompt_tokens=0,
            completion_tokens=0,
            attempt_diagnostics=(_attempt_diag_for_receipt(rcpt),),
            response_envelope=envelope,
        )

    def _build_t6_abstain(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c4 = ConceptSetContract(
            concept_set_id="cset-abstain-oos",
            entity_span=request.user_query[:80],
            confidence_band=ConfidenceBand.ABSTAIN,
            concepts=(),
            resolved_descendant_count=0,
            matched_distinct_person_count=0,
            unit_homogeneity_flag=True,
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Out-of-Scope Abstention (0 SQL Executed)\n"
                    "- **Decision**: The request falls outside governed OMOP clinical "
                    "vocabulary and analytics marts.\n"
                    "- **Safety**: Zero SQL queries were generated or executed."
                ),
                evidence_citations=(c4.concept_set_id,),
                caveat_banners=(
                    "Request abstained at Phase 3 clinical scope gate (ABSTAIN_OUT_OF_SCOPE).",
                ),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(
                render_mode=VisualRenderMode.EMPTY_STATE,
                alt_text="Abstained out-of-scope query; no clinical chart rendered.",
            ),
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=6.4,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c4,),
                cohort_state=prior,
                sql_receipts=(),
                dq_caveat_refs=(),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.99,
            routing_rationale="Phase 3 ABSTAIN short-circuit (zero SQL).",
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            routing=routing,
            query_plan=None,
            cohort_state=prior,
            concept_sets=(c4,),
            sql_receipts=(),
            tabular_result=None,
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=1.8, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=3.1,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=1.5,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            total_latency_ms=6.4,
            prompt_tokens=0,
            completion_tokens=0,
            short_circuit_reason="Phase 3 returned ABSTAIN for out-of-scope request.",
            response_envelope=envelope,
        )

    def _build_t6_zero_cohort(
        self,
        request: OrchestratorTurnRequest,
        trace_id: str,
        prior: SessionCohortState | None,
    ) -> OrchestratorTurnResult:
        c4 = ConceptSetContract(
            concept_set_id="cset-zero-ebola",
            entity_span="Ebola virus disease",
            confidence_band=ConfidenceBand.ZERO_COHORT,
            concepts=(
                GroundedConceptItem(
                    concept_id=4145020,
                    vocabulary_id="SNOMED",
                    domain_id=OMOPDomain.CONDITION,
                    standard_concept="S",
                    concept_name="Ebola virus disease",
                    include_descendants=True,
                    include_mapped=False,
                    is_excluded=False,
                ),
            ),
            resolved_descendant_count=1,
            matched_distinct_person_count=0,
            unit_homogeneity_flag=True,
        )
        envelope = TriModalResponseEnvelope(
            response_id=f"resp-{trace_id}",
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.ZERO_COHORT,
            narrative=NarrativeBlock(
                summary_markdown=(
                    "### Zero-Cohort Refusal (0 Patients in Dataset)\n"
                    "- **Concept Grounding**: Mapped `Ebola virus disease` "
                    "(`concept_id = 4145020`) with `matched_distinct_person_count = 0`.\n"
                    "- **Short-Circuit**: Halted before SQL compilation (`ZERO_COHORT`); "
                    "prior cohort state preserved."
                ),
                evidence_citations=(c4.concept_set_id,),
                caveat_banners=(
                    "Zero patients matched this clinical concept in the Synthea MA 10K dataset.",
                ),
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(
                render_mode=VisualRenderMode.EMPTY_STATE,
                alt_text="Zero-cohort empty state for Ebola virus disease (0 matching patients).",
            ),
            telemetry=GlassBoxTelemetryBlock(
                trace_id=trace_id,
                total_latency_ms=7.1,
                prompt_tokens=0,
                completion_tokens=0,
                concept_sets=(c4,),
                cohort_state=prior,
                sql_receipts=(),
                dq_caveat_refs=(),
            ),
        )
        routing = IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=0.99,
            routing_rationale="Phase 3 ZERO_COHORT short-circuit (zero SQL).",
        )
        return OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=ResponseStatus.ZERO_COHORT,
            routing=routing,
            query_plan=None,
            cohort_state=prior,
            concept_sets=(c4,),
            sql_receipts=(),
            tabular_result=None,
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="stage1_router", latency_ms=1.7, prompt_tokens=0, completion_tokens=0
                ),
                StageTelemetryEntry(
                    stage_name="stage2_concept_and_state",
                    latency_ms=3.8,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
                StageTelemetryEntry(
                    stage_name="stage6_handoff",
                    latency_ms=1.6,
                    prompt_tokens=0,
                    completion_tokens=0,
                ),
            ),
            total_latency_ms=7.1,
            prompt_tokens=0,
            completion_tokens=0,
            short_circuit_reason="Phase 3 returned ZERO_COHORT for 'Ebola virus disease'.",
            response_envelope=envelope,
        )


__all__ = ["DEMO_PRESETS", "DemoOrchestratorAdapter"]
