"""Live PostgreSQL 18 + pinned SapBERT workflows for PR #2 Track A (`-m postgres`)."""

from __future__ import annotations

import pytest

from engine.contracts import (
    CacheMode,
    OMOPDomain,
    ResponseStatus,
    TemporalGranularity,
    VisualRenderMode,
)
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    PlanMode,
    load_calibrated_explain_config,
)
from engine.presentation import LINE_LIST_GOVERNANCE_BANNER
from engine.terminology import (
    SAPBERT_MODEL_ID,
    SAPBERT_MODEL_REVISION,
    ConceptResolver,
    PhraseCache,
    PostgresTerminologyRepository,
    SapBERTEmbedder,
    TerminologyConfig,
    load_environment_manifest,
)

pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def live_pr2_resolver() -> ConceptResolver:
    cfg = TerminologyConfig(cache_path=None)
    embedder = SapBERTEmbedder(
        model_id=SAPBERT_MODEL_ID,
        model_revision=SAPBERT_MODEL_REVISION,
        local_files_only=True,
    )
    resolver = ConceptResolver(
        manifest=load_environment_manifest(),
        repository=PostgresTerminologyRepository(cfg),
        embedder=embedder,
        cache=PhraseCache(None),
        config=cfg,
        local_files_only=True,
    )
    yield resolver
    resolver.close()


def test_live_pr2_existential_topic_pivot_transformations_and_line_list(
    live_pr2_resolver: ConceptResolver,
) -> None:
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_pr2_resolver,
        local_files_only=True,
    ) as orch:
        # 1. Existential T2DM phrasing -> clean span, 1-row KPI, no delta=0 boilerplate
        t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="How many Type 2 diabetes patients are there?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t1.concept_sets[0].entity_span == "Type 2 diabetes"
        assert t1.tabular_result is not None
        t1_count = int(t1.tabular_result.rows[0][0])
        assert t1_count == 1984
        assert t1.response_envelope is not None
        assert t1.response_envelope.narrative.numerical_auditor_passed is True
        assert "delta=0" not in t1.response_envelope.narrative.summary_markdown

        # 2. Chart request on 1-row KPI -> non-advancing, KPI_CARD preserved (no 1-bar chart)
        t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Make a chart of this",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t2.routing.operation == ConversationalOperation.CHART_REQUEST
        assert t2.cohort_state is not None
        assert t2.cohort_state.state_version == 1
        assert t2.response_envelope is not None
        assert t2.response_envelope.visual.render_mode == VisualRenderMode.KPI_CARD
        assert t2.response_envelope.narrative.numerical_auditor_passed is True

        # 3. Volume over time -> TEMPORAL_TREND LINE chart on locked T2DM cohort
        t3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Show volume over time",
                turn_index=2,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t3.query_plan is not None
        assert t3.query_plan.plan_mode == PlanMode.TEMPORAL_TREND
        assert t3.response_envelope is not None
        assert t3.response_envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART

        # 4. Break down by age band -> clears granularity, DEMOGRAPHIC_BREAKDOWN sum == 819
        t4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Break down by age band",
                turn_index=3,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t4.query_plan is not None
        assert t4.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN
        assert t4.cohort_state is not None
        assert t4.cohort_state.active_granularity == TemporalGranularity.NONE
        assert t4.tabular_result is not None
        assert sum(int(r[-1]) for r in t4.tabular_result.rows) == t1_count

        # 5. Break down by clinic -> 1 primary clinic per patient, sum == 819
        t5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Break down by clinic",
                turn_index=4,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t5.query_plan is not None
        assert t5.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN
        assert t5.routing.breakdown_dimensions == ("care_site",)
        assert t5.tabular_result is not None
        assert sum(int(r[-1]) for r in t5.tabular_result.rows) == t1_count
        assert t5.response_envelope is not None
        assert t5.response_envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART

        # 6. COHORT_LINE_LIST -> 819 unique person_ids, TABLE_ONLY, governance banner
        t6 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Give me a spreadsheet for chart review",
                turn_index=5,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t6.query_plan is not None
        assert t6.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        assert t6.tabular_result is not None
        assert t6.tabular_result.row_count == t1_count
        assert t6.tabular_result.truncated is False
        pids = [r[0] for r in t6.tabular_result.rows]
        assert len(set(pids)) == t1_count
        assert t6.response_envelope is not None
        assert t6.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert LINE_LIST_GOVERNANCE_BANNER in t6.response_envelope.narrative.caveat_banners
        assert t6.response_envelope.narrative.numerical_auditor_passed is True

        # 7. Export prompt -> non-advancing, carries 819 rows + requested_export_format='xlsx'
        t7 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="Export this table to Excel",
                turn_index=6,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t7.routing.operation == ConversationalOperation.EXPORT_REQUEST
        assert t7.requested_export_format == "xlsx"
        assert t7.tabular_result is not None
        assert t7.tabular_result.row_count == t1_count
        assert t7.response_envelope is not None
        assert t7.response_envelope.narrative.numerical_auditor_passed is True

        # 8. Standalone topic-pivot reset with existential phrasing -> NEW_ANALYSIS
        t8 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-chain",
                user_query="How many cancer patients are there?",
                turn_index=7,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t8.routing.operation == ConversationalOperation.NEW_ANALYSIS
        assert t8.cohort_state is not None
        assert len(t8.cohort_state.inclusion_criteria) == 1
        assert t8.concept_sets[0].entity_span == "cancer"


def test_live_pr2_compare_arms_line_list_procedure_depth3_and_truncation(
    live_pr2_resolver: ConceptResolver,
) -> None:
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_pr2_resolver,
        local_files_only=True,
    ) as orch:
        # 1. COMPARE_ARMS -> COHORT_LINE_LIST (strictly scoped to metformin vs lisinopril arms)
        t_cmp = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-cmp-ll",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_cmp.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_cmp.tabular_result is not None
        cmp_pid_idx = t_cmp.tabular_result.column_names.index("person_id")
        cmp_persons = {r[cmp_pid_idx] for r in t_cmp.tabular_result.rows}

        t_ll = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-cmp-ll",
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_ll.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_ll.query_plan is not None
        assert t_ll.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        assert t_ll.tabular_result is not None
        assert "arm_label" in t_ll.tabular_result.column_names
        arm_idx = t_ll.tabular_result.column_names.index("arm_label")
        assert {r[arm_idx] for r in t_ll.tabular_result.rows} == {"metformin", "lisinopril"}
        ll_pid_idx = t_ll.tabular_result.column_names.index("person_id")
        ll_persons = {r[ll_pid_idx] for r in t_ll.tabular_result.rows}
        assert cmp_persons.issubset(ll_persons)
        assert t_ll.response_envelope is not None
        assert t_ll.response_envelope.narrative.numerical_auditor_passed is True

        # 2. Procedure COHORT_LINE_LIST (min_levels_of_separation <= 3) clears EXPLAIN gate
        t_p1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-proc-ll",
                user_query="How many patients underwent colonoscopy?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_p1.tabular_result is not None
        proc_count = int(t_p1.tabular_result.rows[0][0])

        t_p2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-proc-ll",
                user_query="Export patient list for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_p2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_p2.tabular_result is not None
        assert t_p2.tabular_result.row_count == proc_count
        assert t_p2.response_envelope is not None
        assert t_p2.response_envelope.narrative.numerical_auditor_passed is True

        # 3. Large cohort (>5,000 patients, e.g. BMI) -> exact truncated=True at 5,000 rows
        t_b1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-bmi-ll",
                user_query="What is the average BMI for adult patients?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_b1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)

        t_b2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-bmi-ll",
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_b2.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert t_b2.tabular_result is not None
        assert t_b2.tabular_result.row_count == 5_000
        assert t_b2.tabular_result.truncated is True
        assert t_b2.response_envelope is not None
        assert t_b2.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert t_b2.response_envelope.narrative.numerical_auditor_passed is True
        assert any(
            "truncated" in b.lower() for b in t_b2.response_envelope.narrative.caveat_banners
        )
        assert t_b2.sql_receipts[-1].explain_plan is not None
        assert t_b2.sql_receipts[-1].explain_plan.top_total_cost <= 250_000.0


def test_live_pr2_audit_remediations_end_to_end(live_pr2_resolver: ConceptResolver) -> None:
    """Live PG18 regression suite covering all CRITICAL/HIGH/MEDIUM audit findings."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=live_pr2_resolver,
        local_files_only=True,
    ) as orch:
        # 1. [CRITICAL-01] Date-bounded SBP: KPI -> clinic breakdown -> line list (4,459)
        s_sbp = "live-pr2-sbp-2018"
        t_sbp1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_sbp,
                user_query="How many patients have systolic blood pressure?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_sbp1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)

        t_sbp2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_sbp,
                user_query="Restrict to since 2018-01-01 before 2018-06-01",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_sbp2.tabular_result is not None
        p_cnt_idx = t_sbp2.tabular_result.column_names.index("patient_count")
        sbp_2018_count = int(t_sbp2.tabular_result.rows[0][p_cnt_idx])
        assert sbp_2018_count == 4_459

        t_sbp3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_sbp,
                user_query="Break down by clinic",
                turn_index=2,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_sbp3.tabular_result is not None
        assert sum(int(r[-1]) for r in t_sbp3.tabular_result.rows) == sbp_2018_count
        assert t_sbp3.sql_receipts[-1].explain_plan is not None
        assert t_sbp3.sql_receipts[-1].explain_plan.top_total_cost < 320_000.0

        t_sbp4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_sbp,
                user_query="Give me a spreadsheet for chart review",
                turn_index=3,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_sbp4.tabular_result is not None
        assert t_sbp4.tabular_result.row_count == sbp_2018_count
        assert t_sbp4.sql_receipts[-1].explain_plan is not None
        assert t_sbp4.sql_receipts[-1].explain_plan.top_total_cost <= 250_000.0

        # 2. [HIGH-01] Broaden chip query
        t_broad = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-broaden",
                user_query=(
                    "Compare HbA1c between Type 2 diabetes patients taking metformin vs insulin"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_broad.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_broad.cohort_state is not None
        assert len(t_broad.cohort_state.comparison_arms) == 2

        # 3. [HIGH-02 & HIGH-05] Asthma KPI -> COHORT_LINE_LIST -> Age Band -> UNDO v2 -> export csv
        s_asthma = "live-pr2-asthma-undo"
        t_a1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_asthma,
                user_query="How many asthma patients are there?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_a1.tabular_result is not None
        asthma_count = int(t_a1.tabular_result.rows[0][0])
        assert asthma_count == 263

        t_a2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_asthma,
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert (
            t_a2.query_plan is not None and t_a2.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        )
        assert t_a2.tabular_result is not None and t_a2.tabular_result.row_count == asthma_count

        t_a3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_asthma,
                user_query="Break down by age band",
                turn_index=2,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_a3.query_plan is not None
        assert t_a3.query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN

        t_a4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_asthma,
                user_query="Undo to version 2",
                turn_index=3,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_a4.routing.operation == ConversationalOperation.UNDO_STEP
        assert t_a4.query_plan is not None
        assert t_a4.query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
        assert t_a4.response_envelope is not None
        assert t_a4.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert t_a4.tabular_result is not None
        assert t_a4.tabular_result.row_count == asthma_count

        t_a5 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_asthma,
                user_query="export csv",
                turn_index=4,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_a5.routing.operation == ConversationalOperation.EXPORT_REQUEST
        assert t_a5.requested_export_format == "csv"
        assert t_a5.cohort_state is not None and t_a5.cohort_state.state_version == 4

        # 4. [HIGH-03] Diabetes -> Show line list of asthma resets to asthma (263) + clean cancer
        s_piv = "live-pr2-ll-pivot"
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_piv,
                user_query="How many diabetes patients are there?",
                turn_index=0,
                cache_mode=CacheMode.WARM,
            )
        )
        t_piv2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_piv,
                user_query="Show line list of asthma patients",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_piv2.tabular_result is not None
        assert t_piv2.tabular_result.row_count == 263

        t_piv3 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-pr2-cancer-ll",
                user_query="Give me a patient-level line list of cancer patients",
                turn_index=0,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_piv3.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_piv3.concept_sets[0].entity_span == "cancer"
        assert t_piv3.concept_sets[0].concepts[0].domain_id == OMOPDomain.CONDITION
        assert t_piv3.tabular_result is not None
        assert t_piv3.tabular_result.row_count == 1_561
        assert t_piv3.response_envelope is not None
        assert t_piv3.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert t_piv3.response_envelope.narrative.numerical_auditor_passed is True

        # Follow-up topic-pivot Export patient-level line list of asthma patients -> Condition (263)
        s_piv_ast = "live-pr2-dm-to-asthma-ll"
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_piv_ast,
                user_query="How many diabetes patients are there?",
                turn_index=0,
                cache_mode=CacheMode.WARM,
            )
        )
        t_piv4 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_piv_ast,
                user_query="Export patient-level line list of asthma patients",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_piv4.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        assert t_piv4.concept_sets[0].entity_span == "asthma"
        assert t_piv4.concept_sets[0].concepts[0].domain_id == OMOPDomain.CONDITION
        assert t_piv4.tabular_result is not None
        assert t_piv4.tabular_result.row_count == 263
        assert t_piv4.response_envelope is not None
        assert t_piv4.response_envelope.visual.render_mode == VisualRenderMode.TABLE_ONLY
        assert t_piv4.response_envelope.narrative.numerical_auditor_passed is True

        # 5. [HIGH-04] Heart failure + HbA1c -> line list preserves all 332 heart failure members
        s_hf = "live-pr2-hf-hba1c"
        t_hf1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_hf,
                user_query="What is the average HbA1c for patients with heart failure?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        assert t_hf1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        t_hf2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_hf,
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_hf2.tabular_result is not None
        assert t_hf2.tabular_result.row_count == 332

        # 6. [MEDIUM-02] Unfiltered Break down by clinic -> LINE_LIST executes zero SQL (AMBIGUOUS)
        s_unfilt = "live-pr2-unfiltered-ll"
        t_uf1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_unfilt,
                user_query="Break down by clinic",
                turn_index=0,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_uf1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
        t_uf2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id=s_unfilt,
                user_query="Give me a spreadsheet for chart review",
                turn_index=1,
                cache_mode=CacheMode.WARM,
            )
        )
        assert t_uf2.status == ResponseStatus.AMBIGUOUS_CLARIFICATION
        assert t_uf2.sql_receipts == ()
        assert t_uf2.response_envelope is not None
        assert t_uf2.response_envelope.visual.render_mode == VisualRenderMode.EMPTY_STATE
