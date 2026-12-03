"""Live PostgreSQL 18 + pinned SapBERT end-to-end M5B C9 integration tests (`-m postgres`)."""

from __future__ import annotations

import json

import pytest

from engine.contracts import (
    CacheMode,
    ChartType,
    PostgresReadOnlyRole,
    ResponseStatus,
    TriModalResponseEnvelope,
    VisualRenderMode,
)
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    StatisticalComputeArm,
    load_calibrated_explain_config,
)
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
def live_m3_resolver() -> ConceptResolver:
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


def _assert_valid_c9(res) -> TriModalResponseEnvelope:
    env = res.response_envelope
    assert env is not None
    assert env.status == res.status
    assert env.telemetry.dq_caveat_refs == res.dq_caveat_refs
    assert env.telemetry.total_latency_ms == res.total_latency_ms
    assert env.telemetry.prompt_tokens == res.prompt_tokens
    assert env.telemetry.completion_tokens == res.completion_tokens
    assert env.narrative.numerical_auditor_passed is True
    assert "**Direct Answer:**" in env.narrative.summary_markdown
    assert "**Suggested Follow-Ups:**" in env.narrative.summary_markdown

    roundtripped = TriModalResponseEnvelope.model_validate_json(env.model_dump_json())
    assert roundtripped == env

    if res.sql_receipts:
        assert res.sql_receipts[-1].executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO

    if env.visual.render_mode == VisualRenderMode.PLOTLY_CHART:
        assert env.visual.chart_spec is not None
        assert env.visual.rendered_spec is not None
        json.dumps(env.visual.rendered_spec, allow_nan=False)
    return env


def test_live_m5b_plain_success_and_ordinal_age_band_bar(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Pure mart_patient_summary demographic breakdown emits plain SUCCESS + ordinal BAR."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        res = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-plain-ageband",
                user_query="Break down by age band",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    env = _assert_valid_c9(res)
    assert env.status == ResponseStatus.SUCCESS
    assert env.telemetry.dq_caveat_refs == ()
    assert env.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    assert env.visual.chart_spec is not None
    assert env.visual.chart_spec.chart_type == ChartType.BAR
    assert env.structured_evidence.dataframe_profile is not None
    assert env.structured_evidence.dataframe_profile.row_count == 6
    trace = env.visual.rendered_spec["data"][0]
    assert trace["x"] == ["0-17", "18-34", "35-49", "50-64", "65-74", "75+"]


def test_live_m5b_tier1_kpi_long_labels_temporal_line_and_explain_prior(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Tier 1 KPI_CARD, horizontal BAR w/ untruncated hover, temporal LINE, & EXPLAIN_PRIOR."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        # 1. Scalar KPI_CARD (SUCCESS_WITH_CAVEATS from Condition C2 caveats)
        r_kpi = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-t1-chain",
                user_query="How many patients have T2DM?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_kpi = _assert_valid_c9(r_kpi)
        assert env_kpi.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_kpi.visual.render_mode == VisualRenderMode.KPI_CARD
        assert env_kpi.telemetry.dq_caveat_refs
        assert env_kpi.structured_evidence.dataframe_profile is not None
        assert env_kpi.structured_evidence.dataframe_profile.row_count == 1

        # 2. Long race labels -> horizontal BAR with truncated ticks & full customdata
        r_race = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-t1-chain",
                user_query="Break down by race",
                turn_index=1,
                cache_mode=CacheMode.COLD,
            )
        )
        env_race = _assert_valid_c9(r_race)
        assert env_race.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_race.visual.chart_spec is not None
        assert env_race.visual.chart_spec.chart_type == ChartType.BAR
        race_trace = env_race.visual.rendered_spec["data"][0]
        assert race_trace["orientation"] == "h"
        assert all(len(lbl) <= 32 for lbl in race_trace["y"])
        assert any(len(str(cd[0])) > 32 for cd in race_trace["customdata"])

        # 3. EXPLAIN_PRIOR follow-up -> EMPTY_STATE, 0 new SQL
        r_ep = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-t1-chain",
                user_query="Explain the previous query",
                turn_index=2,
                cache_mode=CacheMode.COLD,
            )
        )
        env_ep = _assert_valid_c9(r_ep)
        assert r_ep.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
        assert env_ep.visual.render_mode == VisualRenderMode.EMPTY_STATE
        assert len(env_ep.telemetry.sql_receipts) >= 1

        # 4. Monthly temporal LINE
        r_line = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-t1-line",
                user_query="Show monthly emergency visits since 2021",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_line = _assert_valid_c9(r_line)
        assert env_line.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_line.visual.chart_spec is not None
        assert env_line.visual.chart_spec.chart_type == ChartType.LINE
        assert env_line.structured_evidence.dataframe_profile is not None
        assert env_line.structured_evidence.dataframe_profile.row_count >= 60


def test_live_m5b_short_circuits_and_execution_failed(
    live_m3_resolver: ConceptResolver,
) -> None:
    """All 4 non-success ResponseStatuses emit valid C9 envelopes with EMPTY_STATE & 0 SQL."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        for idx, (query, expected) in enumerate(
            [
                ("PE", ResponseStatus.AMBIGUOUS_CLARIFICATION),
                ("gestational diabetes", ResponseStatus.ZERO_COHORT),
                ("best pizza in Boston", ResponseStatus.ABSTAIN_OUT_OF_SCOPE),
                ("Explain the previous query", ResponseStatus.EXECUTION_FAILED),
            ]
        ):
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id=f"live-m5b-sc-{idx}",
                    user_query=query,
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )
            env = _assert_valid_c9(res)
            assert env.status == expected
            assert env.visual.render_mode == VisualRenderMode.EMPTY_STATE
            assert env.telemetry.sql_receipts == ()


def test_live_m5b_tier2_all_five_families_and_arm_a(
    live_m3_resolver: ConceptResolver,
) -> None:
    """All 5 Tier 2 statistical families + Ablation #5 Arm A produce valid C9 envelopes."""
    cfg_b = OrchestratorConfig(explain=load_calibrated_explain_config())
    cfg_a = OrchestratorConfig(
        explain=load_calibrated_explain_config(),
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        ),
    )

    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_b:
        # Family 1: Group Comparison -> BOX + Mean 95% CI
        r_f1 = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f1",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f1 = _assert_valid_c9(r_f1)
        assert env_f1.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f1.visual.chart_spec is not None
        assert env_f1.visual.chart_spec.chart_type == ChartType.BOX
        assert env_f1.visual.rendered_spec["data"][0]["type"] == "box"
        assert env_f1.visual.rendered_spec["data"][1]["name"] == "Mean (95% CI)"

        # Family 2a: 2x2 Categorical -> FOREST with x=1.0 shape
        r_f2a = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f2a",
                user_query=(
                    "Compare mortality odds ratio between patients taking metformin vs lisinopril"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f2a = _assert_valid_c9(r_f2a)
        assert env_f2a.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f2a.visual.chart_spec is not None
        assert env_f2a.visual.chart_spec.chart_type == ChartType.FOREST
        assert env_f2a.visual.rendered_spec["layout"]["shapes"][0]["x0"] == 1.0

        # Family 2b: R x C Categorical -> BAR + Wilson CI
        r_f2b = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f2b",
                user_query="Chi-square test of 30-day readmission by age band",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f2b = _assert_valid_c9(r_f2b)
        assert env_f2b.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f2b.visual.chart_spec is not None
        assert env_f2b.visual.chart_spec.chart_type == ChartType.BAR
        tr_f2b = env_f2b.visual.rendered_spec["data"][0]
        assert "error_x" in tr_f2b or "error_y" in tr_f2b

        # Family 3: Survival -> KAPLAN_MEIER
        r_f3 = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f3",
                user_query=(
                    "Compare Kaplan-Meier survival between patients taking metformin vs lisinopril"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f3 = _assert_valid_c9(r_f3)
        assert env_f3.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f3.visual.chart_spec is not None
        assert env_f3.visual.chart_spec.chart_type == ChartType.KAPLAN_MEIER
        assert env_f3.visual.rendered_spec["layout"]["shapes"][0]["y0"] == 0.5
        assert any(tr["line"]["shape"] == "hv" for tr in env_f3.visual.rendered_spec["data"])

        # Family 4: Time-Series Trend & Anomaly -> LINE
        r_f4 = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f4",
                user_query=(
                    "Run Mann-Kendall trend and MAD anomaly detection on monthly diabetes mellitus "
                    "prevalence since 2020"
                ),
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f4 = _assert_valid_c9(r_f4)
        assert env_f4.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f4.visual.chart_spec is not None
        assert env_f4.visual.chart_spec.chart_type == ChartType.LINE
        trace_names = {tr["name"] for tr in env_f4.visual.rendered_spec["data"]}
        assert {"Observed Series", "Rolling MAD Baseline", "Theil-Sen Trend"}.issubset(trace_names)

        # Family 5: Treatment Pathways -> SANKEY
        r_f5 = orch_b.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-f5",
                user_query="Show longitudinal treatment pathways for diabetes mellitus",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_f5 = _assert_valid_c9(r_f5)
        assert env_f5.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_f5.visual.chart_spec is not None
        assert env_f5.visual.chart_spec.chart_type == ChartType.SANKEY
        assert env_f5.visual.rendered_spec["data"][0]["type"] == "sankey"

    # Ablation #5 Arm A (Pure SQL Only) still produces valid audited C9
    with ClinicalPrismOrchestrator(
        config=cfg_a, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch_a:
        r_arm_a = orch_a.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-arm-a",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
    env_a = _assert_valid_c9(r_arm_a)
    assert env_a.structured_evidence.statistical_results == ()
    assert env_a.visual.render_mode in (
        VisualRenderMode.PLOTLY_CHART,
        VisualRenderMode.TABLE_ONLY,
    )


def test_live_m5b_remediation_bp_panel_constant_gender_collapse_and_small_cell_blocked(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Live PG18 proof for HIGH-01 (BP mean_value), HIGH-03 (collapse), & CRITICAL-01/MEDIUM-01."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        # 1. HIGH-01: Blood pressure panel routes mean_value (mmHg), not patient_count (819 vs 819)
        r_bp = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-bp",
                user_query="What is the average blood pressure for patients with diabetes?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_bp = _assert_valid_c9(r_bp)
        assert env_bp.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_bp.visual.chart_spec is not None
        assert env_bp.visual.chart_spec.chart_type == ChartType.BAR
        assert env_bp.visual.chart_spec.y_field == "mean_value"
        assert "114.94" in env_bp.narrative.summary_markdown
        assert "77.42" in env_bp.narrative.summary_markdown

        # 2. HIGH-03: Multi-turn constant gender_name='Female' collapses to age_band vertical BAR
        r_t0 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-constcat",
                user_query="How many patients have hypertension?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        _assert_valid_c9(r_t0)
        r_t1 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-constcat",
                user_query="Restrict to females over 50",
                turn_index=1,
                cache_mode=CacheMode.COLD,
            )
        )
        _assert_valid_c9(r_t1)
        r_t2 = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-constcat",
                user_query="Break down by age band and gender",
                turn_index=2,
                cache_mode=CacheMode.COLD,
            )
        )
        env_t2 = _assert_valid_c9(r_t2)
        assert env_t2.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_t2.visual.chart_spec is not None
        assert env_t2.visual.chart_spec.chart_type == ChartType.BAR
        assert env_t2.visual.chart_spec.x_field == "age_band"
        assert env_t2.visual.chart_spec.series_field is None

        # 3. CRITICAL-01 / MEDIUM-01: Live Tier 2 SMALL_CELL_BLOCKED suppresses p-values
        r_scb = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-scb",
                user_query="Compare HbA1c between patients under 36 taking metformin vs furosemide",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_scb = _assert_valid_c9(r_scb)
        assert env_scb.status == ResponseStatus.SUCCESS_WITH_CAVEATS
        assert env_scb.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_scb.visual.chart_spec is not None
        assert env_scb.visual.chart_spec.chart_type == ChartType.BOX
        assert "suppressed" in env_scb.narrative.summary_markdown.casefold()
        for ann in env_scb.visual.rendered_spec.get("layout", {}).get("annotations", []):
            assert "suppressed" in str(ann.get("text", "")).casefold()


def test_live_m5b_remediation_egfr_unit_homogeneity_precedence(
    live_m3_resolver: ConceptResolver,
) -> None:
    """Live PG18 proof for MEDIUM-NEW-01: SQL unit lock (8795) & demographic eGFR BAR."""
    cfg = OrchestratorConfig(explain=load_calibrated_explain_config())
    with ClinicalPrismOrchestrator(
        config=cfg, concept_resolver=live_m3_resolver, local_files_only=True
    ) as orch:
        # 1. Scalar eGFR measurement query -> honors unit lock (8795) -> KPI_CARD
        r_egfr_kpi = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-egfr-kpi",
                user_query="What is the average eGFR for patients with diabetes?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_kpi = _assert_valid_c9(r_egfr_kpi)
        prof_kpi = env_kpi.structured_evidence.dataframe_profile
        assert prof_kpi is not None
        assert prof_kpi.unit_homogeneous is True
        assert prof_kpi.homogeneous_unit_concept_id == 8795
        assert env_kpi.visual.render_mode == VisualRenderMode.KPI_CARD

        # 2. Demographic eGFR gender breakdown -> pure counts render BAR (not TABLE_ONLY)
        r_egfr_bar = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="live-m5b-remed-egfr-bar",
                user_query="What is the average eGFR by gender for patients with diabetes?",
                turn_index=0,
                cache_mode=CacheMode.COLD,
            )
        )
        env_bar = _assert_valid_c9(r_egfr_bar)
        assert env_bar.visual.render_mode == VisualRenderMode.PLOTLY_CHART
        assert env_bar.visual.chart_spec is not None
        assert env_bar.visual.chart_spec.chart_type == ChartType.BAR
