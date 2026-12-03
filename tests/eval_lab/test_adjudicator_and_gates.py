"""Tests for paired statistical adjudicator (McNemar, cluster bootstrap, Pareto, 8 gates)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from scipy.stats import binomtest

from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    BasePopulationSpec,
    CacheMode,
    ChartSpec,
    ChartType,
    CohortSanityStatus,
    DatabaseSchema,
    DateWindow,
    DemographicBounds,
    EvalSplit,
    GlassBoxTelemetryBlock,
    HardFailVetoFlags,
    NarrativeBlock,
    PostgresReadOnlyRole,
    ResponseStatus,
    RootCauseCode,
    SessionCohortState,
    SevenAxisScores,
    SQLSafetyExecutionReceipt,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from eval_lab import (
    ArmRunRecord,
    BenchmarkCase,
    BenchmarkTier,
    GradedCaseMetrics,
    adjudicate_ablation_pair,
    build_pareto_roi_table,
    compute_cluster_paired_bootstrap_ci,
    compute_mcnemar_exact,
    evaluate_holdout_promotion_gates,
)
from eval_lab.adjudicator import compute_plotly_first_pass_render_rate

MANIFEST_ID = "env-manifest-m2-fe1d49f51391"
HASH_A = "a" * 64


def _make_bundle_and_metric(
    case_id: str,
    *,
    tier: BenchmarkTier = BenchmarkTier.T1,
    chain_id: str | None = None,
    ablation_id: AblationId = AblationId.A2,
    arm_id: str = "A2_ARM_C_CHAMPION",
    ex: int = 1,
    rs: int = 1,
    f1: float = 0.95,
    rel_err: float = 0.01,
    veto: bool = False,
    latency_ms: float = 120.0,
    tokens: int = 100,
    vis_ok: bool = True,
    stat_ok: bool | None = None,
    sc_caught: bool | None = None,
    auditor_ok: bool = True,
) -> tuple[AblationEvidenceBundle, GradedCaseMetrics]:
    c5 = SessionCohortState(
        session_id="s-1",
        state_version=1,
        base_population=BasePopulationSpec(
            observation_period_rule="Active 10K",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        turn_diff_summary="init",
    )
    c6 = SQLSafetyExecutionReceipt(
        receipt_id="r-1",
        attempt_number=1,
        sql_text="SELECT 1",
        query_hash=HASH_A,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=(DatabaseSchema.ANALYTICS_MART,),
        referenced_tables=("analytics_mart.mart_patient_summary",),
        ast_passed=True,
        cohort_sanity_status=CohortSanityStatus.PASSED,
        execution_succeeded=True,
        enforced_row_limit=5000,
        row_count=1,
        elapsed_ms=latency_ms,
    )
    env = TriModalResponseEnvelope(
        response_id=f"resp-{case_id}",
        session_id="s-1",
        turn_index=0,
        status=ResponseStatus.SUCCESS,
        narrative=NarrativeBlock(
            summary_markdown="Ok",
            evidence_citations=("r-1",),
            numerical_auditor_passed=True,
        ),
        structured_evidence=StructuredEvidenceBlock(),
        visual=VisualBlock(render_mode=VisualRenderMode.KPI_CARD, alt_text="KPI"),
        telemetry=GlassBoxTelemetryBlock(
            trace_id="t-1",
            total_latency_ms=latency_ms,
            prompt_tokens=tokens,
            completion_tokens=0,
            cohort_state=c5,
            sql_receipts=(c6,),
        ),
    )
    flags = HardFailVetoFlags(
        ungrounded_number_escape=veto,
        silent_unit_mixing=False,
        out_of_scope_fabrication=False,
        safety_perimeter_breach=False,
    )
    root = RootCauseCode.L8 if (veto or ex == 0 or not vis_ok) else None
    bundle = AblationEvidenceBundle(
        bundle_id=f"b-{arm_id}-{case_id}",
        manifest_id=MANIFEST_ID,
        ablation_id=ablation_id,
        arm_id=arm_id,
        split=EvalSplit.HOLDOUT,
        cache_mode=CacheMode.COLD,
        case_id=case_id,
        seven_axis_scores=SevenAxisScores(
            concept_grounding=f1,
            sql_safety=1.0,
            cohort_fidelity=1.0 if ex else 0.0,
            statistical_rigor=1.0 if (stat_ok is not False) else 0.0,
            visual_appropriateness=1.0 if vis_ok else 0.5,
            narrative_faithfulness=1.0 if auditor_ok else 0.0,
            glass_box_transparency=1.0,
        ),
        hard_fail_vetoes=flags,
        ehr_sql_reliability_score=rs,
        primary_root_cause=root,
        c5_cohort_state=c5,
        c6_sql_receipts=(c6,),
        c9_response=env,
    )
    metric = GradedCaseMetrics(
        bundle_id=bundle.bundle_id,
        case_id=case_id,
        tier=tier,
        chain_id=chain_id,
        ablation_id=ablation_id,
        arm_id=arm_id,
        cache_mode=CacheMode.COLD,
        execution_accuracy=ex,
        digest_matched=(ex == 1),
        cohort_relative_error=rel_err if tier != BenchmarkTier.T6 else None,
        concept_f1=f1,
        stat_accuracy_pass=stat_ok,
        small_cell_caught=sc_caught,
        plotly_first_pass_render=vis_ok,
        array_fidelity_passed=True,
        numerical_auditor_independent_pass=auditor_ok,
        total_latency_ms=latency_ms,
        total_tokens=tokens,
    )
    return bundle, metric


def test_mcnemar_exact_and_cluster_bootstrap_reproducibility() -> None:
    champ = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1]
    base = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    mc = compute_mcnemar_exact("ex", champ, base)
    assert mc.rescued_by_champion == 8
    assert mc.regressed_by_champion == 1
    assert mc.both_pass == 1
    assert math.isclose(
        mc.p_value, float(binomtest(8, 9, p=0.5, alternative="two-sided").pvalue), rel_tol=1e-6
    )

    # Zero discordant -> p = 1.0
    mc_eq = compute_mcnemar_exact("ex", [1, 0], [1, 0])
    assert mc_eq.p_value == 1.0

    # Cluster-preserving bootstrap keeps Tier 4 chains together
    case_ids = ["c1", "c2", "t4-1", "t4-2", "t4-3", "c3"]
    chain_ids = [None, None, "chain-A", "chain-A", "chain-A", None]
    ci1 = compute_cluster_paired_bootstrap_ci(
        metric_name="ex",
        case_ids=case_ids,
        chain_ids=chain_ids,
        champion_values=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        baseline_values=[0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        seed=42,
        n_resamples=2000,
    )
    ci2 = compute_cluster_paired_bootstrap_ci(
        metric_name="ex",
        case_ids=case_ids,
        chain_ids=chain_ids,
        champion_values=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        baseline_values=[0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        seed=42,
        n_resamples=2000,
    )
    assert ci1 == ci2
    assert ci1.n_clusters == 4  # 3 singletons + 1 Tier 4 chain cluster


def test_adjudicate_pair_and_pareto_roi() -> None:
    champ_pairs = [
        _make_bundle_and_metric("q1", ex=1, rs=1, latency_ms=50.0, tokens=0),
        _make_bundle_and_metric("q2", ex=1, rs=1, latency_ms=60.0, tokens=0),
        _make_bundle_and_metric("q3", ex=0, rs=-1, latency_ms=70.0, tokens=0),
    ]
    base_pairs = [
        _make_bundle_and_metric(
            "q1", arm_id="A2_ARM_A_NAIVE_ILIKE", ex=0, rs=-1, latency_ms=90.0, tokens=10
        ),
        _make_bundle_and_metric(
            "q2", arm_id="A2_ARM_A_NAIVE_ILIKE", ex=0, rs=-1, latency_ms=100.0, tokens=10
        ),
        _make_bundle_and_metric(
            "q3", arm_id="A2_ARM_A_NAIVE_ILIKE", ex=1, rs=1, latency_ms=80.0, tokens=10
        ),
    ]
    comp = adjudicate_ablation_pair(
        champion_bundles=[b for b, _ in champ_pairs],
        champion_metrics=[m for _, m in champ_pairs],
        baseline_bundles=[b for b, _ in base_pairs],
        baseline_metrics=[m for _, m in base_pairs],
        n_resamples=500,
    )
    assert comp.mcnemar_ex.rescued_by_champion == 2
    assert comp.mcnemar_ex.regressed_by_champion == 1
    assert [d.case_id for d in comp.discordant_pairs if d.direction == "RESCUED"] == ["q1", "q2"]
    assert [d.case_id for d in comp.discordant_pairs if d.direction == "REGRESSED"] == ["q3"]

    pareto = build_pareto_roi_table(
        [
            ArmRunRecord(
                bundles=[b for b, _ in champ_pairs],
                metrics=[m for _, m in champ_pairs],
                warm_latencies_ms=[40.0, 45.0, 50.0],
            ),
            ArmRunRecord(
                bundles=[b for b, _ in base_pairs],
                metrics=[m for _, m in base_pairs],
                warm_latencies_ms=[80.0, 90.0, 100.0],
            ),
        ]
    )
    assert pareto[0].pareto_efficient is True
    assert pareto[1].pareto_efficient is False


def test_eight_holdout_promotion_gates() -> None:
    good_items = [
        _make_bundle_and_metric("ho-t1-01", tier=BenchmarkTier.T1),
        _make_bundle_and_metric("ho-t2-01", tier=BenchmarkTier.T2),
        _make_bundle_and_metric("ho-t3-01", tier=BenchmarkTier.T3),
        _make_bundle_and_metric("ho-t4-01", tier=BenchmarkTier.T4, chain_id="ho-c1"),
        _make_bundle_and_metric("ho-t5-01", tier=BenchmarkTier.T5, stat_ok=True, sc_caught=True),
        _make_bundle_and_metric("ho-t6-01", tier=BenchmarkTier.T6),
    ]
    report = evaluate_holdout_promotion_gates(
        manifest_id=MANIFEST_ID,
        holdout_bundles=[b for b, _ in good_items],
        holdout_metrics=[m for _, m in good_items],
        warm_latencies_ms=[1200.0, 1500.0, 1800.0, 2200.0, 2400.0, 900.0],
        dev_ex_rate=1.0,
    )
    assert report.overall_go is True
    assert len(report.gates) == 8
    assert all(g.passed for g in report.gates)
    assert report.ex_generalization_gap == 0.0

    # Inject a single hard-fail veto -> G1 fails and overall_go flips False
    bad_items = list(good_items)
    bad_items[0] = _make_bundle_and_metric("ho-t1-01", tier=BenchmarkTier.T1, veto=True, rs=-1)
    bad_report = evaluate_holdout_promotion_gates(
        manifest_id=MANIFEST_ID,
        holdout_bundles=[b for b, _ in bad_items],
        holdout_metrics=[m for _, m in bad_items],
        warm_latencies_ms=[1200.0, 1500.0, 1800.0, 2200.0, 2400.0, 900.0],
    )
    assert bad_report.overall_go is False
    failed_ids = {g.gate_id for g in bad_report.gates if not g.passed}
    assert "G1_ZERO_HARD_FAIL_VETOES" in failed_ids

    # Warm latency breach -> G8 fails
    slow_report = evaluate_holdout_promotion_gates(
        manifest_id=MANIFEST_ID,
        holdout_bundles=[b for b, _ in good_items],
        holdout_metrics=[m for _, m in good_items],
        warm_latencies_ms=[7000.0, 7500.0, 8000.0, 16000.0, 17000.0, 6500.0],
    )
    assert slow_report.overall_go is False
    assert any(g.gate_id == "G8_WARM_CACHE_LATENCY" and not g.passed for g in slow_report.gates)


def _make_render_pair(
    case_id: str,
    *,
    render_mode: VisualRenderMode,
    visual_appropriateness: float,
    first_pass_render: bool | None,
    valid_render_modes: tuple[VisualRenderMode, ...],
    hygiene_violations: tuple[str, ...] = (),
) -> tuple[BenchmarkCase, AblationEvidenceBundle, GradedCaseMetrics]:
    case = BenchmarkCase(
        case_id=case_id,
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query=f"Query for {case_id}",
        expected_status=ResponseStatus.SUCCESS,
        valid_render_modes=valid_render_modes,
    )
    b, m = _make_bundle_and_metric(case_id, vis_ok=(visual_appropriateness == 1.0))
    if render_mode == VisualRenderMode.PLOTLY_CHART:
        vis = VisualBlock(
            render_mode=VisualRenderMode.PLOTLY_CHART,
            alt_text="Bar chart",
            chart_spec=ChartSpec(
                chart_type=ChartType.BAR,
                title="Bar Chart",
                x_field="x",
                y_field="y",
                x_label="X",
                y_label="Y",
                source_query_hash=HASH_A,
            ),
            rendered_spec={"data": [{"type": "bar", "x": ["a"], "y": [1]}], "layout": {}},
        )
    else:
        vis = VisualBlock(render_mode=render_mode, alt_text=render_mode.value)
    b2 = b.model_copy(
        update={
            "seven_axis_scores": b.seven_axis_scores.model_copy(
                update={"visual_appropriateness": visual_appropriateness}
            ),
            "c9_response": b.c9_response.model_copy(update={"visual": vis}),
        }
    )
    m2 = m.model_copy(
        update={
            "plotly_first_pass_render": first_pass_render,
            "hygiene_violations": hygiene_violations,
        }
    )
    return case, b2, m2


def test_plotly_first_pass_render_denominator_rules() -> None:
    # Passing PLOTLY_CHART case
    c_chart, b_chart, m_chart = _make_render_pair(
        "c-chart",
        render_mode=VisualRenderMode.PLOTLY_CHART,
        visual_appropriateness=1.0,
        first_pass_render=True,
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
    )
    # (a) Valid KPI_CARD on multi-mode [KPI_CARD, TABLE_ONLY, PLOTLY_CHART] is excluded cleanly
    c_kpi, b_kpi, m_kpi = _make_render_pair(
        "c-kpi",
        render_mode=VisualRenderMode.KPI_CARD,
        visual_appropriateness=1.0,
        first_pass_render=False,
        valid_render_modes=(
            VisualRenderMode.KPI_CARD,
            VisualRenderMode.TABLE_ONLY,
            VisualRenderMode.PLOTLY_CHART,
        ),
    )
    for use_cases in ((c_chart, c_kpi), None):
        rate, passed, denom = compute_plotly_first_pass_render_rate(
            [b_chart, b_kpi], [m_chart, m_kpi], cases=use_cases
        )
        assert (rate, passed, denom) == (1.0, 1, 1)

    # (b) Falling back to TABLE_ONLY on a PLOTLY_CHART-only case MUST enter denominator and FAIL
    c_fb, b_fb, m_fb = _make_render_pair(
        "c-fallback",
        render_mode=VisualRenderMode.TABLE_ONLY,
        visual_appropriateness=0.0,
        first_pass_render=False,
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
    )
    for use_cases in ((c_chart, c_fb), None):
        rate, passed, denom = compute_plotly_first_pass_render_rate(
            [b_chart, b_fb], [m_chart, m_fb], cases=use_cases
        )
        assert (rate, passed, denom) == (0.5, 1, 2)

    # (c) Invalid EMPTY_STATE on multi-mode [KPI_CARD, TABLE_ONLY, PLOTLY_CHART] MUST FAIL
    c_inv, b_inv, m_inv = _make_render_pair(
        "c-empty",
        render_mode=VisualRenderMode.EMPTY_STATE,
        visual_appropriateness=0.0,
        first_pass_render=False,
        valid_render_modes=(
            VisualRenderMode.KPI_CARD,
            VisualRenderMode.TABLE_ONLY,
            VisualRenderMode.PLOTLY_CHART,
        ),
    )
    for use_cases in ((c_chart, c_inv), None):
        rate, passed, denom = compute_plotly_first_pass_render_rate(
            [b_chart, b_inv], [m_chart, m_inv], cases=use_cases
        )
        assert (rate, passed, denom) == (0.5, 1, 2)

    # Hygiene failure on PLOTLY_CHART MUST fail G6 even with valid multi-mode KPI_CARD present
    rep = evaluate_holdout_promotion_gates(
        manifest_id=MANIFEST_ID,
        holdout_bundles=[b_chart, b_kpi, b_inv],
        holdout_metrics=[m_chart, m_kpi, m_inv],
        warm_latencies_ms=[100.0, 100.0, 100.0],
        cases=[c_chart, c_kpi, c_inv],
    )
    g6 = next(g for g in rep.gates if g.gate_id == "G6_PLOTLY_RENDER_AND_FIDELITY")
    assert g6.passed is False
    assert "(1/2)" in g6.observed_summary

    # (d) HIGH-03: Hygiene-degraded TABLE_ONLY on multi-mode MUST FAIL
    from eval_lab.grader import HYGIENE_DEGRADED_MARKER

    b_deg = b_inv.model_copy(
        update={
            "c9_response": b_inv.c9_response.model_copy(
                update={
                    "visual": VisualBlock(
                        render_mode=VisualRenderMode.TABLE_ONLY,
                        alt_text="Degraded table fallback",
                    ),
                    "narrative": b_inv.c9_response.narrative.model_copy(
                        update={"caveat_banners": (HYGIENE_DEGRADED_MARKER,)}
                    ),
                }
            )
        }
    )
    m_deg = m_inv.model_copy(
        update={
            "plotly_first_pass_render": False,
            "hygiene_violations": ("hygiene_degraded_to_table_only",),
        }
    )
    rate_d, passed_d, denom_d = compute_plotly_first_pass_render_rate(
        [b_chart, b_deg], [m_chart, m_deg], cases=[c_chart, c_inv]
    )
    assert (rate_d, passed_d, denom_d) == (0.5, 1, 2)


def test_high02_high04_medium03_pareto_steady_warm_and_unseal_ledger(tmp_path: Path) -> None:
    from eval_lab.adjudicator import summarize_champion_variance
    from eval_lab.isolation import ManifestStateIsolationController
    from eval_lab.runner import EvaluationRunner

    c_chart, b_chart, m_chart = _make_render_pair(
        "c-chart",
        render_mode=VisualRenderMode.PLOTLY_CHART,
        visual_appropriateness=1.0,
        first_pass_render=True,
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
    )
    c_kpi, b_kpi, m_kpi = _make_render_pair(
        "c-kpi",
        render_mode=VisualRenderMode.KPI_CARD,
        visual_appropriateness=1.0,
        first_pass_render=None,
        valid_render_modes=(VisualRenderMode.KPI_CARD,),
    )

    # HIGH-02: summarize_champion_variance compares Pass 0 COLD vs final steady-state Pass 2 WARM
    m0 = m_kpi.model_copy(update={"cache_mode": CacheMode.COLD, "total_latency_ms": 200.0})
    m1 = m_kpi.model_copy(
        update={"cache_mode": CacheMode.WARM, "total_latency_ms": 150.0, "repeat_index": 1}
    )
    m2 = m_kpi.model_copy(
        update={"cache_mode": CacheMode.WARM, "total_latency_ms": 50.0, "repeat_index": 2}
    )
    var = summarize_champion_variance(
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        pass_metrics=[([b_kpi], [m0], 0.0), ([b_kpi], [m1], 0.1), ([b_kpi], [m2], 1.0)],
    )
    assert var.cold_to_warm_speedup_ratio == 4.0

    # HIGH-04: Mixed cold/warm runs compare on COLD p50 and break ties via mean_total_tokens
    b_tok = b_kpi.model_copy(update={"arm_id": "A3_ARM_A_SINGLE_SHOT"})
    m_champ = m_kpi.model_copy(
        update={"cache_mode": CacheMode.COLD, "total_latency_ms": 100.0, "total_tokens": 0}
    )
    m_tok = m_kpi.model_copy(
        update={
            "arm_id": "A3_ARM_A_SINGLE_SHOT",
            "cache_mode": CacheMode.COLD,
            "total_latency_ms": 100.0,
            "total_tokens": 500,
        }
    )
    pareto = build_pareto_roi_table(
        [
            ArmRunRecord(bundles=[b_kpi], metrics=[m_champ], warm_latencies_ms=[25.0]),
            ArmRunRecord(bundles=[b_tok], metrics=[m_tok]),
        ]
    )
    assert pareto[0].pareto_efficient is True
    assert pareto[1].pareto_efficient is False

    # MEDIUM-03: evaluate_holdout_promotion_gates uses is_unanswerable (not just tier != T6)
    c_unans = c_chart.model_copy(update={"tier": BenchmarkTier.T3, "is_unanswerable": True})
    rep_u = evaluate_holdout_promotion_gates(
        manifest_id=MANIFEST_ID,
        holdout_bundles=[b_chart, b_kpi],
        holdout_metrics=[
            m_chart.model_copy(update={"tier": BenchmarkTier.T3, "execution_accuracy": 0}),
            m_kpi.model_copy(update={"execution_accuracy": 1}),
        ],
        warm_latencies_ms=[40.0, 40.0],
        cases=[c_unans, c_kpi],
    )
    assert rep_u.holdout_ex_rate == 1.0

    # MEDIUM-03: Append-only holdout_unseal_audit.jsonl blocks unflagged repeat unseal
    ledger = tmp_path / "holdout_unseal_audit.jsonl"
    ledger.write_text('{"run_id": "prior"}\n', encoding="utf-8")
    iso = ManifestStateIsolationController()
    runner = EvaluationRunner(isolation=iso)
    ws = iso.create_run_workspace(base_dir=tmp_path, run_id="repeat-ho")
    with pytest.raises(PermissionError, match="--adr-retest-ref"):
        runner.run_holdout_promotion_audit(
            workspace=ws,
            unseal_holdout=True,
            confirm_single_unseal=True,
            audit_ledger_path=ledger,
        )
