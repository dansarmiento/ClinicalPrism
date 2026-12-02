"""Offline hermetic tests for Stage 5B analytics wiring, 5-family SQL AST, and Ablation #5."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from engine.contracts import (
    CacheMode,
    ConceptSetContract,
    ConfidenceBand,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    StatGuardrail,
    StatTestFamily,
)
from engine.orchestrator import (
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    IntentTierRouter,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorTurnRequest,
    PlanMode,
    SchemaTargetArm,
    StatisticalComputeArm,
    TabularResultSet,
    validate_sql_ast,
)


@dataclass(frozen=True)
class _FakeResolutionResult:
    contract: ConceptSetContract


def _make_c4(
    cid: str,
    span: str,
    concept_id: int,
    domain: OMOPDomain,
    *,
    unit_id: int | None = None,
) -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=concept_id,
                vocabulary_id="SNOMED" if domain == OMOPDomain.CONDITION else "RxNorm",
                domain_id=domain,
                standard_concept="S",
                concept_name=span,
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=5,
        matched_distinct_person_count=200,
        dominant_unit_concept_id=unit_id,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(),
    )


class _FakeResolver:
    def __init__(self, mapping: dict[str, ConceptSetContract]) -> None:
        self._mapping = {k.casefold(): v for k, v in mapping.items()}

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
    ) -> _FakeResolutionResult:
        _ = (context_text, cache_mode)
        key = phrase.strip().casefold()
        for k, contract in self._mapping.items():
            if k in key or key in k:
                return _FakeResolutionResult(contract=contract)
        raise KeyError(f"Unexpected phrase in fake resolver: {phrase!r}")

    def close(self) -> None:
        return None


class _ScriptedBackend:
    def __init__(self, handler: Callable[[str], TabularResultSet]) -> None:
        self._handler = handler
        self.executed_sqls: list[str] = []

    def verify_session_perimeter(self) -> dict[str, str]:
        return {
            "current_user": PostgresReadOnlyRole.CLINICALPRISM_RO.value,
            "default_transaction_read_only": "on",
            "statement_timeout": "15s",
            "lock_timeout": "5s",
            "work_mem": "32MB",
        }

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        _ = sql_text
        return {
            "Plan": {
                "Node Type": "Limit",
                "Total Cost": 120.0,
                "Plan Rows": 100,
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "mart_patient_summary",
                        "Total Cost": 80.0,
                        "Plan Rows": 100,
                    }
                ],
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        _ = row_limit
        self.executed_sqls.append(sql_text)
        return self._handler(sql_text)

    def close(self) -> None:
        return None


def _base_resolver() -> _FakeResolver:
    return _FakeResolver(
        {
            "hba1c": _make_c4("cs-hba1c", "HbA1c", 3004410, OMOPDomain.MEASUREMENT, unit_id=8554),
            "metformin": _make_c4("cs-met", "metformin", 1503297, OMOPDomain.DRUG),
            "lisinopril": _make_c4("cs-lis", "lisinopril", 1308216, OMOPDomain.DRUG),
            "atorvastatin": _make_c4("cs-ato", "atorvastatin", 1545958, OMOPDomain.DRUG),
            "albuterol": _make_c4("cs-alb", "albuterol", 1154343, OMOPDomain.DRUG),
            "diabetes mellitus": _make_c4(
                "cs-dm", "diabetes mellitus", 201826, OMOPDomain.CONDITION
            ),
        }
    )


def test_router_three_arm_splitting_and_m4_complement_parity() -> None:
    """Router splits 3-arm comma/'and' and chained 'vs' comparisons while keeping M4 parity."""
    router = IntentTierRouter()

    d_comma = router.route(
        "Compare HbA1c between patients taking metformin, lisinopril, and atorvastatin"
    )
    assert d_comma.routing.operation == ConversationalOperation.COMPARE_ARMS
    assert d_comma.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
    assert d_comma.outcome_phrase == "HbA1c"
    assert d_comma.arm_phrases == ("metformin", "lisinopril", "atorvastatin")

    d_vs = router.route("Compare HbA1c between metformin vs lisinopril vs atorvastatin")
    assert d_vs.arm_phrases == ("metformin", "lisinopril", "atorvastatin")

    # M4 complement-arm parity preserved
    d_comp = router.route("Compare patients on albuterol vs. those not on albuterol")
    assert d_comp.arm_phrases == ("albuterol", "albuterol")
    assert d_comp.complement_arm_indices == (1,)


@pytest.mark.parametrize(
    ("query", "expected_mode", "arm_b_result", "expected_families"),
    [
        (
            "Compare HbA1c between patients taking metformin, lisinopril, and atorvastatin",
            PlanMode.COMPARE_ARMS_EXTRACT,
            TabularResultSet(
                column_names=("arm_id", "arm_label", "person_id", "value_as_number"),
                rows=tuple(
                    [("arm-1", "metformin", i, 6.5 + 0.05 * i) for i in range(1, 35)]
                    + [("arm-2", "lisinopril", 100 + i, 7.2 + 0.05 * i) for i in range(1, 35)]
                    + [("arm-3", "atorvastatin", 200 + i, 8.0 + 0.05 * i) for i in range(1, 35)]
                ),
                row_count=102,
                enforced_row_limit=50_000,
            ),
            {StatTestFamily.ANOVA, StatTestFamily.WELCH_T_TEST},
        ),
        (
            "Compare mortality odds ratio between patients taking metformin vs lisinopril",
            PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT,
            TabularResultSet(
                column_names=("group_label", "outcome_label", "person_count"),
                rows=(
                    ("metformin", "event", 25),
                    ("metformin", "no_event", 175),
                    ("lisinopril", "event", 45),
                    ("lisinopril", "no_event", 155),
                ),
                row_count=4,
                enforced_row_limit=50_000,
            ),
            {StatTestFamily.CHI_SQUARE},
        ),
        (
            "Compare Kaplan-Meier survival between patients taking metformin vs lisinopril",
            PlanMode.SURVIVAL_EXTRACT,
            TabularResultSet(
                column_names=("person_id", "group_id", "duration_days", "event_flag"),
                rows=tuple(
                    [(i, "metformin", 100 + i * 10, i % 3 == 0) for i in range(1, 35)]
                    + [(100 + i, "lisinopril", 50 + i * 8, i % 2 == 0) for i in range(1, 35)]
                ),
                row_count=68,
                enforced_row_limit=50_000,
            ),
            {StatTestFamily.KAPLAN_MEIER_LOG_RANK},
        ),
        (
            "Run Mann-Kendall trend and MAD anomaly detection on monthly diabetes mellitus "
            "prevalence since 2020",
            PlanMode.TEMPORAL_TREND,
            TabularResultSet(
                column_names=(
                    "year_month",
                    "rate_per_1000_person_months",
                    "event_count",
                    "active_denominator",
                ),
                rows=tuple(
                    (f"2023-{m:02d}", 40.0 + m * 1.2, 400 + m * 12, 10000) for m in range(1, 13)
                ),
                row_count=12,
                enforced_row_limit=50_000,
            ),
            {StatTestFamily.MANN_KENDALL, StatTestFamily.MAD_ANOMALY},
        ),
        (
            "Show longitudinal treatment pathways for diabetes mellitus",
            PlanMode.TREATMENT_PATHWAY_EXTRACT,
            TabularResultSet(
                column_names=("person_id", "step_index", "ingredient_name"),
                rows=tuple(
                    item
                    for pid in range(1, 35)
                    for item in ((pid, 1, "Metformin"), (pid, 2, "Glipizide"))
                ),
                row_count=68,
                enforced_row_limit=50_000,
            ),
            {StatTestFamily.SANKEY_PATHWAY},
        ),
    ],
)
def test_stage5b_five_family_dispatch_and_ablation5_switchboard(
    query: str,
    expected_mode: PlanMode,
    arm_b_result: TabularResultSet,
    expected_families: set[StatTestFamily],
) -> None:
    """Every Tier 2 family passes AST, runs Stage 5B under Arm B, and bypasses under Arm A."""
    # Arm B: SQL Extract + Stage 5B Deterministic Statistical Compute -> C7
    backend_b = _ScriptedBackend(lambda _sql: arm_b_result)
    cfg_b = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS
        )
    )
    with ClinicalPrismOrchestrator(
        config=cfg_b,
        concept_resolver=_base_resolver(),
        backend=backend_b,
    ) as orch_b:
        res_b = orch_b.run_turn(
            OrchestratorTurnRequest(session_id="s-b", user_query=query, turn_index=0)
        )

    assert res_b.status == ResponseStatus.SUCCESS_WITH_CAVEATS
    assert res_b.query_plan is not None
    assert res_b.query_plan.plan_mode == expected_mode
    assert "statistical_arm=ARM_B_SQL_PLUS_PYTHON_STATS" in res_b.query_plan.plan_notes
    assert len(res_b.statistical_results) >= 1
    assert {r.test_family for r in res_b.statistical_results}.issubset(expected_families)
    assert "stage5b_statistical_compute" in [s.stage_name for s in res_b.stage_waterfall]
    for stat in res_b.statistical_results:
        assert stat.query_hash == res_b.sql_receipts[-1].query_hash
        assert StatGuardrail.OBSERVATIONAL_NON_CAUSAL in stat.guardrails

    # Verify compiled Arm B SQL passes strict Layer 1 AST independently
    assert backend_b.executed_sqls
    ast_b = validate_sql_ast(backend_b.executed_sqls[-1], ablation=cfg_b.ablation)
    assert ast_b.passed is True
    if expected_mode == PlanMode.TREATMENT_PATHWAY_EXTRACT:
        assert "analytics_mart.mart_clinical_eras" in backend_b.executed_sqls[-1]
        assert "era_domain = 'Drug'" in backend_b.executed_sqls[-1]

    # Arm A: Pure SQL Aggregates, bypassing engine/analytics completely
    arm_a_stub = TabularResultSet(
        column_names=("group_label", "patient_count"),
        rows=(("arm-1", 100), ("arm-2", 120)),
        row_count=2,
        enforced_row_limit=50_000,
    )
    backend_a = _ScriptedBackend(lambda _sql: arm_a_stub)
    cfg_a = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
        )
    )
    with ClinicalPrismOrchestrator(
        config=cfg_a,
        concept_resolver=_base_resolver(),
        backend=backend_a,
    ) as orch_a:
        res_a = orch_a.run_turn(
            OrchestratorTurnRequest(session_id="s-a", user_query=query, turn_index=0)
        )

    assert res_a.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
    assert res_a.query_plan is not None
    assert "statistical_arm=ARM_A_PURE_SQL_ONLY" in res_a.query_plan.plan_notes
    assert res_a.statistical_results == ()
    assert "stage5b_statistical_compute" not in [s.stage_name for s in res_a.stage_waterfall]
    assert backend_a.executed_sqls
    ast_a = validate_sql_ast(backend_a.executed_sqls[-1], ablation=cfg_a.ablation)
    assert ast_a.passed is True
    assert "GROUP BY" in backend_a.executed_sqls[-1].upper()


def test_pathway_ablation1_arm_a_uses_omop_cdm_drug_era() -> None:
    """Under Ablation #1 Arm A (omop_cdm), TREATMENT_PATHWAY_EXTRACT queries omop_cdm.drug_era."""
    stub = TabularResultSet(
        column_names=("person_id", "step_index", "ingredient_name"),
        rows=tuple((pid, 1, "Metformin") for pid in range(1, 20)),
        row_count=19,
        enforced_row_limit=50_000,
    )
    backend = _ScriptedBackend(lambda _sql: stub)
    cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM)
    )
    with ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=_base_resolver(),
        backend=backend,
    ) as orch:
        res = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="s-a1-path",
                user_query="Show longitudinal treatment pathways for diabetes mellitus",
                turn_index=0,
            )
        )
    assert res.query_plan is not None
    assert res.query_plan.plan_mode == PlanMode.TREATMENT_PATHWAY_EXTRACT
    assert "omop_cdm.drug_era" in backend.executed_sqls[-1]
    assert validate_sql_ast(backend.executed_sqls[-1], ablation=cfg.ablation).passed is True


def test_high03_router_across_compound_cohort_age_under_and_association() -> None:
    """HIGH-03: Router handles across/among, vs-before-and, under-30, and X-and-Y association."""
    router = IntentTierRouter()

    d_across = router.route(
        "Compare HbA1c across patients taking metformin, lisinopril, and simvastatin"
    )
    assert d_across.outcome_phrase == "HbA1c"
    assert d_across.arm_phrases == ("metformin", "lisinopril", "simvastatin")

    d_compound = router.route(
        "Compare HbA1c between patients with diabetes mellitus and hypertension "
        "taking metformin vs lisinopril"
    )
    assert d_compound.outcome_phrase == "HbA1c"
    assert d_compound.arm_phrases == ("metformin", "lisinopril")
    assert d_compound.inclusion_phrases == ("diabetes mellitus", "hypertension")

    d_age = router.route("How many patients under 30 have asthma?")
    assert d_age.max_age == 30
    assert d_age.inclusion_phrases == ("asthma",)

    d_age_cmp = router.route(
        "Compare HbA1c between patients under 30 taking metformin vs lisinopril"
    )
    assert d_age_cmp.max_age == 30
    assert d_age_cmp.arm_phrases == ("metformin", "lisinopril")
    assert d_age_cmp.inclusion_phrases == ()

    d_assoc = router.route("Evaluate chi-square association between metformin and hypertension")
    assert d_assoc.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
    assert d_assoc.arm_phrases == ("metformin", "metformin")
    assert d_assoc.complement_arm_indices == (1,)
    assert d_assoc.outcome_phrase == "hypertension"

    d_assoc_test = router.route("Test association between metformin and hypertension")
    assert d_assoc_test.routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
    assert d_assoc_test.arm_phrases == ("metformin", "metformin")
    assert d_assoc_test.complement_arm_indices == (1,)
    assert d_assoc_test.outcome_phrase == "hypertension"


def test_critical01_and_high01_sql_remediation_contracts() -> None:
    """CRITICAL-01 & HIGH-01: Verify OMOP parity, post-index pathways, and initial-arm survival."""
    resolver = _base_resolver()
    resolver._mapping["hypertension"] = _make_c4(
        "cs-htn", "hypertension", 320128, OMOPDomain.CONDITION
    )

    # 1. ARM_A_RAW_OMOP_CDM TREATMENT_PATHWAY_EXTRACT joins vocab outside ranked_eras + post-index
    cfg_a1 = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM)
    )
    stub_path = TabularResultSet(
        column_names=("person_id", "step_index", "ingredient_name"),
        rows=tuple((pid, 1, "Metformin") for pid in range(1, 20)),
        row_count=19,
        enforced_row_limit=50_000,
    )
    backend_p = _ScriptedBackend(lambda _sql: stub_path)
    with ClinicalPrismOrchestrator(
        config=cfg_a1, concept_resolver=resolver, backend=backend_p
    ) as orch:
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id="c1-path",
                user_query="Show longitudinal treatment pathways for diabetes mellitus",
                turn_index=0,
            )
        )
    sql_path = backend_p.executed_sqls[-1]
    assert "cohort_index_dates" in sql_path
    assert "de.drug_era_start_date >= cid.first_index_date" in sql_path
    assert "FROM ranked_eras AS re\nJOIN vocab.concept AS c" in sql_path
    assert validate_sql_ast(sql_path, ablation=cfg_a1.ablation).passed is True

    # 2. ARM_A_RAW_OMOP_CDM CATEGORICAL 30d readmission uses visit_occurrence EXISTS, not death
    stub_cat = TabularResultSet(
        column_names=("group_label", "outcome_label", "person_count"),
        rows=(
            ("metformin", "event", 12),
            ("metformin", "no_event", 50),
            ("lisinopril", "event", 15),
            ("lisinopril", "no_event", 55),
        ),
        row_count=4,
        enforced_row_limit=50_000,
    )
    backend_c = _ScriptedBackend(lambda _sql: stub_cat)
    with ClinicalPrismOrchestrator(
        config=cfg_a1, concept_resolver=resolver, backend=backend_c
    ) as orch:
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id="c1-cat",
                user_query="Compare 30-day readmission odds ratio between metformin vs lisinopril",
                turn_index=0,
            )
        )
    sql_cat = backend_c.executed_sqls[-1]
    assert "omop_cdm.visit_occurrence" in sql_cat
    assert "EXISTS (" in sql_cat
    assert "omop_cdm.death" not in sql_cat
    assert validate_sql_ast(sql_cat, ablation=cfg_a1.ablation).passed is True

    # 3. ARM_A_RAW_OMOP_CDM COMPARE_ARMS_EXTRACT deduplicates measurement via ROW_NUMBER()
    stub_cmp = TabularResultSet(
        column_names=("arm_id", "arm_label", "person_id", "value_as_number"),
        rows=tuple(
            [("arm-1", "metformin", i, 7.0 + 0.05 * i) for i in range(1, 20)]
            + [("arm-2", "lisinopril", 100 + i, 7.5 + 0.05 * i) for i in range(1, 20)]
        ),
        row_count=38,
        enforced_row_limit=50_000,
    )
    backend_m = _ScriptedBackend(lambda _sql: stub_cmp)
    with ClinicalPrismOrchestrator(
        config=cfg_a1, concept_resolver=resolver, backend=backend_m
    ) as orch:
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id="c1-meas",
                user_query="Compare HbA1c between patients taking metformin vs lisinopril",
                turn_index=0,
            )
        )
    sql_meas = backend_m.executed_sqls[-1]
    assert "latest_meas AS (" in sql_meas
    assert "WHERE lm.rn = 1" in sql_meas
    assert validate_sql_ast(sql_meas, ablation=cfg_a1.ablation).passed is True

    # 4. HIGH-01 Multi-arm survival uses initial_positive_arms (arm_rn = 1)
    stub_surv = TabularResultSet(
        column_names=("person_id", "group_id", "duration_days", "event_flag"),
        rows=tuple(
            [(i, "metformin", 100 + i * 5, i % 2 == 0) for i in range(1, 20)]
            + [(100 + i, "lisinopril", 80 + i * 5, i % 3 == 0) for i in range(1, 20)]
        ),
        row_count=38,
        enforced_row_limit=50_000,
    )
    backend_s = _ScriptedBackend(lambda _sql: stub_surv)
    cfg_b = OrchestratorConfig()
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=resolver, backend=backend_s
    ) as orch:
        orch.run_turn(
            OrchestratorTurnRequest(
                session_id="h1-surv",
                user_query=(
                    "Compare Kaplan-Meier survival between patients taking metformin vs lisinopril"
                ),
                turn_index=0,
            )
        )
    sql_surv = backend_s.executed_sqls[-1]
    assert "initial_positive_arms AS (" in sql_surv
    assert "WHERE ipa.arm_rn = 1" in sql_surv
    assert validate_sql_ast(sql_surv, ablation=cfg_b.ablation).passed is True


def test_medium_a_and_medium_b_categorical_routing_symmetric_lookback_and_labels() -> None:
    """MEDIUM-A & MEDIUM-B: Binary Compare routes to categorical; symmetric unanchored & labels."""
    resolver = _base_resolver()
    resolver._mapping["asthma"] = _make_c4("cs-asthma", "asthma", 317009, OMOPDomain.CONDITION)
    resolver._mapping["pneumonia"] = _make_c4("cs-pna", "pneumonia", 255848, OMOPDomain.CONDITION)

    stub_cat = TabularResultSet(
        column_names=("group_label", "outcome_label", "person_count"),
        rows=(
            ("metformin", "event", 12),
            ("metformin", "no_event", 88),
            ("lisinopril", "event", 18),
            ("lisinopril", "no_event", 82),
        ),
        row_count=4,
        enforced_row_limit=50_000,
    )
    cfg_b = OrchestratorConfig()

    # 1. MEDIUM-A: "Compare 30-day readmission between ..." without chi-square/OR keywords
    backend_r = _ScriptedBackend(lambda _sql: stub_cat)
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=resolver, backend=backend_r
    ) as orch:
        res_r = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="ma-readmit",
                user_query=(
                    "Compare 30-day readmission between patients taking metformin vs lisinopril"
                ),
                turn_index=0,
            )
        )
    assert res_r.query_plan is not None
    assert res_r.query_plan.plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT
    assert "categorical_outcome=readmission" in res_r.query_plan.plan_notes
    assert res_r.statistical_results[0].test_family in (
        StatTestFamily.CHI_SQUARE,
        StatTestFamily.FISHER_EXACT,
    )
    assert validate_sql_ast(backend_r.executed_sqls[-1], ablation=cfg_b.ablation).passed is True

    # 2. MEDIUM-A: "Compare mortality between ..." without chi-square/OR keywords
    backend_m = _ScriptedBackend(lambda _sql: stub_cat)
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=resolver, backend=backend_m
    ) as orch:
        res_m = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="ma-mort",
                user_query="Compare mortality between patients taking metformin vs lisinopril",
                turn_index=0,
            )
        )
    assert res_m.query_plan is not None
    assert res_m.query_plan.plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT
    assert "categorical_outcome=mortality" in res_m.query_plan.plan_notes
    assert validate_sql_ast(backend_m.executed_sqls[-1], ablation=cfg_b.ablation).passed is True

    # 3. MEDIUM-A non-regression: bare "Compare patients taking metformin vs lisinopril" -> F1
    stub_age = TabularResultSet(
        column_names=("arm_id", "arm_label", "person_id", "age_years"),
        rows=tuple(
            [("arm-1", "metformin", i, 55 + (i % 10)) for i in range(1, 20)]
            + [("arm-2", "lisinopril", 100 + i, 60 + (i % 10)) for i in range(1, 20)]
        ),
        row_count=38,
        enforced_row_limit=50_000,
    )
    backend_bare = _ScriptedBackend(lambda _sql: stub_age)
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=resolver, backend=backend_bare
    ) as orch:
        res_bare = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="ma-bare",
                user_query="Compare patients taking metformin vs lisinopril",
                turn_index=0,
            )
        )
    assert res_bare.query_plan is not None
    assert res_bare.query_plan.plan_mode == PlanMode.COMPARE_ARMS_EXTRACT

    # 4. MEDIUM-B: Unanchored condition association -> "Without asthma" + symmetric lookback SQL
    stub_assoc = TabularResultSet(
        column_names=("group_label", "outcome_label", "person_count"),
        rows=(
            ("asthma", "event", 25),
            ("asthma", "no_event", 175),
            ("Without asthma", "event", 50),
            ("Without asthma", "no_event", 950),
        ),
        row_count=4,
        enforced_row_limit=50_000,
    )
    backend_sym = _ScriptedBackend(lambda _sql: stub_assoc)
    with ClinicalPrismOrchestrator(
        config=cfg_b, concept_resolver=resolver, backend=backend_sym
    ) as orch:
        res_sym = orch.run_turn(
            OrchestratorTurnRequest(
                session_id="mb-sym",
                user_query="Evaluate association between asthma and pneumonia",
                turn_index=0,
            )
        )
    assert res_sym.query_plan is not None
    assert res_sym.query_plan.plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT
    assert "lookback=cross_sectional_symmetric" in res_sym.query_plan.plan_notes
    assert res_sym.cohort_state is not None
    assert [a.label for a in res_sym.cohort_state.comparison_arms] == ["asthma", "Without asthma"]
    sql_sym = backend_sym.executed_sqls[-1]
    assert "arm_index_date" not in sql_sym
    assert validate_sql_ast(sql_sym, ablation=cfg_b.ablation).passed is True
