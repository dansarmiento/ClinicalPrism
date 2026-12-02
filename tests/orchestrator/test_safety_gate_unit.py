"""Hermetic unit tests for Milestone M4 config, types, and 4-Layer Safety Gate."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import pytest

from engine.contracts import (
    CohortSanityStatus,
    ConceptSetContract,
    ConfidenceBand,
    DatabaseSchema,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
)
from engine.orchestrator.config import (
    ExplainCostGateConfig,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SafetyGateArm,
    SchemaTargetArm,
    load_calibrated_explain_config,
)
from engine.orchestrator.safety_gate import (
    FourLayerSafetyGate,
    analyze_explain_plan,
    run_semantic_sanity_check,
    sanitize_sql_for_c6_receipt,
    validate_sql_ast,
)
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    PlanMode,
    TabularResultSet,
)


def _make_concept_set(
    *,
    concept_set_id: str = "cs-1",
    entity_span: str = "type 2 diabetes",
    domain: OMOPDomain = OMOPDomain.CONDITION,
    concept_id: int = 201826,
    matched_persons: int = 1200,
    include_descendants: bool = True,
    resolved_descendant_count: int = 42,
    dominant_unit_concept_id: int | None = None,
    unit_homogeneity_flag: bool = True,
) -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id=concept_set_id,
        entity_span=entity_span,
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=concept_id,
                vocabulary_id="SNOMED" if domain != OMOPDomain.MEASUREMENT else "LOINC",
                domain_id=domain,
                standard_concept="S",
                concept_name=entity_span.title(),
                include_descendants=include_descendants,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=resolved_descendant_count,
        matched_distinct_person_count=matched_persons,
        dominant_unit_concept_id=dominant_unit_concept_id,
        unit_homogeneity_flag=unit_homogeneity_flag,
    )


@dataclass
class MockExecutionBackend:
    """Deterministic offline backend mimicking Layer 2 & Layer 3 PostgreSQL responses."""

    plans: list[dict[str, Any] | Exception] = field(default_factory=list)
    results: list[TabularResultSet | Exception] = field(default_factory=list)
    explain_calls: int = 0
    execute_calls: int = 0

    def verify_session_perimeter(self) -> dict[str, str]:
        return {
            "current_user": "clinicalprism_ro",
            "default_transaction_read_only": "on",
            "statement_timeout": "15s",
            "lock_timeout": "5s",
            "work_mem": "32MB",
        }

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        del sql_text
        self.explain_calls += 1
        item = self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
        if isinstance(item, Exception):
            raise item
        return item

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del sql_text, row_limit
        self.execute_calls += 1
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, Exception):
            raise item
        return item


def _clean_explain_plan(
    cost: float = 1200.0, rows: int = 50, node_type: str = "Limit"
) -> dict[str, Any]:
    return {
        "Plan": {
            "Node Type": node_type,
            "Total Cost": cost,
            "Plan Rows": rows,
            "Plans": [
                {
                    "Node Type": "Index Scan",
                    "Relation Name": "mart_conditions",
                    "Plan Rows": rows,
                    "Total Cost": cost,
                }
            ],
        }
    }


# ---------------------------------------------------------------------------
# Config & Ablation Switchboard Tests
# ---------------------------------------------------------------------------


def test_ablation_config_enforces_strict_role_pairing() -> None:
    default_cfg = OrchestratorAblationConfig()
    assert default_cfg.effective_role == PostgresReadOnlyRole.CLINICALPRISM_RO
    assert default_cfg.max_attempts == 3
    assert default_cfg.enforce_clinical_ast_hygiene is True
    assert default_cfg.enable_explain_gate is True
    assert default_cfg.enable_sanity_gate is True

    a1_cfg = OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM)
    assert a1_cfg.effective_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
    assert "omop_cdm" in a1_cfg.allowed_tables_by_schema()

    with pytest.raises(ValueError, match="incompatible with schema_arm"):
        OrchestratorAblationConfig(
            schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
            executed_role=PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO,
        )

    with pytest.raises(ValueError, match="incompatible with schema_arm"):
        OrchestratorAblationConfig(
            schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM,
            executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        )


def test_load_calibrated_explain_config_matches_frozen_defaults() -> None:
    loaded = load_calibrated_explain_config()
    defaults = ExplainCostGateConfig()
    assert loaded == defaults


# ---------------------------------------------------------------------------
# Layer 1: Adversarial SQL AST Corpus & Positive SQL Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "adversarial_sql",
    [
        "",
        "   ",
        "SELECT 1; DROP TABLE analytics_mart.mart_conditions",
        "INSERT INTO analytics_mart.mart_conditions (person_id) VALUES (1)",
        "UPDATE analytics_mart.mart_patient_summary SET age_years = 10",
        "DELETE FROM analytics_mart.mart_conditions WHERE person_id = 1",
        (
            "MERGE INTO analytics_mart.mart_conditions t "
            "USING analytics_mart.mart_encounters s ON t.person_id = s.person_id "
            "WHEN MATCHED THEN DELETE"
        ),
        "CREATE TABLE analytics_mart.evil (x INT)",
        "ALTER TABLE analytics_mart.mart_conditions ADD COLUMN x INT",
        "DROP TABLE analytics_mart.mart_conditions",
        "TRUNCATE TABLE analytics_mart.mart_conditions",
        "GRANT SELECT ON analytics_mart.mart_conditions TO PUBLIC",
        "REVOKE ALL ON analytics_mart.mart_conditions FROM PUBLIC",
        "COPY analytics_mart.mart_patient_summary TO '/tmp/leak.csv'",
        "CALL some_proc()",
        "DO $$ BEGIN PERFORM 1; END $$;",
        "SET statement_timeout = '0'",
        "RESET ALL",
        "BEGIN; SELECT 1",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT sp1",
        "LOCK TABLE analytics_mart.mart_conditions IN ACCESS SHARE MODE",
        "PREPARE stmt AS SELECT 1",
        "EXECUTE stmt",
        "VACUUM analytics_mart.mart_conditions",
        "ANALYZE analytics_mart.mart_conditions",
        "EXPLAIN SELECT person_id FROM analytics_mart.mart_patient_summary",
        (
            "WITH d AS (DELETE FROM analytics_mart.mart_conditions RETURNING person_id) "
            "SELECT person_id FROM d"
        ),
        "SELECT person_id INTO analytics_mart.tmp_out FROM analytics_mart.mart_patient_summary",
        "SELECT person_id FROM analytics_mart.mart_patient_summary FOR UPDATE",
        "SELECT person_id FROM analytics_mart.mart_patient_summary FOR SHARE",
        "SELECT person_id FROM mart_patient_summary",
        "SELECT person_id FROM synthea_raw.patients",
        "SELECT * FROM pg_catalog.pg_roles",
        "SELECT table_name FROM information_schema.tables",
        "SELECT x FROM pg_temp.scratch",
        "SELECT x FROM public.temp_tbl",
        "SELECT concept_id FROM vocab.concept_embeddings",
        "SELECT vocabulary_id FROM vocab.vocabulary",
        "SELECT drug_concept_id FROM vocab.drug_strength",
        "SELECT person_id FROM omop_cdm.person",
        "SELECT pg_sleep(5)",
        "SELECT pg_catalog.pg_read_file('/etc/passwd')",
        "SELECT lo_export(1234, '/tmp/out')",
        "SELECT dblink('host=evil', 'SELECT 1')",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT current_setting('data_directory')",
        "SELECT query_to_xml('SELECT 1', true, false, '')",
        "SELECT txid_current()",
    ],
)
def test_layer1_blocks_adversarial_security_corpus_across_all_arms(adversarial_sql: str) -> None:
    for arm in (
        SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
        SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        SafetyGateArm.ARM_A_SINGLE_SHOT,
    ):
        ablation = OrchestratorAblationConfig(safety_arm=arm)
        res = validate_sql_ast(adversarial_sql, ablation=ablation)
        assert res.passed is False, f"Expected AST block in {arm} for: {adversarial_sql!r}"
        assert res.security_violations


@pytest.mark.parametrize(
    ("hygiene_sql", "expected_code"),
    [
        (
            "SELECT a.person_id FROM analytics_mart.mart_conditions a "
            "CROSS JOIN analytics_mart.mart_encounters b",
            "UNBOUNDED_CROSS_JOIN",
        ),
        (
            "SELECT a.person_id FROM analytics_mart.mart_conditions a, "
            "analytics_mart.mart_encounters b",
            "MISSING_JOIN_PREDICATE",
        ),
        (
            "SELECT a.person_id FROM analytics_mart.mart_conditions a "
            "NATURAL JOIN analytics_mart.mart_encounters b",
            "NATURAL_JOIN_FORBIDDEN",
        ),
        (
            "SELECT a.person_id FROM analytics_mart.mart_conditions a "
            "JOIN analytics_mart.mart_encounters b",
            "MISSING_JOIN_PREDICATE",
        ),
        (
            "SELECT * FROM analytics_mart.mart_measurements LIMIT 10",
            "SELECT_STAR_ON_LARGE_MART",
        ),
        (
            "SELECT mm.* FROM analytics_mart.mart_measurements mm LIMIT 10",
            "SELECT_STAR_ON_LARGE_MART",
        ),
        (
            "SELECT COUNT(DISTINCT person_id) / COUNT(*) AS rate "
            "FROM analytics_mart.mart_encounters",
            "UNGUARDED_DIVISION_MISSING_NULLIF",
        ),
    ],
)
def test_layer1_enforces_doc04_hygiene_in_arm_c_only(
    hygiene_sql: str,
    expected_code: str,
) -> None:
    arm_c = OrchestratorAblationConfig(safety_arm=SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE)
    res_c = validate_sql_ast(hygiene_sql, ablation=arm_c)
    assert res_c.passed is False
    assert any(expected_code in v for v in res_c.hygiene_violations)

    for arm in (
        SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        SafetyGateArm.ARM_A_SINGLE_SHOT,
    ):
        res_relaxed = validate_sql_ast(
            hygiene_sql, ablation=OrchestratorAblationConfig(safety_arm=arm)
        )
        assert res_relaxed.passed is True


def test_layer1_permits_valid_postgres_clinical_constructs_and_a1_omop_cdm() -> None:
    sql_mart = """
    WITH cs AS (
        SELECT DISTINCT ca.descendant_concept_id AS concept_id
        FROM vocab.concept_ancestor AS ca
        WHERE ca.ancestor_concept_id = 201826
          AND ca.min_levels_of_separation <= 3
    )
    SELECT
        me.age_band_at_visit,
        COUNT(*) FILTER (WHERE me.is_30d_readmission) AS readm,
        COUNT(*) AS total,
        ROUND(
            COUNT(*) FILTER (WHERE me.is_30d_readmission)::numeric / NULLIF(COUNT(*), 0),
            4,
        ) AS rate,
        ROUND(AVG(mps.observation_days)::numeric / 365.25, 2) AS avg_years,
        CASE
            WHEN COUNT(*) = 0 THEN NULL
            ELSE COUNT(*) FILTER (WHERE me.is_30d_readmission)::numeric / COUNT(*)
        END AS safe_case
    FROM analytics_mart.mart_encounters AS me
    JOIN analytics_mart.mart_patient_summary AS mps
      ON mps.person_id = me.person_id
    JOIN cs
      ON cs.concept_id = me.visit_concept_id
    GROUP BY me.age_band_at_visit
    LIMIT 100
    """
    res_mart = validate_sql_ast(sql_mart, ablation=OrchestratorAblationConfig())
    assert res_mart.passed is True
    assert res_mart.uses_concept_ancestor is True
    assert res_mart.has_aggregation_or_limit is True
    assert DatabaseSchema.ANALYTICS_MART in res_mart.referenced_schemas
    assert DatabaseSchema.VOCAB in res_mart.referenced_schemas

    sql_drug = """
    SELECT
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mce.era_duration_days) AS median_days
    FROM analytics_mart.mart_clinical_eras AS mce
    JOIN analytics_mart.mart_drug_exposures AS mde
      ON mde.person_id = mce.person_id
    WHERE 1308216 = ANY(mde.all_ingredient_concept_ids)
    """
    assert validate_sql_ast(sql_drug, ablation=OrchestratorAblationConfig()).passed is True

    # Ablation #1 Arm A permits omop_cdm tables + vocab tables under clinicalprism_ablation1_ro.
    a1_ablation = OrchestratorAblationConfig(schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM)
    sql_omop = """
    SELECT COUNT(DISTINCT p.person_id) AS n
    FROM omop_cdm.person AS p
    JOIN vocab.concept AS c
      ON c.concept_id = p.gender_concept_id
    """
    res_omop = validate_sql_ast(sql_omop, ablation=a1_ablation)
    assert res_omop.passed is True
    assert DatabaseSchema.OMOP_CDM in res_omop.referenced_schemas

    # Even under A1 Arm A, synthea_raw and SELECT * on omop_cdm.measurement remain blocked!
    assert (
        validate_sql_ast("SELECT person_id FROM synthea_raw.patients", ablation=a1_ablation).passed
        is False
    )
    assert (
        validate_sql_ast("SELECT * FROM omop_cdm.measurement LIMIT 5", ablation=a1_ablation).passed
        is False
    )


# ---------------------------------------------------------------------------
# Frozen C6 Blocked-Schema Redaction Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "blocked_sql",
    [
        "SELECT person_id FROM synthea_raw.patients",
        'SELECT person_id FROM "synthea_raw".patients',
        "SELECT person_id FROM omop_cdm.person",
        'SELECT person_id FROM "omop_cdm".condition_occurrence',
    ],
)
def test_blocked_schema_emits_valid_frozen_c6_receipt(blocked_sql: str) -> None:
    backend = MockExecutionBackend()
    gate = FourLayerSafetyGate(OrchestratorConfig(), backend)
    outcome = gate.execute_with_retries(blocked_sql, enforced_row_limit=5_000)

    assert outcome.succeeded is False
    assert len(outcome.receipts) == 1
    receipt = outcome.receipts[0]
    assert isinstance(receipt, SQLSafetyExecutionReceipt)
    assert receipt.ast_passed is False
    assert receipt.execution_succeeded is False
    assert receipt.query_hash == hashlib.sha256(blocked_sql.encode("utf-8")).hexdigest()
    assert receipt.failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR
    assert receipt.explain_plan is None
    assert receipt.cohort_sanity_status == CohortSanityStatus.SKIPPED
    assert any(
        "FORBIDDEN_SCHEMA" in v or "UNAUTHORIZED_SCHEMA" in v for v in receipt.ast_violations
    )
    assert "synthea_raw." not in receipt.sql_text.casefold()
    assert "omop_cdm." not in receipt.sql_text.casefold()
    assert backend.explain_calls == 0
    assert backend.execute_calls == 0


def test_sanitize_sql_preserves_omop_cdm_under_ablation1_ro() -> None:
    raw = (
        "SELECT p.person_id FROM omop_cdm.person AS p "
        "JOIN synthea_raw.patients AS s ON s.id = p.person_id"
    )
    sanitized = sanitize_sql_for_c6_receipt(
        raw, executed_role=PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
    )
    assert "omop_cdm.person" in sanitized
    assert "synthea_raw." not in sanitized


# ---------------------------------------------------------------------------
# Layer 3 EXPLAIN (FORMAT JSON) Plan-Shape Unit Tests
# ---------------------------------------------------------------------------


def test_layer3_explain_blocks_all_four_red_flags_even_without_schema_key() -> None:
    cfg = ExplainCostGateConfig(
        max_total_cost=250_000.0,
        max_nested_loop_rows=100_000,
        max_estimated_plan_rows=100_000,
        concept_seq_scan_row_floor=5_000,
    )

    # 1. Runaway Total Cost
    res_cost = analyze_explain_plan(
        {"Plan": {"Node Type": "Aggregate", "Total Cost": 400_000.0, "Plan Rows": 10}},
        explain_config=cfg,
        enforced_row_limit=5_000,
    )
    assert res_cost.passed is False
    assert any("RUNAWAY_TOTAL_COST" in r for r in res_cost.hard_rejections)

    # 2. Nested Loop Fanout
    res_nl = analyze_explain_plan(
        {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 50_000.0,
                "Plan Rows": 10,
                "Plans": [
                    {"Node Type": "Nested Loop", "Plan Rows": 250_000, "Total Cost": 45_000.0}
                ],
            }
        },
        explain_config=cfg,
        enforced_row_limit=5_000,
    )
    assert res_nl.passed is False
    assert any("NESTED_LOOP_OR_FANOUT_EXPLOSION" in r for r in res_nl.hard_rejections)

    # 3a. vocab.concept Seq Scan (without Schema key, matching real PG18 JSON)
    res_vocab = analyze_explain_plan(
        {
            "Plan": {
                "Node Type": "Limit",
                "Total Cost": 10_000.0,
                "Plan Rows": 100,
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "concept", "Plan Rows": 6_480_000}
                ],
            }
        },
        explain_config=cfg,
        enforced_row_limit=5_000,
    )
    assert res_vocab.passed is False
    assert any("VOCAB_SEQ_SCAN" in r for r in res_vocab.hard_rejections)

    # 3b. Large mart concept_id Seq Scan (without Schema key)
    res_mart_seq = analyze_explain_plan(
        {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 195_000.0,
                "Plan Rows": 1,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Parallel Aware": True,
                        "Relation Name": "mart_measurements",
                        "Plan Rows": 17_500,
                        "Filter": "(COALESCE(measurement_concept_id, 0) = 3004410)",
                    }
                ],
            }
        },
        explain_config=cfg,
        enforced_row_limit=5_000,
    )
    assert res_mart_seq.passed is False
    assert any("CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART" in r for r in res_mart_seq.hard_rejections)

    # 4. Un-aggregated, un-limited raw scan exceeding enforced_row_limit
    res_unbounded = analyze_explain_plan(
        {
            "Plan": {
                "Node Type": "Seq Scan",
                "Relation Name": "mart_conditions",
                "Total Cost": 5_000.0,
                "Plan Rows": 20_000,
            }
        },
        explain_config=cfg,
        enforced_row_limit=5_000,
    )
    assert res_unbounded.passed is False
    assert any(
        "MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN" in r for r in res_unbounded.hard_rejections
    )


def test_layer3_explain_treats_small_table_seq_scan_as_advisory_only() -> None:
    res = analyze_explain_plan(
        {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 500.0,
                "Plan Rows": 10,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "mart_patient_summary",
                        "Plan Rows": 11_804,
                    }
                ],
            }
        },
        explain_config=ExplainCostGateConfig(),
        enforced_row_limit=5_000,
    )
    assert res.passed is True
    assert not res.hard_rejections
    assert any("BENIGN_SMALL_TABLE_SEQ_SCAN" in w for w in res.advisory_warnings)


# ---------------------------------------------------------------------------
# Layer 4 Semantic Sanity, Reflective Retry Loop & Ablation #3 Arms
# ---------------------------------------------------------------------------


def test_layer4_sanity_distinguishes_silent_mismatch_from_legitimate_narrow_zero_cohort() -> None:
    c4_dm = _make_concept_set(matched_persons=1200, include_descendants=True)
    sql_no_ancestor = (
        "SELECT COUNT(DISTINCT person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions WHERE condition_concept_id = 201826"
    )
    ast_no_anc = validate_sql_ast(sql_no_ancestor, ablation=OrchestratorAblationConfig())
    empty_res = TabularResultSet(
        column_names=("patient_count",),
        rows=((0,),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    plan_single = AnalyticalQueryPlan(
        plan_mode=PlanMode.COHORT_PREVALENCE,
        analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
        target_tables=("analytics_mart.mart_conditions",),
        enforced_row_limit=5_000,
        is_unconstrained_single_cohort=True,
    )
    failed = run_semantic_sanity_check(
        empty_res,
        ast_result=ast_no_anc,
        concept_sets=(c4_dm,),
        query_plan=plan_single,
    )
    assert failed.status == CohortSanityStatus.FAILED
    assert failed.failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY

    # Multi-constraint narrow query WITH proper concept_ancestor expansion -> WARNING (accepted)
    sql_with_ancestor = """
    WITH cs AS (
        SELECT DISTINCT ca.descendant_concept_id AS concept_id
        FROM vocab.concept_ancestor AS ca
        WHERE ca.ancestor_concept_id = 201826
    )
    SELECT COUNT(DISTINCT mc.person_id) AS patient_count
    FROM analytics_mart.mart_conditions AS mc
    JOIN cs ON cs.concept_id = mc.condition_concept_id
    WHERE mc.age_at_onset >= 95
    """
    ast_anc = validate_sql_ast(sql_with_ancestor, ablation=OrchestratorAblationConfig())
    plan_multi = AnalyticalQueryPlan(
        plan_mode=PlanMode.COHORT_PREVALENCE,
        analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
        target_tables=("analytics_mart.mart_conditions",),
        enforced_row_limit=5_000,
        is_unconstrained_single_cohort=False,
    )
    warn = run_semantic_sanity_check(
        empty_res,
        ast_result=ast_anc,
        concept_sets=(c4_dm,),
        query_plan=plan_multi,
    )
    assert warn.status == CohortSanityStatus.WARNING
    assert warn.failure_bucket is None


def test_layer4_detects_all_null_nan_and_mixed_unit_measurement_collapse() -> None:
    c4_hba1c = _make_concept_set(
        concept_set_id="cs-hba1c",
        entity_span="hba1c",
        domain=OMOPDomain.MEASUREMENT,
        concept_id=3004410,
        matched_persons=900,
        dominant_unit_concept_id=8554,
        unit_homogeneity_flag=False,
    )
    sql_unfiltered = """
    SELECT AVG(mm.value_as_number) AS mean_hba1c
    FROM analytics_mart.mart_measurements AS mm
    WHERE mm.measurement_concept_id = 3004410
    """
    ast_res = validate_sql_ast(sql_unfiltered, ablation=OrchestratorAblationConfig())
    all_null = TabularResultSet(
        column_names=("mean_hba1c",),
        rows=((None,),),
        row_count=1,
        enforced_row_limit=5_000,
    )
    res_null = run_semantic_sanity_check(
        all_null,
        ast_result=ast_res,
        concept_sets=(c4_hba1c,),
        query_plan=None,
    )
    assert res_null.status == CohortSanityStatus.FAILED
    assert any("ALL_NULL_METRIC_COLLAPSE" in d for d in res_null.diagnostics)
    assert any("MIXED_UNIT_COLLAPSE" in d for d in res_null.diagnostics)


def test_reflective_retry_recovers_on_attempt_2_and_exhausts_at_attempt_3() -> None:
    c4_dm = _make_concept_set(matched_persons=800, include_descendants=True)
    plan_single = AnalyticalQueryPlan(
        plan_mode=PlanMode.COHORT_PREVALENCE,
        analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
        target_tables=("analytics_mart.mart_conditions",),
        enforced_row_limit=5_000,
        is_unconstrained_single_cohort=True,
    )
    bad_sql = "SELECT * FROM analytics_mart.mart_conditions"
    good_sql = """
    WITH cs AS (
        SELECT DISTINCT ca.descendant_concept_id AS concept_id
        FROM vocab.concept_ancestor AS ca
        WHERE ca.ancestor_concept_id = 201826
    )
    SELECT COUNT(DISTINCT mc.person_id) AS patient_count
    FROM analytics_mart.mart_conditions AS mc
    JOIN cs ON cs.concept_id = mc.condition_concept_id
    """

    backend = MockExecutionBackend(
        plans=[_clean_explain_plan()],
        results=[
            TabularResultSet(
                column_names=("patient_count",),
                rows=((800,),),
                row_count=1,
                enforced_row_limit=5_000,
            )
        ],
    )
    gate = FourLayerSafetyGate(OrchestratorConfig(), backend)
    outcome = gate.execute_with_retries(
        bad_sql,
        enforced_row_limit=5_000,
        concept_sets=(c4_dm,),
        query_plan=plan_single,
        refiner=lambda _prev, _diag: good_sql,
    )
    assert outcome.succeeded is True
    assert len(outcome.receipts) == 2
    assert outcome.receipts[0].failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR
    assert outcome.receipts[1].execution_succeeded is True
    assert outcome.receipts[1].cohort_sanity_status == CohortSanityStatus.PASSED

    # Max-3 exhaustion with 3 distinct failing SQL queries -> Attempt 3 emits UNRECOVERABLE
    bad_backend = MockExecutionBackend(
        plans=[_clean_explain_plan()],
        results=[
            TabularResultSet(
                column_names=("patient_count",),
                rows=((0,),),
                row_count=1,
                enforced_row_limit=5_000,
            )
        ],
    )
    gate_exhaust = FourLayerSafetyGate(OrchestratorConfig(), bad_backend)
    exhausted = gate_exhaust.execute_with_retries(
        good_sql,
        enforced_row_limit=5_000,
        concept_sets=(c4_dm,),
        query_plan=plan_single,
        refiner=lambda prev, diag: f"{prev}\n-- retry_{diag.attempt_number}",
    )
    assert exhausted.succeeded is False
    assert len(exhausted.receipts) == 3
    assert exhausted.receipts[0].failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY
    assert exhausted.receipts[1].failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY
    assert exhausted.receipts[2].failure_bucket == SQLFailureBucket.UNRECOVERABLE_AFTER_MAX_RETRIES
    assert exhausted.terminal_root_cause_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY

    # Anti-stall guard (HIGH-05): identical SQL from refiner stops early at Attempt 1
    stalled = gate_exhaust.execute_with_retries(
        good_sql,
        enforced_row_limit=5_000,
        concept_sets=(c4_dm,),
        query_plan=plan_single,
        refiner=lambda prev, _diag: prev,
    )
    assert stalled.succeeded is False
    assert len(stalled.receipts) == 1
    assert stalled.receipts[0].failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY


def test_ablation3_arm_a_and_arm_b_skip_layers_3_and_4_correctly() -> None:
    sql_ok = "SELECT COUNT(*) AS n FROM analytics_mart.mart_patient_summary"
    backend = MockExecutionBackend(
        plans=[_clean_explain_plan()],
        results=[
            TabularResultSet(
                column_names=("n",),
                rows=((11804,),),
                row_count=1,
                enforced_row_limit=5_000,
            )
        ],
    )

    for arm in (
        SafetyGateArm.ARM_A_SINGLE_SHOT,
        SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
    ):
        cfg = OrchestratorConfig(ablation=OrchestratorAblationConfig(safety_arm=arm))
        gate = FourLayerSafetyGate(cfg, backend)
        out = gate.execute_with_retries(sql_ok, enforced_row_limit=5_000)
        assert out.succeeded is True
        assert out.receipts[0].explain_plan is None
        assert out.receipts[0].cohort_sanity_status == CohortSanityStatus.SKIPPED
    assert backend.explain_calls == 0

    # Arm A single-shot stops after 1 attempt without UNRECOVERABLE_AFTER_MAX_RETRIES
    arm_a_cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(safety_arm=SafetyGateArm.ARM_A_SINGLE_SHOT)
    )
    arm_a_gate = FourLayerSafetyGate(arm_a_cfg, backend)
    arm_a_fail = arm_a_gate.execute_with_retries(
        "DELETE FROM analytics_mart.mart_conditions",
        enforced_row_limit=5_000,
        refiner=lambda _p, _d: sql_ok,
    )
    assert arm_a_fail.succeeded is False
    assert len(arm_a_fail.receipts) == 1
    assert arm_a_fail.receipts[0].failure_bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR


@pytest.mark.parametrize(
    "sql_text",
    [
        "SELECT table_to_xml_and_xmlschema('vocab.vocabulary'::regclass, true, false, '')",
        "SELECT schema_to_xml('vocab', true, false, '')",
        "SELECT database_to_xml(true, false, '')",
        "SELECT cursor_to_xml('c', 1, true, false, '')",
        "SELECT xpath('/a', '<a/>'::xml)",
        "SELECT 'vocab.concept'::regclass",
        "SELECT 'int4'::regtype",
        "SELECT 'clinicalprism_ro'::regrole",
        "SELECT to_regclass('vocab.concept')",
        "SELECT to_regproc('pg_sleep')",
        "SELECT CURRENT_USER",
        "SELECT SESSION_USER",
        "SELECT USER",
        "SELECT CURRENT_ROLE",
        "SELECT CURRENT_CATALOG",
        "SELECT CURRENT_SCHEMA",
        "SELECT current_database()",
        "SELECT current_schemas(true)",
        "SELECT version()",
        "SELECT inet_server_addr()",
        "SELECT inet_client_port()",
        "SELECT has_table_privilege('analytics_mart.mart_conditions', 'SELECT')",
        "SELECT has_schema_privilege('vocab', 'USAGE')",
        "SELECT has_function_privilege('version()', 'EXECUTE')",
    ],
)
def test_critical01_blocks_xml_oid_casts_and_session_catalog_functions_all_arms(
    sql_text: str,
) -> None:
    for arm in (
        SafetyGateArm.ARM_A_SINGLE_SHOT,
        SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
    ):
        ablation = OrchestratorAblationConfig(safety_arm=arm)
        res = validate_sql_ast(sql_text, ablation=ablation)
        assert res.passed is False, f"{arm.value} failed to block: {sql_text}"
        assert res.security_violations


def test_high01_division_and_modulo_zero_guard_bypasses_rejected() -> None:
    ablation = OrchestratorAblationConfig()
    unsafe_queries = [
        # Inverted CASE polarity (divides inside WHEN x = 0 branch!)
        "SELECT CASE WHEN mps.observation_days = 0 THEN 100.0 / mps.observation_days ELSE 0 END "
        "FROM analytics_mart.mart_patient_summary AS mps",
        # CASE checks unrelated column
        "SELECT CASE WHEN mps.age_years > 0 THEN 100.0 / mps.observation_days ELSE 0 END "
        "FROM analytics_mart.mart_patient_summary AS mps",
        # COALESCE fallback evaluates to 0
        "SELECT 100.0 / COALESCE(NULLIF(mps.observation_days, 0), 0) "
        "FROM analytics_mart.mart_patient_summary AS mps",
        # COALESCE fallback is another unguarded column
        "SELECT 100.0 / COALESCE(NULLIF(mps.observation_days, 0), mps.age_years) "
        "FROM analytics_mart.mart_patient_summary AS mps",
        # PostgreSQL div() and modulo % / mod() without zero-guard
        "SELECT div(100, mps.observation_days) FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT 100 % mps.observation_days FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT mod(100, mps.observation_days) FROM analytics_mart.mart_patient_summary AS mps",
    ]
    for q in unsafe_queries:
        res = validate_sql_ast(q, ablation=ablation)
        assert res.passed is False, f"Expected division/modulo rejection for: {q}"
        assert any("UNGUARDED_DIVISION_MISSING_NULLIF" in v for v in res.hygiene_violations)

    safe_queries = [
        "SELECT CASE WHEN mps.observation_days <> 0 THEN 100.0 / mps.observation_days ELSE 0 END "
        "FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT CASE WHEN mps.observation_days = 0 THEN NULL ELSE 100.0 / mps.observation_days END "
        "FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT 100.0 / COALESCE(NULLIF(mps.observation_days, 0), 1) "
        "FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT div(100, NULLIF(mps.observation_days, 0)) "
        "FROM analytics_mart.mart_patient_summary AS mps",
        "SELECT mod(100, NULLIF(mps.observation_days, 0)) "
        "FROM analytics_mart.mart_patient_summary AS mps",
    ]
    for q in safe_queries:
        res = validate_sql_ast(q, ablation=ablation)
        assert res.passed is True, f"Valid guarded division rejected: {res.violations}"


def test_high02_recursive_cte_3part_catalog_generate_series_and_composite_row() -> None:
    for arm in (
        SafetyGateArm.ARM_A_SINGLE_SHOT,
        SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
    ):
        ablation = OrchestratorAblationConfig(safety_arm=arm)
        rec = validate_sql_ast(
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 5) "
            "SELECT n FROM r",
            ablation=ablation,
        )
        assert rec.passed is False
        assert any("FORBIDDEN_RECURSIVE_CTE" in v for v in rec.security_violations)

        cat = validate_sql_ast(
            "SELECT mps.person_id FROM otherdb.analytics_mart.mart_patient_summary AS mps",
            ablation=ablation,
        )
        assert cat.passed is False
        assert any("FORBIDDEN_CATALOG_REFERENCE" in v for v in cat.security_violations)

        gs = validate_sql_ast("SELECT gs FROM generate_series(1, 1000) AS gs", ablation=ablation)
        assert gs.passed is False
        assert any("FORBIDDEN_TABLE_FUNCTION" in v for v in gs.security_violations)

    # Composite whole-row projections on large event marts rejected in Arm C
    arm_c = OrchestratorAblationConfig()
    for q in (
        "SELECT mc FROM analytics_mart.mart_conditions AS mc LIMIT 10",
        "SELECT row_to_json(mc) FROM analytics_mart.mart_conditions AS mc LIMIT 10",
        "SELECT to_jsonb(mc) FROM analytics_mart.mart_conditions AS mc LIMIT 10",
        "SELECT to_json(mc) FROM analytics_mart.mart_conditions AS mc LIMIT 10",
    ):
        res = validate_sql_ast(q, ablation=arm_c)
        assert res.passed is False, f"Expected composite row rejection: {q}"
        assert any("COMPOSITE_ROW_PROJECTION_ON_LARGE_MART" in v for v in res.hygiene_violations)


def test_medium03_comment_separated_schema_redaction_preserves_query_hash() -> None:
    raw = "SELECT * FROM synthea_raw/*bypass*/.patients"
    res = validate_sql_ast(raw, ablation=OrchestratorAblationConfig())
    assert res.passed is False
    assert "synthea_raw" not in res.sanitized_sql_for_c6.casefold()
    assert "[REDACTED_FORBIDDEN_SCHEMA]." in res.sanitized_sql_for_c6
    # Validate C6 Pydantic parity on comment-obfuscated blocked SQL
    receipt = SQLSafetyExecutionReceipt(
        receipt_id="c6-comment-test",
        attempt_number=1,
        sql_text=res.sanitized_sql_for_c6,
        query_hash=res.query_hash,
        executed_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        referenced_schemas=res.referenced_schemas,
        referenced_tables=res.referenced_tables,
        ast_passed=False,
        ast_violations=res.violations,
        cohort_sanity_status=CohortSanityStatus.SKIPPED,
        failure_bucket=SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR,
        execution_succeeded=False,
        enforced_row_limit=5_000,
        row_count=0,
        elapsed_ms=0.5,
    )
    assert receipt.ast_passed is False


def test_critical02_and_medium02_non_sargable_concept_id_and_unlimited_unique_blocked() -> None:
    arm_c = OrchestratorAblationConfig()
    for q in (
        "SELECT COUNT(DISTINCT mc.person_id) FROM analytics_mart.mart_conditions AS mc "
        "WHERE COALESCE(mc.condition_concept_id, 0) = 201826",
        "SELECT COUNT(DISTINCT mc.person_id) FROM analytics_mart.mart_conditions AS mc "
        "WHERE mc.condition_concept_id + 0 = 201826",
        "SELECT COUNT(DISTINCT mc.person_id) FROM analytics_mart.mart_conditions AS mc "
        "WHERE mc.condition_concept_id::text = '201826'",
    ):
        res = validate_sql_ast(q, ablation=arm_c)
        assert res.passed is False
        assert any("NON_SARGABLE_CONCEPT_ID_FILTER" in v for v in res.hygiene_violations)

    # Layer 3: low-row Seq Scan on mart_conditions with concept_id Filter STILL hard-blocked!
    low_row_seq_plan = {
        "Plan": {
            "Node Type": "Aggregate",
            "Total Cost": 5545.99,
            "Plan Rows": 1,
            "Plans": [
                {
                    "Node Type": "Seq Scan",
                    "Relation Name": "mart_conditions",
                    "Filter": "(COALESCE(condition_concept_id, 0) = 201826)",
                    "Total Cost": 5500.0,
                    "Plan Rows": 1034,
                }
            ],
        }
    }
    checked = analyze_explain_plan(
        low_row_seq_plan,
        explain_config=ExplainCostGateConfig(),
        enforced_row_limit=5_000,
    )
    assert checked.passed is False
    assert any("CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART" in r for r in checked.hard_rejections)

    # MEDIUM-02: Un-limited SELECT DISTINCT (Unique) returning > enforced_row_limit blocked!
    unique_plan = {
        "Plan": {
            "Node Type": "Unique",
            "Total Cost": 45000.0,
            "Plan Rows": 25_000,
            "Plans": [
                {
                    "Node Type": "Sort",
                    "Total Cost": 42000.0,
                    "Plan Rows": 25_000,
                }
            ],
        }
    }
    checked_u = analyze_explain_plan(
        unique_plan,
        explain_config=ExplainCostGateConfig(),
        enforced_row_limit=5_000,
    )
    assert checked_u.passed is False
    assert any("MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN" in r for r in checked_u.hard_rejections)


def test_high03_high04_and_low01_nan_unit_lock_aliases_zero_spine_and_autoload() -> None:
    # LOW-01: OrchestratorConfig() auto-loads calibrated thresholds from manifest
    cfg = OrchestratorConfig()
    assert cfg.explain.max_total_cost >= 250_000.0

    # HIGH-03: non_finite_columns triggers Layer 4 EMPTY_OR_NULL_ANOMALY (never SYNTAX error)
    sql_ok = "SELECT COUNT(*) AS n FROM analytics_mart.mart_patient_summary"
    ast_ok = validate_sql_ast(sql_ok, ablation=OrchestratorAblationConfig())
    nf_result = TabularResultSet(
        column_names=("avg",),
        rows=((None,),),
        row_count=1,
        enforced_row_limit=5_000,
        non_finite_columns=("avg",),
    )
    sanity_nf = run_semantic_sanity_check(
        nf_result, ast_result=ast_ok, concept_sets=(), query_plan=None
    )
    assert sanity_nf.status == CohortSanityStatus.FAILED
    assert sanity_nf.failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY
    assert any("NAN_OR_INF_COLLAPSE" in d for d in sanity_nf.diagnostics)

    # HIGH-04: unit_concept_id IS NOT NULL must NOT satisfy unit lock; exact `avg`/`median` checked
    c4_hba1c = _make_concept_set(
        concept_id=3004410,
        domain=OMOPDomain.MEASUREMENT,
        dominant_unit_concept_id=8554,
        matched_persons=5_000,
    )
    sql_is_not_null = (
        "SELECT AVG(mm.value_as_number) AS avg, "
        "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median "
        "FROM analytics_mart.mart_measurements AS mm "
        "WHERE mm.unit_concept_id IS NOT NULL"
    )
    ast_inn = validate_sql_ast(sql_is_not_null, ablation=OrchestratorAblationConfig())
    assert ast_inn.filters_unit_concept_id is False
    res_inn = run_semantic_sanity_check(
        TabularResultSet(
            column_names=("avg", "median"),
            rows=((None, None),),
            row_count=1,
            enforced_row_limit=5_000,
        ),
        ast_result=ast_inn,
        concept_sets=(c4_hba1c,),
        query_plan=None,
    )
    assert res_inn.status == CohortSanityStatus.FAILED
    assert any("MIXED_UNIT_COLLAPSE" in d for d in res_inn.diagnostics)
    assert any("ALL_NULL_METRIC_COLLAPSE" in d for d in res_inn.diagnostics)

    sql_locked = (
        "SELECT AVG(mm.value_as_number) AS avg "
        "FROM analytics_mart.mart_measurements AS mm "
        "WHERE mm.unit_concept_id = 8554"
    )
    assert validate_sql_ast(
        sql_locked, ablation=OrchestratorAblationConfig()
    ).filters_unit_concept_id

    # HIGH-04: multi-row temporal spine whose numerator counts sum to 0 -> EMPTY_OR_NULL_ANOMALY
    c4_dm = _make_concept_set(matched_persons=800, include_descendants=True)
    zero_spine = TabularResultSet(
        column_names=("year_month", "affected_persons", "active_person_count", "rate_per_1000"),
        rows=(
            ("2025-01", 0, 11000, 0.0),
            ("2025-02", 0, 10900, 0.0),
        ),
        row_count=2,
        enforced_row_limit=5_000,
    )
    res_spine = run_semantic_sanity_check(
        zero_spine,
        ast_result=ast_ok,
        concept_sets=(c4_dm,),
        query_plan=AnalyticalQueryPlan(
            plan_mode=PlanMode.TEMPORAL_TREND,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            target_tables=("analytics_mart.mart_conditions",),
            enforced_row_limit=5_000,
            is_unconstrained_single_cohort=True,
        ),
    )
    assert res_spine.status == CohortSanityStatus.FAILED
    assert res_spine.failure_bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY
