"""Live read-only PG18 EXPLAIN (FORMAT JSON) calibration suite for Layer 3 (Milestone M4)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.contracts import ExplainPlanSummary
from engine.orchestrator.config import (
    M4_CALIBRATION_MANIFEST_PATH,
    ExplainCostGateConfig,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SafetyGateArm,
)
from engine.orchestrator.safety_gate import (
    ExecutionBackend,
    PostgresExecutionBackend,
    analyze_explain_plan,
    validate_sql_ast,
)


@dataclass(frozen=True, slots=True)
class CalibrationQuerySpec:
    """Single canonical or synthetic pathological SQL benchmark for Layer 3 calibration."""

    query_name: str
    category: str  # "canonical" | "pathological"
    enforced_row_limit: int
    description: str
    sql_text: str


@dataclass(frozen=True, slots=True)
class CalibrationQueryMeasurement:
    """Measured live PG18 EXPLAIN (FORMAT JSON) output and Layer 3 verdict."""

    query_name: str
    category: str
    ast_passed: bool
    top_total_cost: float
    estimated_rows: int
    plan_warnings: tuple[str, ...]
    hard_rejections: tuple[str, ...]
    advisory_warnings: tuple[str, ...]
    layer3_verdict: str  # "PASS" | "BLOCK"


@dataclass(frozen=True, slots=True)
class ExplainCalibrationReport:
    """Full Layer 3 calibration artifact written to manifests/m4_explain_calibration.json."""

    calibrated_at: str
    role: str
    calibrated_thresholds: ExplainCostGateConfig
    canonical_max_cost: float
    canonical_max_rows: int
    pathological_min_cost: float | None
    measurements: tuple[CalibrationQueryMeasurement, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "calibrated_at": self.calibrated_at,
            "role": self.role,
            "calibrated_thresholds": asdict(self.calibrated_thresholds),
            "canonical_max_cost": self.canonical_max_cost,
            "canonical_max_rows": self.canonical_max_rows,
            "pathological_min_cost": self.pathological_min_cost,
            "measurements": [asdict(m) for m in self.measurements],
        }


CALIBRATION_QUERIES: tuple[CalibrationQuerySpec, ...] = (
    CalibrationQuerySpec(
        query_name="canonical_t1_active_condition_era_prevalence",
        category="canonical",
        enforced_row_limit=5_000,
        description=(
            "Monthly active Type 2 Diabetes condition era period prevalence per 1,000 active "
            "persons via PG18 range_agg(daterange) overlap (2020+)."
        ),
        sql_text="""
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 201826
),
monthly_denom AS (
    SELECT
        ptm.year_month,
        ptm.month_start_date,
        ptm.month_end_date,
        SUM(ptm.active_person_count) AS active_person_count
    FROM analytics_mart.mart_person_time_monthly AS ptm
    WHERE ptm.month_start_date >= DATE '2020-01-01'
    GROUP BY ptm.year_month, ptm.month_start_date, ptm.month_end_date
),
qualifying_eras AS MATERIALIZED (
    SELECT
        mce.person_id,
        range_agg(daterange(mce.era_start_date, mce.era_end_date, '[]')) AS active_ranges
    FROM analytics_mart.mart_clinical_eras AS mce
    JOIN cs_cond AS cs
      ON cs.concept_id = mce.era_concept_id
    WHERE mce.era_domain = 'Condition'
      AND mce.era_end_date >= DATE '2020-01-01'
    GROUP BY mce.person_id
),
monthly_num AS (
    SELECT
        md.month_start_date,
        COUNT(DISTINCT qe.person_id) AS affected_persons
    FROM monthly_denom AS md
    JOIN qualifying_eras AS qe
      ON qe.active_ranges && daterange(md.month_start_date, md.month_end_date, '[]')
    GROUP BY md.month_start_date
)
SELECT
    md.year_month,
    COALESCE(mn.affected_persons, 0) AS affected_persons,
    md.active_person_count,
    ROUND(
        (COALESCE(mn.affected_persons, 0)::numeric * 1000.0)
        / NULLIF(md.active_person_count, 0),
        3
    ) AS prevalence_per_1000
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn
  ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month DESC
LIMIT 120
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t1_new_onset_condition_incidence",
        category="canonical",
        enforced_row_limit=5_000,
        description="New-onset Essential Hypertension incidence per 1,000 person-years.",
        sql_text="""
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 320128
),
first_onset AS (
    SELECT
        mc.person_id,
        MIN(mc.condition_start_date) AS first_onset_date
    FROM analytics_mart.mart_conditions AS mc
    JOIN cs_cond AS cs
      ON cs.concept_id = mc.condition_concept_id
    WHERE mc.is_within_observation_period = TRUE
    GROUP BY mc.person_id
),
denom AS (
    SELECT SUM(ptm.active_person_years) AS total_person_years
    FROM analytics_mart.mart_person_time_monthly AS ptm
)
SELECT
    COUNT(DISTINCT fo.person_id) AS incident_patients,
    ROUND(d.total_person_years, 2) AS total_person_years,
    ROUND(
        (COUNT(DISTINCT fo.person_id)::numeric * 1000.0)
        / NULLIF(d.total_person_years, 0),
        3
    ) AS incidence_per_1000_py
FROM first_onset AS fo
JOIN denom AS d
  ON TRUE
GROUP BY d.total_person_years
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t1_latest_measurement_hba1c",
        category="canonical",
        enforced_row_limit=5_000,
        description="Unit-locked latest HbA1c measurement summary across patients.",
        sql_text="""
WITH cs_meas AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 3004410
)
SELECT
    mm.unit_concept_id,
    mm.unit_name,
    COUNT(DISTINCT mm.person_id) AS patient_count,
    ROUND(AVG(mm.value_as_number)::numeric, 2) AS mean_value,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM analytics_mart.mart_measurements AS mm
JOIN cs_meas AS cs
  ON cs.concept_id = mm.measurement_concept_id
WHERE mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL
  AND mm.unit_concept_id = 8554
GROUP BY mm.unit_concept_id, mm.unit_name
LIMIT 100
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t1_multi_ingredient_drug_exposure",
        category="canonical",
        enforced_row_limit=5_000,
        description=(
            "Multi-ingredient safe RxNorm Lisinopril exposure summary via concept_ancestor."
        ),
        sql_text="""
WITH cs_drug AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 1308216
)
SELECT
    mps.gender_concept_id,
    mps.gender_name,
    COUNT(DISTINCT mde.person_id) AS exposed_patient_count,
    COUNT(*) AS exposure_count
FROM analytics_mart.mart_drug_exposures AS mde
JOIN cs_drug AS cs
  ON cs.concept_id = mde.drug_concept_id
JOIN analytics_mart.mart_patient_summary AS mps
  ON mps.person_id = mde.person_id
GROUP BY mps.gender_concept_id, mps.gender_name
ORDER BY exposed_patient_count DESC
LIMIT 100
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t1_inpatient_30d_readmission_rate",
        category="canonical",
        enforced_row_limit=5_000,
        description="30-day inpatient readmission rate stratified by age_band_at_visit.",
        sql_text="""
SELECT
    me.age_band_at_visit,
    COUNT(*) FILTER (WHERE me.is_30d_readmission) AS readmission_count,
    COUNT(*) AS inpatient_visit_count,
    ROUND(
        (COUNT(*) FILTER (WHERE me.is_30d_readmission)::numeric * 100.0)
        / NULLIF(COUNT(*), 0),
        2
    ) AS readmission_rate_pct
FROM analytics_mart.mart_encounters AS me
WHERE me.visit_concept_id = 9201
GROUP BY me.age_band_at_visit
ORDER BY me.age_band_at_visit
LIMIT 50
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t1_procedure_depth3_parity",
        category="canonical",
        enforced_row_limit=5_000,
        description="Procedure patient count enforcing M3 ADR-0004 min_levels_of_separation <= 3.",
        sql_text="""
WITH cs_proc AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 4038495
      AND ca.min_levels_of_separation <= 3
)
SELECT
    COUNT(DISTINCT mp.person_id) AS patient_count,
    COUNT(*) AS procedure_count
FROM analytics_mart.mart_procedures AS mp
JOIN cs_proc AS cs
  ON cs.concept_id = mp.procedure_concept_id
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="canonical_t2_two_arm_measurement_extract",
        category="canonical",
        enforced_row_limit=50_000,
        description="Tier 2 unit-locked patient-level measurement + demographic extract (50K cap).",
        sql_text="""
WITH cs_meas AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 3004410
)
SELECT
    mm.person_id,
    mps.age_years,
    mps.gender_concept_id,
    mps.gender_name,
    mm.measurement_concept_id,
    mm.measurement_name,
    mm.measurement_date,
    mm.value_as_number,
    mm.unit_concept_id,
    mm.unit_name
FROM analytics_mart.mart_measurements AS mm
JOIN cs_meas AS cs
  ON cs.concept_id = mm.measurement_concept_id
JOIN analytics_mart.mart_patient_summary AS mps
  ON mps.person_id = mm.person_id
WHERE mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL
  AND mm.unit_concept_id = 8554
ORDER BY mm.person_id
LIMIT 50000
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="pathological_undeduplicated_concept_ancestor_fanout",
        category="pathological",
        enforced_row_limit=5_000,
        description=(
            "Un-deduplicated concept_ancestor join across all Condition ancestors "
            "causing Nested Loop fanout."
        ),
        sql_text="""
SELECT
    mc.person_id,
    COUNT(*) AS fanout_rows
FROM analytics_mart.mart_conditions AS mc
JOIN vocab.concept_ancestor AS ca
  ON ca.descendant_concept_id = mc.condition_concept_id
JOIN vocab.concept AS c
  ON c.concept_id = ca.ancestor_concept_id
WHERE c.domain_id = 'Condition'
GROUP BY mc.person_id
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="pathological_function_wrapped_concept_id_seq_scan",
        category="pathological",
        enforced_row_limit=5_000,
        description="Non-sargable COALESCE(measurement_concept_id, 0) forcing 6.46M-row Seq Scan.",
        sql_text="""
SELECT COUNT(DISTINCT mm.person_id) AS patient_count
FROM analytics_mart.mart_measurements AS mm
WHERE COALESCE(mm.measurement_concept_id, 0) = 3004410
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="pathological_function_wrapped_condition_concept_id_seq_scan",
        category="pathological",
        enforced_row_limit=5_000,
        description=(
            "Non-sargable COALESCE(condition_concept_id, 0) forcing Seq Scan on mart_conditions "
            "(verifies unconditional CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART regardless of Plan Rows)."
        ),
        sql_text="""
SELECT COUNT(DISTINCT mc.person_id) AS patient_count
FROM analytics_mart.mart_conditions AS mc
WHERE COALESCE(mc.condition_concept_id, 0) = 201826
""".strip(),
    ),
    CalibrationQuerySpec(
        query_name="pathological_unlimited_raw_event_mart_scan",
        category="pathological",
        enforced_row_limit=5_000,
        description="Un-aggregated, un-limited raw scan over 6.46M-row mart_measurements.",
        sql_text="""
SELECT
    mm.person_id,
    mm.measurement_concept_id,
    mm.value_as_number
FROM analytics_mart.mart_measurements AS mm
WHERE mm.value_as_number > 0
""".strip(),
    ),
)


def derive_calibrated_thresholds(
    raw_results: list[tuple[CalibrationQuerySpec, ExplainPlanSummary]],
) -> ExplainCostGateConfig:
    """Compute calibrated Layer 3 thresholds separating canonical vs pathological plans."""
    canonical_costs = [
        summary.top_total_cost for spec, summary in raw_results if spec.category == "canonical"
    ]
    canonical_rows = [
        summary.estimated_rows for spec, summary in raw_results if spec.category == "canonical"
    ]
    max_canonical_cost = max(canonical_costs, default=10_000.0)
    max_canonical_rows = max(canonical_rows, default=10_000)

    # Keep comfortable safety margin above canonical maxima while cleanly blocking runaway scans.
    max_total_cost = float(
        max(120_000.0, math.ceil((max_canonical_cost * 1.45) / 10_000.0) * 10_000.0)
    )
    max_rows = int(max(100_000, math.ceil((max_canonical_rows * 2.0) / 10_000.0) * 10_000))
    return ExplainCostGateConfig(
        max_total_cost=max_total_cost,
        max_nested_loop_rows=max_rows,
        max_estimated_plan_rows=max_rows,
        concept_seq_scan_row_floor=5_000,
    )


def run_live_explain_calibration(
    *,
    config: OrchestratorConfig | None = None,
    backend: ExecutionBackend | None = None,
    output_path: Path | None = None,
    write_manifest: bool = False,
) -> ExplainCalibrationReport:
    """Execute the 10-query read-only EXPLAIN (FORMAT JSON) calibration suite."""
    cfg = config or OrchestratorConfig()
    owns_backend = backend is None
    exec_backend = backend or PostgresExecutionBackend(cfg)
    try:
        exec_backend.verify_session_perimeter()
        raw_plans: list[tuple[CalibrationQuerySpec, bool, dict[str, Any], ExplainPlanSummary]] = []
        security_only_ablation = OrchestratorAblationConfig(
            schema_arm=cfg.ablation.schema_arm,
            safety_arm=SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        )
        for spec in CALIBRATION_QUERIES:
            # Canonical queries must pass full Arm C AST (security + hygiene). Pathological probes
            # are checked with security-only AST so Layer 3 EXPLAIN is independently exercised.
            check_ablation = (
                cfg.ablation if spec.category == "canonical" else security_only_ablation
            )
            ast_res = validate_sql_ast(spec.sql_text, ablation=check_ablation)
            if not ast_res.passed:
                raise RuntimeError(
                    f"Calibration query {spec.query_name!r} failed Layer 1 AST: "
                    f"{ast_res.violations}"
                )
            raw_plan = exec_backend.explain_json(ast_res.raw_sql)
            prelim = analyze_explain_plan(
                raw_plan,
                explain_config=cfg.explain,
                enforced_row_limit=spec.enforced_row_limit,
            )
            raw_plans.append((spec, ast_res.passed, raw_plan, prelim.summary))

        calibrated_cfg = derive_calibrated_thresholds(
            [(spec, summary) for spec, _, _, summary in raw_plans]
        )

        measurements: list[CalibrationQueryMeasurement] = []
        for spec, ast_passed, raw_plan, _ in raw_plans:
            checked = analyze_explain_plan(
                raw_plan,
                explain_config=calibrated_cfg,
                enforced_row_limit=spec.enforced_row_limit,
            )
            measurements.append(
                CalibrationQueryMeasurement(
                    query_name=spec.query_name,
                    category=spec.category,
                    ast_passed=ast_passed,
                    top_total_cost=checked.summary.top_total_cost,
                    estimated_rows=checked.summary.estimated_rows,
                    plan_warnings=checked.summary.plan_warnings,
                    hard_rejections=checked.hard_rejections,
                    advisory_warnings=checked.advisory_warnings,
                    layer3_verdict="PASS" if checked.passed else "BLOCK",
                )
            )

        canonical_costs = [m.top_total_cost for m in measurements if m.category == "canonical"]
        canonical_rows = [m.estimated_rows for m in measurements if m.category == "canonical"]
        pathological_costs = [
            m.top_total_cost for m in measurements if m.category == "pathological"
        ]

        report = ExplainCalibrationReport(
            calibrated_at=datetime.now(UTC).isoformat(),
            role=cfg.ablation.effective_role.value,
            calibrated_thresholds=calibrated_cfg,
            canonical_max_cost=max(canonical_costs, default=0.0),
            canonical_max_rows=max(canonical_rows, default=0),
            pathological_min_cost=min(pathological_costs) if pathological_costs else None,
            measurements=tuple(measurements),
        )

        if write_manifest:
            dest = output_path or M4_CALIBRATION_MANIFEST_PATH
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

        return report
    finally:
        if owns_backend and hasattr(exec_backend, "close"):
            exec_backend.close()


__all__ = [
    "CALIBRATION_QUERIES",
    "CalibrationQueryMeasurement",
    "CalibrationQuerySpec",
    "ExplainCalibrationReport",
    "derive_calibrated_thresholds",
    "run_live_explain_calibration",
]
