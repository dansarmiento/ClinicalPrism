"""Stage 3: Curated Dev-only clinical SQL exemplars (zero external benchmark coupling)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from engine.contracts import OMOPDomain
from engine.orchestrator.config import SchemaTargetArm
from engine.orchestrator.types import PlanMode


@dataclass(frozen=True, slots=True)
class ClinicalSQLExemplar:
    """Immutable Dev-only clinical SQL exemplar for Stage 3/4 prompt grounding."""

    exemplar_id: str
    title: str
    schema_arm: SchemaTargetArm
    plan_modes: tuple[PlanMode, ...]
    domains: tuple[OMOPDomain, ...]
    sql_text: str
    notes: str


DEV_CLINICAL_SQL_EXEMPLARS: tuple[ClinicalSQLExemplar, ...] = (
    ClinicalSQLExemplar(
        exemplar_id="dev_monthly_condition_era_rate",
        title="Monthly Condition Era Rate with Deduplicated Concept Ancestor & Person-Time Spine",
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        plan_modes=(PlanMode.COHORT_PREVALENCE, PlanMode.TEMPORAL_TREND),
        domains=(OMOPDomain.CONDITION,),
        sql_text="""
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 201826
),
monthly_denom AS (
    SELECT ptm.year_month, ptm.month_start_date, SUM(ptm.active_person_count) AS active_person_count
    FROM analytics_mart.mart_person_time_monthly AS ptm
    WHERE ptm.month_start_date >= DATE '2020-01-01'
    GROUP BY ptm.year_month, ptm.month_start_date
),
monthly_num AS (
    SELECT DATE_TRUNC('month', mce.era_start_date)::date AS month_start_date,
           COUNT(DISTINCT mce.person_id) AS affected_persons
    FROM analytics_mart.mart_clinical_eras AS mce
    JOIN cs_cond AS cs ON cs.concept_id = mce.era_concept_id
    WHERE mce.era_domain = 'Condition' AND mce.era_start_date >= DATE '2020-01-01'
    GROUP BY DATE_TRUNC('month', mce.era_start_date)::date
)
SELECT md.year_month,
       COALESCE(mn.affected_persons, 0) AS affected_persons,
       md.active_person_count,
       ROUND(
           (COALESCE(mn.affected_persons, 0)::numeric * 1000.0)
           / NULLIF(md.active_person_count, 0),
           3
       ) AS rate_per_1000
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month DESC
LIMIT 120
""".strip(),
        notes=(
            "Uses deduplicated vocab.concept_ancestor CTE, "
            "mart_person_time_monthly spine, and NULLIF denominator guard."
        ),
    ),
    ClinicalSQLExemplar(
        exemplar_id="dev_measurement_unit_locked_summary",
        title="Unit-Locked Latest Measurement Summary with Multi-Concept Panel Separation",
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        plan_modes=(PlanMode.MEASUREMENT_SUMMARY,),
        domains=(OMOPDomain.MEASUREMENT,),
        sql_text="""
SELECT mm.measurement_concept_id,
       mm.measurement_name,
       mm.unit_concept_id,
       mm.unit_name,
       COUNT(DISTINCT mm.person_id) AS patient_count,
       ROUND(AVG(mm.value_as_number)::numeric, 2) AS mean_value,
       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM analytics_mart.mart_measurements AS mm
WHERE mm.measurement_concept_id IN (3004249, 3012888)
  AND mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL
  AND mm.unit_concept_id = 8876
GROUP BY mm.measurement_concept_id, mm.measurement_name, mm.unit_concept_id, mm.unit_name
ORDER BY patient_count DESC
LIMIT 100
""".strip(),
        notes=(
            "Enforces is_latest_per_patient_concept=TRUE, "
            "explicit unit_concept_id lock, and panel separation."
        ),
    ),
    ClinicalSQLExemplar(
        exemplar_id="dev_drug_combination_safe_cohort",
        title="Combination-Drug Safe Ingredient Cohort Count",
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        plan_modes=(
            PlanMode.COHORT_PREVALENCE,
            PlanMode.DEMOGRAPHIC_BREAKDOWN,
            PlanMode.DRUG_PERSISTENCE,
        ),
        domains=(OMOPDomain.DRUG,),
        sql_text="""
WITH cs_drug AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 1308216
)
SELECT mps.gender_concept_id,
       mps.gender_name,
       COUNT(DISTINCT mde.person_id) AS patient_count
FROM analytics_mart.mart_drug_exposures AS mde
JOIN cs_drug AS cs ON cs.concept_id = mde.drug_concept_id
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = mde.person_id
GROUP BY mps.gender_concept_id, mps.gender_name
ORDER BY patient_count DESC
LIMIT 100
""".strip(),
        notes=(
            "Expands RxNorm ingredients via vocab.concept_ancestor on drug_concept_id "
            "(never primary_ingredient_concept_id alone)."
        ),
    ),
    ClinicalSQLExemplar(
        exemplar_id="dev_procedure_depth3_parity",
        title="Procedure Cohort Count with M3 ADR-0004 Depth-3 Parity",
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        plan_modes=(PlanMode.PROCEDURE_SUMMARY, PlanMode.COHORT_PREVALENCE),
        domains=(OMOPDomain.PROCEDURE,),
        sql_text="""
WITH cs_proc AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 4301351
      AND ca.min_levels_of_separation <= 3
)
SELECT COUNT(DISTINCT mp.person_id) AS patient_count,
       COUNT(*) AS procedure_count
FROM analytics_mart.mart_procedures AS mp
JOIN cs_proc AS cs ON cs.concept_id = mp.procedure_concept_id
""".strip(),
        notes="Applies min_levels_of_separation <= 3 matching M3 ConceptResolver count parity.",
    ),
    ClinicalSQLExemplar(
        exemplar_id="dev_tier2_compare_arms_extract",
        title="Tier 2 Unit-Locked Two-Arm Patient-Level Extract for Inferential Testing",
        schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        plan_modes=(PlanMode.COMPARE_ARMS_EXTRACT, PlanMode.PATIENT_LEVEL_EXTRACT),
        domains=(OMOPDomain.DRUG, OMOPDomain.MEASUREMENT),
        sql_text="""
WITH arm1_concepts AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 1503297
),
arm2_concepts AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 1308216
),
arm_assignments AS (
    SELECT DISTINCT mde.person_id, 'arm-1'::text AS arm_id, 'metformin'::text AS arm_label
    FROM analytics_mart.mart_drug_exposures AS mde
    JOIN arm1_concepts AS c1 ON c1.concept_id = mde.drug_concept_id
    UNION ALL
    SELECT DISTINCT mde.person_id, 'arm-2'::text AS arm_id, 'lisinopril'::text AS arm_label
    FROM analytics_mart.mart_drug_exposures AS mde
    JOIN arm2_concepts AS c2 ON c2.concept_id = mde.drug_concept_id
)
SELECT aa.arm_id,
       aa.arm_label,
       mm.person_id,
       mps.age_years,
       mps.gender_name,
       mm.measurement_concept_id,
       mm.measurement_name,
       mm.value_as_number,
       mm.unit_concept_id,
       mm.unit_name
FROM arm_assignments AS aa
JOIN analytics_mart.mart_measurements AS mm ON mm.person_id = aa.person_id
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
WHERE mm.measurement_concept_id = 3004410
  AND mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL
  AND mm.unit_concept_id = 8554
ORDER BY aa.arm_id, mm.person_id
LIMIT 50000
""".strip(),
        notes=(
            "Produces unit-locked patient-level comparison rows ready for M5A deterministic stats."
        ),
    ),
    ClinicalSQLExemplar(
        exemplar_id="dev_a1_raw_omop_cdm_cohort",
        title="Ablation #1 Arm A Raw OMOP CDM Condition Cohort Count",
        schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM,
        plan_modes=(PlanMode.COHORT_PREVALENCE, PlanMode.DEMOGRAPHIC_BREAKDOWN),
        domains=(OMOPDomain.CONDITION, OMOPDomain.PERSON),
        sql_text="""
WITH cs_cond AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM vocab.concept_ancestor AS ca
    WHERE ca.ancestor_concept_id = 201826
)
SELECT COUNT(DISTINCT co.person_id) AS patient_count
FROM omop_cdm.condition_occurrence AS co
JOIN cs_cond AS cs ON cs.concept_id = co.condition_concept_id
""".strip(),
        notes="Raw OMOP CDM query permitted strictly under clinicalprism_ablation1_ro.",
    ),
)


def select_dev_exemplars(
    *,
    schema_arm: SchemaTargetArm,
    plan_mode: PlanMode,
    domains: Sequence[OMOPDomain],
    limit: int = 4,
) -> tuple[ClinicalSQLExemplar, ...]:
    """Deterministically select 2-4 Dev-only SQL exemplars relevant to the schema & plan."""
    domain_set = set(domains)
    candidates = [e for e in DEV_CLINICAL_SQL_EXEMPLARS if e.schema_arm == schema_arm]
    if not candidates:
        candidates = list(DEV_CLINICAL_SQL_EXEMPLARS)

    def _score(ex: ClinicalSQLExemplar) -> tuple[int, int, str]:
        mode_hit = 1 if plan_mode in ex.plan_modes else 0
        dom_hits = len(domain_set & set(ex.domains))
        return (-mode_hit, -dom_hits, ex.exemplar_id)

    ranked = sorted(candidates, key=_score)
    bounded_limit = max(2, min(limit, 4))
    return tuple(ranked[:bounded_limit])


__all__ = [
    "ClinicalSQLExemplar",
    "DEV_CLINICAL_SQL_EXEMPLARS",
    "select_dev_exemplars",
]
