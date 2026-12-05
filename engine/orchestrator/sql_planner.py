"""Stage 4: Structured AnalyticalQueryPlan, Deterministic PG SQL Compiler & AST Refiner."""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from engine.contracts import (
    ConceptSetContract,
    OMOPDomain,
    SessionCohortState,
    SQLFailureBucket,
    TemporalGranularity,
)
from engine.orchestrator.config import (
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SchemaTargetArm,
    StatisticalComputeArm,
)
from engine.orchestrator.router import TurnDirective
from engine.orchestrator.safety_gate import _is_division_zero_guarded
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    AttemptDiagnostic,
    ConversationalOperation,
    PlanMode,
)

# (table_name, concept_id_col, date_col)
_MART_DOMAIN_TARGETS: dict[OMOPDomain, tuple[str, str, str]] = {
    OMOPDomain.CONDITION: (
        "analytics_mart.mart_conditions",
        "condition_concept_id",
        "condition_start_date",
    ),
    OMOPDomain.DRUG: (
        "analytics_mart.mart_drug_exposures",
        "drug_concept_id",
        "drug_exposure_start_date",
    ),
    OMOPDomain.MEASUREMENT: (
        "analytics_mart.mart_measurements",
        "measurement_concept_id",
        "measurement_date",
    ),
    OMOPDomain.PROCEDURE: (
        "analytics_mart.mart_procedures",
        "procedure_concept_id",
        "procedure_date",
    ),
    OMOPDomain.OBSERVATION: (
        "analytics_mart.mart_observations",
        "observation_concept_id",
        "observation_date",
    ),
    OMOPDomain.VISIT: (
        "analytics_mart.mart_encounters",
        "visit_concept_id",
        "visit_start_date",
    ),
}

# (table_name, pk_col, concept_id_col, concept_name_col, date_col)
_MART_LINE_LIST_TARGETS: dict[OMOPDomain, tuple[str, str, str, str, str]] = {
    OMOPDomain.CONDITION: (
        "analytics_mart.mart_conditions",
        "condition_occurrence_id",
        "condition_concept_id",
        "condition_name",
        "condition_start_date",
    ),
    OMOPDomain.DRUG: (
        "analytics_mart.mart_drug_exposures",
        "drug_exposure_id",
        "drug_concept_id",
        "drug_name",
        "drug_exposure_start_date",
    ),
    OMOPDomain.MEASUREMENT: (
        "analytics_mart.mart_measurements",
        "measurement_id",
        "measurement_concept_id",
        "measurement_name",
        "measurement_date",
    ),
    OMOPDomain.PROCEDURE: (
        "analytics_mart.mart_procedures",
        "procedure_occurrence_id",
        "procedure_concept_id",
        "procedure_name",
        "procedure_date",
    ),
    OMOPDomain.OBSERVATION: (
        "analytics_mart.mart_observations",
        "observation_id",
        "observation_concept_id",
        "observation_name",
        "observation_date",
    ),
    OMOPDomain.VISIT: (
        "analytics_mart.mart_encounters",
        "visit_occurrence_id",
        "visit_concept_id",
        "visit_name",
        "visit_start_date",
    ),
}

_OMOP_CDM_DOMAIN_TARGETS: dict[OMOPDomain, tuple[str, str, str]] = {
    OMOPDomain.CONDITION: (
        "omop_cdm.condition_occurrence",
        "condition_concept_id",
        "condition_start_date",
    ),
    OMOPDomain.DRUG: (
        "omop_cdm.drug_exposure",
        "drug_concept_id",
        "drug_exposure_start_date",
    ),
    OMOPDomain.MEASUREMENT: (
        "omop_cdm.measurement",
        "measurement_concept_id",
        "measurement_date",
    ),
    OMOPDomain.PROCEDURE: (
        "omop_cdm.procedure_occurrence",
        "procedure_concept_id",
        "procedure_date",
    ),
    OMOPDomain.OBSERVATION: (
        "omop_cdm.observation",
        "observation_concept_id",
        "observation_date",
    ),
    OMOPDomain.VISIT: (
        "omop_cdm.visit_occurrence",
        "visit_concept_id",
        "visit_start_date",
    ),
}

_DATE_TRUNC_UNIT: dict[TemporalGranularity, str] = {
    TemporalGranularity.DAY: "day",
    TemporalGranularity.WEEK: "week",
    TemporalGranularity.MONTH: "month",
    TemporalGranularity.QUARTER: "quarter",
    TemporalGranularity.YEAR: "year",
}

_READMISSION_RE = re.compile(r"\breadmission\b", re.IGNORECASE)
_INCIDENCE_RE = re.compile(r"\bincidence\b|\bnew[-\s]?onset\b", re.IGNORECASE)
_PERSISTENCE_RE = re.compile(
    r"\b(?:drug\s+)?persistence\b|\bera\s+duration\b|\btreatment\s+duration\b",
    re.IGNORECASE,
)
_PATHWAY_RE = re.compile(
    r"\b(?:sankey|treatment\s+pathways?|pathways?|treatment\s+sequences?|lines?\s+of\s+therapy)\b",
    re.IGNORECASE,
)
_SURVIVAL_RE = re.compile(
    r"\b(?:kaplan[-\s]?meier|survival|time[-\s]?to[-\s]?event|log[-\s]?rank|hazard\s+ratio)\b",
    re.IGNORECASE,
)
_CATEGORICAL_RE = re.compile(
    r"\b(?:chi[-\s]?square|fisher(?:'s)?\s+exact|odds\s+ratio|"
    r"risk\s+ratio|relative\s+risk|categorical\s+association|association\s+between)\b",
    re.IGNORECASE,
)
_TIME_SERIES_TIER2_RE = re.compile(
    r"\b(?:mann[-\s]?kendall|mad\s+anomaly|anomaly|anomalies|monotonic\s+trend)\b",
    re.IGNORECASE,
)
_MORTALITY_RE = re.compile(r"\b(?:mortality|death|deceased)\b", re.IGNORECASE)


def _primary_domain_for_c4(cs: ConceptSetContract) -> OMOPDomain:
    for item in cs.concepts:
        if not item.is_excluded:
            return item.domain_id
    return OMOPDomain.CONDITION


def _domain_targets(schema_arm: SchemaTargetArm) -> dict[OMOPDomain, tuple[str, str, str]]:
    if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM:
        return _OMOP_CDM_DOMAIN_TARGETS
    return _MART_DOMAIN_TARGETS


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _omop_age_years_expr(person_alias: str = "p", death_alias: str = "d") -> str:
    """Canonical OMOP CDM age_years matching mart_patient_summary.sql verbatim."""
    return (
        "GREATEST(0, EXTRACT(YEAR FROM AGE("
        f"COALESCE({death_alias}.death_date, DATE '2026-12-01'), "
        f"{person_alias}.birth_datetime::date)))::integer"
    )


def _omop_age_band_expr(age_expr: str) -> str:
    """Canonical 6-bin age_band matching macros/age_band.sql verbatim."""
    return (
        f"CASE WHEN {age_expr} < 18 THEN '0-17' "
        f"WHEN {age_expr} BETWEEN 18 AND 34 THEN '18-34' "
        f"WHEN {age_expr} BETWEEN 35 AND 49 THEN '35-49' "
        f"WHEN {age_expr} BETWEEN 50 AND 64 THEN '50-64' "
        f"WHEN {age_expr} BETWEEN 65 AND 74 THEN '65-74' "
        "ELSE '75+' END"
    )


def _is_unconstrained_cohort(cohort_state: SessionCohortState) -> bool:
    dem = cohort_state.base_population.demographics
    db = cohort_state.base_population.date_bounds
    has_dem_bounds = (
        dem.min_age is not None
        or dem.max_age is not None
        or bool(dem.allowed_gender_concept_ids)
        or bool(dem.allowed_race_concept_ids)
    )
    has_date_bounds = db.start_date is not None or db.end_date is not None
    return (
        len(cohort_state.inclusion_criteria) <= 1
        and len(cohort_state.exclusion_criteria) == 0
        and cohort_state.index_event_anchor is None
        and len(cohort_state.comparison_arms) == 0
        and not has_dem_bounds
        and not has_date_bounds
    )


def _detect_complement_arm_indices(
    cohort_state: SessionCohortState,
    directive: TurnDirective,
) -> tuple[int, ...]:
    indices: set[int] = set(directive.complement_arm_indices)
    for idx, arm in enumerate(cohort_state.comparison_arms):
        lbl = arm.label.strip().casefold()
        if lbl.startswith(("not on ", "without ", "not taking ", "unexposed")):
            indices.add(idx)
    return tuple(sorted(indices))


def build_query_plan(
    *,
    user_query: str,
    directive: TurnDirective,
    cohort_state: SessionCohortState,
    concept_sets: Sequence[ConceptSetContract],
    outcome_concept_set: ConceptSetContract | None,
    config: OrchestratorConfig,
) -> AnalyticalQueryPlan:
    """Build Stage 4 structured AnalyticalQueryPlan before PostgreSQL SQL compilation."""
    routing = directive.routing
    schema_arm = config.ablation.schema_arm
    targets_map = _domain_targets(schema_arm)
    enforced_limit = (
        config.tier2_row_limit
        if routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
        else config.tier1_row_limit
    )

    c4_by_id = {cs.concept_set_id: cs for cs in concept_sets}
    domains: list[OMOPDomain] = []
    for cs in concept_sets:
        dom = _primary_domain_for_c4(cs)
        if dom not in domains:
            domains.append(dom)

    has_categorical_outcome_on_arms = bool(cohort_state.comparison_arms) and (
        bool(_READMISSION_RE.search(user_query))
        or bool(_MORTALITY_RE.search(user_query))
        or (
            outcome_concept_set is not None
            and _primary_domain_for_c4(outcome_concept_set)
            in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE, OMOPDomain.VISIT)
        )
    )

    if routing.operation == ConversationalOperation.LINE_LIST:
        plan_mode = PlanMode.COHORT_LINE_LIST
        enforced_limit = config.tier1_row_limit
    elif _PATHWAY_RE.search(user_query):
        plan_mode = PlanMode.TREATMENT_PATHWAY_EXTRACT
    elif _SURVIVAL_RE.search(user_query):
        plan_mode = PlanMode.SURVIVAL_EXTRACT
    elif _CATEGORICAL_RE.search(user_query) or has_categorical_outcome_on_arms:
        plan_mode = PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT
    elif _TIME_SERIES_TIER2_RE.search(user_query):
        plan_mode = PlanMode.TEMPORAL_TREND
    elif (
        routing.operation == ConversationalOperation.ADD_BREAKDOWN
        and routing.requested_granularity is None
        and routing.breakdown_dimensions
    ):
        plan_mode = PlanMode.DEMOGRAPHIC_BREAKDOWN
    elif cohort_state.comparison_arms:
        plan_mode = PlanMode.COMPARE_ARMS_EXTRACT
    elif routing.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL:
        plan_mode = PlanMode.PATIENT_LEVEL_EXTRACT
    elif _READMISSION_RE.search(user_query):
        plan_mode = PlanMode.READMISSION_RATE
    elif _PERSISTENCE_RE.search(user_query):
        plan_mode = PlanMode.DRUG_PERSISTENCE
    elif _INCIDENCE_RE.search(user_query):
        plan_mode = PlanMode.COHORT_INCIDENCE
    elif cohort_state.active_granularity != TemporalGranularity.NONE:
        plan_mode = PlanMode.TEMPORAL_TREND
    elif routing.operation == ConversationalOperation.ADD_BREAKDOWN or routing.breakdown_dimensions:
        plan_mode = PlanMode.DEMOGRAPHIC_BREAKDOWN
    elif outcome_concept_set is not None or (
        len(cohort_state.inclusion_criteria) == 1
        and cohort_state.inclusion_criteria[0].concept_set_id in c4_by_id
        and _primary_domain_for_c4(c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id])
        == OMOPDomain.MEASUREMENT
    ):
        plan_mode = PlanMode.MEASUREMENT_SUMMARY
    elif (
        len(cohort_state.inclusion_criteria) == 1
        and cohort_state.inclusion_criteria[0].concept_set_id in c4_by_id
        and _primary_domain_for_c4(c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id])
        == OMOPDomain.PROCEDURE
    ):
        plan_mode = PlanMode.PROCEDURE_SUMMARY
    else:
        plan_mode = PlanMode.COHORT_PREVALENCE

    target_tables: list[str] = []
    for dom in domains:
        if dom in targets_map:
            tbl = targets_map[dom][0]
            if tbl not in target_tables:
                target_tables.append(tbl)
    if plan_mode in (PlanMode.DRUG_PERSISTENCE, PlanMode.TREATMENT_PATHWAY_EXTRACT):
        era_tbl = (
            "omop_cdm.drug_era"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_clinical_eras"
        )
        if era_tbl not in target_tables:
            target_tables.append(era_tbl)
    if plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT and _READMISSION_RE.search(user_query):
        enc_tbl = (
            "omop_cdm.visit_occurrence"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_encounters"
        )
        if enc_tbl not in target_tables:
            target_tables.append(enc_tbl)
    if (
        plan_mode == PlanMode.TEMPORAL_TREND
        and schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
        and OMOPDomain.CONDITION in domains
        and "analytics_mart.mart_clinical_eras" not in target_tables
    ):
        target_tables.append("analytics_mart.mart_clinical_eras")
    if plan_mode == PlanMode.COHORT_LINE_LIST:
        pat_tbl = (
            "omop_cdm.person"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_patient_summary"
        )
        if pat_tbl not in target_tables:
            target_tables.append(pat_tbl)
    if plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN and "care_site" in routing.breakdown_dimensions:
        enc_tbl = (
            "omop_cdm.visit_occurrence"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_encounters"
        )
        if enc_tbl not in target_tables:
            target_tables.append(enc_tbl)
        if (
            schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            and "omop_cdm.care_site" not in target_tables
        ):
            target_tables.append("omop_cdm.care_site")
    if not target_tables:
        fallback_tbl = (
            "omop_cdm.person"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_patient_summary"
        )
        target_tables.append(fallback_tbl)

    spine_table: str | None = None
    if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART and plan_mode in (
        PlanMode.TEMPORAL_TREND,
        PlanMode.COHORT_INCIDENCE,
    ):
        spine_table = "analytics_mart.mart_person_time_monthly"
        if spine_table not in target_tables:
            target_tables.append(spine_table)

    complement_indices = _detect_complement_arm_indices(cohort_state, directive)
    notes = [
        f"schema_arm={schema_arm.value}",
        f"statistical_arm={config.ablation.statistical_arm.value}",
        f"procedure_min_levels_limit={config.procedure_min_levels_limit}",
        f"enforced_row_limit={enforced_limit}",
        f"operation={routing.operation.value}",
    ]
    if routing.breakdown_dimensions:
        notes.append(f"breakdown_dimensions={','.join(routing.breakdown_dimensions)}")
    if routing.requested_granularity is not None:
        notes.append(f"requested_granularity={routing.requested_granularity.value}")
    if outcome_concept_set is not None:
        notes.append(f"outcome_concept_set_id={outcome_concept_set.concept_set_id}")
    if plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT:
        if _READMISSION_RE.search(user_query):
            notes.append("categorical_outcome=readmission")
        elif _MORTALITY_RE.search(user_query):
            notes.append("categorical_outcome=mortality")
        has_cond_or_proc_anchor = any(
            crit.concept_set_id in c4_by_id
            and _primary_domain_for_c4(c4_by_id[crit.concept_set_id])
            in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE)
            for crit in cohort_state.inclusion_criteria
        )
        if cohort_state.comparison_arms and complement_indices and not has_cond_or_proc_anchor:
            notes.append("lookback=cross_sectional_symmetric")
    if cohort_state.active_unit_concept_id is not None:
        notes.append(f"unit_locked={cohort_state.active_unit_concept_id}")
    if complement_indices:
        notes.append(f"complement_arms={list(complement_indices)}")
    if plan_mode == PlanMode.COHORT_LINE_LIST:
        notes.append("line_list_grain=1_row_per_patient")
    if plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN and "care_site" in routing.breakdown_dimensions:
        notes.append("clinic_attribution=1_primary_care_site_per_patient")

    return AnalyticalQueryPlan(
        plan_mode=plan_mode,
        analytical_tier=routing.analytical_tier,
        target_tables=tuple(target_tables),
        denominator_spine_table=spine_table,
        active_unit_concept_id=cohort_state.active_unit_concept_id,
        procedure_depth_limit=config.procedure_min_levels_limit,
        enforced_row_limit=enforced_limit,
        concept_set_ids=cohort_state.active_concept_set_ids,
        complement_arm_indices=complement_indices,
        plan_notes=tuple(notes),
        is_unconstrained_single_cohort=_is_unconstrained_cohort(cohort_state),
    )


def _compile_concept_set_cte(
    cte_name: str,
    cs: ConceptSetContract,
    *,
    procedure_depth_limit: int,
    materialize: bool = False,
) -> str:
    included = [c for c in cs.concepts if not c.is_excluded]
    if not included:
        included = list(cs.concepts)
    included_ids = ", ".join(str(c.concept_id) for c in included)
    uses_descendants = any(c.include_descendants for c in included)
    is_procedure = any(c.domain_id == OMOPDomain.PROCEDURE for c in included)
    mat_suffix = " AS MATERIALIZED" if materialize else " AS"

    if uses_descendants:
        lines = [
            f"{cte_name}{mat_suffix} (",
            "    SELECT DISTINCT ca.descendant_concept_id AS concept_id",
            "    FROM vocab.concept_ancestor AS ca",
            f"    WHERE ca.ancestor_concept_id IN ({included_ids})",
        ]
        # Binding M3 ADR-0004 count-parity invariant for Procedure hierarchies
        if is_procedure:
            lines.append(f"      AND ca.min_levels_of_separation <= {procedure_depth_limit}")
        if cs.excluded_concept_ids:
            exc_ids = ", ".join(str(cid) for cid in cs.excluded_concept_ids)
            lines.append(f"      AND ca.descendant_concept_id NOT IN ({exc_ids})")
        lines.append(")")
        return "\n".join(lines)

    lines = [
        f"{cte_name}{mat_suffix} (",
        "    SELECT c.concept_id",
        "    FROM vocab.concept AS c",
        f"    WHERE c.concept_id IN ({included_ids})",
        "      AND c.standard_concept = 'S'",
    ]
    if cs.excluded_concept_ids:
        exc_ids = ", ".join(str(cid) for cid in cs.excluded_concept_ids)
        lines.append(f"      AND c.concept_id NOT IN ({exc_ids})")
    lines.append(")")
    return "\n".join(lines)


def _build_demographic_where_clauses(
    cohort_state: SessionCohortState,
    *,
    alias: str,
    schema_arm: SchemaTargetArm,
    death_alias: str = "d_age",
) -> list[str]:
    dem = cohort_state.base_population.demographics
    clauses: list[str] = []
    if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
        if dem.min_age is not None:
            clauses.append(f"{alias}.age_years >= {dem.min_age}")
        if dem.max_age is not None:
            clauses.append(f"{alias}.age_years <= {dem.max_age}")
    else:
        age_expr = _omop_age_years_expr(alias, death_alias)
        if dem.min_age is not None:
            clauses.append(f"{age_expr} >= {dem.min_age}")
        if dem.max_age is not None:
            clauses.append(f"{age_expr} <= {dem.max_age}")
    if dem.allowed_gender_concept_ids:
        g_ids = ", ".join(str(g) for g in dem.allowed_gender_concept_ids)
        clauses.append(f"{alias}.gender_concept_id IN ({g_ids})")
    if dem.allowed_race_concept_ids:
        r_ids = ", ".join(str(r) for r in dem.allowed_race_concept_ids)
        clauses.append(f"{alias}.race_concept_id IN ({r_ids})")
    return clauses


def _build_date_where_clauses(
    cohort_state: SessionCohortState,
    *,
    date_col_expr: str,
) -> list[str]:
    db = cohort_state.base_population.date_bounds
    clauses: list[str] = []
    if db.start_date is not None:
        clauses.append(f"{date_col_expr} >= DATE '{db.start_date.isoformat()}'")
    if db.end_date is not None:
        clauses.append(f"{date_col_expr} <= DATE '{db.end_date.isoformat()}'")
    return clauses


def _compile_person_base_with_map(
    *,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    schema_arm: SchemaTargetArm,
    procedure_depth_limit: int,
    apply_date_to_first_only_when_mixed: bool = False,
    skip_date_on_condition_criteria: bool = False,
    materialize_eligible: bool = False,
    materialize_cs: bool = False,
    skip_first_inclusion: bool = False,
    extra_eligible_join_cte: str | None = None,
) -> tuple[list[str], str, dict[str, str]]:
    """Build concept-set CTEs + eligible_persons CTE and return (ctes, eligible_cte, cs_map)."""
    targets = _domain_targets(schema_arm)
    ctes: list[str] = []
    cs_cte_map: dict[str, str] = {}

    def _ensure_cs_cte(cid: str, prefix: str) -> str:
        if cid in cs_cte_map:
            return cs_cte_map[cid]
        cs = c4_by_id[cid]
        name = f"{prefix}_{len(cs_cte_map) + 1}"
        ctes.append(
            _compile_concept_set_cte(
                name,
                cs,
                procedure_depth_limit=procedure_depth_limit,
                materialize=materialize_cs,
            )
        )
        cs_cte_map[cid] = name
        return name

    inc_ctes: list[str] = []
    first_domain = (
        _primary_domain_for_c4(c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id])
        if cohort_state.inclusion_criteria
        else None
    )
    for idx, crit in enumerate(cohort_state.inclusion_criteria, start=1):
        if skip_first_inclusion and idx == 1:
            continue
        cs = c4_by_id[crit.concept_set_id]
        cs_cte = _ensure_cs_cte(crit.concept_set_id, "cs")
        dom = _primary_domain_for_c4(cs)
        tbl, col, dt_col = targets[dom]
        # When restricting a Visit-anchored temporal cohort (e.g., "monthly emergency visits
        # since 2021" -> "restrict that to patients with asthma"), do not exclude chronic
        # conditions diagnosed prior to the visit window!
        apply_dates = not (
            dom == OMOPDomain.CONDITION
            and (
                skip_date_on_condition_criteria
                or (
                    apply_date_to_first_only_when_mixed
                    and idx > 1
                    and first_domain == OMOPDomain.VISIT
                )
            )
        )
        date_clauses = (
            _build_date_where_clauses(cohort_state, date_col_expr=f"ev.{dt_col}")
            if apply_dates
            else []
        )
        if (
            schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
            and dom == OMOPDomain.MEASUREMENT
            and cs.dominant_unit_concept_id is not None
        ):
            date_clauses.append(f"ev.unit_concept_id = {cs.dominant_unit_concept_id}")
        where_sql = f"\n    WHERE {' AND '.join(date_clauses)}" if date_clauses else ""
        inc_name = f"inc_cohort_{idx}"
        if crit.min_occurrences > 1:
            ctes.append(
                "\n".join(
                    [
                        f"{inc_name} AS (",
                        "    SELECT ev.person_id",
                        f"    FROM {tbl} AS ev",
                        f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}{where_sql}",
                        "    GROUP BY ev.person_id",
                        f"    HAVING COUNT(*) >= {crit.min_occurrences}",
                        ")",
                    ]
                )
            )
        else:
            ctes.append(
                "\n".join(
                    [
                        f"{inc_name} AS (",
                        "    SELECT DISTINCT ev.person_id",
                        f"    FROM {tbl} AS ev",
                        f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}{where_sql}",
                        ")",
                    ]
                )
            )
        inc_ctes.append(inc_name)

    exc_ctes: list[str] = []
    for idx, crit in enumerate(cohort_state.exclusion_criteria, start=1):
        cs = c4_by_id[crit.concept_set_id]
        cs_cte = _ensure_cs_cte(crit.concept_set_id, "cs")
        dom = _primary_domain_for_c4(cs)
        tbl, col, _ = targets[dom]
        exc_name = f"exc_cohort_{idx}"
        ctes.append(
            "\n".join(
                [
                    f"{exc_name} AS (",
                    "    SELECT DISTINCT ev.person_id",
                    f"    FROM {tbl} AS ev",
                    f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}",
                    ")",
                ]
            )
        )
        exc_ctes.append(exc_name)

    if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
        base_tbl = "analytics_mart.mart_patient_summary"
        base_alias = "mps"
    else:
        base_tbl = "omop_cdm.person"
        base_alias = "p"

    dem_clauses = _build_demographic_where_clauses(
        cohort_state, alias=base_alias, schema_arm=schema_arm, death_alias="d_age"
    )
    dem = cohort_state.base_population.demographics
    join_lines: list[str] = []
    if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM and (
        dem.min_age is not None or dem.max_age is not None
    ):
        join_lines.append(
            f"    LEFT JOIN omop_cdm.death AS d_age ON d_age.person_id = {base_alias}.person_id"
        )
    if extra_eligible_join_cte is not None:
        join_lines.append(
            f"    JOIN {extra_eligible_join_cte} AS qe_inc "
            f"ON qe_inc.person_id = {base_alias}.person_id"
        )
    join_lines.extend(
        f"    JOIN {inc_name} ON {inc_name}.person_id = {base_alias}.person_id"
        for inc_name in inc_ctes
    )
    for exc_name in exc_ctes:
        join_lines.append(
            f"    LEFT JOIN {exc_name} ON {exc_name}.person_id = {base_alias}.person_id"
        )
        dem_clauses.append(f"{exc_name}.person_id IS NULL")

    where_sql = f"\n    WHERE {' AND '.join(dem_clauses)}" if dem_clauses else ""
    joins_sql = ("\n" + "\n".join(join_lines)) if join_lines else ""
    elig_hdr = (
        "eligible_persons AS MATERIALIZED (" if materialize_eligible else "eligible_persons AS ("
    )

    ctes.append(
        "\n".join(
            [
                elig_hdr,
                f"    SELECT {base_alias}.person_id",
                f"    FROM {base_tbl} AS {base_alias}{joins_sql}{where_sql}",
                ")",
            ]
        )
    )
    return ctes, "eligible_persons", cs_cte_map


def _compile_person_base_and_criteria_ctes(
    *,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    schema_arm: SchemaTargetArm,
    procedure_depth_limit: int,
    apply_date_to_first_only_when_mixed: bool = False,
    skip_date_on_condition_criteria: bool = False,
) -> tuple[list[str], str]:
    """Build concept-set CTEs + eligible_persons CTE and return (ctes, eligible_cte_name)."""
    ctes, elig_cte, _ = _compile_person_base_with_map(
        cohort_state=cohort_state,
        c4_by_id=c4_by_id,
        schema_arm=schema_arm,
        procedure_depth_limit=procedure_depth_limit,
        apply_date_to_first_only_when_mixed=apply_date_to_first_only_when_mixed,
        skip_date_on_condition_criteria=skip_date_on_condition_criteria,
    )
    return ctes, elig_cte


def _append_cohort_index_cte(
    ctes: list[str],
    *,
    eligible_cte: str,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    targets: dict[OMOPDomain, tuple[str, str, str]],
    procedure_depth_limit: int,
    condition_or_procedure_only: bool = True,
) -> str | None:
    """Build cohort_index_dates CTE from earliest qualifying Condition/Procedure inclusion date."""
    chosen_cs: ConceptSetContract | None = None
    for crit in cohort_state.inclusion_criteria:
        cs = c4_by_id.get(crit.concept_set_id)
        if cs is None:
            continue
        dom = _primary_domain_for_c4(cs)
        if not condition_or_procedure_only or dom in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE):
            chosen_cs = cs
            break
    if chosen_cs is None:
        return None
    dom = _primary_domain_for_c4(chosen_cs)
    tbl, col, dt_col = targets[dom]
    cs_cte = "cohort_idx_cs"
    ctes.append(
        _compile_concept_set_cte(cs_cte, chosen_cs, procedure_depth_limit=procedure_depth_limit)
    )
    ctes.append(
        f"""cohort_index_dates AS (
    SELECT ep.person_id, MIN(ev.{dt_col}) AS first_index_date
    FROM {eligible_cte} AS ep
    JOIN {tbl} AS ev ON ev.person_id = ep.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}
    GROUP BY ep.person_id
)"""
    )
    return "cohort_index_dates"


def _append_disjoint_arm_ctes(
    ctes: list[str],
    *,
    eligible_cte: str,
    query_plan: AnalyticalQueryPlan,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    targets: dict[OMOPDomain, tuple[str, str, str]],
    include_index_date: bool = False,
    initial_treatment_assignment: bool = False,
    cohort_index_cte: str | None = None,
) -> None:
    """Append mutually exclusive disjoint/complement arm_assignments CTE (0 overlap).

    When initial_treatment_assignment=True (survival active comparators), patients exposed to
    multiple positive comparator arms are assigned to their earliest initiated arm
    (MIN(arm_index_date), deterministic arm_order tie-break) to eliminate future-information
    exclusion bias while strictly preserving overlap == 0.
    """
    complement_set = set(query_plan.complement_arm_indices)
    raw_arm_ctes: list[tuple[int, str, str, str, bool]] = []
    arm_cs_cache: dict[str, str] = {}

    for idx, arm in enumerate(cohort_state.comparison_arms):
        is_comp = idx in complement_set
        cid = arm.concept_set_ids[0]
        cs = c4_by_id[cid]
        if cid in arm_cs_cache:
            cs_cte = arm_cs_cache[cid]
        else:
            cs_cte = f"arm_cs_{idx + 1}"
            ctes.append(
                _compile_concept_set_cte(
                    cs_cte, cs, procedure_depth_limit=query_plan.procedure_depth_limit
                )
            )
            arm_cs_cache[cid] = cs_cte

        raw_cte_name = f"arm_raw_{idx + 1}"
        if not is_comp:
            dom = _primary_domain_for_c4(cs)
            tbl, col, dt_col = targets[dom]
            arm_date_clauses = _build_date_where_clauses(cohort_state, date_col_expr=f"ev.{dt_col}")
            cid_join = ""
            if cohort_index_cte is not None and include_index_date:
                cid_join = f"\n    JOIN {cohort_index_cte} AS cid ON cid.person_id = ep.person_id"
                arm_date_clauses.append(f"ev.{dt_col} >= cid.first_index_date")
            where_arm = f"\n    WHERE {' AND '.join(arm_date_clauses)}" if arm_date_clauses else ""
            if include_index_date:
                ctes.append(
                    "\n".join(
                        [
                            f"{raw_cte_name} AS (",
                            "    SELECT",
                            "        ep.person_id,",
                            f"        MIN(ev.{dt_col}) AS arm_index_date",
                            f"    FROM {eligible_cte} AS ep{cid_join}",
                            f"    JOIN {tbl} AS ev ON ev.person_id = ep.person_id",
                            f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}{where_arm}",
                            "    GROUP BY ep.person_id",
                            ")",
                        ]
                    )
                )
            else:
                ctes.append(
                    "\n".join(
                        [
                            f"{raw_cte_name} AS (",
                            "    SELECT DISTINCT ep.person_id",
                            f"    FROM {eligible_cte} AS ep",
                            f"    JOIN {tbl} AS ev ON ev.person_id = ep.person_id",
                            f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}{where_arm}",
                            ")",
                        ]
                    )
                )
        raw_arm_ctes.append((idx, arm.arm_id, arm.label, raw_cte_name, is_comp))

    positive_raw_ctes = [(idx, rname) for idx, _, _, rname, is_c in raw_arm_ctes if not is_c]
    arm_unions: list[str] = []

    if initial_treatment_assignment and include_index_date and len(positive_raw_ctes) >= 2:
        pos_union_lines: list[str] = []
        for idx, arm_id, arm_label, raw_cte_name, is_comp in raw_arm_ctes:
            if is_comp:
                continue
            pos_union_lines.append(
                "\n".join(
                    [
                        "    SELECT",
                        "        a.person_id,",
                        f"        {_sql_quote(arm_id)}::text AS arm_id,",
                        f"        {_sql_quote(arm_label)}::text AS arm_label,",
                        "        a.arm_index_date,",
                        f"        {idx} AS arm_order",
                        f"    FROM {raw_cte_name} AS a",
                    ]
                )
            )
        ctes.append(
            "positive_arm_candidates AS (\n" + "\n    UNION ALL\n".join(pos_union_lines) + "\n)"
        )
        ctes.append(
            """initial_positive_arms AS (
    SELECT
        pac.person_id,
        pac.arm_id,
        pac.arm_label,
        pac.arm_index_date,
        ROW_NUMBER() OVER (
            PARTITION BY pac.person_id
            ORDER BY pac.arm_index_date ASC, pac.arm_order ASC
        ) AS arm_rn
    FROM positive_arm_candidates AS pac
)"""
        )
        arm_unions.append(
            """    SELECT
        ipa.person_id,
        ipa.arm_id,
        ipa.arm_label,
        ipa.arm_index_date
    FROM initial_positive_arms AS ipa
    WHERE ipa.arm_rn = 1"""
        )
        for _idx, arm_id, arm_label, _raw_cte_name, is_comp in raw_arm_ctes:
            if not is_comp:
                continue
            cid_join_comp = (
                f"\n    LEFT JOIN {cohort_index_cte} AS cid ON cid.person_id = ep.person_id"
                if cohort_index_cte is not None
                else ""
            )
            idx_expr_comp = "cid.first_index_date" if cohort_index_cte is not None else "NULL::date"
            arm_unions.append(
                "\n".join(
                    [
                        "    SELECT",
                        "        ep.person_id,",
                        f"        {_sql_quote(arm_id)}::text AS arm_id,",
                        f"        {_sql_quote(arm_label)}::text AS arm_label,",
                        f"        {idx_expr_comp} AS arm_index_date",
                        f"    FROM {eligible_cte} AS ep{cid_join_comp}",
                        "    LEFT JOIN initial_positive_arms AS ipa "
                        "ON ipa.person_id = ep.person_id AND ipa.arm_rn = 1",
                        "    WHERE ipa.person_id IS NULL",
                    ]
                )
            )
        ctes.append("arm_assignments AS (\n" + "\n    UNION ALL\n".join(arm_unions) + "\n)")
        return

    for idx, arm_id, arm_label, raw_cte_name, is_comp in raw_arm_ctes:
        idx_col_pos = ",\n        a.arm_index_date" if include_index_date else ""
        if is_comp:
            cid_join_comp = (
                f"\n    LEFT JOIN {cohort_index_cte} AS cid ON cid.person_id = ep.person_id"
                if (include_index_date and cohort_index_cte is not None)
                else ""
            )
            idx_col_comp = (
                (
                    ",\n        cid.first_index_date AS arm_index_date"
                    if cohort_index_cte is not None
                    else ",\n        NULL::date AS arm_index_date"
                )
                if include_index_date
                else ""
            )
            anti_joins = "\n".join(
                f"    LEFT JOIN {pr} AS excl_{pidx} ON excl_{pidx}.person_id = ep.person_id"
                for pidx, pr in positive_raw_ctes
            )
            anti_wheres = " AND ".join(
                f"excl_{pidx}.person_id IS NULL" for pidx, _ in positive_raw_ctes
            )
            where_clause = f"\n    WHERE {anti_wheres}" if anti_wheres else ""
            arm_unions.append(
                "\n".join(
                    [
                        "    SELECT",
                        "        ep.person_id,",
                        f"        {_sql_quote(arm_id)}::text AS arm_id,",
                        f"        {_sql_quote(arm_label)}::text AS arm_label{idx_col_comp}",
                        f"    FROM {eligible_cte} AS ep{cid_join_comp}",
                        f"{anti_joins}{where_clause}",
                    ]
                )
            )
        else:
            other_pos = [(pidx, pr) for pidx, pr in positive_raw_ctes if pidx != idx]
            if other_pos:
                anti_joins = "\n".join(
                    f"    LEFT JOIN {pr} AS other_{pidx} ON other_{pidx}.person_id = a.person_id"
                    for pidx, pr in other_pos
                )
                anti_wheres = " AND ".join(
                    f"other_{pidx}.person_id IS NULL" for pidx, _ in other_pos
                )
                arm_unions.append(
                    "\n".join(
                        [
                            "    SELECT",
                            "        a.person_id,",
                            f"        {_sql_quote(arm_id)}::text AS arm_id,",
                            f"        {_sql_quote(arm_label)}::text AS arm_label{idx_col_pos}",
                            f"    FROM {raw_cte_name} AS a",
                            anti_joins,
                            f"    WHERE {anti_wheres}",
                        ]
                    )
                )
            else:
                arm_unions.append(
                    "\n".join(
                        [
                            "    SELECT",
                            "        a.person_id,",
                            f"        {_sql_quote(arm_id)}::text AS arm_id,",
                            f"        {_sql_quote(arm_label)}::text AS arm_label{idx_col_pos}",
                            f"    FROM {raw_cte_name} AS a",
                        ]
                    )
                )

    ctes.append("arm_assignments AS (\n" + "\n    UNION ALL\n".join(arm_unions) + "\n)")


def _qualifying_event_where_clauses(
    *,
    cohort_state: SessionCohortState,
    dom: OMOPDomain,
    dt_col: str,
    active_unit_concept_id: int | None,
    require_visit_id: bool = False,
) -> list[str]:
    clauses: list[str] = []
    if require_visit_id:
        clauses.append("ev.visit_occurrence_id IS NOT NULL")
    if dom == OMOPDomain.MEASUREMENT and active_unit_concept_id is not None:
        clauses.append(f"ev.unit_concept_id = {active_unit_concept_id}")
    clauses.extend(_build_date_where_clauses(cohort_state, date_col_expr=f"ev.{dt_col}"))
    return clauses


def _compile_cohort_line_list_sql(
    *,
    query_plan: AnalyticalQueryPlan,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    outcome_concept_set: ConceptSetContract | None,
    schema_arm: SchemaTargetArm,
) -> str:
    """Compile deterministic 1-row-per-patient COHORT_LINE_LIST SQL with LIMIT + 1 detection."""
    line_limit = query_plan.enforced_row_limit + 1
    targets = _domain_targets(schema_arm)
    has_arms = bool(cohort_state.comparison_arms)

    is_outcome_primary = False
    primary_cs: ConceptSetContract | None = None
    if outcome_concept_set is not None and (
        _primary_domain_for_c4(outcome_concept_set) == OMOPDomain.MEASUREMENT
        or (has_arms and not cohort_state.inclusion_criteria)
    ):
        primary_cs = outcome_concept_set
        is_outcome_primary = True
    elif cohort_state.inclusion_criteria:
        primary_cs = c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id]

    if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM:
        ctes, eligible_cte, _ = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
        )
        if has_arms:
            _append_disjoint_arm_ctes(
                ctes,
                eligible_cte=eligible_cte,
                query_plan=query_plan,
                cohort_state=cohort_state,
                c4_by_id=c4_by_id,
                targets=targets,
                include_index_date=False,
            )
            body = f"""
SELECT
    p.person_id,
    aa.arm_label,
    {_omop_age_years_expr("p", "d")} AS age_years,
    gc.concept_name AS gender_name
FROM arm_assignments AS aa
JOIN omop_cdm.person AS p ON p.person_id = aa.person_id
LEFT JOIN omop_cdm.death AS d ON d.person_id = p.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
ORDER BY aa.arm_label ASC, p.person_id ASC
LIMIT {line_limit}
""".strip()
        else:
            body = f"""
SELECT
    p.person_id,
    {_omop_age_years_expr("p", "d")} AS age_years,
    gc.concept_name AS gender_name
FROM {eligible_cte} AS ep
JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
LEFT JOIN omop_cdm.death AS d ON d.person_id = p.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
ORDER BY p.person_id ASC
LIMIT {line_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # ARM_B_ANALYTICS_MART
    if has_arms:
        ctes, eligible_cte, cs_cte_map = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
        )
        _append_disjoint_arm_ctes(
            ctes,
            eligible_cte=eligible_cte,
            query_plan=query_plan,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            targets=targets,
            include_index_date=False,
        )
        if primary_cs is None:
            body = f"""
SELECT
    mps.person_id,
    aa.arm_label,
    mps.age_years,
    mps.age_band,
    mps.gender_name,
    mps.race_name,
    mps.is_deceased
FROM arm_assignments AS aa
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
ORDER BY aa.arm_label ASC, mps.person_id ASC
LIMIT {line_limit}
""".strip()
            return "WITH " + ",\n".join(ctes) + "\n" + body

        dom = _primary_domain_for_c4(primary_cs)
        tbl, pk_col, cid_col, name_col, dt_col = _MART_LINE_LIST_TARGETS[dom]
        cs_cte = cs_cte_map.get(primary_cs.concept_set_id)
        if cs_cte is None:
            cs_cte = "line_list_cs"
            ctes.append(
                _compile_concept_set_cte(
                    cs_cte,
                    primary_cs,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                    materialize=True,
                )
            )
        order_dir = "DESC" if dom == OMOPDomain.MEASUREMENT else "ASC"
        unit_id = (
            query_plan.active_unit_concept_id
            if query_plan.active_unit_concept_id is not None
            else primary_cs.dominant_unit_concept_id
        )
        where_clauses = _qualifying_event_where_clauses(
            cohort_state=cohort_state,
            dom=dom,
            dt_col=dt_col,
            active_unit_concept_id=unit_id,
        )
        where_sql = f"\n    WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        meas_inner = (
            ",\n        ev.value_as_number,\n        ev.unit_concept_id,\n        ev.unit_name"
            if dom == OMOPDomain.MEASUREMENT
            else ""
        )
        meas_outer = (
            ",\n    qe.value_as_number,\n    qe.unit_concept_id,\n    qe.unit_name"
            if dom == OMOPDomain.MEASUREMENT
            else ""
        )
        ctes.append(
            f"""qualifying_event AS (
    SELECT DISTINCT ON (aa.person_id)
        aa.person_id,
        ev.{cid_col} AS qualifying_concept_id,
        ev.{name_col} AS qualifying_concept_name,
        ev.{dt_col} AS qualifying_date{meas_inner}
    FROM arm_assignments AS aa
    JOIN {tbl} AS ev ON ev.person_id = aa.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{cid_col}{where_sql}
    ORDER BY aa.person_id, ev.{dt_col} {order_dir}, ev.{pk_col} {order_dir}
)"""
        )
        qe_join_kw = "LEFT JOIN" if is_outcome_primary else "JOIN"
        body = f"""
SELECT
    mps.person_id,
    aa.arm_label,
    mps.age_years,
    mps.age_band,
    mps.gender_name,
    mps.race_name,
    mps.is_deceased,
    qe.qualifying_concept_id,
    qe.qualifying_concept_name,
    qe.qualifying_date{meas_outer}
FROM arm_assignments AS aa
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
{qe_join_kw} qualifying_event AS qe ON qe.person_id = aa.person_id
ORDER BY aa.arm_label ASC, mps.person_id ASC
LIMIT {line_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # Single-cohort COHORT_LINE_LIST (ARM_B_ANALYTICS_MART)
    if primary_cs is None:
        ctes, eligible_cte, _ = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
        )
        body = f"""
SELECT
    mps.person_id,
    mps.age_years,
    mps.age_band,
    mps.gender_name,
    mps.race_name,
    mps.is_deceased
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
ORDER BY mps.person_id ASC
LIMIT {line_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    dom = _primary_domain_for_c4(primary_cs)
    tbl, pk_col, cid_col, name_col, dt_col = _MART_LINE_LIST_TARGETS[dom]
    order_dir = "DESC" if dom == OMOPDomain.MEASUREMENT else "ASC"
    unit_id = (
        query_plan.active_unit_concept_id
        if query_plan.active_unit_concept_id is not None
        else primary_cs.dominant_unit_concept_id
    )
    where_clauses = _qualifying_event_where_clauses(
        cohort_state=cohort_state,
        dom=dom,
        dt_col=dt_col,
        active_unit_concept_id=unit_id,
    )
    where_sql = f"\n    WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    meas_inner = (
        ",\n        ev.value_as_number,\n        ev.unit_concept_id,\n        ev.unit_name"
        if dom == OMOPDomain.MEASUREMENT
        else ""
    )
    meas_outer = (
        ",\n    qe.value_as_number,\n    qe.unit_concept_id,\n    qe.unit_name"
        if dom == OMOPDomain.MEASUREMENT
        else ""
    )

    can_single_pass = (
        not is_outcome_primary
        and bool(cohort_state.inclusion_criteria)
        and cohort_state.inclusion_criteria[0].min_occurrences == 1
    )
    if can_single_pass:
        pre_ctes = [
            _compile_concept_set_cte(
                "line_list_cs",
                primary_cs,
                procedure_depth_limit=query_plan.procedure_depth_limit,
                materialize=True,
            ),
            f"""qualifying_event AS MATERIALIZED (
    SELECT DISTINCT ON (ev.person_id)
        ev.person_id,
        ev.{cid_col} AS qualifying_concept_id,
        ev.{name_col} AS qualifying_concept_name,
        ev.{dt_col} AS qualifying_date{meas_inner}
    FROM {tbl} AS ev
    JOIN line_list_cs AS cs ON cs.concept_id = ev.{cid_col}{where_sql}
    ORDER BY ev.person_id, ev.{dt_col} {order_dir}, ev.{pk_col} {order_dir}
)""",
        ]
        rest_ctes, eligible_cte, _ = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
            skip_first_inclusion=True,
            extra_eligible_join_cte="qualifying_event",
        )
        ctes = [*pre_ctes, *rest_ctes]
    else:
        ctes, eligible_cte, cs_cte_map = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
        )
        cs_cte = cs_cte_map.get(primary_cs.concept_set_id)
        if cs_cte is None:
            cs_cte = "line_list_cs"
            ctes.append(
                _compile_concept_set_cte(
                    cs_cte,
                    primary_cs,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                    materialize=True,
                )
            )
        ctes.append(
            f"""qualifying_event AS (
    SELECT DISTINCT ON (ep.person_id)
        ep.person_id,
        ev.{cid_col} AS qualifying_concept_id,
        ev.{name_col} AS qualifying_concept_name,
        ev.{dt_col} AS qualifying_date{meas_inner}
    FROM {eligible_cte} AS ep
    JOIN {tbl} AS ev ON ev.person_id = ep.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{cid_col}{where_sql}
    ORDER BY ep.person_id, ev.{dt_col} {order_dir}, ev.{pk_col} {order_dir}
)"""
        )

    qe_join_kw = "LEFT JOIN" if is_outcome_primary else "JOIN"
    body = f"""
SELECT
    mps.person_id,
    mps.age_years,
    mps.age_band,
    mps.gender_name,
    mps.race_name,
    mps.is_deceased,
    qe.qualifying_concept_id,
    qe.qualifying_concept_name,
    qe.qualifying_date{meas_outer}
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
{qe_join_kw} qualifying_event AS qe ON qe.person_id = ep.person_id
ORDER BY mps.person_id ASC
LIMIT {line_limit}
""".strip()
    return "WITH " + ",\n".join(ctes) + "\n" + body


def _compile_clinic_breakdown_sql(
    *,
    query_plan: AnalyticalQueryPlan,
    cohort_state: SessionCohortState,
    c4_by_id: dict[str, ConceptSetContract],
    dims: tuple[str, ...],
    schema_arm: SchemaTargetArm,
) -> str:
    """Compile disjoint 1-primary-clinic-per-patient breakdown grouped by care_site_name."""
    targets = _domain_targets(schema_arm)
    primary_cs: ConceptSetContract | None = (
        c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id]
        if cohort_state.inclusion_criteria
        else None
    )
    primary_dom = _primary_domain_for_c4(primary_cs) if primary_cs is not None else None
    can_single_pass_clinic = (
        schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
        and not cohort_state.comparison_arms
        and primary_cs is not None
        and primary_dom is not None
        and primary_dom != OMOPDomain.VISIT
        and bool(cohort_state.inclusion_criteria)
        and cohort_state.inclusion_criteria[0].min_occurrences == 1
    )

    if can_single_pass_clinic:
        assert primary_cs is not None and primary_dom is not None
        tbl, pk_col, cid_col, _, dt_col = _MART_LINE_LIST_TARGETS[primary_dom]
        order_dir = "DESC" if primary_dom == OMOPDomain.MEASUREMENT else "ASC"
        unit_id = (
            query_plan.active_unit_concept_id
            if query_plan.active_unit_concept_id is not None
            else primary_cs.dominant_unit_concept_id
        )
        where_clauses = _qualifying_event_where_clauses(
            cohort_state=cohort_state,
            dom=primary_dom,
            dt_col=dt_col,
            active_unit_concept_id=unit_id,
            require_visit_id=False,
        )
        where_sql = f"\n    WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        pre_ctes = [
            _compile_concept_set_cte(
                "clinic_primary_cs",
                primary_cs,
                procedure_depth_limit=query_plan.procedure_depth_limit,
                materialize=True,
            ),
            f"""qualifying_event_visit AS MATERIALIZED (
    SELECT DISTINCT ON (ev.person_id)
        ev.person_id,
        ev.visit_occurrence_id
    FROM {tbl} AS ev
    JOIN clinic_primary_cs AS cs ON cs.concept_id = ev.{cid_col}{where_sql}
    ORDER BY ev.person_id, (ev.visit_occurrence_id IS NULL) ASC,
             ev.{dt_col} {order_dir}, ev.{pk_col} {order_dir}
)""",
        ]
        rest_ctes, scope_cte, _ = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
            materialize_eligible=True,
            skip_first_inclusion=True,
            extra_eligible_join_cte="qualifying_event_visit",
        )
        ctes = [*pre_ctes, *rest_ctes]
        ctes.append(
            f"""latest_encounter_fallback AS (
    SELECT DISTINCT ON (ep.person_id)
        ep.person_id,
        me.care_site_name
    FROM {scope_cte} AS ep
    JOIN qualifying_event_visit AS qev ON qev.person_id = ep.person_id
    JOIN analytics_mart.mart_encounters AS me ON me.person_id = ep.person_id
    WHERE qev.visit_occurrence_id IS NULL
      AND me.care_site_name IS NOT NULL
    ORDER BY ep.person_id, me.visit_start_date DESC, me.visit_occurrence_id DESC
)"""
        )
        ctes.append(
            f"""patient_primary_clinic AS (
    SELECT
        ep.person_id,
        COALESCE(me_q.care_site_name, lef.care_site_name, 'Unknown Care Site') AS care_site_name
    FROM {scope_cte} AS ep
    LEFT JOIN qualifying_event_visit AS qev ON qev.person_id = ep.person_id
    LEFT JOIN analytics_mart.mart_encounters AS me_q
      ON me_q.visit_occurrence_id = qev.visit_occurrence_id
    LEFT JOIN latest_encounter_fallback AS lef ON lef.person_id = ep.person_id
)"""
        )
    else:
        ctes, eligible_cte, cs_cte_map = _compile_person_base_with_map(
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            schema_arm=schema_arm,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            apply_date_to_first_only_when_mixed=True,
            materialize_eligible=True,
        )
        if cohort_state.comparison_arms:
            _append_disjoint_arm_ctes(
                ctes,
                eligible_cte=eligible_cte,
                query_plan=query_plan,
                cohort_state=cohort_state,
                c4_by_id=c4_by_id,
                targets=targets,
                include_index_date=False,
            )
            ctes.append(
                """arm_eligible_persons AS MATERIALIZED (
    SELECT DISTINCT aa.person_id
    FROM arm_assignments AS aa
)"""
            )
            scope_cte = "arm_eligible_persons"
        else:
            scope_cte = eligible_cte

        if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM:
            ctes.append(
                f"""latest_encounter_clinic AS (
    SELECT DISTINCT ON (ep.person_id)
        ep.person_id,
        cs_site.care_site_name
    FROM {scope_cte} AS ep
    JOIN omop_cdm.visit_occurrence AS vo ON vo.person_id = ep.person_id
    JOIN omop_cdm.care_site AS cs_site ON cs_site.care_site_id = vo.care_site_id
    WHERE cs_site.care_site_name IS NOT NULL
    ORDER BY ep.person_id, vo.visit_start_date DESC, vo.visit_occurrence_id DESC
)"""
            )
            body = f"""
SELECT
    COALESCE(lec.care_site_name, 'Unknown Care Site') AS care_site_name,
    COUNT(DISTINCT ep.person_id) AS patient_count
FROM {scope_cte} AS ep
LEFT JOIN latest_encounter_clinic AS lec ON lec.person_id = ep.person_id
GROUP BY COALESCE(lec.care_site_name, 'Unknown Care Site')
ORDER BY patient_count DESC, care_site_name ASC
LIMIT {query_plan.enforced_row_limit}
""".strip()
            return "WITH " + ",\n".join(ctes) + "\n" + body

        if primary_cs is not None and primary_dom is not None and primary_dom != OMOPDomain.VISIT:
            tbl, pk_col, cid_col, _, dt_col = _MART_LINE_LIST_TARGETS[primary_dom]
            cs_cte = cs_cte_map.get(primary_cs.concept_set_id)
            if cs_cte is None:
                cs_cte = "clinic_primary_cs"
                ctes.append(
                    _compile_concept_set_cte(
                        cs_cte,
                        primary_cs,
                        procedure_depth_limit=query_plan.procedure_depth_limit,
                    )
                )
            order_dir = "DESC" if primary_dom == OMOPDomain.MEASUREMENT else "ASC"
            unit_id = (
                query_plan.active_unit_concept_id
                if query_plan.active_unit_concept_id is not None
                else primary_cs.dominant_unit_concept_id
            )
            where_clauses = _qualifying_event_where_clauses(
                cohort_state=cohort_state,
                dom=primary_dom,
                dt_col=dt_col,
                active_unit_concept_id=unit_id,
                require_visit_id=True,
            )
            where_sql = "\n    WHERE " + "\n      AND ".join(where_clauses) if where_clauses else ""
            ctes.append(
                f"""qualifying_event_visit AS MATERIALIZED (
    SELECT DISTINCT ON (ep.person_id)
        ep.person_id,
        ev.visit_occurrence_id
    FROM {scope_cte} AS ep
    JOIN {tbl} AS ev ON ev.person_id = ep.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{cid_col}{where_sql}
    ORDER BY ep.person_id, ev.{dt_col} {order_dir}, ev.{pk_col} {order_dir}
)"""
            )
            ctes.append(
                f"""missing_visit_persons AS MATERIALIZED (
    SELECT ep.person_id
    FROM {scope_cte} AS ep
    LEFT JOIN qualifying_event_visit AS qev ON qev.person_id = ep.person_id
    WHERE qev.person_id IS NULL
)"""
            )
            ctes.append(
                """latest_encounter_fallback AS (
    SELECT DISTINCT ON (mvp.person_id)
        mvp.person_id,
        me.care_site_name
    FROM missing_visit_persons AS mvp
    JOIN analytics_mart.mart_encounters AS me ON me.person_id = mvp.person_id
    WHERE me.care_site_name IS NOT NULL
    ORDER BY mvp.person_id, me.visit_start_date DESC, me.visit_occurrence_id DESC
)"""
            )
            ctes.append(
                f"""patient_primary_clinic AS (
    SELECT
        ep.person_id,
        COALESCE(me_q.care_site_name, lef.care_site_name, 'Unknown Care Site') AS care_site_name
    FROM {scope_cte} AS ep
    LEFT JOIN qualifying_event_visit AS qev ON qev.person_id = ep.person_id
    LEFT JOIN analytics_mart.mart_encounters AS me_q
      ON me_q.visit_occurrence_id = qev.visit_occurrence_id
    LEFT JOIN latest_encounter_fallback AS lef ON lef.person_id = ep.person_id
)"""
            )
        else:
            ctes.append(
                f"""latest_encounter_fallback AS (
    SELECT DISTINCT ON (ep.person_id)
        ep.person_id,
        me.care_site_name
    FROM {scope_cte} AS ep
    JOIN analytics_mart.mart_encounters AS me ON me.person_id = ep.person_id
    WHERE me.care_site_name IS NOT NULL
    ORDER BY ep.person_id, me.visit_start_date DESC, me.visit_occurrence_id DESC
)"""
            )
            ctes.append(
                f"""patient_primary_clinic AS (
    SELECT
        ep.person_id,
        COALESCE(lef.care_site_name, 'Unknown Care Site') AS care_site_name
    FROM {scope_cte} AS ep
    LEFT JOIN latest_encounter_fallback AS lef ON lef.person_id = ep.person_id
)"""
            )

    select_cols: list[str] = ["ppc.care_site_name"]
    group_cols: list[str] = ["ppc.care_site_name"]
    needs_mps = any(d in dims for d in ("gender", "age_band", "race"))
    if "gender" in dims:
        select_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
        group_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
    if "age_band" in dims:
        select_cols.append("mps.age_band")
        group_cols.append("mps.age_band")
    if "race" in dims:
        select_cols.extend(["mps.race_concept_id", "mps.race_name"])
        group_cols.extend(["mps.race_concept_id", "mps.race_name"])
    mps_join = (
        "\nJOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ppc.person_id"
        if needs_mps
        else ""
    )
    sel_sql = ",\n    ".join(select_cols)
    grp_sql = ", ".join(group_cols)
    body = f"""
SELECT
    {sel_sql},
    COUNT(DISTINCT ppc.person_id) AS patient_count
FROM patient_primary_clinic AS ppc{mps_join}
GROUP BY {grp_sql}
ORDER BY patient_count DESC, ppc.care_site_name ASC
LIMIT {query_plan.enforced_row_limit}
""".strip()
    return "WITH " + ",\n".join(ctes) + "\n" + body


def compile_deterministic_sql(
    *,
    query_plan: AnalyticalQueryPlan,
    cohort_state: SessionCohortState,
    concept_sets: Sequence[ConceptSetContract],
    outcome_concept_set: ConceptSetContract | None,
    directive: TurnDirective,
    ablation: OrchestratorAblationConfig,
) -> str:
    """Compile a verified AnalyticalQueryPlan + C5 state into PostgreSQL-dialect SQL."""
    schema_arm = ablation.schema_arm
    is_pure_sql_arm = ablation.statistical_arm == StatisticalComputeArm.ARM_A_PURE_SQL_ONLY
    targets = _domain_targets(schema_arm)
    c4_by_id = {cs.concept_set_id: cs for cs in concept_sets}
    if outcome_concept_set is not None:
        c4_by_id[outcome_concept_set.concept_set_id] = outcome_concept_set

    if query_plan.plan_mode == PlanMode.COHORT_LINE_LIST:
        return _compile_cohort_line_list_sql(
            query_plan=query_plan,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            outcome_concept_set=outcome_concept_set,
            schema_arm=schema_arm,
        )

    if query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN and "care_site" in (
        directive.routing.breakdown_dimensions or ()
    ):
        return _compile_clinic_breakdown_sql(
            query_plan=query_plan,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            dims=directive.routing.breakdown_dimensions,
            schema_arm=schema_arm,
        )

    is_condition_temporal_trend = (
        query_plan.plan_mode == PlanMode.TEMPORAL_TREND
        and bool(cohort_state.inclusion_criteria)
        and _primary_domain_for_c4(c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id])
        == OMOPDomain.CONDITION
    )
    ctes, eligible_cte = _compile_person_base_and_criteria_ctes(
        cohort_state=cohort_state,
        c4_by_id=c4_by_id,
        schema_arm=schema_arm,
        procedure_depth_limit=query_plan.procedure_depth_limit,
        apply_date_to_first_only_when_mixed=True,
        skip_date_on_condition_criteria=is_condition_temporal_trend,
    )

    # 1. COMPARE_ARMS_EXTRACT (Family 1: Arm B patient extract vs. Arm A pure SQL aggregate)
    if query_plan.plan_mode == PlanMode.COMPARE_ARMS_EXTRACT and cohort_state.comparison_arms:
        _append_disjoint_arm_ctes(
            ctes,
            eligible_cte=eligible_cte,
            query_plan=query_plan,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            targets=targets,
            include_index_date=False,
        )

        if (
            outcome_concept_set is not None
            and _primary_domain_for_c4(outcome_concept_set) == OMOPDomain.MEASUREMENT
        ):
            out_cte = "outcome_cs"
            ctes.append(
                _compile_concept_set_cte(
                    out_cte,
                    outcome_concept_set,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                )
            )
            m_tbl, m_col, _ = targets[OMOPDomain.MEASUREMENT]
            unit_filter = (
                f"\n  AND mm.unit_concept_id = {query_plan.active_unit_concept_id}"
                if query_plan.active_unit_concept_id is not None
                else ""
            )
            if is_pure_sql_arm and schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    mm.unit_concept_id,
    mm.unit_name,
    COUNT(DISTINCT mm.person_id) AS patient_count,
    ROUND(AVG(mm.value_as_number)::numeric, 3) AS mean_value,
    ROUND(STDDEV_SAMP(mm.value_as_number)::numeric, 3) AS sd_value,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM arm_assignments AS aa
JOIN {m_tbl} AS mm ON mm.person_id = aa.person_id
JOIN {out_cte} AS ocs ON ocs.concept_id = mm.{m_col}
WHERE mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL{unit_filter}
GROUP BY aa.arm_id, aa.arm_label, mm.unit_concept_id, mm.unit_name
ORDER BY aa.arm_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            elif is_pure_sql_arm:
                ctes.append(
                    f"""latest_meas AS (
    SELECT
        aa.arm_id,
        aa.arm_label,
        mm.person_id,
        mm.measurement_concept_id,
        mm.measurement_date,
        mm.value_as_number,
        mm.unit_concept_id,
        ROW_NUMBER() OVER (
            PARTITION BY mm.person_id, mm.measurement_concept_id
            ORDER BY mm.measurement_date DESC, mm.measurement_id DESC
        ) AS rn
    FROM arm_assignments AS aa
    JOIN {m_tbl} AS mm ON mm.person_id = aa.person_id
    JOIN {out_cte} AS ocs ON ocs.concept_id = mm.{m_col}
    WHERE mm.value_as_number IS NOT NULL{unit_filter}
)"""
                )
                body = f"""
SELECT
    lm.arm_id,
    lm.arm_label,
    lm.unit_concept_id,
    COUNT(DISTINCT lm.person_id) AS patient_count,
    ROUND(AVG(lm.value_as_number)::numeric, 3) AS mean_value,
    ROUND(STDDEV_SAMP(lm.value_as_number)::numeric, 3) AS sd_value,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY lm.value_as_number) AS median_value
FROM latest_meas AS lm
WHERE lm.rn = 1
GROUP BY lm.arm_id, lm.arm_label, lm.unit_concept_id
ORDER BY lm.arm_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            elif schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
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
FROM arm_assignments AS aa
JOIN {m_tbl} AS mm ON mm.person_id = aa.person_id
JOIN {out_cte} AS ocs ON ocs.concept_id = mm.{m_col}
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
WHERE mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL{unit_filter}
ORDER BY aa.arm_id, mm.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            else:
                ctes.append(
                    f"""latest_meas AS (
    SELECT
        aa.arm_id,
        aa.arm_label,
        mm.person_id,
        mm.measurement_concept_id,
        mm.measurement_date,
        mm.value_as_number,
        mm.unit_concept_id,
        ROW_NUMBER() OVER (
            PARTITION BY mm.person_id, mm.measurement_concept_id
            ORDER BY mm.measurement_date DESC, mm.measurement_id DESC
        ) AS rn
    FROM arm_assignments AS aa
    JOIN {m_tbl} AS mm ON mm.person_id = aa.person_id
    JOIN {out_cte} AS ocs ON ocs.concept_id = mm.{m_col}
    WHERE mm.value_as_number IS NOT NULL{unit_filter}
)"""
                )
                body = f"""
SELECT
    lm.arm_id,
    lm.arm_label,
    lm.person_id,
    {_omop_age_years_expr("p", "d")} AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name,
    lm.measurement_concept_id,
    mc.concept_name AS measurement_name,
    lm.measurement_date,
    lm.value_as_number,
    lm.unit_concept_id,
    uc.concept_name AS unit_name
FROM latest_meas AS lm
JOIN omop_cdm.person AS p ON p.person_id = lm.person_id
LEFT JOIN omop_cdm.death AS d ON d.person_id = p.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
JOIN vocab.concept AS mc ON mc.concept_id = lm.measurement_concept_id
LEFT JOIN vocab.concept AS uc
  ON uc.concept_id = lm.unit_concept_id AND lm.unit_concept_id > 0
WHERE lm.rn = 1
ORDER BY lm.arm_id, lm.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            if is_pure_sql_arm and schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    COUNT(DISTINCT mps.person_id) AS patient_count,
    ROUND(AVG(mps.age_years)::numeric, 2) AS mean_age_years,
    ROUND(STDDEV_SAMP(mps.age_years)::numeric, 2) AS sd_age_years,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mps.age_years) AS median_age_years,
    COUNT(*) FILTER (WHERE mps.is_deceased) AS deceased_count
FROM arm_assignments AS aa
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
GROUP BY aa.arm_id, aa.arm_label
ORDER BY aa.arm_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            elif is_pure_sql_arm:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    COUNT(DISTINCT p.person_id) AS patient_count
FROM arm_assignments AS aa
JOIN omop_cdm.person AS p ON p.person_id = aa.person_id
GROUP BY aa.arm_id, aa.arm_label
ORDER BY aa.arm_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            elif schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    mps.person_id,
    mps.age_years,
    mps.gender_concept_id,
    mps.gender_name,
    mps.age_band,
    mps.observation_days,
    mps.is_deceased
FROM arm_assignments AS aa
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
ORDER BY aa.arm_id, mps.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
            else:
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    p.person_id,
    {_omop_age_years_expr("p", "d")} AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name
FROM arm_assignments AS aa
JOIN omop_cdm.person AS p ON p.person_id = aa.person_id
LEFT JOIN omop_cdm.death AS d ON d.person_id = p.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
ORDER BY aa.arm_id, p.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 1B. CATEGORICAL_CONTINGENCY_EXTRACT (Family 2: pre-aggregated counts vs Arm A SQL rates)
    if query_plan.plan_mode == PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT:
        has_arms = bool(cohort_state.comparison_arms)
        cohort_idx_cte = _append_cohort_index_cte(
            ctes,
            eligible_cte=eligible_cte,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            targets=targets,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            condition_or_procedure_only=True,
        )
        # MEDIUM-B: When comparing an unanchored complement arm (no cohort_index_dates anchor),
        # apply symmetric cross-sectional lookback across BOTH arms instead of filtering only
        # Arm 0 to >= arm_index_date while scanning the complement arm from birth.
        use_symmetric_unanchored = (
            has_arms and bool(query_plan.complement_arm_indices) and cohort_idx_cte is None
        )
        if has_arms:
            _append_disjoint_arm_ctes(
                ctes,
                eligible_cte=eligible_cte,
                query_plan=query_plan,
                cohort_state=cohort_state,
                c4_by_id=c4_by_id,
                targets=targets,
                include_index_date=not use_symmetric_unanchored,
                cohort_index_cte=cohort_idx_cte,
            )
            group_source_cte = "arm_assignments"
            group_col_expr = "grp.arm_label"
            arm_idx_col: str | None = None if use_symmetric_unanchored else "grp.arm_index_date"
        else:
            cid_join_grp = (
                f"\n    LEFT JOIN {cohort_idx_cte} AS cid ON cid.person_id = ep.person_id"
                if cohort_idx_cte is not None
                else ""
            )
            idx_expr_grp = "cid.first_index_date" if cohort_idx_cte is not None else "NULL::date"
            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                dim = (
                    "mps.age_band"
                    if "age_band" in directive.routing.breakdown_dimensions
                    else "mps.gender_name"
                )
                ctes.append(
                    f"""group_strata AS (
    SELECT ep.person_id, {dim} AS group_label, {idx_expr_grp} AS arm_index_date
    FROM {eligible_cte} AS ep
    JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id{cid_join_grp}
)"""
                )
            elif "age_band" in directive.routing.breakdown_dimensions:
                cdm_age_band = _omop_age_band_expr(_omop_age_years_expr("p", "d_age"))
                ctes.append(
                    f"""group_strata AS (
    SELECT ep.person_id, {cdm_age_band} AS group_label, {idx_expr_grp} AS arm_index_date
    FROM {eligible_cte} AS ep
    JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
    LEFT JOIN omop_cdm.death AS d_age ON d_age.person_id = p.person_id{cid_join_grp}
)"""
                )
            else:
                ctes.append(
                    f"""group_strata AS (
    SELECT ep.person_id, gc.concept_name AS group_label, {idx_expr_grp} AS arm_index_date
    FROM {eligible_cte} AS ep
    JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
    JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id{cid_join_grp}
)"""
                )
            group_source_cte = "group_strata"
            group_col_expr = "grp.group_label"
            arm_idx_col = "grp.arm_index_date"

        is_readmit_outcome = "categorical_outcome=readmission" in query_plan.plan_notes
        if outcome_concept_set is not None:
            out_cte = "cat_outcome_cs"
            ctes.append(
                _compile_concept_set_cte(
                    out_cte,
                    outcome_concept_set,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                )
            )
            out_dom = _primary_domain_for_c4(outcome_concept_set)
            out_tbl, out_col, out_dt = targets[out_dom]
            out_clauses: list[str] = []
            if arm_idx_col is not None:
                out_clauses.append(f"({arm_idx_col} IS NULL OR ev.{out_dt} >= {arm_idx_col})")
            out_clauses.extend(
                _build_date_where_clauses(cohort_state, date_col_expr=f"ev.{out_dt}")
            )
            out_where = f"\n    WHERE {' AND '.join(out_clauses)}" if out_clauses else ""
            ctes.append(
                f"""cat_outcome_persons AS (
    SELECT DISTINCT grp.person_id
    FROM {group_source_cte} AS grp
    JOIN {out_tbl} AS ev ON ev.person_id = grp.person_id
    JOIN {out_cte} AS ocs ON ocs.concept_id = ev.{out_col}{out_where}
)"""
            )
            outcome_join = "LEFT JOIN cat_outcome_persons AS op ON op.person_id = grp.person_id"
            event_cond = "op.person_id IS NOT NULL"
        elif is_readmit_outcome and schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            readmit_clauses = [
                "me.visit_concept_id = 9201",
                "me.is_30d_readmission = TRUE",
            ]
            if arm_idx_col is not None:
                readmit_clauses.append(
                    f"({arm_idx_col} IS NULL OR me.visit_start_date >= {arm_idx_col})"
                )
            readmit_clauses.extend(
                _build_date_where_clauses(cohort_state, date_col_expr="me.visit_start_date")
            )
            ctes.append(
                f"""cat_outcome_persons AS (
    SELECT DISTINCT grp.person_id
    FROM {group_source_cte} AS grp
    JOIN analytics_mart.mart_encounters AS me ON me.person_id = grp.person_id
    WHERE {" AND ".join(readmit_clauses)}
)"""
            )
            outcome_join = "LEFT JOIN cat_outcome_persons AS op ON op.person_id = grp.person_id"
            event_cond = "op.person_id IS NOT NULL"
        elif is_readmit_outcome:
            # CRITICAL-01: True 30-day inpatient readmission over omop_cdm.visit_occurrence
            readmit_clauses = ["vo.visit_concept_id = 9201"]
            if arm_idx_col is not None:
                readmit_clauses.append(
                    f"({arm_idx_col} IS NULL OR vo.visit_start_date >= {arm_idx_col})"
                )
            readmit_clauses.extend(
                _build_date_where_clauses(cohort_state, date_col_expr="vo.visit_start_date")
            )
            ctes.append(
                f"""cat_outcome_persons AS (
    SELECT DISTINCT grp.person_id
    FROM {group_source_cte} AS grp
    JOIN omop_cdm.visit_occurrence AS vo ON vo.person_id = grp.person_id
    WHERE {" AND ".join(readmit_clauses)}
      AND EXISTS (
          SELECT 1
          FROM omop_cdm.visit_occurrence AS prev_vo
          WHERE prev_vo.person_id = vo.person_id
            AND prev_vo.visit_concept_id = 9201
            AND prev_vo.visit_occurrence_id <> vo.visit_occurrence_id
            AND vo.visit_start_date >= prev_vo.visit_end_date + INTERVAL '1 day'
            AND vo.visit_start_date <= prev_vo.visit_end_date + INTERVAL '30 days'
      )
)"""
            )
            outcome_join = "LEFT JOIN cat_outcome_persons AS op ON op.person_id = grp.person_id"
            event_cond = "op.person_id IS NOT NULL"
        elif schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            outcome_join = (
                "JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = grp.person_id"
            )
            death_date_clauses = _build_date_where_clauses(
                cohort_state, date_col_expr="mps.death_date"
            )
            extra_death = (" AND " + " AND ".join(death_date_clauses)) if death_date_clauses else ""
            if arm_idx_col is not None:
                event_cond = (
                    f"(mps.is_deceased = TRUE AND "
                    f"({arm_idx_col} IS NULL OR mps.death_date IS NULL "
                    f"OR mps.death_date >= {arm_idx_col}){extra_death})"
                )
            else:
                event_cond = f"(mps.is_deceased = TRUE{extra_death})"
        else:
            outcome_join = "LEFT JOIN omop_cdm.death AS d ON d.person_id = grp.person_id"
            death_date_clauses = _build_date_where_clauses(
                cohort_state, date_col_expr="d.death_date"
            )
            extra_death = (" AND " + " AND ".join(death_date_clauses)) if death_date_clauses else ""
            if arm_idx_col is not None:
                event_cond = (
                    f"(d.person_id IS NOT NULL AND "
                    f"({arm_idx_col} IS NULL OR d.death_date IS NULL "
                    f"OR d.death_date >= {arm_idx_col}){extra_death})"
                )
            else:
                event_cond = f"(d.person_id IS NOT NULL{extra_death})"

        if is_pure_sql_arm:
            body = f"""
SELECT
    {group_col_expr} AS group_label,
    COUNT(DISTINCT grp.person_id) AS total_patients,
    COUNT(DISTINCT grp.person_id) FILTER (WHERE {event_cond}) AS event_patients,
    ROUND(
        (COUNT(DISTINCT grp.person_id) FILTER (WHERE {event_cond})::numeric * 100.0)
        / NULLIF(COUNT(DISTINCT grp.person_id), 0),
        2
    ) AS event_rate_pct
FROM {group_source_cte} AS grp
{outcome_join}
GROUP BY {group_col_expr}
ORDER BY group_label
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            body = f"""
SELECT
    {group_col_expr} AS group_label,
    CASE WHEN {event_cond} THEN 'event' ELSE 'no_event' END AS outcome_label,
    COUNT(DISTINCT grp.person_id) AS person_count
FROM {group_source_cte} AS grp
{outcome_join}
GROUP BY {group_col_expr}, CASE WHEN {event_cond} THEN 'event' ELSE 'no_event' END
ORDER BY group_label, outcome_label
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 1C. TREATMENT_PATHWAY_EXTRACT (Family 5: post-index Drug eras)
    if query_plan.plan_mode == PlanMode.TREATMENT_PATHWAY_EXTRACT:
        cohort_idx_cte = _append_cohort_index_cte(
            ctes,
            eligible_cte=eligible_cte,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            targets=targets,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            condition_or_procedure_only=True,
        )
        cid_join = (
            f"\n    JOIN {cohort_idx_cte} AS cid ON cid.person_id = ep.person_id"
            if cohort_idx_cte is not None
            else ""
        )
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            era_where = ["mce.era_domain = 'Drug'"]
            if cohort_idx_cte is not None:
                era_where.append("mce.era_start_date >= cid.first_index_date")
            era_where.extend(
                _build_date_where_clauses(cohort_state, date_col_expr="mce.era_start_date")
            )
            where_block = "\n      AND ".join(era_where)
            if is_pure_sql_arm:
                body = f"""
SELECT
    mce.era_concept_id,
    mce.era_name AS ingredient_name,
    COUNT(DISTINCT mce.person_id) AS patient_count,
    COUNT(*) AS era_count
FROM {eligible_cte} AS ep{cid_join}
JOIN analytics_mart.mart_clinical_eras AS mce ON mce.person_id = ep.person_id
WHERE {where_block}
GROUP BY mce.era_concept_id, mce.era_name
ORDER BY patient_count DESC
LIMIT 50
""".strip()
            else:
                ctes.append(
                    f"""ranked_eras AS (
    SELECT
        mce.person_id,
        ROW_NUMBER() OVER (
            PARTITION BY mce.person_id
            ORDER BY mce.era_start_date ASC, mce.era_concept_id ASC
        ) AS step_index,
        mce.era_name AS ingredient_name
    FROM {eligible_cte} AS ep{cid_join}
    JOIN analytics_mart.mart_clinical_eras AS mce ON mce.person_id = ep.person_id
    WHERE {where_block}
)"""
                )
                body = f"""
SELECT
    re.person_id,
    re.step_index,
    re.ingredient_name
FROM ranked_eras AS re
WHERE re.step_index <= 10
ORDER BY re.person_id, re.step_index
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            era_clauses: list[str] = []
            if cohort_idx_cte is not None:
                era_clauses.append("de.drug_era_start_date >= cid.first_index_date")
            era_clauses.extend(
                _build_date_where_clauses(cohort_state, date_col_expr="de.drug_era_start_date")
            )
            where_sql = f"\n    WHERE {' AND '.join(era_clauses)}" if era_clauses else ""
            if is_pure_sql_arm:
                ctes.append(
                    f"""drug_counts AS (
    SELECT
        de.drug_concept_id AS era_concept_id,
        COUNT(DISTINCT de.person_id) AS patient_count,
        COUNT(*) AS era_count
    FROM {eligible_cte} AS ep{cid_join}
    JOIN omop_cdm.drug_era AS de ON de.person_id = ep.person_id{where_sql}
    GROUP BY de.drug_concept_id
)"""
                )
                body = """
SELECT
    dc.era_concept_id,
    c.concept_name AS ingredient_name,
    dc.patient_count,
    dc.era_count
FROM drug_counts AS dc
JOIN vocab.concept AS c ON c.concept_id = dc.era_concept_id
ORDER BY dc.patient_count DESC
LIMIT 50
""".strip()
            else:
                # CRITICAL-01: Rank drug_era first, filter step_index<=10, join vocab outer
                ctes.append(
                    f"""ranked_eras AS (
    SELECT
        de.person_id,
        de.drug_concept_id,
        ROW_NUMBER() OVER (
            PARTITION BY de.person_id
            ORDER BY de.drug_era_start_date ASC, de.drug_concept_id ASC
        ) AS step_index
    FROM {eligible_cte} AS ep{cid_join}
    JOIN omop_cdm.drug_era AS de ON de.person_id = ep.person_id{where_sql}
)"""
                )
                body = f"""
SELECT
    re.person_id,
    re.step_index,
    c.concept_name AS ingredient_name
FROM ranked_eras AS re
JOIN vocab.concept AS c ON c.concept_id = re.drug_concept_id
WHERE re.step_index <= 10
ORDER BY re.person_id, re.step_index
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 2A. SURVIVAL_EXTRACT (Family 3: non-negative index-anchored survival & initial-treatment arms)
    if query_plan.plan_mode == PlanMode.SURVIVAL_EXTRACT:
        has_arms = bool(cohort_state.comparison_arms)
        cohort_idx_cte = _append_cohort_index_cte(
            ctes,
            eligible_cte=eligible_cte,
            cohort_state=cohort_state,
            c4_by_id=c4_by_id,
            targets=targets,
            procedure_depth_limit=query_plan.procedure_depth_limit,
            condition_or_procedure_only=has_arms,
        )
        if has_arms:
            _append_disjoint_arm_ctes(
                ctes,
                eligible_cte=eligible_cte,
                query_plan=query_plan,
                cohort_state=cohort_state,
                c4_by_id=c4_by_id,
                targets=targets,
                include_index_date=True,
                initial_treatment_assignment=True,
                cohort_index_cte=cohort_idx_cte,
            )
            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                ctes.append(
                    """survival_index AS (
    SELECT
        aa.person_id,
        aa.arm_label AS group_id,
        GREATEST(
            mps.observation_period_start_date,
            LEAST(
                COALESCE(aa.arm_index_date, mps.observation_period_start_date),
                COALESCE(mps.death_date, mps.observation_period_end_date),
                mps.observation_period_end_date
            )
        ) AS index_date,
        mps.observation_period_end_date,
        mps.death_date,
        mps.is_deceased
    FROM arm_assignments AS aa
    JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = aa.person_id
    WHERE COALESCE(aa.arm_index_date, mps.observation_period_start_date)
          <= COALESCE(mps.death_date, mps.observation_period_end_date)
)"""
                )
            else:
                ctes.append(
                    """survival_index AS (
    SELECT
        aa.person_id,
        aa.arm_label AS group_id,
        GREATEST(
            op.observation_period_start_date,
            LEAST(
                COALESCE(aa.arm_index_date, op.observation_period_start_date),
                COALESCE(d.death_date, op.observation_period_end_date),
                op.observation_period_end_date
            )
        ) AS index_date,
        op.observation_period_end_date,
        d.death_date,
        (d.person_id IS NOT NULL) AS is_deceased
    FROM arm_assignments AS aa
    JOIN omop_cdm.observation_period AS op ON op.person_id = aa.person_id
    LEFT JOIN omop_cdm.death AS d ON d.person_id = aa.person_id
    WHERE COALESCE(aa.arm_index_date, op.observation_period_start_date)
          <= COALESCE(d.death_date, op.observation_period_end_date)
)"""
                )
        else:
            idx_join = (
                f"LEFT JOIN {cohort_idx_cte} AS cid ON cid.person_id = ep.person_id"
                if cohort_idx_cte is not None
                else ""
            )
            idx_expr = "cid.first_index_date" if cohort_idx_cte is not None else "NULL::date"

            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                if "gender" in directive.routing.breakdown_dimensions:
                    grp_expr = "mps.gender_name"
                elif "age_band" in directive.routing.breakdown_dimensions:
                    grp_expr = "mps.age_band"
                else:
                    grp_expr = "'All Cohort'::text"
                ctes.append(
                    f"""survival_index AS (
    SELECT
        ep.person_id,
        {grp_expr} AS group_id,
        GREATEST(
            mps.observation_period_start_date,
            LEAST(
                COALESCE({idx_expr}, mps.observation_period_start_date),
                COALESCE(mps.death_date, mps.observation_period_end_date),
                mps.observation_period_end_date
            )
        ) AS index_date,
        mps.observation_period_end_date,
        mps.death_date,
        mps.is_deceased
    FROM {eligible_cte} AS ep
    JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
    {idx_join}
)"""
                )
            else:
                age_calc = _omop_age_years_expr("p", "d")
                if "gender" in directive.routing.breakdown_dimensions:
                    cdm_grp_expr = "gc.concept_name"
                    cdm_grp_joins = (
                        "\n    JOIN omop_cdm.person AS p ON p.person_id = ep.person_id"
                        "\n    JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id"
                    )
                elif "age_band" in directive.routing.breakdown_dimensions:
                    cdm_grp_expr = _omop_age_band_expr(age_calc)
                    cdm_grp_joins = "\n    JOIN omop_cdm.person AS p ON p.person_id = ep.person_id"
                else:
                    cdm_grp_expr = "'All Cohort'::text"
                    cdm_grp_joins = ""
                ctes.append(
                    f"""survival_index AS (
    SELECT
        ep.person_id,
        {cdm_grp_expr} AS group_id,
        GREATEST(
            op.observation_period_start_date,
            LEAST(
                COALESCE({idx_expr}, op.observation_period_start_date),
                COALESCE(d.death_date, op.observation_period_end_date),
                op.observation_period_end_date
            )
        ) AS index_date,
        op.observation_period_end_date,
        d.death_date,
        (d.person_id IS NOT NULL) AS is_deceased
    FROM {eligible_cte} AS ep
    JOIN omop_cdm.observation_period AS op ON op.person_id = ep.person_id{cdm_grp_joins}
    LEFT JOIN omop_cdm.death AS d ON d.person_id = ep.person_id
    {idx_join}
)"""
                )

        if outcome_concept_set is not None:
            out_cte = "surv_outcome_cs"
            ctes.append(
                _compile_concept_set_cte(
                    out_cte,
                    outcome_concept_set,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                )
            )
            out_dom = _primary_domain_for_c4(outcome_concept_set)
            out_tbl, out_col, out_dt = targets[out_dom]
            ctes.append(
                f"""survival_events AS (
    SELECT
        si.person_id,
        MIN(ev.{out_dt}) AS event_date
    FROM survival_index AS si
    JOIN {out_tbl} AS ev ON ev.person_id = si.person_id
    JOIN {out_cte} AS ocs ON ocs.concept_id = ev.{out_col}
    WHERE ev.{out_dt} >= si.index_date
      AND ev.{out_dt} <= si.observation_period_end_date
    GROUP BY si.person_id
)"""
            )
            ctes.append(
                """survival_rows AS (
    SELECT
        si.person_id,
        si.group_id,
        GREATEST(
            0,
            (
                LEAST(
                    COALESCE(se.event_date, si.death_date, si.observation_period_end_date),
                    si.observation_period_end_date
                ) - si.index_date
            )
        )::integer AS duration_days,
        (se.event_date IS NOT NULL) AS event_flag
    FROM survival_index AS si
    LEFT JOIN survival_events AS se ON se.person_id = si.person_id
)"""
            )
        else:
            ctes.append(
                """survival_rows AS (
    SELECT
        si.person_id,
        si.group_id,
        GREATEST(
            0,
            (
                LEAST(
                    COALESCE(si.death_date, si.observation_period_end_date),
                    si.observation_period_end_date
                ) - si.index_date
            )
        )::integer AS duration_days,
        (
            si.is_deceased = TRUE
            AND si.death_date IS NOT NULL
            AND si.death_date >= si.index_date
        ) AS event_flag
    FROM survival_index AS si
)"""
            )

        if is_pure_sql_arm:
            body = f"""
SELECT
    sr.group_id,
    COUNT(DISTINCT sr.person_id) AS patient_count,
    COUNT(*) FILTER (WHERE sr.event_flag) AS event_count,
    ROUND(
        (COUNT(*) FILTER (WHERE sr.event_flag)::numeric * 100.0)
        / NULLIF(COUNT(*), 0),
        2
    ) AS event_rate_pct,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sr.duration_days) AS median_followup_days
FROM survival_rows AS sr
GROUP BY sr.group_id
ORDER BY sr.group_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            body = f"""
SELECT
    sr.person_id,
    sr.group_id,
    sr.duration_days,
    sr.event_flag
FROM survival_rows AS sr
ORDER BY sr.group_id, sr.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 2B. PATIENT_LEVEL_EXTRACT (Fallback Tier 2)
    if query_plan.plan_mode == PlanMode.PATIENT_LEVEL_EXTRACT:
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            body = f"""
SELECT
    mps.person_id,
    mps.age_years,
    mps.age_band,
    mps.gender_concept_id,
    mps.gender_name,
    mps.observation_period_start_date,
    mps.observation_period_end_date,
    mps.observation_days,
    mps.is_deceased,
    mps.death_date
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
ORDER BY mps.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            body = f"""
SELECT
    p.person_id,
    {_omop_age_years_expr("p", "d")} AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name,
    op.observation_period_start_date,
    op.observation_period_end_date
FROM {eligible_cte} AS ep
JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
LEFT JOIN omop_cdm.death AS d ON d.person_id = p.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
JOIN omop_cdm.observation_period AS op ON op.person_id = p.person_id
ORDER BY p.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 3. READMISSION_RATE (Tier 1 canonical KPI)
    if query_plan.plan_mode == PlanMode.READMISSION_RATE:
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            body = f"""
SELECT
    me.age_band_at_visit,
    COUNT(*) FILTER (WHERE me.is_30d_readmission) AS readmission_count,
    COUNT(*) AS inpatient_visit_count,
    ROUND(
        (COUNT(*) FILTER (WHERE me.is_30d_readmission)::numeric * 100.0)
        / NULLIF(COUNT(*), 0),
        2
    ) AS readmission_rate_pct
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_encounters AS me ON me.person_id = ep.person_id
WHERE me.visit_concept_id = 9201
GROUP BY me.age_band_at_visit
ORDER BY me.age_band_at_visit
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            body = f"""
SELECT
    COUNT(DISTINCT vo.visit_occurrence_id) AS inpatient_visit_count
FROM {eligible_cte} AS ep
JOIN omop_cdm.visit_occurrence AS vo ON vo.person_id = ep.person_id
WHERE vo.visit_concept_id = 9201
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 4. COHORT_INCIDENCE (C3 new_onset_condition_incidence_per_1000_person_years)
    if query_plan.plan_mode == PlanMode.COHORT_INCIDENCE and cohort_state.inclusion_criteria:
        first_crit = cohort_state.inclusion_criteria[0]
        first_cs = c4_by_id[first_crit.concept_set_id]
        dom = _primary_domain_for_c4(first_cs)
        tbl, col, dt_col = targets[dom]
        cs_cte = "inc_rate_cs"
        ctes.append(
            _compile_concept_set_cte(
                cs_cte, first_cs, procedure_depth_limit=query_plan.procedure_depth_limit
            )
        )
        db = cohort_state.base_population.date_bounds
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            obs_filter = (
                "WHERE ev.is_within_observation_period = TRUE"
                if dom == OMOPDomain.CONDITION
                else ""
            )
            having_clauses: list[str] = []
            if db.start_date is not None:
                having_clauses.append(f"MIN(ev.{dt_col}) >= DATE '{db.start_date.isoformat()}'")
            if db.end_date is not None:
                having_clauses.append(f"MIN(ev.{dt_col}) <= DATE '{db.end_date.isoformat()}'")
            having_sql = f"\n    HAVING {' AND '.join(having_clauses)}" if having_clauses else ""

            denom_clauses = _build_date_where_clauses(
                cohort_state, date_col_expr="ptm.month_start_date"
            )
            denom_where = f"\n    WHERE {' AND '.join(denom_clauses)}" if denom_clauses else ""

            ctes.append(
                "\n".join(
                    [
                        "first_onset AS (",
                        "    SELECT",
                        "        ev.person_id,",
                        f"        MIN(ev.{dt_col}) AS first_onset_date",
                        f"    FROM {eligible_cte} AS ep",
                        f"    JOIN {tbl} AS ev ON ev.person_id = ep.person_id",
                        f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}",
                        *(["    " + obs_filter] if obs_filter else []),
                        f"    GROUP BY ev.person_id{having_sql}",
                        ")",
                    ]
                )
            )
            ctes.append(
                "\n".join(
                    [
                        "person_time_denom AS (",
                        "    SELECT SUM(ptm.active_person_years) AS total_person_years",
                        f"    FROM analytics_mart.mart_person_time_monthly AS ptm{denom_where}",
                        ")",
                    ]
                )
            )
            body = """
SELECT
    COUNT(DISTINCT fo.person_id) AS incident_patients,
    ROUND(d.total_person_years::numeric, 2) AS total_person_years,
    ROUND(
        (COUNT(DISTINCT fo.person_id)::numeric * 1000.0)
        / NULLIF(d.total_person_years, 0),
        3
    ) AS incidence_per_1000_py
FROM first_onset AS fo
JOIN person_time_denom AS d ON TRUE
GROUP BY d.total_person_years
""".strip()
        else:
            ctes.append(
                "\n".join(
                    [
                        "first_onset AS (",
                        "    SELECT",
                        "        ev.person_id,",
                        f"        MIN(ev.{dt_col}) AS first_onset_date",
                        f"    FROM {eligible_cte} AS ep",
                        f"    JOIN {tbl} AS ev ON ev.person_id = ep.person_id",
                        f"    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}",
                        "    JOIN omop_cdm.observation_period AS op ON op.person_id = ev.person_id",
                        f"    WHERE ev.{dt_col} >= op.observation_period_start_date",
                        f"      AND ev.{dt_col} <= op.observation_period_end_date",
                        "    GROUP BY ev.person_id",
                        ")",
                    ]
                )
            )
            ctes.append(
                """person_time_denom AS (
    SELECT
        SUM((op.observation_period_end_date - op.observation_period_start_date + 1)::numeric)
        / 365.25 AS total_person_years
    FROM omop_cdm.observation_period AS op
)"""
            )
            body = """
SELECT
    COUNT(DISTINCT fo.person_id) AS incident_patients,
    ROUND(d.total_person_years::numeric, 2) AS total_person_years,
    ROUND(
        (COUNT(DISTINCT fo.person_id)::numeric * 1000.0)
        / NULLIF(d.total_person_years, 0),
        3
    ) AS incidence_per_1000_py
FROM first_onset AS fo
JOIN person_time_denom AS d ON TRUE
GROUP BY d.total_person_years
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 5. DRUG_PERSISTENCE (C3 drug_era_persistence_days over mart_clinical_eras era_domain='Drug')
    if query_plan.plan_mode == PlanMode.DRUG_PERSISTENCE and cohort_state.inclusion_criteria:
        drug_cs = next(
            (
                c4_by_id[c.concept_set_id]
                for c in cohort_state.inclusion_criteria
                if _primary_domain_for_c4(c4_by_id[c.concept_set_id]) == OMOPDomain.DRUG
            ),
            c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id],
        )
        cs_cte = "pers_cs"
        ctes.append(
            _compile_concept_set_cte(
                cs_cte, drug_cs, procedure_depth_limit=query_plan.procedure_depth_limit
            )
        )
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            era_dates = _build_date_where_clauses(cohort_state, date_col_expr="mce.era_start_date")
            extra_where = ("\n  AND " + "\n  AND ".join(era_dates)) if era_dates else ""
            body = f"""
SELECT
    COUNT(DISTINCT mce.person_id) AS patient_count,
    COUNT(*) AS era_count,
    ROUND(AVG(mce.era_duration_days)::numeric, 2) AS mean_persistence_days,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mce.era_duration_days) AS median_persistence_days
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_clinical_eras AS mce ON mce.person_id = ep.person_id
JOIN {cs_cte} AS cs ON cs.concept_id = mce.era_concept_id
WHERE mce.era_domain = 'Drug'{extra_where}
""".strip()
        else:
            era_dates = _build_date_where_clauses(
                cohort_state, date_col_expr="de.drug_era_start_date"
            )
            where_sql = f"\nWHERE {' AND '.join(era_dates)}" if era_dates else ""
            body = f"""
SELECT
    COUNT(DISTINCT de.person_id) AS patient_count,
    COUNT(*) AS era_count,
    ROUND(AVG(de.drug_era_end_date - de.drug_era_start_date + 1)::numeric, 2)
        AS mean_persistence_days,
    PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY (de.drug_era_end_date - de.drug_era_start_date + 1)
    ) AS median_persistence_days
FROM {eligible_cte} AS ep
JOIN omop_cdm.drug_era AS de ON de.person_id = ep.person_id
JOIN {cs_cte} AS cs ON cs.concept_id = de.drug_concept_id{where_sql}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 6. MEASUREMENT_SUMMARY (Tier 1 unit-locked & panel-separated)
    if query_plan.plan_mode == PlanMode.MEASUREMENT_SUMMARY:
        meas_c4 = outcome_concept_set or (
            c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id]
            if cohort_state.inclusion_criteria
            else None
        )
        if meas_c4 is not None:
            cs_cte = "meas_cs"
            ctes.append(
                _compile_concept_set_cte(
                    cs_cte,
                    meas_c4,
                    procedure_depth_limit=query_plan.procedure_depth_limit,
                )
            )
            m_tbl, m_col, _ = targets[OMOPDomain.MEASUREMENT]
            unit_filter = (
                f"\n  AND mm.unit_concept_id = {query_plan.active_unit_concept_id}"
                if query_plan.active_unit_concept_id is not None
                else ""
            )
            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
                body = f"""
SELECT
    mm.measurement_concept_id,
    mm.measurement_name,
    mm.unit_concept_id,
    mm.unit_name,
    COUNT(DISTINCT mm.person_id) AS patient_count,
    ROUND(AVG(mm.value_as_number)::numeric, 2) AS mean_value,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM {eligible_cte} AS ep
JOIN {m_tbl} AS mm ON mm.person_id = ep.person_id
JOIN {cs_cte} AS cs ON cs.concept_id = mm.{m_col}
WHERE mm.is_latest_per_patient_concept = TRUE
  AND mm.value_as_number IS NOT NULL{unit_filter}
GROUP BY mm.measurement_concept_id, mm.measurement_name, mm.unit_concept_id, mm.unit_name
ORDER BY patient_count DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
            else:
                body = f"""
SELECT
    mm.measurement_concept_id,
    mc.concept_name AS measurement_name,
    mm.unit_concept_id,
    uc.concept_name AS unit_name,
    COUNT(DISTINCT mm.person_id) AS patient_count,
    ROUND(AVG(mm.value_as_number)::numeric, 2) AS mean_value,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY mm.value_as_number) AS median_value
FROM {eligible_cte} AS ep
JOIN {m_tbl} AS mm ON mm.person_id = ep.person_id
JOIN {cs_cte} AS cs ON cs.concept_id = mm.{m_col}
JOIN vocab.concept AS mc ON mc.concept_id = mm.measurement_concept_id
LEFT JOIN vocab.concept AS uc
  ON uc.concept_id = mm.unit_concept_id AND mm.unit_concept_id > 0
WHERE mm.value_as_number IS NOT NULL{unit_filter}
GROUP BY mm.measurement_concept_id, mc.concept_name, mm.unit_concept_id, uc.concept_name
ORDER BY patient_count DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
            return "WITH " + ",\n".join(ctes) + "\n" + body

    # 7. TEMPORAL_TREND (Condition era-overlap prevalence & Visit/Event monthly trends)
    if query_plan.plan_mode == PlanMode.TEMPORAL_TREND and cohort_state.inclusion_criteria:
        first_crit = cohort_state.inclusion_criteria[0]
        first_cs = c4_by_id[first_crit.concept_set_id]
        dom = _primary_domain_for_c4(first_cs)
        tbl, col, dt_col = targets[dom]
        cs_cte = "trend_cs"
        ctes.append(
            _compile_concept_set_cte(
                cs_cte,
                first_cs,
                procedure_depth_limit=query_plan.procedure_depth_limit,
            )
        )
        effective_granularity = (
            TemporalGranularity.MONTH
            if (
                cohort_state.active_granularity == TemporalGranularity.NONE
                and query_plan.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
            )
            else cohort_state.active_granularity
        )
        is_tier2_ts = query_plan.analytical_tier == AnalyticalTier.TIER_2_INFERENTIAL
        trunc_unit = _DATE_TRUNC_UNIT.get(effective_granularity, "month")
        db = cohort_state.base_population.date_bounds
        min_date = db.start_date.isoformat() if db.start_date is not None else "2020-01-01"
        end_date_clause = (
            f"\n      AND ptm.month_start_date <= DATE '{db.end_date.isoformat()}'"
            if db.end_date is not None
            else ""
        )

        if (
            schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
            and effective_granularity == TemporalGranularity.MONTH
            and dom == OMOPDomain.CONDITION
        ):
            # Active Condition Era Period Prevalence per 1,000 active persons (C3 parity).
            # Uses PG18 range_agg(daterange) for exact month overlap within Layer 3 budget.
            ctes.append(
                f"""monthly_denom AS (
    SELECT
        ptm.year_month,
        ptm.month_start_date,
        ptm.month_end_date,
        SUM(ptm.active_person_count) AS active_person_count
    FROM analytics_mart.mart_person_time_monthly AS ptm
    WHERE ptm.month_start_date >= DATE '{min_date}'{end_date_clause}
    GROUP BY ptm.year_month, ptm.month_start_date, ptm.month_end_date
)"""
            )
            ctes.append(
                f"""qualifying_eras AS MATERIALIZED (
    SELECT
        mce.person_id,
        range_agg(daterange(mce.era_start_date, mce.era_end_date, '[]')) AS active_ranges
    FROM {eligible_cte} AS ep
    JOIN analytics_mart.mart_clinical_eras AS mce ON mce.person_id = ep.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = mce.era_concept_id
    WHERE mce.era_domain = 'Condition'
      AND mce.era_end_date >= DATE '{min_date}'
    GROUP BY mce.person_id
)"""
            )
            ctes.append(
                """monthly_num AS (
    SELECT
        md.month_start_date,
        COUNT(DISTINCT qe.person_id) AS patient_count
    FROM monthly_denom AS md
    JOIN qualifying_eras AS qe
      ON qe.active_ranges && daterange(md.month_start_date, md.month_end_date, '[]')
    GROUP BY md.month_start_date
)"""
            )
            if is_tier2_ts:
                body = f"""
SELECT
    md.year_month,
    ROUND(
        (COALESCE(mn.patient_count, 0)::numeric * 1000.0)
        / NULLIF(md.active_person_count, 0),
        3
    ) AS rate_per_1000_person_months,
    COALESCE(mn.patient_count, 0) AS event_count,
    md.active_person_count AS active_denominator
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month ASC
LIMIT {query_plan.enforced_row_limit}
""".strip()
            else:
                body = f"""
SELECT
    md.year_month,
    COALESCE(mn.patient_count, 0) AS patient_count,
    md.active_person_count,
    ROUND(
        (COALESCE(mn.patient_count, 0)::numeric * 1000.0)
        / NULLIF(md.active_person_count, 0),
        3
    ) AS prevalence_per_1000
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        elif (
            schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
            and effective_granularity == TemporalGranularity.MONTH
        ):
            ev_end_clause = (
                f"\n      AND ev.{dt_col} <= DATE '{db.end_date.isoformat()}'"
                if db.end_date is not None
                else ""
            )
            ctes.append(
                f"""monthly_denom AS (
    SELECT
        ptm.year_month,
        ptm.month_start_date,
        SUM(ptm.active_person_count) AS active_person_count
    FROM analytics_mart.mart_person_time_monthly AS ptm
    WHERE ptm.month_start_date >= DATE '{min_date}'{end_date_clause}
    GROUP BY ptm.year_month, ptm.month_start_date
)"""
            )
            ctes.append(
                f"""monthly_num AS (
    SELECT
        DATE_TRUNC('month', ev.{dt_col})::date AS month_start_date,
        COUNT(DISTINCT ev.person_id) AS patient_count,
        COUNT(*) AS event_count
    FROM {eligible_cte} AS ep
    JOIN {tbl} AS ev ON ev.person_id = ep.person_id
    JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}
    WHERE ev.{dt_col} >= DATE '{min_date}'{ev_end_clause}
    GROUP BY DATE_TRUNC('month', ev.{dt_col})::date
)"""
            )
            if is_tier2_ts:
                body = f"""
SELECT
    md.year_month,
    ROUND(
        (COALESCE(mn.patient_count, 0)::numeric * 1000.0)
        / NULLIF(md.active_person_count, 0),
        3
    ) AS rate_per_1000_person_months,
    COALESCE(mn.event_count, 0) AS event_count,
    md.active_person_count AS active_denominator
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month ASC
LIMIT {query_plan.enforced_row_limit}
""".strip()
            else:
                body = f"""
SELECT
    md.year_month,
    COALESCE(mn.patient_count, 0) AS patient_count,
    COALESCE(mn.event_count, 0) AS event_count,
    md.active_person_count,
    ROUND(
        (COALESCE(mn.patient_count, 0)::numeric * 1000.0)
        / NULLIF(md.active_person_count, 0),
        3
    ) AS rate_per_1000
FROM monthly_denom AS md
LEFT JOIN monthly_num AS mn ON mn.month_start_date = md.month_start_date
ORDER BY md.year_month DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            ev_end_clause = (
                f"\n  AND ev.{dt_col} <= DATE '{db.end_date.isoformat()}'"
                if db.end_date is not None
                else ""
            )
            body = f"""
SELECT
    DATE_TRUNC('{trunc_unit}', ev.{dt_col})::date AS period_start,
    COUNT(DISTINCT ev.person_id) AS patient_count,
    COUNT(*) AS event_count
FROM {eligible_cte} AS ep
JOIN {tbl} AS ev ON ev.person_id = ep.person_id
JOIN {cs_cte} AS cs ON cs.concept_id = ev.{col}
WHERE ev.{dt_col} >= DATE '{min_date}'{ev_end_clause}
GROUP BY DATE_TRUNC('{trunc_unit}', ev.{dt_col})::date
ORDER BY period_start DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 8. DEMOGRAPHIC_BREAKDOWN (stratified by gender / age_band / race)
    if query_plan.plan_mode == PlanMode.DEMOGRAPHIC_BREAKDOWN:
        dims = directive.routing.breakdown_dimensions or ("gender",)
        if cohort_state.comparison_arms:
            _append_disjoint_arm_ctes(
                ctes,
                eligible_cte=eligible_cte,
                query_plan=query_plan,
                cohort_state=cohort_state,
                c4_by_id=c4_by_id,
                targets=targets,
                include_index_date=False,
            )
            breakdown_source_cte = "arm_assignments"
        else:
            breakdown_source_cte = eligible_cte
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
            select_cols: list[str] = []
            group_cols: list[str] = []
            if "gender" in dims:
                select_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
                group_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
            if "age_band" in dims:
                select_cols.append("mps.age_band")
                group_cols.append("mps.age_band")
            if "race" in dims:
                select_cols.extend(["mps.race_concept_id", "mps.race_name"])
                group_cols.extend(["mps.race_concept_id", "mps.race_name"])
            if not select_cols:
                select_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
                group_cols.extend(["mps.gender_concept_id", "mps.gender_name"])
            sel_sql = ",\n    ".join(select_cols)
            grp_sql = ", ".join(group_cols)
            body = f"""
SELECT
    {sel_sql},
    COUNT(DISTINCT ep.person_id) AS patient_count
FROM {breakdown_source_cte} AS ep
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
GROUP BY {grp_sql}
ORDER BY patient_count DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            cdm_sel: list[str] = []
            cdm_grp: list[str] = []
            cdm_joins = ["JOIN omop_cdm.person AS p ON p.person_id = ep.person_id"]
            if "gender" in dims:
                cdm_sel.extend(["p.gender_concept_id", "gc.concept_name AS gender_name"])
                cdm_grp.extend(["p.gender_concept_id", "gc.concept_name"])
                cdm_joins.append("JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id")
            if "age_band" in dims:
                ab_expr = _omop_age_band_expr(_omop_age_years_expr("p", "d_age"))
                cdm_sel.append(f"{ab_expr} AS age_band")
                cdm_grp.append(ab_expr)
                cdm_joins.append(
                    "LEFT JOIN omop_cdm.death AS d_age ON d_age.person_id = p.person_id"
                )
            if not cdm_sel:
                cdm_sel.extend(["p.gender_concept_id", "gc.concept_name AS gender_name"])
                cdm_grp.extend(["p.gender_concept_id", "gc.concept_name"])
                cdm_joins.append("JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id")
            sel_sql = ",\n    ".join(cdm_sel)
            grp_sql = ", ".join(cdm_grp)
            join_sql = "\n".join(cdm_joins)
            body = f"""
SELECT
    {sel_sql},
    COUNT(DISTINCT ep.person_id) AS patient_count
FROM {breakdown_source_cte} AS ep
{join_sql}
GROUP BY {grp_sql}
ORDER BY patient_count DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 9. Default COHORT_PREVALENCE / PROCEDURE_SUMMARY
    pop_tbl = (
        "analytics_mart.mart_patient_summary"
        if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
        else "omop_cdm.person"
    )
    body = f"""
SELECT
    COUNT(DISTINCT ep.person_id) AS patient_count,
    ROUND(
        (COUNT(DISTINCT ep.person_id)::numeric * 100.0)
        / NULLIF((SELECT COUNT(*) FROM {pop_tbl}), 0),
        2
    ) AS cohort_pct
FROM {eligible_cte} AS ep
""".strip()
    return "WITH " + ",\n".join(ctes) + "\n" + body


def _ast_wrap_unguarded_divisions(tree: exp.Expression) -> bool:
    """Wrap unguarded division/modulo denominators in NULLIF(..., 0) via sqlglot AST."""
    changed = False
    for node in list(tree.walk()):
        if isinstance(node, (exp.Div, exp.IntDiv, exp.Mod)):
            denom = node.expression
            if denom is not None and not _is_division_zero_guarded(node, denom):
                node.set(
                    "expression",
                    exp.Nullif(this=denom.copy(), expression=exp.Literal.number(0)),
                )
                changed = True
    return changed


def _ast_unwrap_concept_id_wrappers(tree: exp.Expression) -> bool:
    """Unwrap COALESCE/ABS/CAST/+0/-0 wrappers on *_concept_id / person_id in WHERE/JOIN ON."""
    changed = False

    def _is_key_col(node: exp.Expression | None) -> bool:
        return isinstance(node, exp.Column) and (
            node.name.casefold() == "person_id" or node.name.casefold().endswith("_concept_id")
        )

    def _is_zero_lit(node: exp.Expression | None) -> bool:
        if isinstance(node, exp.Literal) and node.is_number:
            try:
                return float(node.this) == 0.0
            except (TypeError, ValueError):
                return False
        return False

    pred_roots: list[exp.Expression] = []
    for node in tree.walk():
        if isinstance(node, exp.Where):
            pred_roots.append(node)
        elif isinstance(node, exp.Join) and node.args.get("on") is not None:
            pred_roots.append(node.args["on"])

    for root in pred_roots:
        for node in list(root.walk()):
            if isinstance(node, (exp.Coalesce, exp.Abs, exp.Cast, exp.TryCast)) and _is_key_col(
                node.this
            ):
                node.replace(node.this.copy())
                changed = True
            elif isinstance(node, (exp.Add, exp.Sub)):
                if _is_key_col(node.this) and _is_zero_lit(node.expression):
                    node.replace(node.this.copy())
                    changed = True
                elif (
                    isinstance(node, exp.Add)
                    and _is_zero_lit(node.this)
                    and _is_key_col(node.expression)
                ):
                    node.replace(node.expression.copy())
                    changed = True
            elif isinstance(node, exp.Anonymous) and node.name.casefold() in {"coalesce", "abs"}:
                args = node.expressions or []
                if args and _is_key_col(args[0]):
                    node.replace(args[0].copy())
                    changed = True
    return changed


def _ast_deduplicate_concept_ancestor_join(
    tree: exp.Expression,
    concept_sets: Sequence[ConceptSetContract],
) -> bool:
    """Hoist an un-deduplicated vocab.concept_ancestor JOIN into a SELECT DISTINCT CTE."""
    if not isinstance(tree, exp.Select):
        return False
    joins = list(tree.args.get("joins") or ())
    ca_join: exp.Join | None = None
    ca_alias = "ca"
    for join in joins:
        tbl = join.this
        if (
            isinstance(tbl, exp.Table)
            and (tbl.db or "").casefold() == "vocab"
            and (tbl.name or "").casefold() == "concept_ancestor"
        ):
            ca_join = join
            ca_alias = (tbl.alias or "ca").strip()
            break
    if ca_join is None:
        return False

    ancestor_ids = [c.concept_id for cs in concept_sets for c in cs.concepts if not c.is_excluded]
    if not ancestor_ids:
        return False

    ids_sql = ", ".join(str(cid) for cid in dict.fromkeys(ancestor_ids))
    cte_select = sqlglot.parse_one(
        f"SELECT DISTINCT ca_dedup.descendant_concept_id AS concept_id "
        f"FROM vocab.concept_ancestor AS ca_dedup "
        f"WHERE ca_dedup.ancestor_concept_id IN ({ids_sql})",
        read="postgres",
    )
    tree.with_("dedup_concept_ancestor", as_=cte_select, copy=False)
    ca_join.set(
        "this",
        exp.Table(
            this=exp.to_identifier("dedup_concept_ancestor"),
            alias=exp.TableAlias(this=exp.to_identifier(ca_alias)),
        ),
    )
    on_expr = ca_join.args.get("on")
    if on_expr is not None:
        for col in list(on_expr.find_all(exp.Column)):
            if (
                col.table.casefold() == ca_alias.casefold()
                and col.name.casefold() == "descendant_concept_id"
            ):
                col.set("this", exp.to_identifier("concept_id"))
    return True


def refine_sql_deterministically(
    failed_sql: str,
    diagnostic: AttemptDiagnostic,
    *,
    query_plan: AnalyticalQueryPlan | None,
    cohort_state: SessionCohortState,
    concept_sets: Sequence[ConceptSetContract],
    outcome_concept_set: ConceptSetContract | None,
    directive: TurnDirective,
    ablation: OrchestratorAblationConfig,
) -> str | None:
    """Deterministic Stage 4/5 reflective repair via sqlglot AST transforms."""
    bucket = diagnostic.root_cause_bucket
    updated = failed_sql.strip()

    # 1. If a custom/LLM query failed Layer 1/3/4 and we have a verified deterministic plan,
    # recompile cleanly from the plan first.
    if query_plan is not None and query_plan.plan_mode != PlanMode.CUSTOM_LLM:
        recompiled = compile_deterministic_sql(
            query_plan=query_plan,
            cohort_state=cohort_state,
            concept_sets=concept_sets,
            outcome_concept_set=outcome_concept_set,
            directive=directive,
            ablation=ablation,
        )
        if recompiled.strip() != updated:
            return recompiled

    # 2. Pure sqlglot AST transformations for standalone SQL repair.
    try:
        tree = sqlglot.parse_one(updated, read="postgres")
    except ParseError:
        return None

    changed = False
    feedback = diagnostic.refiner_feedback

    if (
        bucket == SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR
        and "UNGUARDED_DIVISION_MISSING_NULLIF" in feedback
    ):
        changed = _ast_wrap_unguarded_divisions(tree) or changed

    if (
        "NON_SARGABLE_CONCEPT_ID_FILTER" in feedback
        or "CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART" in feedback
    ):
        changed = _ast_unwrap_concept_id_wrappers(tree) or changed

    if (
        bucket == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
        and "MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN" in feedback
        and isinstance(tree, (exp.Select, exp.SetOperation))
        and tree.args.get("limit") is None
    ):
        limit = query_plan.enforced_row_limit if query_plan else 5_000
        tree = tree.limit(limit)
        changed = True

    if (
        bucket == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
        and "NESTED_LOOP_OR_FANOUT_EXPLOSION" in feedback
    ):
        changed = _ast_deduplicate_concept_ancestor_join(tree, concept_sets) or changed

    if changed:
        repaired = tree.sql(dialect="postgres")
        if repaired.strip() != updated:
            return repaired
    return None


__all__ = [
    "build_query_plan",
    "compile_deterministic_sql",
    "refine_sql_deterministically",
]
