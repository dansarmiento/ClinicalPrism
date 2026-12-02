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
_SURVIVAL_RE = re.compile(
    r"\b(?:kaplan[-\s]?meier|survival|time\s+to\s+event|log[-\s]?rank)\b", re.IGNORECASE
)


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

    if cohort_state.comparison_arms:
        plan_mode = PlanMode.COMPARE_ARMS_EXTRACT
    elif _SURVIVAL_RE.search(user_query):
        plan_mode = PlanMode.SURVIVAL_EXTRACT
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
    if plan_mode == PlanMode.DRUG_PERSISTENCE:
        era_tbl = (
            "omop_cdm.drug_era"
            if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM
            else "analytics_mart.mart_clinical_eras"
        )
        if era_tbl not in target_tables:
            target_tables.append(era_tbl)
    if (
        plan_mode == PlanMode.TEMPORAL_TREND
        and schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
        and OMOPDomain.CONDITION in domains
        and "analytics_mart.mart_clinical_eras" not in target_tables
    ):
        target_tables.append("analytics_mart.mart_clinical_eras")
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
        f"procedure_min_levels_limit={config.procedure_min_levels_limit}",
        f"enforced_row_limit={enforced_limit}",
    ]
    if cohort_state.active_unit_concept_id is not None:
        notes.append(f"unit_locked={cohort_state.active_unit_concept_id}")
    if complement_indices:
        notes.append(f"complement_arms={list(complement_indices)}")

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
) -> str:
    included = [c for c in cs.concepts if not c.is_excluded]
    if not included:
        included = list(cs.concepts)
    included_ids = ", ".join(str(c.concept_id) for c in included)
    uses_descendants = any(c.include_descendants for c in included)
    is_procedure = any(c.domain_id == OMOPDomain.PROCEDURE for c in included)

    if uses_descendants:
        lines = [
            f"{cte_name} AS (",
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
        f"{cte_name} AS (",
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
) -> list[str]:
    dem = cohort_state.base_population.demographics
    clauses: list[str] = []
    if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
        if dem.min_age is not None:
            clauses.append(f"{alias}.age_years >= {dem.min_age}")
        if dem.max_age is not None:
            clauses.append(f"{alias}.age_years <= {dem.max_age}")
    else:
        age_expr = (
            f"GREATEST(0, EXTRACT(YEAR FROM AGE(DATE '2026-12-01', {alias}.birth_datetime::date)))"
        )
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
    targets = _domain_targets(schema_arm)
    ctes: list[str] = []
    cs_cte_map: dict[str, str] = {}

    def _ensure_cs_cte(cid: str, prefix: str) -> str:
        if cid in cs_cte_map:
            return cs_cte_map[cid]
        cs = c4_by_id[cid]
        name = f"{prefix}_{len(cs_cte_map) + 1}"
        ctes.append(_compile_concept_set_cte(name, cs, procedure_depth_limit=procedure_depth_limit))
        cs_cte_map[cid] = name
        return name

    inc_ctes: list[str] = []
    first_domain = (
        _primary_domain_for_c4(c4_by_id[cohort_state.inclusion_criteria[0].concept_set_id])
        if cohort_state.inclusion_criteria
        else None
    )
    for idx, crit in enumerate(cohort_state.inclusion_criteria, start=1):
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
        cohort_state, alias=base_alias, schema_arm=schema_arm
    )
    join_lines = [
        f"    JOIN {inc_name} ON {inc_name}.person_id = {base_alias}.person_id"
        for inc_name in inc_ctes
    ]
    for exc_name in exc_ctes:
        join_lines.append(
            f"    LEFT JOIN {exc_name} ON {exc_name}.person_id = {base_alias}.person_id"
        )
        dem_clauses.append(f"{exc_name}.person_id IS NULL")

    where_sql = f"\n    WHERE {' AND '.join(dem_clauses)}" if dem_clauses else ""
    joins_sql = ("\n" + "\n".join(join_lines)) if join_lines else ""

    ctes.append(
        "\n".join(
            [
                "eligible_persons AS (",
                f"    SELECT {base_alias}.person_id",
                f"    FROM {base_tbl} AS {base_alias}{joins_sql}{where_sql}",
                ")",
            ]
        )
    )
    return ctes, "eligible_persons"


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
    targets = _domain_targets(schema_arm)
    c4_by_id = {cs.concept_set_id: cs for cs in concept_sets}
    if outcome_concept_set is not None:
        c4_by_id[outcome_concept_set.concept_set_id] = outcome_concept_set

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

    # 1. COMPARE_ARMS_EXTRACT (Tier 2 mutually exclusive disjoint / complement arms for M5A)
    if query_plan.plan_mode == PlanMode.COMPARE_ARMS_EXTRACT and cohort_state.comparison_arms:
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
                arm_date_clauses = _build_date_where_clauses(
                    cohort_state, date_col_expr=f"ev.{dt_col}"
                )
                where_arm = (
                    f"\n    WHERE {' AND '.join(arm_date_clauses)}" if arm_date_clauses else ""
                )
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
        for idx, arm_id, arm_label, raw_cte_name, is_comp in raw_arm_ctes:
            if is_comp:
                # Complement arm: eligible patients NOT in any positive exposure arm.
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
                            f"        {_sql_quote(arm_label)}::text AS arm_label",
                            f"    FROM {eligible_cte} AS ep",
                            f"{anti_joins}{where_clause}",
                        ]
                    )
                )
            else:
                # Mutually exclusive disjoint positive arm: exclude patients in other positive arms
                other_pos = [(pidx, pr) for pidx, pr in positive_raw_ctes if pidx != idx]
                if other_pos:
                    anti_joins = "\n".join(
                        f"    LEFT JOIN {pr} AS other_{pidx} "
                        f"ON other_{pidx}.person_id = a.person_id"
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
                                f"        {_sql_quote(arm_label)}::text AS arm_label",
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
                                f"        {_sql_quote(arm_label)}::text AS arm_label",
                                f"    FROM {raw_cte_name} AS a",
                            ]
                        )
                    )

        ctes.append("arm_assignments AS (\n" + "\n    UNION ALL\n".join(arm_unions) + "\n)")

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
            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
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
                body = f"""
SELECT
    aa.arm_id,
    aa.arm_label,
    mm.person_id,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(DATE '2026-12-01', p.birth_datetime::date))
    )::integer AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name,
    mm.measurement_concept_id,
    mc.concept_name AS measurement_name,
    mm.measurement_date,
    mm.value_as_number,
    mm.unit_concept_id,
    uc.concept_name AS unit_name
FROM arm_assignments AS aa
JOIN {m_tbl} AS mm ON mm.person_id = aa.person_id
JOIN {out_cte} AS ocs ON ocs.concept_id = mm.{m_col}
JOIN omop_cdm.person AS p ON p.person_id = aa.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
JOIN vocab.concept AS mc ON mc.concept_id = mm.measurement_concept_id
LEFT JOIN vocab.concept AS uc
  ON uc.concept_id = mm.unit_concept_id AND mm.unit_concept_id > 0
WHERE mm.value_as_number IS NOT NULL{unit_filter}
ORDER BY aa.arm_id, mm.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            if schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART:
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
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(DATE '2026-12-01', p.birth_datetime::date))
    )::integer AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name
FROM arm_assignments AS aa
JOIN omop_cdm.person AS p ON p.person_id = aa.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
ORDER BY aa.arm_id, p.person_id
LIMIT {query_plan.enforced_row_limit}
""".strip()
        return "WITH " + ",\n".join(ctes) + "\n" + body

    # 2. PATIENT_LEVEL_EXTRACT / SURVIVAL_EXTRACT (Tier 2)
    if query_plan.plan_mode in (PlanMode.PATIENT_LEVEL_EXTRACT, PlanMode.SURVIVAL_EXTRACT):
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
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(DATE '2026-12-01', p.birth_datetime::date))
    )::integer AS age_years,
    p.gender_concept_id,
    gc.concept_name AS gender_name,
    op.observation_period_start_date,
    op.observation_period_end_date
FROM {eligible_cte} AS ep
JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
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
        trunc_unit = _DATE_TRUNC_UNIT.get(cohort_state.active_granularity, "month")
        db = cohort_state.base_population.date_bounds
        min_date = db.start_date.isoformat() if db.start_date is not None else "2020-01-01"
        end_date_clause = (
            f"\n      AND ptm.month_start_date <= DATE '{db.end_date.isoformat()}'"
            if db.end_date is not None
            else ""
        )

        if (
            schema_arm == SchemaTargetArm.ARM_B_ANALYTICS_MART
            and cohort_state.active_granularity == TemporalGranularity.MONTH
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
            and cohort_state.active_granularity == TemporalGranularity.MONTH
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
FROM {eligible_cte} AS ep
JOIN analytics_mart.mart_patient_summary AS mps ON mps.person_id = ep.person_id
GROUP BY {grp_sql}
ORDER BY patient_count DESC
LIMIT {query_plan.enforced_row_limit}
""".strip()
        else:
            body = f"""
SELECT
    p.gender_concept_id,
    gc.concept_name AS gender_name,
    COUNT(DISTINCT ep.person_id) AS patient_count
FROM {eligible_cte} AS ep
JOIN omop_cdm.person AS p ON p.person_id = ep.person_id
JOIN vocab.concept AS gc ON gc.concept_id = p.gender_concept_id
GROUP BY p.gender_concept_id, gc.concept_name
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
