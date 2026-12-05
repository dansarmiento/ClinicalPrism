"""Stage 3: Scoped C3 SemanticMetadataCatalog & Dev SQL Exemplar Linker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from engine.contracts import (
    AllowedJoinEdge,
    CanonicalKPIDefinition,
    MartTableMetadata,
    OMOPDomain,
    SemanticMetadataCatalog,
    SyntheaCoverageBoundary,
)
from engine.orchestrator.config import SchemaTargetArm
from engine.orchestrator.exemplars import ClinicalSQLExemplar, select_dev_exemplars
from engine.orchestrator.types import PlanMode
from engine.terminology.config import MANIFESTS_DIR

DEFAULT_SEMANTIC_CATALOG_PATH = MANIFESTS_DIR / "semantic_metadata_catalog.yaml"

_DOMAIN_PRIMARY_MART: dict[OMOPDomain, str] = {
    OMOPDomain.CONDITION: "analytics_mart.mart_conditions",
    OMOPDomain.DRUG: "analytics_mart.mart_drug_exposures",
    OMOPDomain.MEASUREMENT: "analytics_mart.mart_measurements",
    OMOPDomain.PROCEDURE: "analytics_mart.mart_procedures",
    OMOPDomain.OBSERVATION: "analytics_mart.mart_observations",
    OMOPDomain.VISIT: "analytics_mart.mart_encounters",
    OMOPDomain.PERSON: "analytics_mart.mart_patient_summary",
}

_OMOP_CDM_RAW_SCHEMAS: dict[OMOPDomain, tuple[str, str]] = {
    OMOPDomain.CONDITION: (
        "omop_cdm.condition_occurrence",
        "One row per condition occurrence (person_id, condition_concept_id, condition_start_date).",
    ),
    OMOPDomain.DRUG: (
        "omop_cdm.drug_exposure",
        "One row per drug exposure (person_id, drug_concept_id, start/end dates).",
    ),
    OMOPDomain.MEASUREMENT: (
        "omop_cdm.measurement",
        "One row per measurement (person_id, measurement_concept_id, value, unit_concept_id).",
    ),
    OMOPDomain.PROCEDURE: (
        "omop_cdm.procedure_occurrence",
        "One row per procedure occurrence (person_id, procedure_concept_id, procedure_date).",
    ),
    OMOPDomain.OBSERVATION: (
        "omop_cdm.observation",
        "One row per observation (person_id, observation_concept_id, value, unit_concept_id).",
    ),
    OMOPDomain.VISIT: (
        "omop_cdm.visit_occurrence",
        "One row per visit (person_id, visit_occurrence_id, visit_concept_id, dates).",
    ),
}


@dataclass(frozen=True, slots=True)
class ScopedSchemaContext:
    """Minimal schema, KPI, join, coverage, and Dev exemplar context for Stage 4."""

    schema_arm: SchemaTargetArm
    tables: tuple[MartTableMetadata, ...]
    canonical_kpis: tuple[CanonicalKPIDefinition, ...]
    allowed_joins: tuple[AllowedJoinEdge, ...]
    coverage_boundaries: tuple[SyntheaCoverageBoundary, ...]
    exemplars: tuple[ClinicalSQLExemplar, ...]
    prompt_text: str


def load_semantic_catalog(path: Path | None = None) -> SemanticMetadataCatalog:
    """Read-only load & strict C3 validation of manifests/semantic_metadata_catalog.yaml."""
    target = path or DEFAULT_SEMANTIC_CATALOG_PATH
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    return SemanticMetadataCatalog.model_validate(payload)


class SchemaExemplarLinker:
    """Stage 3 linker scoping C3 metadata + 2-4 Dev-only SQL exemplars to the active plan."""

    def __init__(self, catalog: SemanticMetadataCatalog | None = None) -> None:
        self._catalog = catalog or load_semantic_catalog()

    @property
    def catalog(self) -> SemanticMetadataCatalog:
        return self._catalog

    def link(
        self,
        *,
        schema_arm: SchemaTargetArm,
        domains: Sequence[OMOPDomain],
        plan_mode: PlanMode,
    ) -> ScopedSchemaContext:
        domain_set = set(domains) or {OMOPDomain.CONDITION}
        exemplars = select_dev_exemplars(
            schema_arm=schema_arm,
            plan_mode=plan_mode,
            domains=tuple(domain_set),
            limit=4,
        )
        boundaries = tuple(
            b for b in self._catalog.synthea_coverage_boundaries if b.domain in domain_set
        )

        if schema_arm == SchemaTargetArm.ARM_A_RAW_OMOP_CDM:
            raw_lines = [
                (
                    "Schema Arm: ARM_A_RAW_OMOP_CDM "
                    "(omop_cdm + vocab under clinicalprism_ablation1_ro)"
                ),
                "Tables:",
                "- omop_cdm.person: One row per patient (person_id, gender, race, birth_datetime).",
                "- omop_cdm.observation_period: One row per patient observation interval.",
                "- vocab.concept: Standard OHDSI concepts (concept_id, concept_name, domain_id).",
                "- vocab.concept_ancestor: Transitive closure (ancestor, descendant, min_levels).",
            ]
            for dom in sorted(domain_set, key=lambda d: d.value):
                if dom in _OMOP_CDM_RAW_SCHEMAS:
                    tbl, desc = _OMOP_CDM_RAW_SCHEMAS[dom]
                    raw_lines.append(f"- {tbl}: {desc}")
            if exemplars:
                raw_lines.append("Dev Exemplars:")
                for ex in exemplars:
                    raw_lines.append(f"-- {ex.exemplar_id}: {ex.notes}\n{ex.sql_text}")
            return ScopedSchemaContext(
                schema_arm=schema_arm,
                tables=tuple(
                    t
                    for t in self._catalog.tables
                    if f"{t.schema_name.value}.{t.table_name}"
                    in {"vocab.concept", "vocab.concept_ancestor"}
                ),
                canonical_kpis=(),
                allowed_joins=(),
                coverage_boundaries=boundaries,
                exemplars=exemplars,
                prompt_text="\n".join(raw_lines),
            )

        selected_fq_tables: set[str] = {
            "analytics_mart.mart_patient_summary",
            "vocab.concept",
            "vocab.concept_ancestor",
        }
        for dom in domain_set:
            if dom in _DOMAIN_PRIMARY_MART:
                selected_fq_tables.add(_DOMAIN_PRIMARY_MART[dom])

        if plan_mode in (
            PlanMode.COHORT_PREVALENCE,
            PlanMode.COHORT_INCIDENCE,
            PlanMode.TEMPORAL_TREND,
        ):
            selected_fq_tables.add("analytics_mart.mart_person_time_monthly")
        if plan_mode in (
            PlanMode.COHORT_PREVALENCE,
            PlanMode.DRUG_PERSISTENCE,
            PlanMode.TREATMENT_PATHWAY_EXTRACT,
        ):
            selected_fq_tables.add("analytics_mart.mart_clinical_eras")
        if plan_mode in (
            PlanMode.READMISSION_RATE,
            PlanMode.CATEGORICAL_CONTINGENCY_EXTRACT,
            PlanMode.DEMOGRAPHIC_BREAKDOWN,
            PlanMode.COHORT_LINE_LIST,
        ):
            selected_fq_tables.add("analytics_mart.mart_encounters")

        tables = tuple(
            t
            for t in self._catalog.tables
            if f"{t.schema_name.value}.{t.table_name}" in selected_fq_tables
        )
        kpis = tuple(
            k for k in self._catalog.canonical_kpis if k.primary_table in selected_fq_tables
        )
        joins = tuple(
            j
            for j in self._catalog.allowed_join_graph
            if j.left_table in selected_fq_tables and j.right_table in selected_fq_tables
        )

        lines: list[str] = [
            f"C3 Catalog v{self._catalog.catalog_version} (Schema Arm: {schema_arm.value})",
            "Scoped Tables:",
        ]
        for t in tables:
            fq = f"{t.schema_name.value}.{t.table_name}"
            dk = ", ".join(
                f"({d.concept_id_column}, {d.concept_name_column})" for d in t.dual_key_columns
            )
            lines.append(f"- {fq}: {t.grain_statement}" + (f" DualKeys=[{dk}]" if dk else ""))
            for warn in t.anti_duplication_warnings:
                lines.append(f"  * WARN: {warn}")
        if kpis:
            lines.append("Relevant KPI Rules:")
            for k in kpis:
                lines.append(
                    f"- {k.kpi_id}: {k.formula_description} "
                    f"[Num: {k.numerator_definition} | Denom: {k.denominator_definition}]"
                )
        if boundaries:
            lines.append("Synthea Coverage Boundaries:")
            for b in boundaries:
                lines.append(f"- {b.domain.value}: {b.coverage_summary}")
        if exemplars:
            lines.append("Curated Dev SQL Exemplars:")
            for ex in exemplars:
                lines.append(f"-- {ex.exemplar_id}: {ex.notes}\n{ex.sql_text}")

        return ScopedSchemaContext(
            schema_arm=schema_arm,
            tables=tables,
            canonical_kpis=kpis,
            allowed_joins=joins,
            coverage_boundaries=boundaries,
            exemplars=exemplars,
            prompt_text="\n".join(lines),
        )


__all__ = [
    "DEFAULT_SEMANTIC_CATALOG_PATH",
    "SchemaExemplarLinker",
    "ScopedSchemaContext",
    "load_semantic_catalog",
]
