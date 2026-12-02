"""C2 DQAuditSummary emitter reconciling analytics_mart.dq_audit_summary and dbt tests."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from data_platform.dbt_omop.config import (
    DBT_PROJECT_DIR,
    DbtDatabaseConfig,
    require_role_password,
)
from engine.contracts import (
    DomainUnitCompletenessRate,
    DomainUnmappedRate,
    DQAuditSummary,
    DQCaveat,
    DQStatus,
    EnvironmentManifest,
    KahnCheckResult,
    KahnDQCategory,
    OMOPDomain,
)

DOMAIN_UNMAPPED_QUERIES: tuple[tuple[OMOPDomain, str, str], ...] = (
    (OMOPDomain.CONDITION, "condition_occurrence", "condition_concept_id"),
    (OMOPDomain.DRUG, "drug_exposure", "drug_concept_id"),
    (OMOPDomain.MEASUREMENT, "measurement", "measurement_concept_id"),
    (OMOPDomain.PROCEDURE, "procedure_occurrence", "procedure_concept_id"),
    (OMOPDomain.OBSERVATION, "observation", "observation_concept_id"),
    (OMOPDomain.DEVICE, "device_exposure", "device_concept_id"),
    (OMOPDomain.VISIT, "visit_occurrence", "visit_concept_id"),
)

REQUIRED_BLOCKING_DBT_TESTS: frozenset[str] = frozenset(
    {
        "assert_all_persons_have_observation_period",
        "assert_omop_standard_concepts_only",
        "assert_mart_no_zero_concepts_and_dual_key_complete",
        "assert_omop_interval_conformance",
        "assert_mart_active_concepts_reduction_gt_95pct",
        "assert_mart_patient_summary_no_disease_flags",
        "assert_synthea_to_omop_row_conservation",
    }
)

CHECK_ID_DOMAIN_MAP: dict[str, OMOPDomain | None] = {
    "conformance_all_persons_have_observation_period": OMOPDomain.PERSON,
    "conformance_omop_standard_concepts": None,
    "conformance_omop_interval_validity": None,
    "conformance_mart_dual_key_and_no_zero_concepts": None,
    "conformance_mart_active_concepts_reduction_gt_95pct": None,
    "conformance_mart_patient_summary_no_disease_flags": OMOPDomain.PERSON,
    "completeness_condition_unmapped_rate": OMOPDomain.CONDITION,
    "completeness_device_unmapped_rate": OMOPDomain.DEVICE,
    "completeness_observation_unmapped_rate": OMOPDomain.OBSERVATION,
    "completeness_measurement_unit_populated": OMOPDomain.MEASUREMENT,
    "plausibility_events_after_death_date": None,
    "plausibility_events_outside_observation_period": None,
    "plausibility_implausible_measurement_values": OMOPDomain.MEASUREMENT,
}


def rollup_overall_status(checks: Sequence[KahnCheckResult]) -> DQStatus:
    """Honest glass-box rollup: FAIL if any FAIL, WARN if any WARN, else PASS."""
    if any(check.status == DQStatus.FAIL for check in checks):
        return DQStatus.FAIL
    if any(check.status == DQStatus.WARN for check in checks):
        return DQStatus.WARN
    return DQStatus.PASS


def _verify_dbt_run_results(run_results_path: Path) -> None:
    """Require a full `dbt build`/`dbt test` run_results.json with all blocking tests passing."""
    if not run_results_path.exists():
        raise FileNotFoundError(f"Expected dbt run_results.json at {run_results_path}")
    payload = json.loads(run_results_path.read_text(encoding="utf-8"))

    invoked_cmd = payload.get("args", {}).get("which")
    if invoked_cmd not in {"build", "test"}:
        raise RuntimeError(
            f"run_results.json must come from `dbt build` or `dbt test`, got '{invoked_cmd}'."
        )

    results = payload.get("results", [])
    failures = [
        r.get("unique_id", "unknown") for r in results if r.get("status") in {"error", "fail"}
    ]
    if failures:
        raise RuntimeError(f"Blocking dbt failures present in run_results.json: {failures}")

    passed_test_ids = {str(r.get("unique_id", "")) for r in results if r.get("status") == "pass"}
    missing_blocking = sorted(
        test_name
        for test_name in REQUIRED_BLOCKING_DBT_TESTS
        if not any(
            uid.endswith(f".{test_name}") or f".{test_name}." in uid for uid in passed_test_ids
        )
    )
    if missing_blocking:
        raise RuntimeError(
            f"run_results.json is missing required passing blocking dbt tests: {missing_blocking}"
        )


def emit_dq_audit_summary(
    db_config: DbtDatabaseConfig,
    output_path: Path,
    manifest_path: Path,
    *,
    run_results_path: Path | None = None,
) -> DQAuditSummary:
    """Query live DQ summary + omop_cdm rates, validate C2 contract, and write JSON."""
    resolved_run_results = run_results_path or (DBT_PROJECT_DIR / "target" / "run_results.json")
    _verify_dbt_run_results(resolved_run_results)

    manifest = EnvironmentManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    admin_password = require_role_password(db_config.admin_role)

    kahn_checks: list[KahnCheckResult] = []
    unmapped_rates: list[DomainUnmappedRate] = []
    unit_rates: list[DomainUnitCompletenessRate] = []

    with (
        psycopg.connect(
            db_config.conninfo(
                user=db_config.admin_role,
                password=admin_password,
                dbname=db_config.dbname,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
            SELECT
                check_id,
                category,
                description,
                table_name,
                status,
                violated_row_count,
                total_row_count
            FROM analytics_mart.dq_audit_summary
            ORDER BY check_id
            """
        )
        for check_id, category, desc, tbl, status, violated, total in cur.fetchall():
            kahn_checks.append(
                KahnCheckResult(
                    check_id=str(check_id),
                    category=KahnDQCategory(str(category)),
                    description=str(desc),
                    table_name=str(tbl),
                    status=DQStatus(str(status)),
                    violated_row_count=int(violated),
                    total_row_count=int(total),
                )
            )

        for domain, table_name, col_name in DOMAIN_UNMAPPED_QUERIES:
            cur.execute(
                f"""
                SELECT
                    COUNT(*) FILTER (WHERE {col_name} = 0)::bigint,
                    COUNT(*)::bigint
                FROM omop_cdm.{table_name}
                """
            )
            zero_cnt, total_cnt = cur.fetchone()
            zero_int = int(zero_cnt)
            total_int = int(total_cnt)
            rate = round(zero_int / total_int, 6) if total_int > 0 else 0.0
            unmapped_rates.append(
                DomainUnmappedRate(
                    domain=domain,
                    unmapped_concept_zero_count=zero_int,
                    total_row_count=total_int,
                    unmapped_rate=rate,
                )
            )

        for domain, table_name in (
            (OMOPDomain.MEASUREMENT, "measurement"),
            (OMOPDomain.OBSERVATION, "observation"),
        ):
            cur.execute(
                f"""
                SELECT
                    COUNT(*) FILTER (
                        WHERE value_as_number IS NOT NULL
                          AND unit_concept_id IS NOT NULL
                          AND unit_concept_id > 0
                    )::bigint,
                    COUNT(*) FILTER (WHERE value_as_number IS NOT NULL)::bigint
                FROM omop_cdm.{table_name}
                """
            )
            pop_cnt, num_total_cnt = cur.fetchone()
            pop_int = int(pop_cnt)
            num_total_int = int(num_total_cnt)
            comp_rate = round(pop_int / num_total_int, 6) if num_total_int > 0 else 1.0
            unit_rates.append(
                DomainUnitCompletenessRate(
                    domain=domain,
                    unit_populated_count=pop_int,
                    total_row_count=num_total_int,
                    completeness_rate=comp_rate,
                )
            )

        cur.execute("SELECT COUNT(*)::bigint FROM synthea_raw.procedures WHERE \"SYSTEM\" = 'CDT'")
        cdt_count = int(cur.fetchone()[0])

        cur.execute("SELECT COUNT(*)::bigint FROM synthea_raw.careplans")
        careplans_count = int(cur.fetchone()[0])

        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE observation_source_value IN ('DALY', 'QALY', 'QOLS')
                )::bigint,
                COUNT(*) FILTER (
                    WHERE observation_concept_id = 0
                      AND observation_source_value NOT IN ('DALY', 'QALY', 'QOLS')
                )::bigint,
                COUNT(*) FILTER (WHERE c.domain_id IN ('Episode', 'Note'))::bigint
            FROM omop_cdm.observation AS o
            LEFT JOIN vocab.concept AS c ON c.concept_id = o.observation_concept_id
            """
        )
        daly_count, non_daly_unmapped_obs_count, episode_note_count = (
            int(v) for v in cur.fetchone()
        )

        cur.execute(
            """
            SELECT COUNT(*) FILTER (WHERE device_concept_id = 0)::bigint
            FROM omop_cdm.device_exposure
            """
        )
        device_unmapped_count = int(cur.fetchone()[0])

    caveats: list[DQCaveat] = [
        DQCaveat(
            caveat_id="cdt_dental_procedures_excluded",
            severity=DQStatus.WARN,
            domain=OMOPDomain.PROCEDURE,
            message=(
                f"{cdt_count:,} out-of-scope CDT dental procedure rows from synthea_raw.procedures "
                "are excluded in M2 staging because CDT is not in the licensed Athena bundle."
            ),
        ),
        DQCaveat(
            caveat_id="careplans_excluded_from_omop",
            severity=DQStatus.WARN,
            domain=OMOPDomain.OBSERVATION,
            message=(
                f"{careplans_count:,} Synthea careplans rows are excluded from "
                "omop_cdm/analytics_mart because Synthea careplan artifacts have no standard "
                "OMOP CDM v5.4 clinical table."
            ),
        ),
        DQCaveat(
            caveat_id="synthea_daly_qaly_qols_unmapped",
            severity=DQStatus.WARN,
            domain=OMOPDomain.OBSERVATION,
            message=(
                f"{daly_count:,} synthetic Synthea DALY/QALY/QOLS rows and "
                f"{non_daly_unmapped_obs_count:,} remaining unmapped LOINC observation rows are "
                "retained in omop_cdm.observation with observation_concept_id = 0 for C2 auditing "
                "and excluded from analytics_mart.mart_observations."
            ),
        ),
        DQCaveat(
            caveat_id="episode_and_note_routed_to_observation",
            severity=DQStatus.WARN,
            domain=OMOPDomain.OBSERVATION,
            message=(
                f"{episode_note_count:,} Episode/Note-domain mapped records (e.g., Remission and "
                "clinical note LOINC codes) are routed into omop_cdm.observation for completeness."
            ),
        ),
        DQCaveat(
            caveat_id="device_unmapped_snomed_objects",
            severity=DQStatus.WARN,
            domain=OMOPDomain.DEVICE,
            message=(
                f"{device_unmapped_count:,} unmapped SNOMED physical-object device rows remain "
                "device_concept_id = 0 in omop_cdm.device_exposure."
            ),
        ),
        DQCaveat(
            caveat_id="measurement_zero_unmapped_domain_routing",
            severity=DQStatus.PASS,
            domain=OMOPDomain.MEASUREMENT,
            message=(
                "omop_cdm.measurement reports 0.0% unmapped rows because unmapped LOINC "
                "synthea_raw.observations rows lack a Measurement target domain_id and default "
                "into omop_cdm.observation."
            ),
        ),
        DQCaveat(
            caveat_id="measurement_reference_range_sparsity",
            severity=DQStatus.WARN,
            domain=OMOPDomain.MEASUREMENT,
            message=(
                "Synthea v3.3.0 CSV exports omit numeric reference ranges (range_low/range_high); "
                "abnormal_range_flag in mart_measurements defaults to UNKNOWN."
            ),
        ),
    ]

    for check in kahn_checks:
        if check.status == DQStatus.WARN:
            caveats.append(
                DQCaveat(
                    caveat_id=f"warn_{check.check_id}",
                    severity=DQStatus.WARN,
                    domain=CHECK_ID_DOMAIN_MAP.get(check.check_id),
                    message=(
                        f"Diagnostic check {check.check_id} flagged {check.violated_row_count} "
                        f"of {check.total_row_count} rows ({check.description})"
                    ),
                )
            )

    summary = DQAuditSummary(
        audit_id=f"dq-audit-m2-{uuid.uuid4().hex[:12]}",
        executed_at=datetime.now(UTC),
        manifest_id=manifest.manifest_id,
        overall_status=rollup_overall_status(kahn_checks),
        kahn_checks=tuple(kahn_checks),
        domain_unmapped_rates=tuple(unmapped_rates),
        domain_unit_completeness_rates=tuple(unit_rates),
        caveats=tuple(caveats),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary
