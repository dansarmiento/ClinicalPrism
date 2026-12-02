"""CLI entrypoint (`clinicalprism-dbt`) for Milestone M2 dbt OMOP & Semantic Marts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from data_platform.dbt_omop.catalog_validator import validate_catalog_live_parity
from data_platform.dbt_omop.config import MANIFESTS_DIR, DbtDatabaseConfig
from data_platform.dbt_omop.dq_emitter import emit_dq_audit_summary
from data_platform.dbt_omop.explain_checks import run_m2_explain_checks
from data_platform.dbt_omop.manifest_updater import update_environment_manifest
from data_platform.dbt_omop.runner import run_dbt_build, vacuum_analyze_m2_schemas
from engine.contracts import DQStatus


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicalprism-dbt",
        description="ClinicalPrism Milestone M2 dbt OMOP CDM v5.4, Kahn DQD & Mart CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build", help="Run dbt build against clinicalprism.")
    build_p.add_argument("--select", default=None, help="Optional dbt --select filter.")

    sub.add_parser("vacuum", help="Run autocommit VACUUM ANALYZE on omop_cdm and analytics_mart.")

    sub.add_parser("emit-dq", help="Validate and emit C2 manifests/dq_audit_summary.json.")

    sub.add_parser("validate-catalog", help="Validate C3 semantic_metadata_catalog.yaml vs PG18.")

    sub.add_parser("explain-checks", help="Run live EXPLAIN (ANALYZE, FORMAT JSON) index proofs.")

    manifest_p = sub.add_parser(
        "update-manifest", help="Update C1 manifests/environment_manifest.json."
    )
    manifest_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow pre-commit C1 manifest update on a dirty git worktree.",
    )

    all_p = sub.add_parser(
        "run-all",
        help="Execute build, vacuum, manifest, DQ, catalog, and EXPLAIN checks.",
    )
    all_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow pre-commit C1 manifest update on a dirty git worktree.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch clinicalprism-dbt CLI subcommands."""
    args = _build_parser().parse_args(argv)
    db_config = DbtDatabaseConfig()

    manifest_path = MANIFESTS_DIR / "environment_manifest.json"
    dq_path = MANIFESTS_DIR / "dq_audit_summary.json"
    catalog_path = MANIFESTS_DIR / "semantic_metadata_catalog.yaml"
    explain_path = MANIFESTS_DIR / "m2_explain_checks.json"

    if args.command == "build":
        summary = run_dbt_build(db_config, select=args.select)
        print(
            json.dumps(
                {
                    "total": summary.total_nodes,
                    "pass": summary.pass_count,
                    "warn": summary.warn_count,
                }
            )
        )
        return 0

    if args.command == "vacuum":
        vacuumed = vacuum_analyze_m2_schemas(db_config)
        print(json.dumps({"vacuumed_count": len(vacuumed)}))
        return 0

    if args.command == "update-manifest":
        manifest = update_environment_manifest(
            db_config,
            manifest_path,
            allow_dirty=bool(args.allow_dirty),
        )
        print(manifest.model_dump_json(indent=2))
        return 0

    if args.command == "emit-dq":
        dq = emit_dq_audit_summary(db_config, dq_path, manifest_path)
        print(dq.model_dump_json(indent=2))
        if dq.overall_status == DQStatus.FAIL:
            raise RuntimeError("C2 DQAuditSummary overall_status is FAIL.")
        return 0

    if args.command == "validate-catalog":
        parity = validate_catalog_live_parity(db_config, catalog_path)
        print(json.dumps(parity.__dict__, indent=2))
        return 0

    if args.command == "explain-checks":
        checks = run_m2_explain_checks(db_config, explain_path)
        for check in checks:
            if check.has_forbidden_seq_scan or not check.matched_expected_indexes:
                raise RuntimeError(
                    f"EXPLAIN check '{check.check_name}' failed: "
                    f"indexes={check.index_names}, seq_scans={check.seq_scan_relations}"
                )
        print(json.dumps({"explain_checks_passed": len(checks)}, indent=2))
        return 0

    if args.command == "run-all":
        build_summary = run_dbt_build(db_config)
        vacuumed = vacuum_analyze_m2_schemas(db_config)
        manifest = update_environment_manifest(
            db_config,
            manifest_path,
            allow_dirty=bool(args.allow_dirty),
        )
        dq = emit_dq_audit_summary(db_config, dq_path, manifest_path)
        if dq.overall_status == DQStatus.FAIL:
            raise RuntimeError("C2 DQAuditSummary overall_status is FAIL.")
        parity = validate_catalog_live_parity(db_config, catalog_path)
        checks = run_m2_explain_checks(db_config, explain_path)
        for check in checks:
            if check.has_forbidden_seq_scan or not check.matched_expected_indexes:
                raise RuntimeError(
                    f"EXPLAIN check '{check.check_name}' failed: "
                    f"indexes={check.index_names}, seq_scans={check.seq_scan_relations}"
                )
        print(
            json.dumps(
                {
                    "dbt_nodes": build_summary.total_nodes,
                    "dbt_warn": build_summary.warn_count,
                    "vacuumed_tables": len(vacuumed),
                    "manifest_id": manifest.manifest_id,
                    "dq_overall_status": dq.overall_status.value,
                    "catalog_tables": parity.table_count,
                    "explain_checks_passed": len(checks),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
