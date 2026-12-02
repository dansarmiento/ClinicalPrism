"""CLI entrypoint (`clinicalprism-ingest`) for Milestone M1 data foundation operations."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from data_platform.ingest.athena import load_athena_vocabularies, validate_athena_directory
from data_platform.ingest.audit import run_m1_baseline_audit
from data_platform.ingest.bootstrap import bootstrap_database
from data_platform.ingest.config import (
    MANIFESTS_DIR,
    AthenaConfig,
    DatabaseConfig,
    SyntheaConfig,
)
from data_platform.ingest.indexes import apply_post_load_indexes
from data_platform.ingest.manifest import emit_environment_manifest
from data_platform.ingest.synthea import (
    check_csv_headers_against_db,
    generate_synthea_tier,
    load_synthea_csvs,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicalprism-ingest",
        description="ClinicalPrism Milestone M1 PostgreSQL 18 & bulk COPY ingest CLI.",
    )
    parser.add_argument("--dbname", default="clinicalprism", help="Target PostgreSQL database.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    boot = subparsers.add_parser("bootstrap", help="Bootstrap roles, schemas, extensions, and DDL.")
    boot.add_argument("--rotate-passwords", action="store_true")

    gen_syn = subparsers.add_parser("generate-synthea", help="Generate deterministic Synthea CSVs.")
    gen_syn.add_argument("--tier", required=True, help="Tier directory name (e.g. tier1_1k).")
    gen_syn.add_argument("--population", type=int, required=True, help="Target cohort size.")

    chk_hdr = subparsers.add_parser(
        "check-synthea-headers",
        help="Verify generated Synthea CSV headers match synthea_raw DDL.",
    )
    chk_hdr.add_argument("--tier", required=True)

    load_syn = subparsers.add_parser("load-synthea", help="Bulk COPY Synthea CSVs to synthea_raw.")
    load_syn.add_argument("--tier", required=True)
    load_syn.add_argument(
        "--append",
        action="store_true",
        help="Append into existing synthea_raw tables instead of truncating first.",
    )

    val_ath = subparsers.add_parser("validate-athena", help="Preflight-validate Athena `.csv`s.")
    val_ath.add_argument("--athena-dir", type=Path, default=AthenaConfig().raw_dir)

    load_ath = subparsers.add_parser("load-athena", help="Bulk COPY Athena `.csv`s to vocab.")
    load_ath.add_argument("--athena-dir", type=Path, default=AthenaConfig().raw_dir)
    load_ath.add_argument("--no-truncate", action="store_true")

    subparsers.add_parser("build-indexes", help="Apply 4-layer indexes and VACUUM ANALYZE.")

    audit_p = subparsers.add_parser("audit", help="Run baseline unmapped-code & EXPLAIN audit.")
    audit_p.add_argument(
        "--output",
        type=Path,
        default=MANIFESTS_DIR / "m1_baseline_audit.json",
    )

    emit_p = subparsers.add_parser("emit-manifest", help="Emit frozen C1 EnvironmentManifest JSON.")
    emit_p.add_argument("--cohort-tier-size", type=int, default=10000)
    emit_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow emitting a pre-commit manifest from a dirty git worktree.",
    )
    emit_p.add_argument(
        "--output",
        type=Path,
        default=MANIFESTS_DIR / "environment_manifest.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands and print JSON summaries without secrets."""
    args = _build_parser().parse_args(argv)
    db_config = DatabaseConfig(dbname=args.dbname)
    syn_config = SyntheaConfig()

    if args.command == "bootstrap":
        summary = bootstrap_database(db_config, rotate_passwords=args.rotate_passwords)
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "generate-synthea":
        summary = generate_synthea_tier(args.tier, args.population, syn_config)
        payload = {
            "tier": summary.tier,
            "population": summary.population,
            "jar_path": str(summary.jar_path),
            "jar_sha256": summary.jar_sha256,
            "csv_dir": str(summary.csv_dir),
            "total_bytes": summary.total_bytes,
            "row_counts": summary.row_counts,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "check-synthea-headers":
        csv_dir = syn_config.base_dir / args.tier / "csv"
        mismatches = check_csv_headers_against_db(csv_dir, db_config)
        print(json.dumps({"tier": args.tier, "mismatches": mismatches}, indent=2))
        return 1 if mismatches else 0

    if args.command == "load-synthea":
        csv_dir = syn_config.base_dir / args.tier / "csv"
        counts = load_synthea_csvs(csv_dir, db_config, truncate=not args.append)
        print(json.dumps({"tier": args.tier, "loaded_counts": counts}, indent=2))
        return 0

    if args.command == "validate-athena":
        result = validate_athena_directory(args.athena_dir)
        payload = asdict(result)
        payload["athena_dir"] = str(result.athena_dir)
        payload["is_valid"] = result.is_valid
        print(json.dumps(payload, indent=2))
        return 0 if result.is_valid else 1

    if args.command == "load-athena":
        result, counts = load_athena_vocabularies(
            args.athena_dir,
            db_config,
            truncate=not args.no_truncate,
        )
        print(
            json.dumps(
                {
                    "omop_vocab_release": result.omop_vocab_release,
                    "loaded_counts": counts,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "build-indexes":
        summary = apply_post_load_indexes(db_config)
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "audit":
        report = run_m1_baseline_audit(db_config, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "emit-manifest":
        manifest = emit_environment_manifest(
            db_config,
            args.output,
            cohort_tier_size=args.cohort_tier_size,
            synthea_config=syn_config,
            allow_dirty=args.allow_dirty,
        )
        print(manifest.model_dump_json(indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
