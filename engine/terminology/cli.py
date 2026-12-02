"""CLI entrypoint for Milestone M3 terminology index build, EXPLAIN proofs, and resolution."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from engine.contracts import CacheMode, OMOPDomain
from engine.terminology.config import MANIFESTS_DIR, ResolutionMode, TerminologyConfig
from engine.terminology.db import run_m3_explain_checks
from engine.terminology.embeddings import build_concept_embeddings_index
from engine.terminology.resolver import ConceptResolver, load_environment_manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicalprism-terminology",
        description="ClinicalPrism M3 terminology index builder, EXPLAIN verifier, and resolver.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser(
        "build-index",
        help="Build vocab.concept_embeddings with pinned SapBERT + HNSW/trigram indexes.",
    )
    build_cmd.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require cached Hugging Face weights without network access.",
    )

    explain_cmd = sub.add_parser(
        "verify-explain",
        help="Run live EXPLAIN (ANALYZE, FORMAT JSON) proofs strictly under clinicalprism_ro.",
    )
    explain_cmd.add_argument(
        "--output",
        type=Path,
        default=MANIFESTS_DIR / "m3_explain_checks.json",
        help="Destination JSON artifact path (default: manifests/m3_explain_checks.json).",
    )
    explain_cmd.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading pinned SapBERT weights if not already cached locally.",
    )

    resolve_cmd = sub.add_parser(
        "resolve",
        help="Resolve clinical phrase(s) strictly under clinicalprism_ro to validated C4 JSON.",
    )
    resolve_cmd.add_argument("query", type=str, help="Clinical phrase or natural-language query.")
    resolve_cmd.add_argument(
        "--domain",
        type=str,
        choices=[d.value for d in OMOPDomain],
        default=None,
        help="Optional explicit OMOP domain hint.",
    )
    resolve_cmd.add_argument(
        "--mode",
        type=str,
        choices=["champion", "arm_b"],
        default="champion",
        help="Resolution mode: champion (Arm C) or arm_b (HYBRID_TOP1_NO_ROLLUP).",
    )
    resolve_cmd.add_argument(
        "--cache",
        type=str,
        choices=["cold", "warm"],
        default="warm",
        help="Phrase cache mode (cold bypasses read & write; warm reads/writes sqlite3 cache).",
    )
    resolve_cmd.add_argument(
        "--manifest",
        type=Path,
        default=MANIFESTS_DIR / "environment_manifest.json",
        help="Path to C1 EnvironmentManifest JSON.",
    )
    resolve_cmd.add_argument(
        "--single-phrase",
        action="store_true",
        help="Treat the entire input string as a single clinical entity span.",
    )
    resolve_cmd.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading pinned SapBERT weights if not already cached locally.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = TerminologyConfig()

    if args.command == "build-index":
        summary = build_concept_embeddings_index(
            config=config,
            local_files_only=bool(args.local_files_only),
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "verify-explain":
        results = run_m3_explain_checks(
            config=config,
            output_path=args.output,
            local_files_only=not bool(args.allow_download),
        )
        all_passed = all(
            r.has_index_scan
            and not r.has_forbidden_seq_scan
            and r.matched_expected_indexes
            and r.within_timeout_budget
            for r in results
        )
        print(
            json.dumps(
                {
                    "output_path": str(args.output),
                    "total_checks": len(results),
                    "all_checks_passed": all_passed,
                },
                indent=2,
            )
        )
        return 0 if all_passed else 1

    if args.command == "resolve":
        manifest = load_environment_manifest(args.manifest)
        domain_hint = OMOPDomain(args.domain) if args.domain is not None else None
        res_mode = (
            ResolutionMode.CHAMPION
            if args.mode == "champion"
            else ResolutionMode.HYBRID_TOP1_NO_ROLLUP
        )
        cache_mode = CacheMode.COLD if args.cache == "cold" else CacheMode.WARM

        with ConceptResolver(
            manifest=manifest,
            config=config,
            local_files_only=not bool(args.allow_download),
        ) as resolver:
            if args.single_phrase:
                results = (
                    resolver.resolve_phrase(
                        args.query,
                        domain_hint=domain_hint,
                        cache_mode=cache_mode,
                        resolution_mode=res_mode,
                    ),
                )
            else:
                results = resolver.resolve_query(
                    args.query,
                    domain_hint=domain_hint,
                    cache_mode=cache_mode,
                    resolution_mode=res_mode,
                )

        payload = [
            {
                "cache_hit": res.cache_hit,
                "cache_key": res.cache_key,
                "resolution_mode": res.resolution_mode.value,
                "cache_mode": res.cache_mode.value,
                "tier_used": res.tier_used,
                "latency_ms": res.latency_ms,
                "concept_set": json.loads(res.contract.model_dump_json()),
            }
            for res in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
