"""CLI entrypoint for Milestone M4 EXPLAIN calibration and headless orchestration."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from engine.contracts import CacheMode, ResponseStatus
from engine.orchestrator.calibration import run_live_explain_calibration
from engine.orchestrator.config import (
    M4_CALIBRATION_MANIFEST_PATH,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SafetyGateArm,
    SchemaTargetArm,
    SQLGenerationMode,
    load_calibrated_explain_config,
)
from engine.orchestrator.graph import ClinicalPrismOrchestrator
from engine.orchestrator.session_state import InMemorySessionStore, SQLiteSessionStore
from engine.orchestrator.types import OrchestratorTurnRequest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicalprism-orchestrator",
        description="ClinicalPrism M4 orchestration and 4-layer PostgreSQL safety gate CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cal_cmd = sub.add_parser(
        "calibrate-explain",
        help="Run read-only live PG18 EXPLAIN (FORMAT JSON) calibration under clinicalprism_ro.",
    )
    cal_cmd.add_argument(
        "--output",
        type=Path,
        default=M4_CALIBRATION_MANIFEST_PATH,
        help=f"Destination JSON manifest path (default: {M4_CALIBRATION_MANIFEST_PATH}).",
    )
    cal_cmd.add_argument(
        "--write-manifest",
        action="store_true",
        help="Persist calibrated thresholds and benchmark measurements to --output.",
    )

    turn_cmd = sub.add_parser(
        "run-turn",
        help="Execute a headless orchestration turn strictly via read-only PG18 roles.",
    )
    turn_cmd.add_argument("query", type=str, help="Clinical analytical query.")
    turn_cmd.add_argument("--session-id", type=str, default="cli-session")
    turn_cmd.add_argument("--turn-index", type=int, default=0)
    turn_cmd.add_argument("--db-path", type=Path, default=None)
    turn_cmd.add_argument(
        "--schema-arm",
        type=str,
        choices=[a.value for a in SchemaTargetArm],
        default=SchemaTargetArm.ARM_B_ANALYTICS_MART.value,
    )
    turn_cmd.add_argument(
        "--safety-arm",
        type=str,
        choices=[a.value for a in SafetyGateArm],
        default=SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE.value,
    )
    turn_cmd.add_argument(
        "--sql-mode",
        type=str,
        choices=[m.value for m in SQLGenerationMode],
        default=SQLGenerationMode.DETERMINISTIC_FIRST.value,
    )
    turn_cmd.add_argument(
        "--cache-mode",
        type=str,
        choices=[c.value for c in CacheMode],
        default=CacheMode.WARM.value,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "calibrate-explain":
        report = run_live_explain_calibration(
            output_path=args.output,
            write_manifest=args.write_manifest,
        )
        print(json.dumps(report.to_dict(), indent=2))
        failed_canonical = [
            m.query_name
            for m in report.measurements
            if m.category == "canonical" and m.layer3_verdict != "PASS"
        ]
        missed_pathological = [
            m.query_name
            for m in report.measurements
            if m.category == "pathological" and m.layer3_verdict != "BLOCK"
        ]
        if failed_canonical or missed_pathological:
            print(
                f"Calibration separation failed: canonical_blocked={failed_canonical}, "
                f"pathological_passed={missed_pathological}",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.command == "run-turn":
        ablation = OrchestratorAblationConfig(
            schema_arm=SchemaTargetArm(args.schema_arm),
            safety_arm=SafetyGateArm(args.safety_arm),
            sql_generation_mode=SQLGenerationMode(args.sql_mode),
        )
        cfg = OrchestratorConfig(
            explain=load_calibrated_explain_config(),
            ablation=ablation,
        )
        store = SQLiteSessionStore(args.db_path) if args.db_path else InMemorySessionStore()
        try:
            with ClinicalPrismOrchestrator(
                config=cfg,
                session_store=store,
                local_files_only=True,
            ) as orch:
                result = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id=args.session_id,
                        user_query=args.query,
                        turn_index=args.turn_index,
                        cache_mode=CacheMode(args.cache_mode),
                    )
                )
        finally:
            store.close()

        payload = {
            "trace_id": result.trace_id,
            "session_id": result.session_id,
            "turn_index": result.turn_index,
            "status": result.status.value,
            "routing": result.routing.model_dump(mode="json"),
            "query_plan": result.query_plan.model_dump(mode="json") if result.query_plan else None,
            "cohort_state": result.cohort_state.model_dump(mode="json")
            if result.cohort_state
            else None,
            "concept_sets": [cs.model_dump(mode="json") for cs in result.concept_sets],
            "sql_receipts": [r.model_dump(mode="json") for r in result.sql_receipts],
            "stage_waterfall": [s.model_dump(mode="json") for s in result.stage_waterfall],
            "dq_caveat_refs": list(result.dq_caveat_refs),
            "total_latency_ms": result.total_latency_ms,
            "preview_rows": list(result.tabular_result.to_records(limit=20))
            if result.tabular_result
            else [],
            "short_circuit_reason": result.short_circuit_reason,
        }
        print(json.dumps(payload, indent=2))
        return 1 if result.status == ResponseStatus.EXECUTION_FAILED else 0

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
