"""Headless CLI entrypoint for M6 Golden Evaluation Harness (`python -m eval_lab.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.contracts import AblationId, EvalSplit
from engine.orchestrator import OrchestratorLLMClient, SQLGenerationMode
from engine.presentation import NarrativeSynthesisMode, PresentationConfig, PresentationLLMClient
from engine.terminology import TerminologyLLMClient
from engine.terminology.config import DEFAULT_CACHE_PATH
from eval_lab.isolation import ManifestStateIsolationController
from eval_lab.llm_adapter import (
    LLMProviderConfig,
    PlotlyCodegenLLMClient,
    StdlibHTTPLLMClient,
    build_local_gemma4_llm_client,
    build_local_gemma4_plotly_client,
)
from eval_lab.regression_gate import run_regression_gate
from eval_lab.runner import (
    DEFAULT_DEV_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_SEAL_PATH,
    EvaluationRunner,
    create_holdout_seal,
    load_benchmark_suite,
    verify_benchmark_suite,
    verify_holdout_seal,
)


def _build_llm_clients(
    args: argparse.Namespace,
) -> tuple[
    OrchestratorLLMClient | None,
    PresentationLLMClient | None,
    TerminologyLLMClient | None,
    PlotlyCodegenLLMClient | None,
]:
    provider = getattr(args, "llm_provider", "none")
    if provider == "none":
        return None, None, None, None
    raw_model = getattr(args, "llm_model", "unconfigured")
    raw_base_url = getattr(args, "llm_base_url", None)
    if provider == "local_gemma4":
        model_override = None if (not raw_model or raw_model == "unconfigured") else raw_model
        client = build_local_gemma4_llm_client(
            base_url=raw_base_url,
            model_id=model_override,
            resolve_keychain=True,
        )
        return client, client, client, build_local_gemma4_plotly_client(client)

    cfg = LLMProviderConfig(
        provider=provider,
        model_id=raw_model,
        base_url=raw_base_url,
    )
    std_client = StdlibHTTPLLMClient(cfg)
    return std_client, std_client, None, std_client


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval_lab.cli",
        description="ClinicalPrism Milestone M6 Golden Evaluation Harness & 5-Ablation Lab CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser(
        "verify-benchmarks", help="Verify benchmark integrity, leakage & PG18 SQL."
    )
    p_ver.add_argument("--split", choices=["DEV", "HOLDOUT", "ALL"], default="DEV")
    p_ver.add_argument("--skip-live-sql", action="store_true")

    p_seal = sub.add_parser("seal-holdout", help="Create or verify Holdout SHA-256 seal.")
    group = p_seal.add_mutually_exclusive_group(required=True)
    group.add_argument("--create", action="store_true")
    group.add_argument("--verify", action="store_true")

    p_dev = sub.add_parser(
        "run-dev", help="Run 3x Champion baseline on Dev split (COLD->WARM->WARM)."
    )
    p_dev.add_argument("--repeats", type=int, default=3)
    p_dev.add_argument("--run-id", default=None)
    p_dev.add_argument(
        "--llm-provider",
        choices=["none", "openai_compat", "gemini", "local_gemma4"],
        default="none",
    )
    p_dev.add_argument("--llm-model", default="unconfigured")
    p_dev.add_argument("--llm-base-url", default=None)

    p_abl = sub.add_parser("run-ablations", help="Run single-factor 5-ablation suite on Dev split.")
    p_abl.add_argument("--split", choices=["DEV"], default="DEV")
    p_abl.add_argument("--order", default="A1,A2,A3,A5,A4")
    p_abl.add_argument("--run-id", default=None)
    p_abl.add_argument(
        "--llm-provider",
        choices=["none", "openai_compat", "gemini", "local_gemma4"],
        default="none",
    )
    p_abl.add_argument("--llm-model", default="unconfigured")
    p_abl.add_argument("--llm-base-url", default=None)

    p_adj = sub.add_parser("adjudicate", help="Print adjudication summary from a run directory.")
    p_adj.add_argument("--run-dir", type=Path, required=True)

    p_ho = sub.add_parser(
        "run-holdout",
        help="Single-unseal Holdout Go/No-Go promotion audit (locked until Phase 4).",
    )
    p_ho.add_argument("--unseal-holdout", action="store_true")
    p_ho.add_argument("--confirm-single-unseal", action="store_true")
    p_ho.add_argument("--dev-ex-rate", type=float, default=None)
    p_ho.add_argument("--adr-retest-ref", default=None)
    p_ho.add_argument("--run-id", default=None)
    p_ho.add_argument(
        "--llm-provider",
        choices=["none", "openai_compat", "gemini", "local_gemma4"],
        default="none",
    )
    p_ho.add_argument("--llm-model", default="unconfigured")
    p_ho.add_argument("--llm-base-url", default=None)

    p_gate = sub.add_parser(
        "regression-gate",
        help="Permanent M6 pre-merge regression gate (offline or live-dev, never unseals Holdout).",
    )
    p_gate.add_argument("--profile", choices=["offline", "live-dev"], default="offline")
    p_gate.add_argument("--repeats", type=int, default=3)
    p_gate.add_argument("--phrase-cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    p_gate.add_argument("--require-phrase-cache", action="store_true")
    p_gate.add_argument("--run-id", default=None)
    p_gate.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "regression-gate":
        if args.profile == "live-dev" and args.repeats < 3:
            print(
                "ERROR: --repeats must be >= 3 when --profile live-dev (COLD -> WARM -> WARM).",
                file=sys.stderr,
            )
            return 2
        try:
            report = run_regression_gate(
                profile=args.profile,
                repeats=args.repeats,
                phrase_cache_path=args.phrase_cache_path,
                require_phrase_cache=args.require_phrase_cache,
                run_id=args.run_id,
                output_path=args.output,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(report.model_dump_json(indent=2))
        return 0 if report.overall_passed else 1

    if args.command == "seal-holdout":
        if args.create:
            seal = create_holdout_seal(
                holdout_path=DEFAULT_HOLDOUT_BENCHMARK_PATH,
                seal_path=DEFAULT_HOLDOUT_SEAL_PATH,
            )
            print(seal.model_dump_json(indent=2))
            return 0
        seal = verify_holdout_seal(
            holdout_path=DEFAULT_HOLDOUT_BENCHMARK_PATH,
            seal_path=DEFAULT_HOLDOUT_SEAL_PATH,
        )
        print(seal.model_dump_json(indent=2))
        return 0

    if args.command == "verify-benchmarks":
        iso = ManifestStateIsolationController()
        dev_suite = (
            load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
            if DEFAULT_DEV_BENCHMARK_PATH.exists()
            else None
        )
        ho_suite = (
            load_benchmark_suite(DEFAULT_HOLDOUT_BENCHMARK_PATH)
            if DEFAULT_HOLDOUT_BENCHMARK_PATH.exists()
            else None
        )
        verify_live_sql = not args.skip_live_sql
        reports = []
        if args.split in ("DEV", "ALL"):
            if dev_suite is None:
                raise FileNotFoundError(f"Missing Dev benchmark: {DEFAULT_DEV_BENCHMARK_PATH}")
            reports.append(
                verify_benchmark_suite(
                    dev_suite,
                    companion_suite=ho_suite,
                    isolation=iso,
                    verify_live_sql=verify_live_sql,
                )
            )
        if args.split in ("HOLDOUT", "ALL"):
            if ho_suite is None:
                raise FileNotFoundError(
                    f"Missing Holdout benchmark: {DEFAULT_HOLDOUT_BENCHMARK_PATH}"
                )
            verify_holdout_seal(
                holdout_path=DEFAULT_HOLDOUT_BENCHMARK_PATH,
                seal_path=DEFAULT_HOLDOUT_SEAL_PATH,
            )
            reports.append(
                verify_benchmark_suite(
                    ho_suite,
                    companion_suite=dev_suite,
                    isolation=iso,
                    verify_live_sql=verify_live_sql,
                )
            )
        payload = [
            {
                "suite_id": r.suite_id,
                "split": r.split.value,
                "case_count": r.case_count,
                "leakage_passed": r.leakage_report.passed,
                "leakage_violations": list(r.leakage_report.violations),
                "sql_verified_count": r.sql_verified_count,
                "sql_mismatches": list(r.sql_mismatches),
            }
            for r in reports
        ]
        print(json.dumps(payload, indent=2))
        ok = all(r.leakage_report.passed and not r.sql_mismatches for r in reports)
        return 0 if ok else 1

    if args.command == "adjudicate":
        adj_file = args.run_dir / "ablation_adjudication.json"
        if not adj_file.exists():
            print(f"Missing adjudication artifact: {adj_file}", file=sys.stderr)
            return 2
        print(adj_file.read_text(encoding="utf-8"))
        return 0

    iso = ManifestStateIsolationController()
    orch_llm, pres_llm, term_llm, plotly_llm = _build_llm_clients(args)
    sql_mode = (
        SQLGenerationMode.LLM_PRIMARY
        if orch_llm is not None
        else SQLGenerationMode.DETERMINISTIC_FIRST
    )
    pres_cfg = (
        PresentationConfig(narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK)
        if pres_llm is not None
        else None
    )
    runner = EvaluationRunner(
        isolation=iso,
        llm_client=orch_llm,
        presentation_llm_client=pres_llm,
        terminology_llm_client=term_llm,
        plotly_llm_client=plotly_llm,
        presentation_config=pres_cfg,
        sql_generation_mode=sql_mode,
    )

    if args.command == "run-dev":
        suite = load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
        ws = iso.create_run_workspace(run_id=args.run_id)
        summary, pass_runs = runner.run_champion_passes(suite, workspace=ws, repeats=args.repeats)
        print(
            json.dumps(
                {
                    "run_dir": str(ws.run_dir),
                    "champion_variance": summary.model_dump(mode="json"),
                    "llm_telemetry_by_pass": [
                        {
                            "repeat_index": r.repeat_index,
                            "cache_mode": r.cache_mode.value,
                            "llm_telemetry": (
                                r.llm_telemetry.model_dump(mode="json") if r.llm_telemetry else None
                            ),
                        }
                        for r in pass_runs
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "run-ablations":
        suite = load_benchmark_suite(DEFAULT_DEV_BENCHMARK_PATH)
        if suite.split != EvalSplit.DEV:
            raise ValueError("Ablations must run on DEV split only.")
        order = tuple(AblationId(tok.strip()) for tok in args.order.split(",") if tok.strip())
        ws = iso.create_run_workspace(run_id=args.run_id)
        summary, cold_res, warm_res = runner.run_champion_3x(suite, workspace=ws)
        comparisons, pareto = runner.run_5_ablations(
            suite,
            workspace=ws,
            order=order,
            champion_cold=cold_res,
            champion_warm=warm_res,
        )
        print(
            json.dumps(
                {
                    "run_dir": str(ws.run_dir),
                    "champion_variance": summary.model_dump(mode="json"),
                    "comparisons": [c.model_dump(mode="json") for c in comparisons],
                    "pareto_roi": [p.model_dump(mode="json") for p in pareto],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "run-holdout":
        if not (args.unseal_holdout and args.confirm_single_unseal):
            print(
                "REFUSED: run-holdout requires both --unseal-holdout and --confirm-single-unseal.",
                file=sys.stderr,
            )
            return 2
        ws = iso.create_run_workspace(run_id=args.run_id)
        report = runner.run_holdout_promotion_audit(
            workspace=ws,
            unseal_holdout=args.unseal_holdout,
            confirm_single_unseal=args.confirm_single_unseal,
            dev_ex_rate=args.dev_ex_rate,
            adr_retest_ref=args.adr_retest_ref,
        )
        print(report.model_dump_json(indent=2))
        return 0 if report.overall_go else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
