"""CLI entrypoint for ClinicalPrism Progressive-Disclosure Desktop UI (`python -m desktop_ui`)."""

from __future__ import annotations

import argparse
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from desktop_ui.m6_evidence_loader import DEFAULT_M6_ARTIFACT_ROOT
from desktop_ui.server import DesktopUIServerConfig, create_http_server
from desktop_ui.service import (
    DEFAULT_LEDGER_DB_PATH,
    DEFAULT_PLOTLY_LOCAL_PATH,
    DEFAULT_SESSION_DB_PATH,
    DesktopUIServiceConfig,
    ExecutionMode,
)
from engine.orchestrator import LocalLLMConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m desktop_ui",
        description="ClinicalPrism Progressive-Disclosure Desktop UI Server (Tiers 1-3).",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "demo"],
        default="live",
        help="Runtime mode: 'live' (PG18 clinicalprism_ro) or 'demo' (offline fixtures).",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Loopback bind host (default 127.0.0.1)."
    )
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")
    parser.add_argument(
        "--session-db",
        type=Path,
        default=DEFAULT_SESSION_DB_PATH,
        help="SQLite path for C5 SessionStore in live mode.",
    )
    parser.add_argument(
        "--ledger-db",
        type=Path,
        default=DEFAULT_LEDGER_DB_PATH,
        help="SQLite path for UI turn ledger in live mode.",
    )
    parser.add_argument(
        "--m6-artifacts-dir",
        type=Path,
        default=DEFAULT_M6_ARTIFACT_ROOT,
        help="Read-only directory containing M6 C10 & ablation JSON artifacts.",
    )
    parser.add_argument(
        "--plotly-js",
        type=Path,
        default=DEFAULT_PLOTLY_LOCAL_PATH,
        help="Optional local staged plotly.min.js path.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the UI automatically in the default local browser.",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="Override local OpenAI-compatible LLM base URL (default env or 127.0.0.1:18080/v1).",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Override local LLM model ID sent on agentic turns.",
    )
    parser.add_argument(
        "--llm-timeout-fast",
        type=float,
        default=None,
        help="Override timeout (seconds) for fast enable_thinking=false calls.",
    )
    parser.add_argument(
        "--llm-timeout-thinking",
        type=float,
        default=None,
        help="Override timeout (seconds) for thinking-mode Stage 5 SQL repair calls.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Default live mode execution to deterministic templates instead of local agentic LLM.",
    )
    return parser


def _build_llm_config_from_args(args: argparse.Namespace) -> LocalLLMConfig:
    base_cfg = LocalLLMConfig.from_env(resolve_keychain=(args.mode == "live"))
    return LocalLLMConfig(
        base_url=args.llm_base_url if args.llm_base_url is not None else base_cfg.base_url,
        model_id=args.llm_model if args.llm_model is not None else base_cfg.model_id,
        api_key=base_cfg.api_key,
        timeout_fast_s=(
            args.llm_timeout_fast if args.llm_timeout_fast is not None else base_cfg.timeout_fast_s
        ),
        timeout_thinking_s=(
            args.llm_timeout_thinking
            if args.llm_timeout_thinking is not None
            else base_cfg.timeout_thinking_s
        ),
        health_timeout_s=base_cfg.health_timeout_s,
        health_ttl_s=base_cfg.health_ttl_s,
        temperature=base_cfg.temperature,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    llm_cfg = _build_llm_config_from_args(args)
    default_exec: ExecutionMode = (
        "deterministic" if (args.mode == "demo" or args.deterministic) else "agentic"
    )
    svc_cfg = DesktopUIServiceConfig(
        mode=args.mode,
        session_db_path=None if args.mode == "demo" else args.session_db,
        ledger_db_path=None if args.mode == "demo" else args.ledger_db,
        m6_artifacts_dir=args.m6_artifacts_dir,
        plotly_local_path=args.plotly_js,
        default_execution_mode=default_exec,
        llm_config=llm_cfg,
    )
    srv_cfg = DesktopUIServerConfig(
        host=args.host,
        port=args.port,
        plotly_local_path=args.plotly_js,
    )
    server = create_http_server(service_config=svc_cfg, server_config=srv_cfg)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"ClinicalPrism Desktop UI ({args.mode} mode) listening at {url}", flush=True)

    if args.open:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ClinicalPrism Desktop UI...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        server.service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
