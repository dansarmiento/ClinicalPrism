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
)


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    svc_cfg = DesktopUIServiceConfig(
        mode=args.mode,
        session_db_path=None if args.mode == "demo" else args.session_db,
        ledger_db_path=None if args.mode == "demo" else args.ledger_db,
        m6_artifacts_dir=args.m6_artifacts_dir,
        plotly_local_path=args.plotly_js,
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
