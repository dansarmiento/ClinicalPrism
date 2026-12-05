"""Zero-dependency Python stdlib ThreadingHTTPServer for ClinicalPrism Desktop UI."""

from __future__ import annotations

import json
import mimetypes
import re
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from desktop_ui.m6_evidence_loader import (
    ArtifactParseError,
    ForbiddenArtifactPathError,
    resolve_local_plotly_asset,
)
from desktop_ui.service import (
    DEFAULT_PLOTLY_LOCAL_PATH,
    DesktopUIService,
    DesktopUIServiceConfig,
    ExecutionMode,
    InputValidationError,
    NotFoundError,
    TurnBusyError,
)
from engine.contracts import CacheMode
from engine.orchestrator import ConversationalOperation

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BODY_BYTES = 262_144  # 256 KiB

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' https://cdn.plot.ly; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)

_RE_TURNS = re.compile(r"^/api/sessions/([^/]+)/turns$")
_RE_UNDO = re.compile(r"^/api/sessions/([^/]+)/undo$")
_RE_TIMELINE = re.compile(r"^/api/sessions/([^/]+)/timeline$")
_RE_TURN_DETAIL = re.compile(r"^/api/sessions/([^/]+)/turns/([^/]+)$")
_RE_EXPORT_CSV = re.compile(r"^/api/sessions/([^/]+)/turns/([^/]+)/export\.csv$")
_RE_EXPORT_XLSX = re.compile(r"^/api/sessions/([^/]+)/turns/([^/]+)/export\.xlsx$")
_RE_M6_RUN = re.compile(r"^/api/m6/runs/([^/]+)$")


class ForbiddenPathError(PermissionError):
    """Raised when a static file request escapes containment (maps to HTTP 403)."""


@dataclass(frozen=True, slots=True)
class DesktopUIServerConfig:
    """Loopback server binding & static directory configuration."""

    host: str = "127.0.0.1"
    port: int = 8765
    static_dir: Path = STATIC_DIR
    plotly_local_path: Path = DEFAULT_PLOTLY_LOCAL_PATH

    def __post_init__(self) -> None:
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Desktop UI must bind strictly to loopback, got {self.host!r}.")
        if not (0 <= self.port <= 65535):
            raise ValueError(f"Invalid port: {self.port}")


class ClinicalPrismHTTPServer(ThreadingHTTPServer):
    """Threaded loopback HTTP server carrying shared DesktopUIService."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        service: DesktopUIService,
        static_dir: Path,
        plotly_local_path: Path,
    ) -> None:
        self.service = service
        self.static_dir = static_dir.resolve()
        self.plotly_local_path = plotly_local_path
        super().__init__(server_address, handler_cls)


def _resolve_static_asset(static_dir: Path, rel_path: str) -> Path:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ForbiddenPathError("Invalid static asset path.")
    candidate = static_dir / rel_path
    resolved = candidate.resolve()
    root_resolved = static_dir.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ForbiddenPathError("Static asset path escapes containment.")
    return resolved


def _parse_positive_int(raw: str, name: str) -> int:
    if not raw.isdigit():
        raise InputValidationError(f"{name} must be a positive integer.")
    val = int(raw)
    if val < 1:
        raise InputValidationError(f"{name} must be >= 1.")
    return val


def _parse_execution_mode(raw: Any) -> ExecutionMode | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in ("agentic", "deterministic"):
        raise InputValidationError("execution_mode must be 'agentic' or 'deterministic'.")
    return raw  # type: ignore[return-value]


class ClinicalPrismRequestHandler(BaseHTTPRequestHandler):
    """Request handler with strict CSP, path containment, and JSON error sanitization."""

    server: ClinicalPrismHTTPServer
    timeout = 15.0

    def log_message(self, format: str, *args: object) -> None:
        # Suppress noisy stdlib stderr logging during tests & CLI usage.
        return None

    def _write_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _CSP_POLICY)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        payload: bytes,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self._write_security_headers()
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return None

    def _send_json(self, status: int, data: Any) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _read_json_body(self) -> dict[str, Any]:
        transfer_enc = self.headers.get("Transfer-Encoding")
        if transfer_enc and "chunked" in transfer_enc.casefold():
            raise InputValidationError("Chunked transfer encoding is not supported.")
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise InputValidationError("Missing Content-Length header.")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise InputValidationError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            raise InputValidationError(
                f"Request body exceeds limit ({MAX_REQUEST_BODY_BYTES} bytes)."
            )
        raw_bytes = self.rfile.read(length)
        if len(raw_bytes) != length:
            raise InputValidationError("Incomplete HTTP request body.")
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InputValidationError("Malformed UTF-8 JSON request body.") from exc
        if not isinstance(parsed, dict):
            raise InputValidationError("JSON request body must be an object.")
        return parsed

    def _handle_exceptions(self, fn: Any) -> None:
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return None
        except InputValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "bad_request", str(exc))
        except ArtifactParseError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid_artifact", str(exc))
        except (ForbiddenPathError, ForbiddenArtifactPathError, PermissionError) as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, "forbidden", str(exc))
        except NotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, "not_found", str(exc))
        except TurnBusyError as exc:
            self._send_error_json(HTTPStatus.CONFLICT, "turn_busy", str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "validation_error", str(exc))
        except Exception:
            # Never leak raw Python tracebacks or internal paths to HTTP clients.
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "internal_error",
                "An internal server error occurred while processing the request.",
            )

    def do_GET(self) -> None:
        self._handle_exceptions(self._dispatch_get)

    def do_POST(self) -> None:
        self._handle_exceptions(self._dispatch_post)

    def _dispatch_get(self) -> None:
        parsed = urlparse(self.path)
        raw_path = parsed.path
        decoded_path = unquote(raw_path)
        qs = parse_qs(parsed.query)

        if decoded_path == "/":
            index_file = _resolve_static_asset(self.server.static_dir, "index.html")
            if not index_file.is_file():
                raise NotFoundError("index.html not found.")
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                index_file.read_bytes(),
            )
            return

        if decoded_path == "/static/vendor/plotly.min.js":
            try:
                resolved_plotly = resolve_local_plotly_asset(self.server.plotly_local_path)
            except FileNotFoundError as exc:
                raise NotFoundError(str(exc)) from exc
            self._send_bytes(
                HTTPStatus.OK,
                "application/javascript; charset=utf-8",
                resolved_plotly.read_bytes(),
            )
            return

        if decoded_path.startswith("/static/"):
            rel = decoded_path[len("/static/") :]
            if ".." in raw_path.split("/"):
                raise ForbiddenPathError("Path traversal rejected.")
            asset = _resolve_static_asset(self.server.static_dir, rel)
            if not asset.is_file():
                raise NotFoundError(f"Static asset not found: {rel}")
            mime, _ = mimetypes.guess_type(asset.name)
            content_type = f"{mime or 'application/octet-stream'}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, content_type, asset.read_bytes())
            return

        if decoded_path == "/api/health":
            self._send_json(HTTPStatus.OK, self.server.service.health().model_dump(mode="json"))
            return

        if decoded_path == "/api/sessions":
            sessions = self.server.service.list_sessions()
            self._send_json(
                HTTPStatus.OK,
                {"sessions": [s.model_dump(mode="json") for s in sessions]},
            )
            return

        if decoded_path == "/api/dq":
            dq = self.server.service.get_dq_audit()
            self._send_json(
                HTTPStatus.OK,
                {
                    "available": dq is not None,
                    "dq_audit_summary": dq.model_dump(mode="json") if dq is not None else None,
                },
            )
            return

        if decoded_path == "/api/m6/runs":
            root, runs = self.server.service.list_m6_runs()
            self._send_json(
                HTTPStatus.OK,
                {
                    "artifact_root": str(root),
                    "runs": [r.model_dump(mode="json") for r in runs],
                },
            )
            return

        m_run = _RE_M6_RUN.match(decoded_path)
        if m_run:
            run_id = m_run.group(1)
            c10_file = qs.get("c10_file", [None])[0]
            limit_raw = qs.get("limit", ["50"])[0]
            limit = _parse_positive_int(limit_raw, "limit")
            payload = self.server.service.get_m6_run(run_id, c10_file=c10_file, limit=limit)
            self._send_json(HTTPStatus.OK, payload.model_dump(mode="json"))
            return

        m_tl = _RE_TIMELINE.match(decoded_path)
        if m_tl:
            sid = m_tl.group(1)
            head_seq, head_c5, nodes = self.server.service.get_timeline(sid)
            self._send_json(
                HTTPStatus.OK,
                {
                    "session_id": sid,
                    "active_head_turn_seq": head_seq,
                    "active_c5_version": head_c5,
                    "active_head_version": head_seq,
                    "nodes": [n.model_dump(mode="json") for n in nodes],
                },
            )
            return

        m_xlsx = _RE_EXPORT_XLSX.match(decoded_path)
        if m_xlsx:
            sid, seq_raw = m_xlsx.group(1), m_xlsx.group(2)
            turn_seq = _parse_positive_int(seq_raw, "turn_seq")
            filename, xlsx_bytes = self.server.service.render_xlsx(sid, turn_seq)
            self._send_bytes(
                HTTPStatus.OK,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                xlsx_bytes,
                extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
            return

        m_csv = _RE_EXPORT_CSV.match(decoded_path)
        if m_csv:
            sid, seq_raw = m_csv.group(1), m_csv.group(2)
            turn_seq = _parse_positive_int(seq_raw, "turn_seq")
            scope = qs.get("scope", ["preview"])[0]
            filename, csv_bytes = self.server.service.render_csv(sid, turn_seq, scope=scope)
            self._send_bytes(
                HTTPStatus.OK,
                "text/csv; charset=utf-8",
                csv_bytes,
                extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
            return

        m_detail = _RE_TURN_DETAIL.match(decoded_path)
        if m_detail:
            sid, seq_raw = m_detail.group(1), m_detail.group(2)
            turn_seq = _parse_positive_int(seq_raw, "turn_seq")
            turn_payload = self.server.service.get_turn_detail(sid, turn_seq)
            self._send_json(HTTPStatus.OK, turn_payload.model_dump(mode="json"))
            return

        raise NotFoundError(f"Unknown endpoint: {decoded_path}")

    def _dispatch_post(self) -> None:
        parsed = urlparse(self.path)
        decoded_path = unquote(parsed.path)

        m_turns = _RE_TURNS.match(decoded_path)
        if m_turns:
            sid = m_turns.group(1)
            body = self._read_json_body()
            raw_query = body.get("user_query")
            if not isinstance(raw_query, str):
                raise InputValidationError("user_query must be a string.")
            raw_cache = body.get("cache_mode", CacheMode.WARM.value)
            try:
                cache_mode = CacheMode(str(raw_cache))
            except ValueError as exc:
                raise InputValidationError(f"Invalid cache_mode: {raw_cache!r}") from exc
            raw_op = body.get("explicit_operation")
            explicit_op: ConversationalOperation | None = None
            if raw_op is not None:
                try:
                    explicit_op = ConversationalOperation(str(raw_op))
                except ValueError as exc:
                    raise InputValidationError(f"Invalid explicit_operation: {raw_op!r}") from exc
            exec_mode = _parse_execution_mode(body.get("execution_mode"))
            result = self.server.service.submit_turn(
                sid,
                raw_query,
                cache_mode=cache_mode,
                explicit_operation=explicit_op,
                execution_mode=exec_mode,
            )
            self._send_json(HTTPStatus.OK, result.model_dump(mode="json"))
            return

        m_undo = _RE_UNDO.match(decoded_path)
        if m_undo:
            sid = m_undo.group(1)
            body = self._read_json_body()
            raw_target = (
                body.get("target_c5_version")
                if "target_c5_version" in body
                else body.get("target_version")
            )
            if not isinstance(raw_target, int) or isinstance(raw_target, bool) or raw_target < 1:
                raise InputValidationError(
                    "target_c5_version / target_version must be an integer >= 1."
                )
            raw_cache = body.get("cache_mode", CacheMode.WARM.value)
            try:
                cache_mode = CacheMode(str(raw_cache))
            except ValueError as exc:
                raise InputValidationError(f"Invalid cache_mode: {raw_cache!r}") from exc
            exec_mode = _parse_execution_mode(body.get("execution_mode"))
            result = self.server.service.undo_to_version(
                sid,
                raw_target,
                cache_mode=cache_mode,
                execution_mode=exec_mode,
            )
            self._send_json(HTTPStatus.OK, result.model_dump(mode="json"))
            return

        raise NotFoundError(f"Unknown endpoint: {decoded_path}")


def create_http_server(
    *,
    service: DesktopUIService | None = None,
    service_config: DesktopUIServiceConfig | None = None,
    server_config: DesktopUIServerConfig | None = None,
) -> ClinicalPrismHTTPServer:
    """Create a configured ClinicalPrismHTTPServer bound to loopback."""
    srv_cfg = server_config or DesktopUIServerConfig()
    svc_cfg = service_config or DesktopUIServiceConfig(plotly_local_path=srv_cfg.plotly_local_path)
    active_service = service or DesktopUIService(svc_cfg)
    return ClinicalPrismHTTPServer(
        (srv_cfg.host, srv_cfg.port),
        ClinicalPrismRequestHandler,
        service=active_service,
        static_dir=srv_cfg.static_dir,
        plotly_local_path=active_service.plotly_local_path,
    )


__all__ = [
    "ClinicalPrismHTTPServer",
    "ClinicalPrismRequestHandler",
    "DesktopUIServerConfig",
    "ForbiddenPathError",
    "STATIC_DIR",
    "create_http_server",
]
