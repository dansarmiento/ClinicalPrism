"""Thread-safe headless service coordinating orchestrator, turn ledger, CSV, and M6 loader."""

from __future__ import annotations

import concurrent.futures
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from desktop_ui.caveat_presenter import build_presented_caveats
from desktop_ui.demo_fixtures import DEMO_PRESETS, STARTER_PROMPTS, DemoOrchestratorAdapter
from desktop_ui.exporters import build_turn_csv, build_turn_xlsx
from desktop_ui.m6_evidence_loader import (
    DEFAULT_M6_ARTIFACT_ROOT,
    ArtifactParseError,
    ForbiddenArtifactPathError,
    M6EvidenceLoader,
    resolve_local_plotly_asset,
)
from desktop_ui.m6_receipt_snapshot import FROZEN_MANIFEST_ID
from desktop_ui.models import (
    HealthPayload,
    M6RunDescriptor,
    M6RunPayload,
    SessionSummary,
    Tier2Payload,
    Tier3Payload,
    TimelineNode,
    TurnViewPayload,
    build_logic_summary,
    compute_sql_retry_diffs,
    derive_follow_up_chips,
    extract_explain_operators,
)
from desktop_ui.turn_ledger import (
    InMemoryTurnLedger,
    SQLiteTurnLedger,
    StoredTurnRecord,
    TurnLedger,
    utc_now_iso,
)
from engine.contracts import CacheMode, DQAuditSummary, DQCaveat, ResponseStatus, VisualRenderMode
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    LLMHealthStatus,
    LocalLLMConfig,
    LocalOpenAICompatLLMClient,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorDatabaseConfig,
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    SQLGenerationMode,
    SQLiteSessionStore,
    load_dq_audit_summary,
)

ExecutionMode = Literal["agentic", "deterministic"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESKTOP_CACHE_DIR = REPO_ROOT / ".cache" / "desktop_ui"
DEFAULT_SESSION_DB_PATH = DEFAULT_DESKTOP_CACHE_DIR / "sessions.sqlite3"
DEFAULT_LEDGER_DB_PATH = DEFAULT_DESKTOP_CACHE_DIR / "ui_ledger.sqlite3"
DEFAULT_PLOTLY_LOCAL_PATH = DEFAULT_DESKTOP_CACHE_DIR / "plotly.min.js"

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CANONICAL_PORT_RE = re.compile(r"^[1-9][0-9]*$")
_READONLY_NON_ADVANCING_OPS = frozenset(
    {
        ConversationalOperation.EXPLAIN_PRIOR,
        ConversationalOperation.CHART_REQUEST,
        ConversationalOperation.EXPORT_REQUEST,
    }
)
_T = TypeVar("_T")


class InputValidationError(ValueError):
    """Raised on invalid client input parameters (maps to HTTP 400)."""


class NotFoundError(LookupError):
    """Raised when a requested session, turn, CSV scope, or M6 run is missing (maps to HTTP 404)."""


class TurnBusyError(RuntimeError):
    """Raised when a turn submission overlaps an active in-flight turn (maps to HTTP 409)."""


@dataclass(frozen=True, slots=True)
class DesktopUIServiceConfig:
    """Configuration for DesktopUIService runtime mode and local storage paths."""

    mode: Literal["live", "demo"] = "live"
    session_db_path: Path | None = DEFAULT_SESSION_DB_PATH
    ledger_db_path: Path | None = DEFAULT_LEDGER_DB_PATH
    m6_artifacts_dir: Path | None = DEFAULT_M6_ARTIFACT_ROOT
    plotly_local_path: Path = DEFAULT_PLOTLY_LOCAL_PATH
    local_files_only: bool = True
    default_execution_mode: ExecutionMode | None = None
    llm_config: LocalLLMConfig | None = None

    @property
    def effective_default_execution_mode(self) -> ExecutionMode:
        if self.mode == "demo":
            return "deterministic"
        return self.default_execution_mode or "agentic"


def _validate_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.match(session_id):
        raise InputValidationError("session_id must match ^[A-Za-z0-9._-]{1,64}$.")
    return session_id


def _validate_user_query(user_query: str) -> str:
    cleaned = user_query.strip()
    if not cleaned:
        raise InputValidationError("user_query must be a non-empty string.")
    if len(cleaned) > 4000:
        raise InputValidationError("user_query exceeds maximum length of 4000 characters.")
    return cleaned


def _validate_positive_seq(value: int, name: str = "state_version") -> int:
    if isinstance(value, bool) or value < 1:
        raise InputValidationError(f"{name} must be an integer >= 1.")
    return int(value)


def _validate_execution_mode(value: Any) -> ExecutionMode:
    if not isinstance(value, str) or value not in ("agentic", "deterministic"):
        raise InputValidationError("execution_mode must be 'agentic' or 'deterministic'.")
    return value  # type: ignore[return-value]


def build_live_orchestrator_config(
    environ: Mapping[str, str] | None = None,
    *,
    sql_generation_mode: SQLGenerationMode = SQLGenerationMode.DETERMINISTIC_FIRST,
) -> OrchestratorConfig:
    """Validate and forward PGHOST/PGPORT to Stage 2 ConceptResolver & Stage 5 Postgres."""
    env = os.environ if environ is None else environ
    raw_host = env.get("PGHOST")
    if raw_host is None or raw_host == "":
        pg_host = "127.0.0.1"
    else:
        if any(ch.isspace() for ch in raw_host):
            raise ValueError(
                f"PGHOST must be a non-empty hostname without whitespace (got {raw_host!r})."
            )
        pg_host = raw_host

    raw_port = env.get("PGPORT")
    if raw_port is None or raw_port == "":
        pg_port = 5432
    else:
        port_err = (
            f"PGPORT must be a canonical decimal integer between 1 and 65535 (got {raw_port!r})."
        )
        if not _CANONICAL_PORT_RE.match(raw_port):
            raise ValueError(port_err)
        pg_port = int(raw_port)
        if not (1 <= pg_port <= 65535):
            raise ValueError(port_err)

    return OrchestratorConfig(
        db=OrchestratorDatabaseConfig(host=pg_host, port=pg_port),
        ablation=OrchestratorAblationConfig(sql_generation_mode=sql_generation_mode),
    )


class DesktopUIService:
    """Thread-safe facade over paired ClinicalPrismOrchestrator (or DemoOrchestratorAdapter)."""

    def __init__(
        self,
        config: DesktopUIServiceConfig | None = None,
        *,
        llm_client: LocalOpenAICompatLLMClient | None = None,
        orchestrator_factory: (
            Callable[
                [
                    ExecutionMode,
                    SQLiteSessionStore,
                    LocalOpenAICompatLLMClient | None,
                ],
                ClinicalPrismOrchestrator | DemoOrchestratorAdapter,
            ]
            | None
        ) = None,
    ) -> None:
        self._config = config or DesktopUIServiceConfig()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="clinicalprism-orch",
        )
        self._turn_lock = threading.Lock()
        self._llm_config = self._config.llm_config or LocalLLMConfig.from_env(
            resolve_keychain=(self._config.mode == "live")
        )
        self._llm_client: LocalOpenAICompatLLMClient | None = (
            None
            if self._config.mode == "demo"
            else (llm_client or LocalOpenAICompatLLMClient(self._llm_config))
        )
        self._orchestrator_factory = orchestrator_factory
        self._session_store: SQLiteSessionStore | None = None
        self._demo_orchestrator: DemoOrchestratorAdapter | None = None
        self._agentic_orchestrator: ClinicalPrismOrchestrator | DemoOrchestratorAdapter | None = (
            None
        )
        self._deterministic_orchestrator: (
            ClinicalPrismOrchestrator | DemoOrchestratorAdapter | None
        ) = None
        self._cached_dq_summary: DQAuditSummary | None = load_dq_audit_summary()
        if self._config.mode == "demo":
            self._ledger: TurnLedger = (
                SQLiteTurnLedger(self._config.ledger_db_path)
                if self._config.ledger_db_path is not None
                else InMemoryTurnLedger()
            )
        else:
            ledger_path = self._config.ledger_db_path or DEFAULT_LEDGER_DB_PATH
            self._ledger = SQLiteTurnLedger(ledger_path)
        self._m6_loader = M6EvidenceLoader(self._config.m6_artifacts_dir)

    @property
    def mode(self) -> Literal["live", "demo"]:
        return self._config.mode

    @property
    def plotly_local_path(self) -> Path:
        return self._config.plotly_local_path

    def _run_on_worker(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        future = self._executor.submit(fn, *args, **kwargs)
        return future.result()

    def _run_exclusive_turn_on_worker(
        self,
        fn: Callable[..., _T],
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        if self._config.mode == "demo":
            return self._run_on_worker(fn, *args, **kwargs)
        if not self._turn_lock.acquire(blocking=False):
            raise TurnBusyError(
                "Another clinical analysis turn is currently in progress. "
                "Wait for it to complete before submitting another request."
            )
        try:
            return self._run_on_worker(fn, *args, **kwargs)
        finally:
            self._turn_lock.release()

    def _get_orchestrator_on_worker(
        self,
        execution_mode: ExecutionMode,
    ) -> ClinicalPrismOrchestrator | DemoOrchestratorAdapter:
        if self._config.mode == "demo":
            if self._demo_orchestrator is None:
                self._demo_orchestrator = DemoOrchestratorAdapter()
            return self._demo_orchestrator

        if self._session_store is None:
            sess_path = self._config.session_db_path or DEFAULT_SESSION_DB_PATH
            self._session_store = SQLiteSessionStore(sess_path)

        if execution_mode == "agentic":
            if self._agentic_orchestrator is None:
                if self._orchestrator_factory is not None:
                    self._agentic_orchestrator = self._orchestrator_factory(
                        "agentic", self._session_store, self._llm_client
                    )
                else:
                    self._agentic_orchestrator = ClinicalPrismOrchestrator(
                        config=build_live_orchestrator_config(
                            sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                        ),
                        session_store=self._session_store,
                        llm_client=self._llm_client,
                        presentation_llm_client=self._llm_client,
                        terminology_llm_client=self._llm_client,
                        local_files_only=self._config.local_files_only,
                    )
            return self._agentic_orchestrator

        if self._deterministic_orchestrator is None:
            if self._orchestrator_factory is not None:
                self._deterministic_orchestrator = self._orchestrator_factory(
                    "deterministic", self._session_store, None
                )
            else:
                self._deterministic_orchestrator = ClinicalPrismOrchestrator(
                    config=build_live_orchestrator_config(
                        sql_generation_mode=SQLGenerationMode.DETERMINISTIC_FIRST
                    ),
                    session_store=self._session_store,
                    local_files_only=self._config.local_files_only,
                )
        return self._deterministic_orchestrator

    def _dq_summary(self) -> DQAuditSummary | None:
        return self._cached_dq_summary

    def _build_timeline(self, session_id: str) -> tuple[TimelineNode, ...]:
        records = self._ledger.list_turns(session_id)
        if not records:
            return ()
        latest_turn_seq = records[-1].turn_seq
        c5_versions = [
            r.c5_state_version
            for r in records
            if r.advances_c5_state and r.c5_state_version is not None
        ]
        latest_c5_head = max(c5_versions) if c5_versions else None
        nodes: list[TimelineNode] = []
        for rec in records:
            c5 = rec.response_envelope.telemetry.cohort_state
            c5_ver = rec.c5_state_version
            parent_c5 = rec.parent_c5_version
            is_branch = (
                rec.advances_c5_state
                and parent_c5 is not None
                and c5_ver is not None
                and parent_c5 != c5_ver - 1
            )
            can_rollback = rec.advances_c5_state and c5_ver is not None
            if rec.advances_c5_state and c5 is not None:
                diff_summary = c5.turn_diff_summary
            elif (
                rec.routing is not None
                and rec.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
            ):
                diff_summary = (
                    f"Read-only EXPLAIN_PRIOR inspection (active C5=v{c5.state_version})"
                    if c5 is not None
                    else "Read-only EXPLAIN_PRIOR inspection"
                )
            elif (
                rec.routing is not None
                and rec.routing.operation == ConversationalOperation.CHART_REQUEST
            ):
                diff_summary = (
                    f"Read-only CHART_REQUEST view (active C5=v{c5.state_version})"
                    if c5 is not None
                    else "Read-only CHART_REQUEST view"
                )
            elif (
                rec.routing is not None
                and rec.routing.operation == ConversationalOperation.EXPORT_REQUEST
            ):
                diff_summary = (
                    f"Read-only EXPORT_REQUEST download (active C5=v{c5.state_version})"
                    if c5 is not None
                    else "Read-only EXPORT_REQUEST download"
                )
            else:
                diff_summary = f"Non-advancing turn ({rec.response_envelope.status.value})"

            nodes.append(
                TimelineNode(
                    turn_seq=rec.turn_seq,
                    c5_state_version=c5_ver,
                    parent_c5_version=parent_c5,
                    advances_c5_state=rec.advances_c5_state,
                    is_branch_from=parent_c5 if is_branch else None,
                    is_active_head=(rec.turn_seq == latest_turn_seq),
                    is_active_c5_head=(
                        rec.advances_c5_state
                        and c5_ver is not None
                        and latest_c5_head is not None
                        and c5_ver == latest_c5_head
                    ),
                    can_rollback=can_rollback,
                    turn_index=rec.turn_index,
                    user_query=rec.user_query,
                    status=rec.response_envelope.status,
                    turn_diff_summary=diff_summary,
                    inclusion_count=len(c5.inclusion_criteria) if c5 is not None else 0,
                    exclusion_count=len(c5.exclusion_criteria) if c5 is not None else 0,
                    arm_count=len(c5.comparison_arms) if c5 is not None else 0,
                    created_at=rec.created_at,
                )
            )
        return tuple(nodes)

    def _build_turn_payload(
        self,
        record: StoredTurnRecord,
        *,
        is_historical_view: bool,
        requested_export_format: Literal["xlsx", "csv"] | None = None,
    ) -> TurnViewPayload:
        env = record.response_envelope
        dq_summary = self._dq_summary()
        dq_details: tuple[DQCaveat, ...] = ()
        if dq_summary is not None and env.telemetry.dq_caveat_refs:
            ref_set = set(env.telemetry.dq_caveat_refs)
            dq_details = tuple(c for c in dq_summary.caveats if c.caveat_id in ref_set)

        preview_count = len(env.structured_evidence.preview_rows)
        full_count = record.tabular_result.row_count if record.tabular_result is not None else 0
        has_full_csv = record.tabular_result is not None and full_count > 0
        has_exportable_rows = bool(preview_count > 0 or has_full_csv)
        effective_export_format: Literal["xlsx", "csv"] | None = (
            requested_export_format
            if (
                not is_historical_view
                and requested_export_format in ("xlsx", "csv")
                and has_exportable_rows
                and env.visual.render_mode != VisualRenderMode.EMPTY_STATE
            )
            else None
        )

        timeline = self._build_timeline(record.session_id)
        tier2 = Tier2Payload(
            logic_summary=build_logic_summary(record.routing, record.query_plan, env),
            routing=record.routing,
            query_plan=record.query_plan,
            timeline=timeline,
        )
        tier3 = Tier3Payload(
            stage_waterfall=record.stage_waterfall,
            sql_retry_diffs=compute_sql_retry_diffs(env.telemetry.sql_receipts),
            explain_operators=extract_explain_operators(record.attempt_diagnostics),
            attempt_diagnostics=record.attempt_diagnostics,
            dq_caveat_details=dq_details,
            has_full_csv=has_full_csv,
            full_row_count=full_count,
            preview_row_count=preview_count,
            llm_telemetry=record.llm_telemetry,
        )
        return TurnViewPayload(
            session_id=record.session_id,
            turn_seq=record.turn_seq,
            c5_state_version=record.c5_state_version,
            parent_c5_version=record.parent_c5_version,
            advances_c5_state=record.advances_c5_state,
            turn_index=record.turn_index,
            user_query=record.user_query,
            created_at=record.created_at,
            is_historical_view=is_historical_view,
            c9=env,
            presented_caveats=build_presented_caveats(env, dq_details),
            follow_up_chips=derive_follow_up_chips(
                env,
                query_plan=record.query_plan,
                routing=record.routing,
            ),
            tier2=tier2,
            tier3=tier3,
            requested_export_format=effective_export_format,
            short_circuit_reason=record.short_circuit_reason,
        )

    def _execute_turn_on_worker(
        self,
        *,
        session_id: str,
        user_query: str,
        cache_mode: CacheMode,
        explicit_operation: ConversationalOperation | None,
        target_undo_version: int | None,
        execution_mode: ExecutionMode | None = None,
    ) -> TurnViewPayload:
        eff_mode = execution_mode or self._config.effective_default_execution_mode
        orch = self._get_orchestrator_on_worker(eff_mode)
        prior_c5_ver = self._ledger.get_latest_c5_version(session_id)
        turn_index = self._ledger.next_turn_index(session_id)
        req = OrchestratorTurnRequest(
            session_id=session_id,
            user_query=user_query,
            turn_index=turn_index,
            cache_mode=cache_mode,
            explicit_operation=explicit_operation,
            target_undo_version=target_undo_version,
        )
        turn_res: OrchestratorTurnResult = orch.run_turn(req)
        if turn_res.response_envelope is None:
            raise RuntimeError("Orchestrator returned empty response_envelope.")

        c5 = turn_res.response_envelope.telemetry.cohort_state
        is_readonly_op = (
            turn_res.routing is not None
            and turn_res.routing.operation in _READONLY_NON_ADVANCING_OPS
        )
        is_success = turn_res.response_envelope.status in (
            ResponseStatus.SUCCESS,
            ResponseStatus.SUCCESS_WITH_CAVEATS,
        )
        advances_c5 = bool(
            c5 is not None
            and is_success
            and not is_readonly_op
            and (prior_c5_ver is None or c5.state_version > prior_c5_ver)
        )
        c5_ver = c5.state_version if c5 is not None else None
        parent_c5_ver = c5.parent_version if (advances_c5 and c5 is not None) else None
        turn_seq = self._ledger.next_turn_seq(session_id)

        record = StoredTurnRecord(
            session_id=session_id,
            turn_seq=turn_seq,
            c5_state_version=c5_ver,
            parent_c5_version=parent_c5_ver,
            advances_c5_state=advances_c5,
            turn_index=turn_index,
            user_query=user_query,
            created_at=utc_now_iso(),
            response_envelope=turn_res.response_envelope,
            routing=turn_res.routing,
            query_plan=turn_res.query_plan,
            stage_waterfall=turn_res.stage_waterfall,
            attempt_diagnostics=turn_res.attempt_diagnostics,
            tabular_result=turn_res.tabular_result,
            llm_telemetry=turn_res.llm_telemetry,
            short_circuit_reason=turn_res.short_circuit_reason,
        )
        self._ledger.save_turn(record)
        return self._build_turn_payload(
            record,
            is_historical_view=False,
            requested_export_format=turn_res.requested_export_format,
        )

    def _undo_to_version_on_worker(
        self,
        *,
        session_id: str,
        target_c5_version: int,
        cache_mode: CacheMode,
        execution_mode: ExecutionMode | None = None,
    ) -> TurnViewPayload:
        target_rec = self._ledger.get_turn_by_c5_version(session_id, target_c5_version)
        if target_rec is None:
            raise NotFoundError(
                f"Rollback-eligible C5 version v{target_c5_version} not found for '{session_id}'."
            )
        latest_c5_ver = self._ledger.get_latest_c5_version(session_id)
        if latest_c5_ver is not None and target_c5_version >= latest_c5_ver:
            raise InputValidationError(
                f"Target version v{target_c5_version} must be < active C5 head v{latest_c5_ver}."
            )
        return self._execute_turn_on_worker(
            session_id=session_id,
            user_query=target_rec.user_query,
            cache_mode=cache_mode,
            explicit_operation=ConversationalOperation.UNDO_STEP,
            target_undo_version=target_c5_version,
            execution_mode=execution_mode,
        )

    def submit_turn(
        self,
        session_id: str,
        user_query: str,
        *,
        cache_mode: CacheMode = CacheMode.WARM,
        explicit_operation: ConversationalOperation | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> TurnViewPayload:
        """Execute a serialized orchestrator turn and persist it in the UI TurnLedger."""
        sid = _validate_session_id(session_id)
        query = _validate_user_query(user_query)
        eff_mode = (
            _validate_execution_mode(execution_mode)
            if execution_mode is not None
            else self._config.effective_default_execution_mode
        )
        return self._run_exclusive_turn_on_worker(
            self._execute_turn_on_worker,
            session_id=sid,
            user_query=query,
            cache_mode=cache_mode,
            explicit_operation=explicit_operation,
            target_undo_version=None,
            execution_mode=eff_mode,
        )

    def undo_to_version(
        self,
        session_id: str,
        target_c5_version: int,
        *,
        cache_mode: CacheMode = CacheMode.WARM,
        execution_mode: ExecutionMode | None = None,
    ) -> TurnViewPayload:
        """Execute atomic 1-click UNDO_STEP rollback & branch from target_c5_version."""
        sid = _validate_session_id(session_id)
        t_ver = _validate_positive_seq(target_c5_version, "target_version")
        eff_mode = (
            _validate_execution_mode(execution_mode)
            if execution_mode is not None
            else self._config.effective_default_execution_mode
        )
        return self._run_exclusive_turn_on_worker(
            self._undo_to_version_on_worker,
            session_id=sid,
            target_c5_version=t_ver,
            cache_mode=cache_mode,
            execution_mode=eff_mode,
        )

    def health(self) -> HealthPayload:
        """Return server capability and health status (read-only; zero network in demo mode)."""
        dq = self._dq_summary()
        manifest_id = dq.manifest_id if dq is not None else FROZEN_MANIFEST_ID
        try:
            resolve_local_plotly_asset(self._config.plotly_local_path)
            plotly_ok = True
        except (FileNotFoundError, ForbiddenArtifactPathError, OSError):
            plotly_ok = False
        if self._config.mode == "demo" or self._llm_client is None:
            llm_health = LLMHealthStatus(
                status="unconfigured",
                base_url=self._llm_config.base_url,
                configured_model_id=self._llm_config.model_id,
                advertised_model_id=None,
                latency_ms=None,
                error=None,
                checked_at=utc_now_iso(),
            )
        else:
            llm_health = self._llm_client.check_health()
        return HealthPayload(
            status="ok",
            mode=self._config.mode,
            manifest_id=manifest_id,
            plotly_local_available=plotly_ok,
            starter_prompts=STARTER_PROMPTS,
            demo_presets=DEMO_PRESETS,
            llm=llm_health,
            default_execution_mode=self._config.effective_default_execution_mode,
        )

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        return self._ledger.list_sessions()

    def get_timeline(
        self, session_id: str
    ) -> tuple[int | None, int | None, tuple[TimelineNode, ...]]:
        sid = _validate_session_id(session_id)
        nodes = self._build_timeline(sid)
        if not nodes:
            return None, None, ()
        head_turn_seq = nodes[-1].turn_seq
        c5_vers = [
            n.c5_state_version
            for n in nodes
            if n.advances_c5_state and n.c5_state_version is not None
        ]
        head_c5_ver = max(c5_vers) if c5_vers else None
        return head_turn_seq, head_c5_ver, nodes

    def get_turn_detail(self, session_id: str, turn_seq: int) -> TurnViewPayload:
        """Read-only inspection of a historical or active turn by turn_seq (never mutates state)."""
        sid = _validate_session_id(session_id)
        seq = _validate_positive_seq(turn_seq, "turn_seq")
        rec = self._ledger.get_turn(sid, seq)
        if rec is None:
            raise NotFoundError(f"Turn #{seq} not found for session '{sid}'.")
        latest = self._ledger.get_latest_turn(sid)
        is_hist = latest is not None and rec.turn_seq != latest.turn_seq
        return self._build_turn_payload(rec, is_historical_view=is_hist)

    def render_csv(
        self,
        session_id: str,
        turn_seq: int,
        *,
        scope: str = "preview",
    ) -> tuple[str, bytes]:
        """Generate hardened RFC 4180 UTF-8 CSV from preview_rows or cached full tabular_result."""
        sid = _validate_session_id(session_id)
        seq = _validate_positive_seq(turn_seq, "turn_seq")
        if scope not in ("preview", "full"):
            raise InputValidationError("CSV scope must be 'preview' or 'full'.")

        rec = self._ledger.get_turn(sid, seq)
        if rec is None:
            raise NotFoundError(f"Turn #{seq} not found for session '{sid}'.")

        try:
            return build_turn_csv(rec, scope=scope)
        except LookupError as exc:
            raise NotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

    def render_xlsx(
        self,
        session_id: str,
        turn_seq: int,
    ) -> tuple[str, bytes]:
        """Generate zero-dependency two-tab OOXML .xlsx workbook from cached turn results."""
        sid = _validate_session_id(session_id)
        seq = _validate_positive_seq(turn_seq, "turn_seq")
        rec = self._ledger.get_turn(sid, seq)
        if rec is None:
            raise NotFoundError(f"Turn #{seq} not found for session '{sid}'.")

        dq_summary = self._dq_summary()
        manifest_id = dq_summary.manifest_id if dq_summary is not None else FROZEN_MANIFEST_ID
        dq_details: tuple[DQCaveat, ...] = ()
        if dq_summary is not None and rec.response_envelope.telemetry.dq_caveat_refs:
            ref_set = set(rec.response_envelope.telemetry.dq_caveat_refs)
            dq_details = tuple(c for c in dq_summary.caveats if c.caveat_id in ref_set)

        try:
            return build_turn_xlsx(rec, manifest_id=manifest_id, dq_details=dq_details)
        except LookupError as exc:
            raise NotFoundError(str(exc)) from exc

    def get_dq_audit(self) -> DQAuditSummary | None:
        return self._dq_summary()

    def list_m6_runs(self) -> tuple[Path, tuple[M6RunDescriptor, ...]]:
        return self._m6_loader.artifact_root, self._m6_loader.list_runs()

    def get_m6_run(
        self,
        run_id: str,
        *,
        c10_file: str | None = None,
        limit: int = 50,
    ) -> M6RunPayload:
        if not _RUN_ID_RE.match(run_id):
            raise InputValidationError("Invalid run_id format.")
        try:
            return self._m6_loader.load_run(run_id, c10_file=c10_file, limit=limit)
        except (ForbiddenArtifactPathError, ArtifactParseError):
            raise
        except FileNotFoundError as exc:
            raise NotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

    def close(self) -> None:
        def _close_orch() -> None:
            for attr in (
                "_demo_orchestrator",
                "_agentic_orchestrator",
                "_deterministic_orchestrator",
                "_session_store",
            ):
                obj = getattr(self, attr, None)
                if obj is not None:
                    try:
                        obj.close()
                    finally:
                        setattr(self, attr, None)

        try:
            self._run_on_worker(_close_orch)
        finally:
            self._executor.shutdown(wait=True)
            self._ledger.close()


__all__ = [
    "DEFAULT_DESKTOP_CACHE_DIR",
    "DEFAULT_LEDGER_DB_PATH",
    "DEFAULT_PLOTLY_LOCAL_PATH",
    "DEFAULT_SESSION_DB_PATH",
    "DesktopUIService",
    "DesktopUIServiceConfig",
    "ExecutionMode",
    "InputValidationError",
    "NotFoundError",
    "TurnBusyError",
    "build_live_orchestrator_config",
]
