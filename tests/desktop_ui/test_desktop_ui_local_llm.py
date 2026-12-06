"""Offline mock-HTTP tests for Desktop UI Local Gemma 4 wiring, 409 lock, & CLI/launch.sh."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import re
import socket
import sqlite3
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import engine.orchestrator.local_llm as local_llm_mod
from desktop_ui.__main__ import _build_llm_config_from_args, _build_parser
from desktop_ui.server import DesktopUIServerConfig, create_http_server
from desktop_ui.service import (
    DesktopUIService,
    DesktopUIServiceConfig,
    ExecutionMode,
    build_live_orchestrator_config,
)
from desktop_ui.turn_ledger import SQLiteTurnLedger, StoredTurnRecord, utc_now_iso
from engine.contracts import (
    DatabaseSchema,
    EnvironmentManifest,
    PostgresReadOnlyRole,
    TriModalResponseEnvelope,
)
from engine.orchestrator import (
    ClinicalPrismOrchestrator,
    LocalLLMConfig,
    LocalOpenAICompatLLMClient,
    SQLGenerationMode,
    SQLiteSessionStore,
    TabularResultSet,
)
from engine.terminology import (
    CandidateRow,
    ConceptResolver,
    MeasurementUnitStat,
    PhraseCache,
    StubEmbedder,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_manifest() -> EnvironmentManifest:
    return EnvironmentManifest(
        manifest_id="env-manifest-ui-local-llm",
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        git_sha="471f389" + "0" * 33,
        python_version="3.12.16",
        postgres_major_version=18,
        dbt_version="1.12.7",
        synthea_version="3.3.0",
        synthea_seed=42,
        synthea_geography="Massachusetts",
        cohort_tier_size=10_000,
        omop_cdm_version="5.4",
        omop_vocab_release="v5.0 29-AUG-26",
        postgres_index_inventory_hash="a" * 64,
        llm_provider="unconfigured",
        llm_model_id="unconfigured",
        read_only_role=PostgresReadOnlyRole.CLINICALPRISM_RO,
        allowed_schemas=(DatabaseSchema.ANALYTICS_MART, DatabaseSchema.VOCAB),
        isolated_schemas=(
            DatabaseSchema.SYNTHEA_RAW,
            DatabaseSchema.VOCAB,
            DatabaseSchema.OMOP_CDM,
            DatabaseSchema.ANALYTICS_MART,
        ),
    )


def _closed_local_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


def _openai_msg(
    content: str,
    *,
    model: str = "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
    prompt_tokens: int = 100,
    completion_tokens: int = 25,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-ui-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@contextmanager
def _mock_openai_server(
    handler_fn: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    *,
    models_payload: dict[str, Any] | None = None,
) -> Iterator[tuple[str, list[tuple[str, dict[str, Any] | None]]]]:
    requests_log: list[tuple[str, dict[str, Any] | None]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            requests_log.append((f"GET {self.path}", None))
            if self.path.endswith("/models"):
                payload = models_payload or {
                    "object": "list",
                    "data": [{"id": "mlx-community/gemma-4-26B-A4B-it-qat-4bit"}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_log.append((f"POST {self.path}", body))
            status, payload = handler_fn(body)
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", requests_log
    finally:
        server.shutdown()
        server.server_close()


class _SocketPairHTTPConnection(http.client.HTTPConnection):
    def __init__(self, server: Any, timeout: float = 10.0) -> None:
        super().__init__("127.0.0.1", timeout=timeout)
        self._server = server

    def connect(self) -> None:
        client_sock, server_sock = socket.socketpair()
        client_sock.settimeout(self.timeout)
        server_sock.settimeout(self.timeout)
        t = threading.Thread(
            target=self._server.process_request_thread,
            args=(server_sock, ("127.0.0.1", 0)),
            daemon=True,
        )
        t.start()
        self.sock = client_sock


@contextmanager
def _running_ui_server(
    service: DesktopUIService,
    tmp_path: Path,
) -> Iterator[Any]:
    plotly_file = tmp_path / "plotly.min.js"
    srv_cfg = DesktopUIServerConfig(host="127.0.0.1", port=0, plotly_local_path=plotly_file)
    server = create_http_server(service=service, server_config=srv_cfg)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    target: Any
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            pass
        target = f"http://127.0.0.1:{port}"
    except PermissionError:
        target = server
    try:
        yield target
    finally:
        server.shutdown()
        server.server_close()
        service.close()


def _http_call(
    target: str | Any,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if not isinstance(target, str):
        conn = _SocketPairHTTPConnection(target)
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()
    req = urllib.request.Request(f"{target}{path}", data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


class _StubTermRepo:
    def __init__(self, rows: Sequence[CandidateRow]) -> None:
        self._rows = list(rows)
        self._last_matches: list[CandidateRow] = list(rows)

    def fetch_cohort_size(self) -> int:
        return 11_804

    def fetch_embeddings_fingerprint(self) -> str:
        return "fp-ui-test"

    def query_tier1_lexical(
        self,
        phrase: str,
        *,
        domain: Any = None,
        top_k: int = 30,
        trigram_threshold: float = 0.25,
        word_similarity_threshold: float = 0.55,
    ) -> list[CandidateRow]:
        del domain, trigram_threshold, word_similarity_threshold
        q = phrase.casefold()
        matches = [
            r
            for r in self._rows
            if r.concept_name.casefold() in q or q in r.concept_name.casefold()
        ]
        selected = matches[:top_k] if matches else self._rows[:top_k]
        self._last_matches = list(selected)
        return selected

    def query_tier1_semantic(
        self,
        query_vector: Sequence[float],
        *,
        domain: Any = None,
        top_k: int = 30,
        overfetch: int = 45,
        ef_search: int = 64,
    ) -> list[CandidateRow]:
        del query_vector, domain, overfetch, ef_search
        return list(self._last_matches[:top_k])

    def query_tier2_athena(
        self,
        phrase: str,
        *,
        domain: Any = None,
        top_k: int = 25,
        trigram_threshold: float = 0.35,
    ) -> list[CandidateRow]:
        del phrase, domain, top_k, trigram_threshold
        return []

    def fetch_standard_descendant_ids(
        self,
        ancestor_ids: Sequence[int],
        *,
        min_levels_limit: int | None = None,
    ) -> tuple[int, ...]:
        del min_levels_limit
        return tuple(ancestor_ids)

    def fetch_atc_rxnorm_ingredients(
        self,
        atc_concept_ids: Sequence[int],
        *,
        active_only: bool = True,
    ) -> list[CandidateRow]:
        del atc_concept_ids, active_only
        return []

    def fetch_atc_concepts_by_codes(self, atc_codes: Sequence[str]) -> list[CandidateRow]:
        del atc_codes
        return []

    def fetch_exclusion_candidates(
        self,
        ancestor_concept_id: int,
        name_patterns: Sequence[str],
    ) -> list[CandidateRow]:
        del ancestor_concept_id, name_patterns
        return []

    def fetch_exact_distinct_person_count(
        self,
        domain: Any,
        included_concept_ids: Sequence[int],
        *,
        excluded_concept_ids: Sequence[int] = (),
        use_drug_ancestor_join: bool = False,
    ) -> int:
        del domain, included_concept_ids, excluded_concept_ids, use_drug_ancestor_join
        return self._rows[0].descendant_person_count if self._rows else 0

    def fetch_measurement_unit_stats(
        self,
        measurement_concept_ids: Sequence[int],
    ) -> tuple[MeasurementUnitStat, ...]:
        del measurement_concept_ids
        return ()

    def fetch_active_concepts_by_exact_names(
        self,
        concept_names: Sequence[str],
        *,
        domain: Any = None,
    ) -> list[CandidateRow]:
        del concept_names, domain
        return []

    def fetch_active_concept_stats_by_ids(
        self,
        concept_ids: Sequence[int],
    ) -> dict[int, tuple[int, int]]:
        del concept_ids
        return {
            r.concept_id: (r.direct_person_count, r.descendant_person_count) for r in self._rows
        }

    def close(self) -> None:
        return None


class _StubBackend:
    def __init__(self) -> None:
        self.executed_sqls: list[str] = []

    def verify_session_perimeter(self) -> dict[str, str]:
        return {
            "current_user": PostgresReadOnlyRole.CLINICALPRISM_RO.value,
            "default_transaction_read_only": "on",
            "statement_timeout": "15s",
            "lock_timeout": "5s",
            "work_mem": "32MB",
        }

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        del sql_text
        return {
            "Plan": {
                "Node Type": "Limit",
                "Total Cost": 42.5,
                "Plan Rows": 10,
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "mart_conditions",
                        "Plan Rows": 10,
                        "Total Cost": 42.5,
                    }
                ],
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del row_limit
        self.executed_sqls.append(sql_text)
        return TabularResultSet(
            column_names=("patient_count", "cohort_pct"),
            rows=((819, 6.94),),
            row_count=1,
            enforced_row_limit=5_000,
        )

    def close(self) -> None:
        return None


def _make_term_rows() -> tuple[CandidateRow, CandidateRow]:
    return (
        CandidateRow(
            201826,
            "Type 2 diabetes mellitus",
            "Condition",
            "SNOMED",
            "Clinical Finding",
            "S",
            "T2DM",
            819,
            819,
            True,
            1.0,
            "Type 2 diabetes mellitus",
        ),
        CandidateRow(
            320128,
            "Essential hypertension",
            "Condition",
            "SNOMED",
            "Clinical Finding",
            "S",
            "HTN",
            1200,
            1200,
            True,
            0.95,
            "Essential hypertension",
        ),
    )


def test_demo_mode_health_makes_zero_outbound_http_calls(tmp_path: Path) -> None:
    """Hermetic --mode demo health() never hits external LLM endpoints."""
    with _mock_openai_server(lambda _b: (200, _openai_msg("ok"))) as (base_url, reqs):
        svc = DesktopUIService(
            DesktopUIServiceConfig(
                mode="demo",
                session_db_path=None,
                ledger_db_path=None,
                m6_artifacts_dir=tmp_path / "m6",
                plotly_local_path=tmp_path / "plotly.min.js",
                llm_config=LocalLLMConfig(base_url=base_url),
            )
        )
        with _running_ui_server(svc, tmp_path) as target:
            st, _, raw = _http_call(target, "/api/health")
            assert st == 200
            payload = json.loads(raw)
            assert payload["mode"] == "demo"
            assert payload["default_execution_mode"] == "deterministic"
            assert payload["llm"]["status"] == "unconfigured"
            assert payload["llm"]["advertised_model_id"] is None
            assert reqs == []


def test_live_health_ready_offline_and_deterministic_default(tmp_path: Path) -> None:
    """Live /api/health reports ready/offline LLM badge and default_execution_mode."""
    with _mock_openai_server(lambda _b: (200, _openai_msg("ok"))) as (base_url, reqs):
        svc_ready = DesktopUIService(
            DesktopUIServiceConfig(
                mode="live",
                session_db_path=tmp_path / "s1.sqlite3",
                ledger_db_path=tmp_path / "l1.sqlite3",
                m6_artifacts_dir=tmp_path / "m6_1",
                plotly_local_path=tmp_path / "plotly.min.js",
                llm_config=LocalLLMConfig(base_url=base_url, health_ttl_s=30.0),
            )
        )
        try:
            h1 = svc_ready.health()
            assert h1.mode == "live"
            assert h1.default_execution_mode == "agentic"
            assert h1.llm is not None
            assert h1.llm.status == "ready"
            assert h1.llm.advertised_model_id == "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
            # Cached on second call within TTL
            h2 = svc_ready.health()
            assert h2.llm is not None and h2.llm.status == "ready"
            assert len(reqs) == 1
        finally:
            svc_ready.close()

    svc_det = DesktopUIService(
        DesktopUIServiceConfig(
            mode="live",
            session_db_path=tmp_path / "s2.sqlite3",
            ledger_db_path=tmp_path / "l2.sqlite3",
            m6_artifacts_dir=tmp_path / "m6_2",
            plotly_local_path=tmp_path / "plotly.min.js",
            default_execution_mode="deterministic",
            llm_config=LocalLLMConfig(base_url=_closed_local_url(), health_timeout_s=0.5),
        )
    )
    try:
        h_off = svc_det.health()
        assert h_off.default_execution_mode == "deterministic"
        assert h_off.llm is not None
        assert h_off.llm.status == "offline"
        assert h_off.llm.error
    finally:
        svc_det.close()


def test_shared_session_store_agentic_deterministic_toggle_undo_and_ledger_compat(
    tmp_path: Path,
) -> None:
    """Toggling Agentic <-> Deterministic preserves C5 state & legacy ledger rows load."""
    t2_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )

    def _dispatch(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count T2DM.",
                        "inclusion_phrases": ["type 2 diabetes mellitus"],
                    }
                )
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "SNOMED",
                    }
                )
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            if usr_p["task"] == "generate_initial_sql":
                return 200, _openai_msg("SELECT * FROM analytics_mart.mart_conditions")
            return 200, _openai_msg(json.dumps({"sql": t2_sql, "rationale": "Fixed."}))
        return 200, _openai_msg(
            "**Direct Answer:** Found 819 patients.\n\n"
            "**Key Findings & Caveats:** Single verified row.\n\n"
            "**Suggested Follow-Ups:**\n- Break down by clinic"
        )

    rows = _make_term_rows()
    manifest = _make_manifest()
    backend = _StubBackend()
    resolvers: list[ConceptResolver] = []

    def _factory(
        mode: ExecutionMode,
        store: SQLiteSessionStore,
        llm_client: LocalOpenAICompatLLMClient | None,
    ) -> ClinicalPrismOrchestrator:
        res = ConceptResolver(
            manifest=manifest,
            repository=_StubTermRepo(rows),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=llm_client,
            fallback_on_llm_error=(mode == "agentic"),
        )
        resolvers.append(res)
        cfg = build_live_orchestrator_config(
            sql_generation_mode=(
                SQLGenerationMode.LLM_PRIMARY
                if mode == "agentic"
                else SQLGenerationMode.DETERMINISTIC_FIRST
            )
        )
        return ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=res,
            backend=backend,
            session_store=store,
            llm_client=llm_client,
            presentation_llm_client=llm_client,
            terminology_llm_client=llm_client,
        )

    sess_db = tmp_path / "sessions.sqlite3"
    ledger_db = tmp_path / "ui_ledger.sqlite3"
    m6_dir = tmp_path / "m6"
    m6_dir.mkdir()
    with _mock_openai_server(_dispatch) as (base_url, reqs):
        svc = DesktopUIService(
            DesktopUIServiceConfig(
                mode="live",
                session_db_path=sess_db,
                ledger_db_path=ledger_db,
                m6_artifacts_dir=m6_dir,
                plotly_local_path=tmp_path / "plotly.min.js",
                llm_config=LocalLLMConfig(base_url=base_url),
            ),
            orchestrator_factory=_factory,
        )
        with _running_ui_server(svc, tmp_path) as target:
            sid = "sess-toggle-c5"
            st1, _, raw1 = _http_call(
                target,
                f"/api/sessions/{sid}/turns",
                method="POST",
                body={"user_query": "How many patients have type 2 diabetes mellitus?"},
            )
            assert st1 == 200
            p1 = json.loads(raw1)
            assert p1["c5_state_version"] == 1
            tel1 = p1["tier3"]["llm_telemetry"]
            assert tel1 is not None
            assert tel1["execution_mode"] == "agentic"
            assert tel1["thinking_escalated"] is True
            assert tel1["thinking_call_count"] == 1
            assert len(tel1["calls"]) == 5

            llm_calls_before_det = len(reqs)
            st2, _, raw2 = _http_call(
                target,
                f"/api/sessions/{sid}/turns",
                method="POST",
                body={
                    "user_query": "Exclude essential hypertension",
                    "execution_mode": "deterministic",
                },
            )
            assert st2 == 200
            p2 = json.loads(raw2)
            assert p2["c5_state_version"] == 2
            assert p2["parent_c5_version"] == 1
            assert p2["advances_c5_state"] is True
            assert len(reqs) == llm_calls_before_det  # Zero LLM calls in deterministic mode
            tel2 = p2["tier3"]["llm_telemetry"]
            assert tel2["execution_mode"] == "deterministic"
            assert tel2["calls"] == []

            st3, _, raw3 = _http_call(
                target,
                f"/api/sessions/{sid}/undo",
                method="POST",
                body={"target_c5_version": 1, "execution_mode": "deterministic"},
            )
            assert st3 == 200
            p3 = json.loads(raw3)
            assert p3["c5_state_version"] == 3
            assert p3["parent_c5_version"] == 1

    # Legacy SQLite turn rows saved before llm_telemetry/short_circuit_reason exist still load
    legacy_ledger_db = tmp_path / "legacy.sqlite3"
    ledger = SQLiteTurnLedger(legacy_ledger_db)
    sample_env = TriModalResponseEnvelope.model_validate(p2["c9"])
    legacy_rec = StoredTurnRecord(
        session_id="sess-legacy",
        turn_seq=1,
        c5_state_version=1,
        advances_c5_state=True,
        turn_index=0,
        user_query="Legacy query",
        created_at=utc_now_iso(),
        response_envelope=sample_env,
    )
    legacy_dict = legacy_rec.model_dump(mode="json")
    legacy_dict.pop("llm_telemetry", None)
    legacy_dict.pop("short_circuit_reason", None)
    ledger.save_turn(legacy_rec)
    ledger.close()
    with sqlite3.connect(legacy_ledger_db) as conn:
        conn.execute(
            "UPDATE ui_turns SET record_json = ? WHERE session_id = 'sess-legacy'",
            (json.dumps(legacy_dict),),
        )
        conn.commit()
    reloaded = SQLiteTurnLedger(legacy_ledger_db)
    try:
        loaded = reloaded.get_turn("sess-legacy", 1)
        assert loaded is not None
        assert loaded.llm_telemetry is None
        assert loaded.short_circuit_reason is None
    finally:
        reloaded.close()
    assert len(resolvers) == 2


def test_execution_mode_strict_validation_returns_400(tmp_path: Path) -> None:
    """Invalid execution_mode values return HTTP 400 on both /turns and /undo."""
    svc = DesktopUIService(
        DesktopUIServiceConfig(
            mode="demo",
            session_db_path=None,
            ledger_db_path=None,
            m6_artifacts_dir=tmp_path / "m6",
            plotly_local_path=tmp_path / "plotly.min.js",
        )
    )
    with _running_ui_server(svc, tmp_path) as target:
        for bad_mode in ("hybrid", "", 123, True):
            st_t, _, raw_t = _http_call(
                target,
                "/api/sessions/s-bad/turns",
                method="POST",
                body={"user_query": "How many patients?", "execution_mode": bad_mode},
            )
            assert st_t == 400
            assert json.loads(raw_t)["error"]["code"] == "bad_request"

            st_u, _, raw_u = _http_call(
                target,
                "/api/sessions/s-bad/undo",
                method="POST",
                body={"target_c5_version": 1, "execution_mode": bad_mode},
            )
            assert st_u == 400
            assert json.loads(raw_u)["error"]["code"] == "bad_request"


def test_turn_busy_guard_returns_409_while_reads_stay_non_blocking_and_unlocks_on_error(
    tmp_path: Path,
) -> None:
    """Overlapping turns return HTTP 409, reads stay fast, and worker errors release the lock."""
    entered = threading.Event()
    release = threading.Event()
    m6_dir = tmp_path / "m6"
    m6_dir.mkdir()
    rows = _make_term_rows()
    backend = _StubBackend()

    class _ControllableOrch:
        def __init__(self, store: SQLiteSessionStore) -> None:
            self._inner = ClinicalPrismOrchestrator(
                config=build_live_orchestrator_config(
                    sql_generation_mode=SQLGenerationMode.DETERMINISTIC_FIRST
                ),
                concept_resolver=ConceptResolver(
                    manifest=_make_manifest(),
                    repository=_StubTermRepo(rows),
                    embedder=StubEmbedder(),
                    cache=PhraseCache(None),
                ),
                backend=backend,
                session_store=store,
            )
            self._call_count = 0

        def run_turn(self, request: Any) -> Any:
            self._call_count += 1
            if self._call_count == 1:
                entered.set()
                assert release.wait(timeout=5.0)
            elif self._call_count == 2:
                raise RuntimeError("Simulated worker failure")
            return self._inner.run_turn(request)

        def close(self) -> None:
            self._inner.close()

    svc = DesktopUIService(
        DesktopUIServiceConfig(
            mode="live",
            session_db_path=tmp_path / "s.sqlite3",
            ledger_db_path=tmp_path / "l.sqlite3",
            m6_artifacts_dir=m6_dir,
            plotly_local_path=tmp_path / "plotly.min.js",
            llm_config=LocalLLMConfig(base_url=_closed_local_url(), health_timeout_s=0.2),
        ),
        orchestrator_factory=lambda _m, store, _c: _ControllableOrch(store),
    )

    with _running_ui_server(svc, tmp_path) as target:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        try:
            fut1 = pool.submit(
                _http_call,
                target,
                "/api/sessions/s-busy/turns",
                method="POST",
                body={"user_query": "How many patients have type 2 diabetes mellitus?"},
            )
            assert entered.wait(timeout=5.0)

            st_busy_t, _, raw_busy_t = _http_call(
                target,
                "/api/sessions/s-busy/turns",
                method="POST",
                body={"user_query": "Break down by age band"},
            )
            assert st_busy_t == 409
            assert json.loads(raw_busy_t)["error"]["code"] == "turn_busy"

            st_busy_u, _, raw_busy_u = _http_call(
                target,
                "/api/sessions/s-busy/undo",
                method="POST",
                body={"target_c5_version": 1},
            )
            assert st_busy_u == 409
            assert json.loads(raw_busy_u)["error"]["code"] == "turn_busy"

            for read_path in ("/api/health", "/api/sessions", "/api/dq", "/api/m6/runs"):
                st_r, _, _ = _http_call(target, read_path)
                assert st_r == 200

            release.set()
            st1, _, _ = fut1.result(timeout=5.0)
            assert st1 == 200
        finally:
            pool.shutdown(wait=True)

        # Worker error returns 500 AND unlocks turn_lock cleanly
        st2, _, _ = _http_call(
            target,
            "/api/sessions/s-busy/turns",
            method="POST",
            body={"user_query": "Trigger error"},
        )
        assert st2 == 500

        st3, _, _ = _http_call(
            target,
            "/api/sessions/s-busy/turns",
            method="POST",
            body={"user_query": "How many patients have type 2 diabetes mellitus?"},
        )
        assert st3 == 200


def test_agentic_offline_returns_explicit_execution_failed_without_silent_fallback(
    tmp_path: Path,
) -> None:
    """Offline endpoint in agentic mode fails explicitly without silent deterministic SQL."""
    rows = _make_term_rows()
    backend = _StubBackend()
    manifest = _make_manifest()
    m6_dir = tmp_path / "m6"
    m6_dir.mkdir()

    def _factory(
        mode: ExecutionMode,
        store: SQLiteSessionStore,
        llm_client: LocalOpenAICompatLLMClient | None,
    ) -> ClinicalPrismOrchestrator:
        res = ConceptResolver(
            manifest=manifest,
            repository=_StubTermRepo(rows),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=llm_client,
            fallback_on_llm_error=(mode == "agentic"),
        )
        return ClinicalPrismOrchestrator(
            config=build_live_orchestrator_config(
                sql_generation_mode=(
                    SQLGenerationMode.LLM_PRIMARY
                    if mode == "agentic"
                    else SQLGenerationMode.DETERMINISTIC_FIRST
                )
            ),
            concept_resolver=res,
            backend=backend,
            session_store=store,
            llm_client=llm_client,
            presentation_llm_client=llm_client,
            terminology_llm_client=llm_client,
        )

    svc = DesktopUIService(
        DesktopUIServiceConfig(
            mode="live",
            session_db_path=tmp_path / "s.sqlite3",
            ledger_db_path=tmp_path / "l.sqlite3",
            m6_artifacts_dir=m6_dir,
            plotly_local_path=tmp_path / "plotly.min.js",
            llm_config=LocalLLMConfig(base_url=_closed_local_url(), timeout_fast_s=1.0),
        ),
        orchestrator_factory=_factory,
    )
    with _running_ui_server(svc, tmp_path) as target:
        st_off, _, raw_off = _http_call(
            target,
            "/api/sessions/s-offline/turns",
            method="POST",
            body={
                "user_query": "How many patients have type 2 diabetes mellitus?",
                "execution_mode": "agentic",
            },
        )
        assert st_off == 200
        p_off = json.loads(raw_off)
        assert p_off["c9"]["status"] == "EXECUTION_FAILED"
        assert p_off["advances_c5_state"] is False
        assert backend.executed_sqls == []
        assert p_off["short_circuit_reason"] is not None
        assert "Local LLM" in p_off["short_circuit_reason"]
        assert "Deterministic" in p_off["short_circuit_reason"]

        # Switching same service/session explicitly to deterministic succeeds
        st_det, _, raw_det = _http_call(
            target,
            "/api/sessions/s-offline/turns",
            method="POST",
            body={
                "user_query": "How many patients have type 2 diabetes mellitus?",
                "execution_mode": "deterministic",
            },
        )
        assert st_det == 200
        p_det = json.loads(raw_det)
        assert p_det["c9"]["status"] in ("SUCCESS", "SUCCESS_WITH_CAVEATS")
        assert len(backend.executed_sqls) == 1


def test_cli_flags_launch_script_and_client_first_ui_markers() -> None:
    """Verify __main__ CLI flags, launch.sh read-only probe, and Inspector/Tier3 markers."""
    parser = _build_parser()
    args = parser.parse_args(
        [
            "--mode",
            "live",
            "--deterministic",
            "--llm-base-url",
            "http://127.0.0.1:18080/v1/",
            "--llm-model",
            "custom/medgemma-2-26b",
            "--llm-timeout-fast",
            "15",
            "--llm-timeout-thinking",
            "75",
        ]
    )
    assert args.deterministic is True
    llm_cfg = _build_llm_config_from_args(args)
    assert llm_cfg.base_url == "http://127.0.0.1:18080/v1"
    assert llm_cfg.model_id == "custom/medgemma-2-26b"
    assert llm_cfg.timeout_fast_s == 15.0
    assert llm_cfg.timeout_thinking_s == 75.0

    launch_path = REPO_ROOT / "scripts" / "launch.sh"
    launch_src = launch_path.read_text(encoding="utf-8")
    assert "curl --noproxy '*'" in launch_src
    for forbidden in ("LocalAgentLab", "launchctl", "pkill", "mlx_lm", "llama-server"):
        assert forbidden not in launch_src

    assert (
        subprocess.run(
            ["bash", "-n", str(launch_path)], check=False, capture_output=True
        ).returncode
        == 0
    )
    help_proc = subprocess.run(
        [str(launch_path), "--help"], check=False, capture_output=True, text=True
    )
    assert help_proc.returncode == 0
    assert "--deterministic" in help_proc.stdout
    assert "--llm-base-url" in help_proc.stdout
    assert "--llm-model" in help_proc.stdout

    for bad_args in (
        ["--llm-base-url", "ftp://bad.local/v1"],
        ["--llm-base-url", ""],
        ["--llm-model", ""],
    ):
        proc = subprocess.run(
            [str(launch_path), *bad_args],
            env=dict(os.environ),
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2

    html_src = (REPO_ROOT / "desktop_ui" / "static" / "index.html").read_text(encoding="utf-8")
    topbar_m = re.search(r'<header class="topbar">.*?</header>', html_src, flags=re.DOTALL)
    assert topbar_m is not None
    popover_m = re.search(
        r'<div\s+id="dev-menu-popover".*?</div>\s*</div>\s*</header>',
        topbar_m.group(0),
        flags=re.DOTALL,
    )
    assert popover_m is not None
    popover_html = popover_m.group(0)
    for marker in (
        'id="llm-status-badge"',
        'id="llm-model-badge"',
        'id="llm-turn-summary"',
        'id="execution-mode-select"',
    ):
        assert marker in popover_html

    # Top bar outside popover still has only the original interactive controls
    topbar_outer = topbar_m.group(0).replace(popover_html, "")
    assert topbar_outer.count("<button") + topbar_outer.count("<select") == 4

    app_js = (REPO_ROOT / "desktop_ui" / "static" / "app.js").read_text(encoding="utf-8")
    assert "Local LLM Execution Telemetry" in app_js
    assert "Thinking Escalated" in app_js
    assert "execution_mode: execMode" in app_js
    assert "showError(payload.short_circuit_reason)" in app_js


def test_keychain_resolution_live_only_and_api_key_redaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Demo never touches Keychain; live resolves Keychain auth and never leaks api_key."""
    secret = "mock-keychain-secret-do-not-leak"
    assert secret not in repr(LocalLLMConfig(api_key=secret))

    calls = {"count": 0}

    def _fake_keychain(service: str) -> str | None:
        assert service == "clinicalprism-llm"
        calls["count"] += 1
        return secret

    monkeypatch.setattr(local_llm_mod, "_lookup_keychain_api_key", _fake_keychain)
    monkeypatch.delenv("CLINICALPRISM_LLM_API_KEY", raising=False)

    # Demo mode must NEVER query Keychain or leak secrets
    demo_cfg = _build_llm_config_from_args(_build_parser().parse_args(["--mode", "demo"]))
    assert demo_cfg.api_key is None
    demo_svc = DesktopUIService(
        DesktopUIServiceConfig(
            mode="demo",
            session_db_path=None,
            ledger_db_path=None,
            m6_artifacts_dir=tmp_path / "m6_demo",
            plotly_local_path=tmp_path / "plotly.min.js",
        )
    )
    try:
        assert demo_svc.health().llm is not None
        assert calls["count"] == 0
    finally:
        demo_svc.close()

    # Live mode resolves Keychain token for authenticated /v1/models without exposing it
    auth_headers_seen: list[str | None] = []

    class _AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            auth = self.headers.get("Authorization")
            auth_headers_seen.append(auth)
            if auth != f"Bearer {secret}":
                body = json.dumps({"error": {"message": "API key required"}}).encode("utf-8")
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {"object": "list", "data": [{"id": "mlx-community/gemma-4-26B-A4B-it-qat-4bit"}]}
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AuthHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        auth_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        monkeypatch.setenv("CLINICALPRISM_LLM_BASE_URL", auth_url)
        live_svc = DesktopUIService(
            DesktopUIServiceConfig(
                mode="live",
                session_db_path=tmp_path / "s_auth.sqlite3",
                ledger_db_path=tmp_path / "l_auth.sqlite3",
                m6_artifacts_dir=tmp_path / "m6_auth",
                plotly_local_path=tmp_path / "plotly.min.js",
            )
        )
        with _running_ui_server(live_svc, tmp_path) as target:
            st, _, raw = _http_call(target, "/api/health")
            assert st == 200
            raw_text = raw.decode("utf-8")
            assert secret not in raw_text
            health = json.loads(raw_text)
            assert health["llm"]["status"] == "ready"
            assert calls["count"] == 1
            assert auth_headers_seen == [f"Bearer {secret}"]
    finally:
        srv.shutdown()
        srv.server_close()

    launch_src = (REPO_ROOT / "scripts" / "launch.sh").read_text(encoding="utf-8")
    assert "security find-generic-password -s clinicalprism-llm" in launch_src
    assert "--config -" in launch_src
    assert '-H "Authorization' not in launch_src


def test_low03_launch_script_strips_crlf_before_curl_config_escaping() -> None:
    """scripts/launch.sh strips \\r and \\n before escaping \\ and \" for curl --config -."""
    import subprocess

    launch_src = (REPO_ROOT / "scripts" / "launch.sh").read_text(encoding="utf-8")
    assert r"${LLM_PROBE_KEY//$'\r'/}" in launch_src
    assert r"${_esc//$'\n'/}" in launch_src

    bash_snippet = r"""
set -euo pipefail
LLM_PROBE_KEY=$'tok"with\\slash\rand\ninjection'
_esc="${LLM_PROBE_KEY//$'\r'/}"
_esc="${_esc//$'\n'/}"
_esc="${_esc//\\/\\\\}"
_esc="${_esc//\"/\\\"}"
printf 'header = "Authorization: Bearer %s"\n' "$_esc"
"""
    proc = subprocess.run(["bash", "-c", bash_snippet], capture_output=True, text=True, check=True)
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    assert lines[0] == r'header = "Authorization: Bearer tok\"with\\slashandinjection"'


def test_keychain_lookup_returns_none_when_security_binary_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing macOS `security` binary (e.g. Linux CI) yields api_key=None without raising."""
    calls: list[Sequence[str]] = []

    def _raise_missing_security(cmd: Sequence[str], *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        calls.append(cmd)
        if cmd and cmd[0] == "security":
            raise FileNotFoundError(2, "No such file or directory", "security")
        raise AssertionError(f"Unexpected subprocess command: {cmd!r}")

    monkeypatch.setattr(local_llm_mod.subprocess, "run", _raise_missing_security)

    cfg = LocalLLMConfig.from_env(environ={}, resolve_keychain=True)
    assert cfg.api_key is None
    assert len(calls) == 1
    assert calls[0][0] == "security"
