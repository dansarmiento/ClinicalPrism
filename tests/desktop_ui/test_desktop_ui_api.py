"""Hermetic --mode demo HTTP API, thread safety, decoupled turn_seq, CSV, and security tests."""

from __future__ import annotations

import concurrent.futures
import csv
import http.client
import io
import json
import socket
import sqlite3
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pytest

from desktop_ui.caveat_presenter import build_presented_caveats
from desktop_ui.demo_fixtures import _success_receipt
from desktop_ui.exporters import (
    _build_worksheet_xml,
    build_turn_csv,
    build_turn_xlsx,
    column_index_to_letter,
    format_csv_cell,
    sanitize_download_filename,
)
from desktop_ui.m6_receipt_snapshot import FROZEN_MANIFEST_ID, FROZEN_SNAPSHOT_RUN_ID
from desktop_ui.server import (
    MAX_REQUEST_BODY_BYTES,
    DesktopUIServerConfig,
    create_http_server,
)
from desktop_ui.service import DesktopUIServiceConfig, build_live_orchestrator_config
from desktop_ui.turn_ledger import SQLiteTurnLedger, StoredTurnRecord
from engine.contracts import (
    AblationEvidenceBundle,
    AblationId,
    BasePopulationSpec,
    CacheMode,
    DateWindow,
    DemographicBounds,
    EvalSplit,
    GlassBoxTelemetryBlock,
    GroupSummaryStats,
    HardFailVetoFlags,
    NarrativeBlock,
    ResponseStatus,
    SessionCohortState,
    SevenAxisScores,
    StatGuardrail,
    StatisticalComputeResult,
    StatTestFamily,
    StructuredEvidenceBlock,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalTier,
    ConversationalOperation,
    IntentRoutingDecision,
    PriorTurnSnapshot,
    SQLiteSessionStore,
    TabularResultSet,
)


class _SocketPairHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection backed by socket.socketpair() when sandbox blocks TCP connect."""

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


def _http_call(
    target: str | Any,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = raw_body
    headers: dict[str, str] = dict(extra_headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if not isinstance(target, str):
        conn = _SocketPairHTTPConnection(target)
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            return (
                resp.status,
                {k.lower(): v for k, v in resp.getheaders()},
                resp.read(),
            )
        finally:
            conn.close()

    req = urllib.request.Request(f"{target}{path}", data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


@pytest.fixture()
def demo_server(tmp_path: Path):
    m6_root = tmp_path / "m6_cache"
    m6_root.mkdir()
    plotly_dir = tmp_path / "plotly_cache"
    plotly_dir.mkdir()
    plotly_file = plotly_dir / "plotly.min.js"

    svc_cfg = DesktopUIServiceConfig(
        mode="demo",
        session_db_path=None,
        ledger_db_path=None,
        m6_artifacts_dir=m6_root,
        plotly_local_path=plotly_file,
    )
    srv_cfg = DesktopUIServerConfig(
        host="127.0.0.1",
        port=0,
        plotly_local_path=plotly_file,
    )
    server = create_http_server(service_config=svc_cfg, server_config=srv_cfg)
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
        yield target, m6_root, plotly_file, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        server.service.close()
        thread.join(timeout=5)


def test_security_headers_static_and_plotly_symlink_containment(demo_server) -> None:
    base_url, _, plotly_file, tmp_path = demo_server

    status, headers, html = _http_call(base_url, "/")
    assert status == 200
    assert b"ClinicalPrism" in html
    assert headers["x-content-type-options"] == "nosniff"
    csp = headers["content-security-policy"]
    assert "script-src 'self' https://cdn.plot.ly" in csp
    assert "style-src 'self' 'unsafe-inline'" in csp
    assert "img-src 'self' data: blob:" in csp

    # Traversal rejected cleanly with 403
    trav_status, _, trav_body = _http_call(base_url, "/static/../service.py")
    assert trav_status == 403
    assert b"Traceback" not in trav_body

    # Unstaged local plotly returns 404
    p_status, _, _ = _http_call(base_url, "/static/vendor/plotly.min.js")
    assert p_status == 404

    # Symlink escaping plotly parent dir -> 403
    outside_secret = tmp_path / "outside_secret.js"
    outside_secret.write_text("SECRET", encoding="utf-8")
    plotly_file.symlink_to(outside_secret)
    sym_status, _, sym_body = _http_call(base_url, "/static/vendor/plotly.min.js")
    assert sym_status == 403
    assert b"SECRET" not in sym_body
    plotly_file.unlink()

    # Regular .js inside parent cache dir -> 200
    plotly_file.write_bytes(b"window.Plotly = {};")
    p_status2, p_hdrs2, p_body2 = _http_call(base_url, "/static/vendor/plotly.min.js")
    assert p_status2 == 200
    assert "application/javascript" in p_hdrs2["content-type"]
    assert p_body2 == b"window.Plotly = {};"


def test_all_six_tiers_csv_parity_and_decoupled_undo_dag(demo_server) -> None:
    base_url, _, _, _ = demo_server

    st, _, raw = _http_call(base_url, "/api/health")
    assert st == 200
    health = json.loads(raw)
    assert health["mode"] == "demo"
    assert len(health["demo_presets"]) >= 6

    # T1 KPI + BAR
    st, _, raw = _http_call(
        base_url,
        "/api/sessions/sess-t1/turns",
        method="POST",
        body={"user_query": "How many patients have Type 2 diabetes?"},
    )
    assert st == 200
    t1_kpi = json.loads(raw)
    assert t1_kpi["turn_seq"] == 1
    assert t1_kpi["c5_state_version"] == 1
    assert t1_kpi["advances_c5_state"] is True
    assert t1_kpi["c9"]["visual"]["render_mode"] == "KPI_CARD"
    assert t1_kpi["c9"]["narrative"]["numerical_auditor_passed"] is True

    # T2 Longitudinal Trend + Verbatim Preview (100 rows) vs Full (120 rows) CSV
    st, _, raw = _http_call(
        base_url,
        "/api/sessions/sess-t2/turns",
        method="POST",
        body={
            "user_query": (
                "Show monthly HbA1c measurement trends over time for Type 2 diabetes patients."
            )
        },
    )
    assert st == 200
    t2 = json.loads(raw)
    assert t2["c9"]["visual"]["chart_spec"]["chart_type"] == "LINE"
    assert t2["tier3"]["preview_row_count"] == 100
    assert t2["tier3"]["full_row_count"] == 120
    assert t2["tier3"]["has_full_csv"] is True

    csv_st, csv_hdrs, csv_bytes = _http_call(
        base_url, f"/api/sessions/sess-t2/turns/{t2['turn_seq']}/export.csv?scope=preview"
    )
    assert csv_st == 200
    assert "text/csv" in csv_hdrs["content-type"]
    assert b"\r\n" in csv_bytes
    parsed_preview = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(parsed_preview) == 100
    first_c9_row = t2["c9"]["structured_evidence"]["preview_rows"][0]
    assert parsed_preview[0]["year_month"] == str(first_c9_row["year_month"])
    assert parsed_preview[0]["mean_hba1c_pct"] == str(first_c9_row["mean_hba1c_pct"])

    full_st, _, full_bytes = _http_call(
        base_url, f"/api/sessions/sess-t2/turns/{t2['turn_seq']}/export.csv?scope=full"
    )
    assert full_st == 200
    parsed_full = list(csv.DictReader(io.StringIO(full_bytes.decode("utf-8"))))
    assert len(parsed_full) == 120

    # CRITICAL-01: T1 -> EXPLAIN_PRIOR -> ZERO_COHORT -> REFINE_COHORT -> UNDO_STEP
    sid = "sess-crit-01"
    st1, _, r1 = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "How many patients have Type 2 diabetes?"},
    )
    assert st1 == 200
    p1 = json.loads(r1)
    assert p1["turn_seq"] == 1 and p1["c5_state_version"] == 1 and p1["advances_c5_state"] is True

    # EXPLAIN_PRIOR (turn_seq=2, advances_c5_state=False, retains attempt_diagnostics LOW-02)
    st2, _, r2 = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "Explain the prior query and SQL plan."},
    )
    assert st2 == 200
    p2 = json.loads(r2)
    assert p2["turn_seq"] == 2
    assert p2["advances_c5_state"] is False
    assert len(p2["tier3"]["explain_operators"]) >= 1

    # ZERO_COHORT (turn_seq=3, advances_c5_state=False)
    st3, _, r3 = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "How many patients have Ebola virus disease?"},
    )
    assert st3 == 200
    p3 = json.loads(r3)
    assert p3["turn_seq"] == 3 and p3["advances_c5_state"] is False
    assert p3["c9"]["status"] == "ZERO_COHORT"

    # REFINE_COHORT (turn_seq=4, c5_state_version=2, parent_c5_version=1)
    st4, _, r4 = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "Restrict to patients aged 50 to 75"},
    )
    assert st4 == 200
    p4 = json.loads(r4)
    assert p4["turn_seq"] == 4
    assert p4["c5_state_version"] == 2
    assert p4["parent_c5_version"] == 1
    assert p4["advances_c5_state"] is True

    # Read-only historical inspect of turn_seq=1 leaves active head untouched
    st_h, _, raw_hist = _http_call(base_url, f"/api/sessions/{sid}/turns/1")
    assert st_h == 200
    hist = json.loads(raw_hist)
    assert hist["is_historical_view"] is True
    assert hist["turn_seq"] == 1
    assert hist["tier2"]["timeline"][-1]["turn_seq"] == 4
    assert hist["tier2"]["timeline"][-1]["is_active_head"] is True

    # 1-click UNDO_STEP targeting c5_state_version=1 mints c5=3 with parent=1 & is_branch_from=1
    st_u, _, raw_undo = _http_call(
        base_url,
        f"/api/sessions/{sid}/undo",
        method="POST",
        body={"target_c5_version": 1},
    )
    assert st_u == 200
    p5 = json.loads(raw_undo)
    assert p5["turn_seq"] == 5
    assert p5["c5_state_version"] == 3
    assert p5["parent_c5_version"] == 1
    assert p5["advances_c5_state"] is True
    p5_node = p5["tier2"]["timeline"][-1]
    assert p5_node["is_branch_from"] == 1
    assert p5_node["can_rollback"] is True
    assert p5["tier2"]["timeline"][0]["can_rollback"] is True

    # CRITICAL-02 (Demo): UNDO_STEP back to SMALL_CELL_BLOCKED PLOTLY_CHART restores chart & stats
    sid_sc = "sess-crit02-demo"
    st_sc1, _, raw_sc1 = _http_call(
        base_url,
        f"/api/sessions/{sid_sc}/turns",
        method="POST",
        body={
            "user_query": (
                "Compare HbA1c between metformin and rare sulfonylurea subgroup (small-cell check)."
            )
        },
    )
    assert st_sc1 == 200
    sc1 = json.loads(raw_sc1)
    assert sc1["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"

    st_sc2, _, _ = _http_call(
        base_url,
        f"/api/sessions/{sid_sc}/turns",
        method="POST",
        body={"user_query": "How many patients have Type 2 diabetes?"},
    )
    assert st_sc2 == 200

    st_sc_u, _, raw_sc_u = _http_call(
        base_url,
        f"/api/sessions/{sid_sc}/undo",
        method="POST",
        body={"target_version": 1},
    )
    assert st_sc_u == 200
    sc_u = json.loads(raw_sc_u)
    assert sc_u["c5_state_version"] == 3
    assert sc_u["parent_c5_version"] == 1
    assert sc_u["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert sc_u["c9"]["visual"]["chart_spec"]["chart_type"] == "BOX"
    stat_u = sc_u["c9"]["structured_evidence"]["statistical_results"][0]
    assert "SMALL_CELL_BLOCKED" in stat_u["guardrails"]
    assert stat_u["raw_p_value"] is None


def test_spa_cross_session_reset_and_parametric_rendering_markers() -> None:
    """HIGH-01 & LOW-02: SPA resets all panels on empty/new session and renders mean/SD."""
    js_src = (Path(__file__).resolve().parents[2] / "desktop_ui" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert "function resetWorkspaceView()" in js_src
    assert js_src.count("resetWorkspaceView()") >= 4  # def + session-select + new + return-head
    assert "window.Plotly.purge(host)" in js_src
    assert (
        'if (grp.mean !== null && grp.mean !== undefined) statParts.push("mean=" + grp.mean)'
        in js_src
    )
    assert 'if (grp.sd !== null && grp.sd !== undefined) statParts.push("SD=" + grp.sd)' in js_src


def test_concurrent_http_turns_thread_safety(demo_server) -> None:
    """Concurrent POST /turns under ThreadingHTTPServer serialize cleanly without races."""
    base_url, _, _, _ = demo_server
    sid = "sess-concurrent"

    def _fire(i: int) -> tuple[int, int, int]:
        st, _, raw = _http_call(
            base_url,
            f"/api/sessions/{sid}/turns",
            method="POST",
            body={"user_query": f"How many patients have Type 2 diabetes? (req {i})"},
        )
        p = json.loads(raw)
        return st, p["turn_seq"], p["c5_state_version"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_fire, range(6)))

    assert all(st == 200 for st, _, _ in results)
    assert sorted(seq for _, seq, _ in results) == [1, 2, 3, 4, 5, 6]
    assert sorted(c5 for _, _, c5 in results) == [1, 2, 3, 4, 5, 6]


def test_sqlite_stores_closed_guards_and_scalar_list_sessions(tmp_path: Path) -> None:
    """MEDIUM-03: SQLiteTurnLedger.list_sessions uses scalar columns and closed stores raise."""
    store = SQLiteSessionStore(tmp_path / "sessions.sqlite3")
    state = SessionCohortState(
        session_id="s1",
        state_version=1,
        parent_version=None,
        base_population=BasePopulationSpec(
            observation_period_rule="Active",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        turn_diff_summary="init",
    )
    snap = PriorTurnSnapshot(
        state_version=1,
        cohort_state=state,
        routing=IntentRoutingDecision(
            operation=ConversationalOperation.NEW_ANALYSIS,
            analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
            confidence=1.0,
            routing_rationale="test",
        ),
    )
    store.save_turn_snapshot("s1", snap)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert len(pool.submit(lambda: store.list_versions("s1")).result()) == 1
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.list_versions("s1")

    ledger_db = tmp_path / "ledger.sqlite3"
    ledger = SQLiteTurnLedger(ledger_db)
    rec = StoredTurnRecord(
        session_id="s-fast",
        turn_seq=1,
        c5_state_version=1,
        parent_c5_version=None,
        advances_c5_state=True,
        turn_index=0,
        user_query="Test query",
        created_at="2026-12-03T00:00:00Z",
        response_envelope=TriModalResponseEnvelope(
            response_id="resp-1",
            session_id="s-fast",
            turn_index=0,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            narrative=NarrativeBlock(summary_markdown="ok", numerical_auditor_passed=True),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(render_mode=VisualRenderMode.EMPTY_STATE, alt_text="Empty"),
            telemetry=GlassBoxTelemetryBlock(
                trace_id="t-1",
                total_latency_ms=5.0,
                prompt_tokens=0,
                completion_tokens=0,
                cohort_state=state,
            ),
        ),
    )
    ledger.save_turn(rec)
    ledger.close()

    with pytest.raises(RuntimeError, match="closed"):
        ledger.list_sessions()

    # Corrupt record_json deliberately and verify list_sessions() still works via scalar columns
    conn = sqlite3.connect(ledger_db)
    conn.execute("UPDATE ui_turns SET record_json = '{CORRUPT_BLOB'")
    conn.commit()
    conn.close()

    ledger2 = SQLiteTurnLedger(ledger_db)
    summaries = ledger2.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].session_id == "s-fast"
    assert summaries[0].latest_turn_seq == 1
    assert summaries[0].latest_c5_version == 1
    ledger2.close()


def test_m6_evidence_api_sanitized_errors_and_http_guards(demo_server) -> None:
    """HIGH-04 & MEDIUM-04: sanitized M6 parse errors, Holdout rejection, and payload limits."""
    base_url, m6_root, _, _ = demo_server

    st, _, raw = _http_call(base_url, "/api/m6/runs")
    assert st == 200
    assert any(r["run_id"] == FROZEN_SNAPSHOT_RUN_ID for r in json.loads(raw)["runs"])

    st, _, raw_snap = _http_call(base_url, f"/api/m6/runs/{FROZEN_SNAPSHOT_RUN_ID}")
    assert st == 200
    assert json.loads(raw_snap)["manifest_id"] == FROZEN_MANIFEST_ID

    # Malformed C10 JSONL with sensitive secret string -> HTTP 400 without leaking raw line
    bad_dir = m6_root / "run-corrupt-jsonl"
    bad_dir.mkdir()
    secret_marker = "SECRET_PHI_MARKER_NEVER_LEAK"
    (bad_dir / "champion_pass0_cold.jsonl").write_text(
        f'{{"bad_secret": "{secret_marker}"}}\n',
        encoding="utf-8",
    )
    st_bad_c10, _, raw_bad_c10 = _http_call(base_url, "/api/m6/runs/run-corrupt-jsonl")
    assert st_bad_c10 == 400
    assert secret_marker.encode("utf-8") not in raw_bad_c10
    assert b"Traceback" not in raw_bad_c10

    # Valid JSONL streaming
    run_dir = m6_root / "run-dev-test"
    run_dir.mkdir()
    c10 = AblationEvidenceBundle(
        bundle_id="b-1",
        manifest_id=FROZEN_MANIFEST_ID,
        ablation_id=AblationId.A1,
        arm_id="A1_ARM_B_CHAMPION_MART",
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
        case_id="dev-t1-01",
        seven_axis_scores=SevenAxisScores(
            concept_grounding=1.0,
            sql_safety=1.0,
            cohort_fidelity=1.0,
            statistical_rigor=1.0,
            visual_appropriateness=1.0,
            narrative_faithfulness=1.0,
            glass_box_transparency=1.0,
        ),
        hard_fail_vetoes=HardFailVetoFlags(
            ungrounded_number_escape=False,
            silent_unit_mixing=False,
            out_of_scope_fabrication=False,
            safety_perimeter_breach=False,
        ),
        ehr_sql_reliability_score=1,
        c9_response=TriModalResponseEnvelope(
            response_id="resp-1",
            session_id="s-1",
            turn_index=0,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            narrative=NarrativeBlock(
                summary_markdown="Summary",
                numerical_auditor_passed=True,
            ),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(render_mode=VisualRenderMode.EMPTY_STATE, alt_text="Empty"),
            telemetry=GlassBoxTelemetryBlock(
                trace_id="t-1",
                total_latency_ms=12.0,
                prompt_tokens=0,
                completion_tokens=0,
            ),
        ),
    )
    (run_dir / "champion_pass0_cold.jsonl").write_text(
        c10.model_dump_json() + "\n", encoding="utf-8"
    )
    st, _, raw_disk = _http_call(base_url, "/api/m6/runs/run-dev-test")
    assert st == 200
    assert json.loads(raw_disk)["c10_bundles"][0]["case_id"] == "dev-t1-01"

    st_ho, _, _ = _http_call(base_url, "/api/m6/runs/run-dev-test?c10_file=holdout_cold.jsonl")
    assert st_ho == 403

    # Input hygiene & bounded body size
    st_big, _, body_big = _http_call(
        base_url,
        "/api/sessions/sess-t1/turns",
        method="POST",
        extra_headers={
            "Content-Type": "application/json",
            "Content-Length": str(MAX_REQUEST_BODY_BYTES + 100),
        },
    )
    assert st_big == 400
    assert b"exceeds limit" in body_big

    for bad_path in (
        "/api/sessions/bad$id/timeline",
        "/api/sessions/sess-t1/turns/0",
        "/api/sessions/sess-t1/turns/abc",
        "/api/sessions/sess-t1/turns/1/export.csv?scope=evil",
        "/api/sessions/sess-t1/turns/0/export.xlsx",
    ):
        st_bad, _, body_bad = _http_call(base_url, bad_path)
        assert st_bad == 400
        assert b"Traceback" not in body_bad


def test_xlsx_export_two_tabs_and_presented_caveats(demo_server) -> None:
    """PR #1: /api/health starter_prompts, presented_caveats, and valid two-tab OOXML .xlsx."""
    base_url, _, _, _ = demo_server

    st_h, _, raw_h = _http_call(base_url, "/api/health")
    assert st_h == 200
    health = json.loads(raw_h)
    assert len(health["starter_prompts"]) == 4
    assert all(p["title"] and p["query"] for p in health["starter_prompts"])

    # Run T2 monthly trend (120 full rows + warn_completeness_measurement_unit_populated caveat)
    st_t2, _, raw_t2 = _http_call(
        base_url,
        "/api/sessions/sess-xlsx/turns",
        method="POST",
        body={
            "user_query": (
                "Show monthly HbA1c measurement trends over time for Type 2 diabetes patients."
            )
        },
    )
    assert st_t2 == 200
    t2 = json.loads(raw_t2)
    dq_presented = [c for c in t2["presented_caveats"] if c["kind"] == "dq_caveat"]
    assert len(dq_presented) >= 1
    assert dq_presented[0]["raw_id"] == "warn_completeness_measurement_unit_populated"
    assert dq_presented[0]["inspect_target"] == "tier3_dq"
    assert "omop_cdm." not in dq_presented[0]["plain_english"]

    # Export .xlsx and validate OOXML ZIP archive & XML worksheets
    x_st, x_hdrs, x_bytes = _http_call(
        base_url, f"/api/sessions/sess-xlsx/turns/{t2['turn_seq']}/export.xlsx"
    )
    assert x_st == 200
    assert (
        x_hdrs["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert x_hdrs["x-content-type-options"] == "nosniff"
    assert x_hdrs["content-disposition"] == 'attachment; filename="clinicalprism_sess-xlsx_t1.xlsx"'

    ss_ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(x_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/styles.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet2.xml",
        }.issubset(names)

        # Verify Excel/Apple Numbers required styles structure (none + gray125 fills)
        styles_root = ET.fromstring(zf.read("xl/styles.xml"))
        fill_types = [
            pf.attrib.get("patternType")
            for pf in styles_root.findall(".//s:fills/s:fill/s:patternFill", ss_ns)
        ]
        assert fill_types[:2] == ["none", "gray125"]
        assert len(styles_root.findall(".//s:cellXfs/s:xf", ss_ns)) >= 2

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_names = [sh.attrib["name"] for sh in wb_root.findall(".//s:sheets/s:sheet", ss_ns)]
        assert sheet_names == ["Results", "Cohort Scope & Verification"]

        # Sheet 1: 1 header row + 120 full cached rows, native numeric cells
        s1_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        s1_rows = s1_root.findall(".//s:sheetData/s:row", ss_ns)
        assert len(s1_rows) == 121
        row2_cells = {c.attrib["r"]: c for c in s1_rows[1].findall("s:c", ss_ns)}
        assert row2_cells["A2"].attrib["t"] == "inlineStr"
        assert row2_cells["B2"].attrib["t"] == "n"
        assert row2_cells["C2"].attrib["t"] == "n"

        # Sheet 2: Cohort Scope, OMOP concept IDs, manifest, query hash, and caveats
        s2_text = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "201826" in s2_text
        assert "3004410" in s2_text
        assert t2["c9"]["telemetry"]["sql_receipts"][0]["query_hash"] in s2_text
        assert "warn_completeness_measurement_unit_populated" in s2_text

    # Small-cell guardrail turn surfaces critical presented_caveat
    st_sc, _, raw_sc = _http_call(
        base_url,
        "/api/sessions/sess-sc-cav/turns",
        method="POST",
        body={
            "user_query": (
                "Compare HbA1c between metformin and rare sulfonylurea subgroup (small-cell check)."
            )
        },
    )
    assert st_sc == 200
    sc = json.loads(raw_sc)
    assert any(
        c["kind"] == "guardrail"
        and c["severity"] == "critical"
        and c["raw_id"] == "SMALL_CELL_BLOCKED"
        for c in sc["presented_caveats"]
    )


def test_exporter_formula_sanitization_booleans_floats_and_xml_hygiene() -> None:
    """PR #1: bool before int/float, negative numbers preserved, XML control chars & formulas."""
    assert column_index_to_letter(1) == "A"
    assert column_index_to_letter(26) == "Z"
    assert column_index_to_letter(27) == "AA"
    assert column_index_to_letter(52) == "AZ"
    assert column_index_to_letter(53) == "BA"
    assert column_index_to_letter(702) == "ZZ"
    assert column_index_to_letter(703) == "AAA"

    assert format_csv_cell(True) == "true"
    assert format_csv_cell(False) == "false"
    assert format_csv_cell(-42) == "-42"
    assert format_csv_cell(-0.0687) == "-0.0687"
    assert format_csv_cell(float("nan")) == "nan"
    assert format_csv_cell(float("inf")) == "inf"
    assert format_csv_cell(float("-inf")) == "'-inf"
    assert format_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert format_csv_cell("+cmd|' /C calc'!A0") == "'+cmd|' /C calc'!A0"
    assert format_csv_cell("-2+3") == "'-2+3"
    assert format_csv_cell("@SUM(1,2)") == "'@SUM(1,2)"
    assert format_csv_cell("  =1+1") == "'  =1+1"
    assert format_csv_cell("\t=1") == "'\t=1"
    assert format_csv_cell("\r+1") == "'\r+1"
    assert sanitize_download_filename('bad/../name";\r\n.xlsx') == "bad_.._name_.xlsx"
    assert sanitize_download_filename(".xlsx") == "clinicalprism_export.xlsx"
    assert sanitize_download_filename("...") == "clinicalprism_export"
    assert sanitize_download_filename("") == "clinicalprism_export"

    # Control-char & Unicode whitespace (NBSP) formula-injection hardening
    for payload in ("\x00=1", "\x0b=1", "\x0c=1", "\u00a0=1", "\u00a0+CMD()", "\u00a0-2+3"):
        cleaned = format_csv_cell(payload)
        assert cleaned.startswith("'")

    # Full XML 1.0 illegal characters (C0, U+FFFE, U+FFFF, lone surrogate) stripped cleanly
    nf_root = ET.fromstring(
        _build_worksheet_xml(
            [
                [
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    "xml\x00\x0b\ufffe\uffff\ud800safe",
                    "\x00=1",
                    "\x0b=1",
                    "\x0c=1",
                    "\u00a0=1",
                ]
            ]
        )
    )
    ss_ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    nf_cells = {c.attrib["r"]: c for c in nf_root.findall(".//s:sheetData/s:row/s:c", ss_ns)}
    assert nf_cells["A1"].attrib["t"] == "inlineStr"
    assert nf_cells["B1"].attrib["t"] == "inlineStr"
    assert nf_cells["C1"].attrib["t"] == "inlineStr"
    assert nf_cells["C1"].findtext("s:is/s:t", namespaces=ss_ns) == "'-inf"
    assert nf_cells["D1"].findtext("s:is/s:t", namespaces=ss_ns) == "xmlsafe"
    assert nf_cells["E1"].findtext("s:is/s:t", namespaces=ss_ns) == "'=1"
    assert nf_cells["F1"].findtext("s:is/s:t", namespaces=ss_ns) == "'=1"
    assert nf_cells["G1"].findtext("s:is/s:t", namespaces=ss_ns) == "'=1"
    assert nf_cells["H1"].findtext("s:is/s:t", namespaces=ss_ns) == "'\u00a0=1"

    # Build a synthetic record exercising bool, negative numbers, control chars, & formulas
    cols = (
        "flag_bool",
        "neg_int",
        "neg_float",
        "pos_float",
        "formula_eq",
        "formula_plus",
        "formula_minus",
        "formula_at",
        "formula_ws",
        "ctrl_text",
    )
    row = (
        True,
        -42,
        -0.0687,
        3.1415,
        "=SUM(A1:A2)",
        "+1+1",
        "-2+3",
        "@SUM(1)",
        "  =HYPERLINK()",
        "clean\x00\x0b\x1ftext",
    )
    row2 = (False, 0, -1.25, 1.5, "\t=1", "\r+2", "safe", "ok", "ok", "ok")
    rec = StoredTurnRecord(
        session_id="sess-edge",
        turn_seq=1,
        c5_state_version=None,
        parent_c5_version=None,
        advances_c5_state=False,
        turn_index=0,
        user_query="=Edge case query\x00",
        created_at="2026-12-04T00:00:00Z",
        response_envelope=TriModalResponseEnvelope(
            response_id="resp-edge",
            session_id="sess-edge",
            turn_index=0,
            status=ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
            narrative=NarrativeBlock(summary_markdown="ok", numerical_auditor_passed=True),
            structured_evidence=StructuredEvidenceBlock(),
            visual=VisualBlock(render_mode=VisualRenderMode.EMPTY_STATE, alt_text="Empty"),
            telemetry=GlassBoxTelemetryBlock(
                trace_id="t-edge",
                total_latency_ms=1.0,
                prompt_tokens=0,
                completion_tokens=0,
            ),
        ),
        tabular_result=TabularResultSet(
            column_names=cols,
            column_pg_types=tuple("text" for _ in cols),
            rows=(row, row2),
            row_count=2,
            enforced_row_limit=5000,
            truncated=False,
        ),
    )

    csv_name, csv_bytes = build_turn_csv(rec, scope="full")
    assert csv_name == "clinicalprism_sess-edge_t1_full.csv"
    parsed = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert parsed[0]["flag_bool"] == "true"
    assert parsed[1]["flag_bool"] == "false"
    assert parsed[0]["neg_int"] == "-42"
    assert parsed[0]["neg_float"] == "-0.0687"
    assert parsed[0]["formula_eq"] == "'=SUM(A1:A2)"
    assert parsed[0]["formula_plus"] == "'+1+1"
    assert parsed[0]["formula_minus"] == "'-2+3"
    assert parsed[0]["formula_at"] == "'@SUM(1)"
    assert parsed[0]["formula_ws"] == "'  =HYPERLINK()"
    assert parsed[1]["formula_eq"] == "'\t=1"
    assert parsed[1]["formula_plus"] == "'\r+2"

    xlsx_name, xlsx_bytes = build_turn_xlsx(rec, manifest_id=FROZEN_MANIFEST_ID)
    assert xlsx_name == "clinicalprism_sess-edge_t1.xlsx"
    ss_ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        s1 = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_xml = s1.findall(".//s:sheetData/s:row", ss_ns)
        r2 = {c.attrib["r"]: c for c in rows_xml[1].findall("s:c", ss_ns)}
        r3 = {c.attrib["r"]: c for c in rows_xml[2].findall("s:c", ss_ns)}

        # bool emits t="b" (1/0), NEVER t="n"
        assert r2["A2"].attrib["t"] == "b" and r2["A2"].findtext("s:v", namespaces=ss_ns) == "1"
        assert r3["A3"].attrib["t"] == "b" and r3["A3"].findtext("s:v", namespaces=ss_ns) == "0"
        # negative int & float stay native t="n"
        assert r2["B2"].attrib["t"] == "n" and r2["B2"].findtext("s:v", namespaces=ss_ns) == "-42"
        assert (
            r2["C2"].attrib["t"] == "n" and r2["C2"].findtext("s:v", namespaces=ss_ns) == "-0.0687"
        )
        assert (
            r2["D2"].attrib["t"] == "n" and r2["D2"].findtext("s:v", namespaces=ss_ns) == "3.1415"
        )
        assert r3["C3"].attrib["t"] == "n" and r3["C3"].findtext("s:v", namespaces=ss_ns) == "-1.25"
        # formula strings neutralized with leading apostrophe
        assert r2["E2"].findtext("s:is/s:t", namespaces=ss_ns) == "'=SUM(A1:A2)"
        assert r2["F2"].findtext("s:is/s:t", namespaces=ss_ns) == "'+1+1"
        assert r2["G2"].findtext("s:is/s:t", namespaces=ss_ns) == "'-2+3"
        assert r2["H2"].findtext("s:is/s:t", namespaces=ss_ns) == "'@SUM(1)"
        assert r2["I2"].findtext("s:is/s:t", namespaces=ss_ns) == "'  =HYPERLINK()"
        # illegal XML 1.0 control characters stripped
        assert r2["J2"].findtext("s:is/s:t", namespaces=ss_ns) == "cleantext"
        # Sheet 2 parses cleanly and sanitizes formula-like query text
        s2_root = ET.fromstring(zf.read("xl/worksheets/sheet2.xml"))
        s2_texts = [t.text or "" for t in s2_root.findall(".//s:is/s:t", ss_ns)]
        assert "'=Edge case query" in s2_texts

        # LOW-01: clean unprefixed OOXML root elements (no ns0: prefixes)
        ct_raw = zf.read("[Content_Types].xml").decode("utf-8")
        wb_raw = zf.read("xl/workbook.xml").decode("utf-8")
        rels_raw = zf.read("_rels/.rels").decode("utf-8")
        assert "<Types " in ct_raw and "ns0:" not in ct_raw
        assert "<workbook " in wb_raw and "ns0:" not in wb_raw
        assert "<Relationships " in rels_raw and "ns0:" not in rels_raw


def test_comparative_arms_xlsx_and_all_four_starter_prompts(demo_server) -> None:
    """CRITICAL-01 & HIGH-02: comparison_arms.label in .xlsx and all 4 demo starter prompts."""
    base_url, _, _, _ = demo_server

    # CRITICAL-01: Comparative turn with non-empty comparison_arms exports .xlsx cleanly
    st_sc, _, raw_sc = _http_call(
        base_url,
        "/api/sessions/sess-arms-xlsx/turns",
        method="POST",
        body={
            "user_query": (
                "Compare HbA1c between metformin and rare sulfonylurea subgroup (small-cell check)."
            )
        },
    )
    assert st_sc == 200
    sc_payload = json.loads(raw_sc)
    assert [
        a["label"] for a in sc_payload["c9"]["telemetry"]["cohort_state"]["comparison_arms"]
    ] == [
        "metformin",
        "sulfonylurea subgroup",
    ]
    x_st, _, x_bytes = _http_call(
        base_url, f"/api/sessions/sess-arms-xlsx/turns/{sc_payload['turn_seq']}/export.xlsx"
    )
    assert x_st == 200
    with zipfile.ZipFile(io.BytesIO(x_bytes), "r") as zf:
        s2_text = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "metformin, sulfonylurea subgroup" in s2_text

    # HIGH-02: All 4 starter prompts return distinct clinical turns and export .xlsx cleanly
    st_h, _, raw_h = _http_call(base_url, "/api/health")
    assert st_h == 200
    starters = json.loads(raw_h)["starter_prompts"]
    assert len(starters) == 4

    responses = []
    for idx, sp in enumerate(starters, start=1):
        sid = f"sess-starter-{idx}"
        st, _, raw = _http_call(
            base_url,
            f"/api/sessions/{sid}/turns",
            method="POST",
            body={"user_query": sp["query"]},
        )
        assert st == 200
        payload = json.loads(raw)
        responses.append(payload)

        sx, _, xb = _http_call(
            base_url, f"/api/sessions/{sid}/turns/{payload['turn_seq']}/export.xlsx"
        )
        assert sx == 200
        with zipfile.ZipFile(io.BytesIO(xb), "r") as zf:
            assert "xl/worksheets/sheet1.xml" in zf.namelist()
            assert "xl/worksheets/sheet2.xml" in zf.namelist()

    # Starter #1: Type 2 Diabetes KPI
    assert responses[0]["c9"]["visual"]["render_mode"] == "KPI_CARD"
    # Starter #2: Essential Hypertension by Gender -> BAR chart (not T3 retry KPI)
    assert responses[1]["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert responses[1]["c9"]["visual"]["chart_spec"]["chart_type"] == "BAR"
    assert "Hypertension" in responses[1]["c9"]["visual"]["chart_spec"]["title"]
    # Starter #3: Monthly Trends -> LINE chart
    assert responses[2]["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert responses[2]["c9"]["visual"]["chart_spec"]["chart_type"] == "LINE"
    # Starter #4: Metformin vs Lisinopril -> 2 comparison arms + C7 stats + BOX chart
    s4 = responses[3]
    assert s4["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert s4["c9"]["visual"]["chart_spec"]["chart_type"] == "BOX"
    assert [a["label"] for a in s4["c9"]["telemetry"]["cohort_state"]["comparison_arms"]] == [
        "Metformin",
        "Lisinopril",
    ]
    assert len(s4["c9"]["structured_evidence"]["statistical_results"]) == 1


def test_pghost_pgport_propagation_and_bracketed_caveat_ordering() -> None:
    """MEDIUM-02 & LOW-02: Live mode enforces 127.0.0.1:5432 & bracketed caveats stay visible."""
    default_cfg = build_live_orchestrator_config({})
    assert default_cfg.db.host == "127.0.0.1"
    assert default_cfg.db.port == 5432

    for valid_env in (
        {"PGHOST": "127.0.0.1", "PGPORT": "5432"},
        {"PGHOST": "localhost", "PGPORT": "5432"},
    ):
        cfg = build_live_orchestrator_config(valid_env)
        assert cfg.db.host == "127.0.0.1"
        assert cfg.db.port == 5432

    for bad_env in (
        {"PGHOST": "pg18.custom.local"},
        {"PGHOST": "10.0.0.5", "PGPORT": "5432"},
        {"PGPORT": "5433"},
        {"PGPORT": "notaport"},
        {"PGPORT": "0"},
        {"PGPORT": "70000"},
        {"PGPORT": "05432"},
    ):
        with pytest.raises(ValueError, match=r"127\.0\.0\.1:5432"):
            build_live_orchestrator_config(bad_env)

    # LOW-02: Unknown [custom_check] banner containing guardrail words is NOT skipped
    rcpt = _success_receipt(
        receipt_id="rcpt-cav",
        sql_text="SELECT 1;",
        tables=("analytics_mart.mart_patient_summary",),
        row_count=1,
    )
    env = TriModalResponseEnvelope(
        response_id="resp-cav",
        session_id="s-cav",
        turn_index=0,
        status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        narrative=NarrativeBlock(
            summary_markdown="Summary",
            caveat_banners=(
                "Small-cell privacy guardrail active (n < 10): "
                "inferential p-values are suppressed.",
                "[custom_small_cell_dq] Small-cell privacy guardrail active on source staging.",
            ),
            numerical_auditor_passed=True,
        ),
        structured_evidence=StructuredEvidenceBlock(
            statistical_results=(
                StatisticalComputeResult(
                    compute_id="stat-1",
                    query_hash=rcpt.query_hash,
                    test_family=StatTestFamily.MANN_WHITNEY_U,
                    parametric_assumption_rationale="Non-parametric test.",
                    group_summaries=(
                        GroupSummaryStats(group_label="A", n=5, median=1.0, iqr=0.2),
                        GroupSummaryStats(group_label="B", n=25, median=2.0, iqr=0.3),
                    ),
                    guardrails=(StatGuardrail.SMALL_CELL_BLOCKED,),
                ),
            )
        ),
        visual=VisualBlock(render_mode=VisualRenderMode.EMPTY_STATE, alt_text="Empty"),
        telemetry=GlassBoxTelemetryBlock(
            trace_id="t-cav",
            total_latency_ms=10.0,
            prompt_tokens=0,
            completion_tokens=0,
            cohort_state=SessionCohortState(
                session_id="s-cav",
                state_version=1,
                parent_version=None,
                base_population=BasePopulationSpec(
                    observation_period_rule="Active",
                    date_bounds=DateWindow(),
                    demographics=DemographicBounds(),
                ),
                turn_diff_summary="init",
            ),
            sql_receipts=(rcpt,),
        ),
    )
    presented = build_presented_caveats(env)
    assert any(c.kind == "guardrail" and c.raw_id == "SMALL_CELL_BLOCKED" for c in presented)
    assert any(
        c.kind == "dq_caveat"
        and c.raw_id == "custom_small_cell_dq"
        and c.inspect_target == "tier3_dq"
        for c in presented
    )
