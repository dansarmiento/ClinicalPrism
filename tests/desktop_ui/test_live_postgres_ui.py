"""Live PostgreSQL 18 integration tests for DesktopUIService(mode='live') & HTTP server."""

from __future__ import annotations

import csv
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from typing import Any

import pytest

from desktop_ui.server import DesktopUIServerConfig, create_http_server
from desktop_ui.service import DesktopUIServiceConfig


def _http_call(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=60) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


@pytest.fixture(scope="module")
def live_ui_server(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("live_desktop_ui")
    m6_root = tmp_dir / "m6_cache"
    m6_root.mkdir()
    plotly_dir = tmp_dir / "plotly_cache"
    plotly_dir.mkdir()
    svc_cfg = DesktopUIServiceConfig(
        mode="live",
        session_db_path=tmp_dir / "sessions.sqlite3",
        ledger_db_path=tmp_dir / "ui_ledger.sqlite3",
        m6_artifacts_dir=m6_root,
        plotly_local_path=plotly_dir / "plotly.min.js",
        local_files_only=True,
        default_execution_mode="deterministic",
    )
    srv_cfg = DesktopUIServerConfig(
        host="127.0.0.1",
        port=0,
        plotly_local_path=plotly_dir / "plotly.min.js",
    )
    server = create_http_server(service_config=svc_cfg, server_config=srv_cfg)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", m6_root
    finally:
        server.shutdown()
        server.server_close()
        server.service.close()
        thread.join(timeout=5)


@pytest.mark.postgres
def test_live_pg18_desktop_ui_all_six_tiers_undo_and_csv(live_ui_server) -> None:
    base_url, m6_root = live_ui_server

    # Health & C2 DQ Audit Summary
    st, _, raw = _http_call(base_url, "/api/health")
    assert st == 200
    assert json.loads(raw)["mode"] == "live"

    st_dq, _, raw_dq = _http_call(base_url, "/api/dq")
    assert st_dq == 200
    dq_payload = json.loads(raw_dq)
    assert dq_payload["available"] is True
    assert dq_payload["dq_audit_summary"]["manifest_id"] == "env-manifest-m2-fe1d49f51391"

    # T1 KPI_CARD & PLOTLY_CHART (BAR) + Verbatim Preview CSV
    st, _, raw = _http_call(
        base_url,
        "/api/sessions/live-t1/turns",
        method="POST",
        body={"user_query": "How many patients have asthma?"},
    )
    assert st == 200
    t1_kpi = json.loads(raw)
    assert t1_kpi["c9"]["status"] in ("SUCCESS", "SUCCESS_WITH_CAVEATS")
    assert t1_kpi["c9"]["visual"]["render_mode"] == "KPI_CARD"
    assert t1_kpi["c9"]["narrative"]["numerical_auditor_passed"] is True
    assert len(t1_kpi["tier3"]["explain_operators"]) >= 1

    st, _, raw = _http_call(
        base_url,
        "/api/sessions/live-t1b/turns",
        method="POST",
        body={"user_query": "Show essential hypertension patients broken down by gender"},
    )
    assert st == 200
    t1_bar = json.loads(raw)
    assert t1_bar["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert isinstance(t1_bar["c9"]["visual"]["rendered_spec"], dict)

    csv_st, _, csv_bytes = _http_call(
        base_url, f"/api/sessions/live-t1b/turns/{t1_bar['turn_seq']}/export.csv?scope=preview"
    )
    assert csv_st == 200
    parsed_csv = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(parsed_csv) == len(t1_bar["c9"]["structured_evidence"]["preview_rows"])

    # T2 Longitudinal Trend
    st, _, raw = _http_call(
        base_url,
        "/api/sessions/live-t2/turns",
        method="POST",
        body={"user_query": "Show the monthly trend of type 2 diabetes mellitus since 2020"},
    )
    assert st == 200
    t2 = json.loads(raw)
    assert t2["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert len(t2["tier3"]["explain_operators"]) >= 1

    # CRITICAL-02 (PG18 MEASUREMENT_SUMMARY): blood pressure + T2DM -> refine -> UNDO_STEP to v1
    sid_meas = "live-t3-meas-undo"
    st, _, raw = _http_call(
        base_url,
        f"/api/sessions/{sid_meas}/turns",
        method="POST",
        body={
            "user_query": (
                "What is the average blood pressure for patients with type 2 diabetes mellitus?"
            )
        },
    )
    assert st == 200
    t3 = json.loads(raw)
    assert t3["c9"]["status"] == "SUCCESS_WITH_CAVEATS"
    assert t3["tier2"]["query_plan"]["plan_mode"] == "MEASUREMENT_SUMMARY"
    assert len(t3["c9"]["narrative"]["caveat_banners"]) >= 1

    st_r, _, _ = _http_call(
        base_url,
        f"/api/sessions/{sid_meas}/turns",
        method="POST",
        body={"user_query": "Restrict to patients age >= 50"},
    )
    assert st_r == 200

    st_mu, _, raw_mu = _http_call(
        base_url,
        f"/api/sessions/{sid_meas}/undo",
        method="POST",
        body={"target_c5_version": 1},
    )
    assert st_mu == 200
    t3_undo = json.loads(raw_mu)
    assert t3_undo["c5_state_version"] == 3
    assert t3_undo["parent_c5_version"] == 1
    assert t3_undo["tier2"]["query_plan"]["plan_mode"] == "MEASUREMENT_SUMMARY"
    assert any(
        "mart_measurements" in r["sql_text"] for r in t3_undo["c9"]["telemetry"]["sql_receipts"]
    )

    # CRITICAL-01 + LOW-02: T1 -> EXPLAIN_PRIOR -> ZERO_COHORT -> REFINE -> UNDO_STEP
    sid_t4 = "live-t4-chain"
    st, _, raw_p1 = _http_call(
        base_url,
        f"/api/sessions/{sid_t4}/turns",
        method="POST",
        body={"user_query": "How many patients have atrial fibrillation?"},
    )
    assert st == 200
    p1 = json.loads(raw_p1)
    assert p1["turn_seq"] == 1 and p1["c5_state_version"] == 1
    assert [c["label"] for c in p1["follow_up_chips"]] == [
        "Show volume over time",
        "Break down by age band",
        "Break down by clinic",
        "Patient list for chart review",
    ]

    st_exp, _, raw_exp = _http_call(
        base_url,
        f"/api/sessions/{sid_t4}/turns",
        method="POST",
        body={"user_query": "Explain the prior query and concept mapping."},
    )
    assert st_exp == 200
    exp_p = json.loads(raw_exp)
    assert exp_p["turn_seq"] == 2
    assert exp_p["tier2"]["routing"]["operation"] == "EXPLAIN_PRIOR"
    assert exp_p["c9"]["status"] == "SUCCESS_WITH_CAVEATS"
    assert exp_p["c5_state_version"] == 1
    assert exp_p["advances_c5_state"] is False
    assert len(exp_p["tier3"]["explain_operators"]) >= 1

    st_z, _, raw_z = _http_call(
        base_url,
        f"/api/sessions/{sid_t4}/turns",
        method="POST",
        body={"user_query": "How many patients were diagnosed with Ebola virus disease?"},
    )
    assert st_z == 200
    z_p = json.loads(raw_z)
    assert z_p["turn_seq"] == 3 and z_p["advances_c5_state"] is False
    assert z_p["c9"]["status"] == "ZERO_COHORT"

    st, _, raw_p4 = _http_call(
        base_url,
        f"/api/sessions/{sid_t4}/turns",
        method="POST",
        body={"user_query": "Restrict to patients age >= 65"},
    )
    assert st == 200
    p4 = json.loads(raw_p4)
    assert p4["turn_seq"] == 4
    assert p4["c5_state_version"] == 2
    assert p4["parent_c5_version"] == 1

    # Read-only historical inspect of turn_seq=1 leaves active head untouched
    st_h, _, raw_h = _http_call(base_url, f"/api/sessions/{sid_t4}/turns/1")
    assert st_h == 200
    hist = json.loads(raw_h)
    assert hist["is_historical_view"] is True
    assert hist["tier2"]["timeline"][-1]["turn_seq"] == 4

    # 1-click UNDO_STEP rollback to c5_state_version=1 mints c5=3 with parent_c5_version=1
    st_u, _, raw_u = _http_call(
        base_url,
        f"/api/sessions/{sid_t4}/undo",
        method="POST",
        body={"target_c5_version": 1},
    )
    assert st_u == 200
    v3_u = json.loads(raw_u)
    assert v3_u["turn_seq"] == 5
    assert v3_u["c5_state_version"] == 3
    assert v3_u["parent_c5_version"] == 1
    assert v3_u["tier2"]["timeline"][-1]["is_branch_from"] == 1
    assert v3_u["tier2"]["timeline"][-1]["can_rollback"] is True

    # CRITICAL-02 (PG18 CATEGORICAL_CONTINGENCY_EXTRACT): metformin + AKI across UNDO_STEP
    sid_aki = "live-t5-aki-undo"
    st_aki1, _, raw_aki1 = _http_call(
        base_url,
        f"/api/sessions/{sid_aki}/turns",
        method="POST",
        body={
            "user_query": "Test categorical association between metformin and acute kidney injury"
        },
    )
    assert st_aki1 == 200
    aki1 = json.loads(raw_aki1)
    assert aki1["tier2"]["query_plan"]["plan_mode"] == "CATEGORICAL_CONTINGENCY_EXTRACT"
    aki_cids = [
        item["concept_id"]
        for cs in aki1["c9"]["telemetry"]["concept_sets"]
        for item in cs["concepts"]
        if item["domain_id"] == "Condition"
    ]
    assert len(aki_cids) >= 1
    aki_cid = aki_cids[0]
    assert aki_cid == 4220631
    aki1_sql = aki1["c9"]["telemetry"]["sql_receipts"][-1]["sql_text"]
    assert "cat_outcome_cs" in aki1_sql
    assert str(aki_cid) in aki1_sql
    assert "is_deceased" not in aki1_sql

    st_aki2, _, _ = _http_call(
        base_url,
        f"/api/sessions/{sid_aki}/turns",
        method="POST",
        body={"user_query": "How many patients have asthma?"},
    )
    assert st_aki2 == 200

    st_aki_u, _, raw_aki_u = _http_call(
        base_url,
        f"/api/sessions/{sid_aki}/undo",
        method="POST",
        body={"target_c5_version": 1},
    )
    assert st_aki_u == 200
    aki_u = json.loads(raw_aki_u)
    assert aki_u["c5_state_version"] == 3
    assert aki_u["parent_c5_version"] == 1
    assert aki_u["tier2"]["query_plan"]["plan_mode"] == "CATEGORICAL_CONTINGENCY_EXTRACT"
    aki_u_sql = aki_u["c9"]["telemetry"]["sql_receipts"][-1]["sql_text"]
    assert "cat_outcome_cs" in aki_u_sql
    assert str(aki_cid) in aki_u_sql
    assert "is_deceased" not in aki_u_sql
    assert len(aki_u["c9"]["structured_evidence"]["statistical_results"]) >= 1

    # T5 Small-Cell Guardrail + Full Inferential C7
    st, _, raw_t5_sc = _http_call(
        base_url,
        "/api/sessions/live-t5-sc/turns",
        method="POST",
        body={"user_query": "Compare HbA1c between patients taking exemestane vs metformin"},
    )
    assert st == 200
    t5_sc = json.loads(raw_t5_sc)
    stat_sc = t5_sc["c9"]["structured_evidence"]["statistical_results"][0]
    assert "SMALL_CELL_BLOCKED" in stat_sc["guardrails"]
    assert stat_sc["raw_p_value"] is None
    assert stat_sc["fdr_adjusted_p_value"] is None

    st, _, raw_t5 = _http_call(
        base_url,
        "/api/sessions/live-t5/turns",
        method="POST",
        body={"user_query": "Compare HbA1c between patients taking metformin vs lisinopril"},
    )
    assert st == 200
    t5 = json.loads(raw_t5)
    assert t5["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert len(t5["c9"]["structured_evidence"]["statistical_results"]) >= 1
    if t5["tier3"]["has_full_csv"]:
        full_st, _, full_bytes = _http_call(
            base_url, f"/api/sessions/live-t5/turns/{t5['turn_seq']}/export.csv?scope=full"
        )
        assert full_st == 200
        assert len(full_bytes) > 0

    # T6 ABSTAIN_OUT_OF_SCOPE & ZERO_COHORT
    st, _, raw_abs = _http_call(
        base_url,
        "/api/sessions/live-t6/turns",
        method="POST",
        body={"user_query": "How many patients had a CDT dental procedure D0120?"},
    )
    assert st == 200
    abs_p = json.loads(raw_abs)
    assert abs_p["c9"]["status"] == "ABSTAIN_OUT_OF_SCOPE"
    assert abs_p["c9"]["visual"]["render_mode"] == "EMPTY_STATE"
    assert abs_p["c9"]["telemetry"]["sql_receipts"] == []

    # M6 runs endpoint & zero Holdout leak
    st_m6, _, raw_m6 = _http_call(base_url, "/api/m6/runs")
    assert st_m6 == 200
    assert len(json.loads(raw_m6)["runs"]) >= 1

    run_dir = m6_root / "dummy-run"
    run_dir.mkdir(exist_ok=True)
    st_ho, _, _ = _http_call(base_url, "/api/m6/runs/dummy-run?c10_file=holdout_cold.jsonl")
    assert st_ho == 403


@pytest.mark.postgres
def test_live_pg18_pr2_followups_line_list_and_export_lifecycle(live_ui_server) -> None:
    """PR #2 live PG18 UI workflows: clinic breakdown, line list, fresh export, & KPI guidance."""
    base_url, _ = live_ui_server

    # 1. T1 KPI -> Clinic Breakdown -> COHORT_LINE_LIST -> EXPORT_REQUEST
    sid = "live-pr2-workflow"
    st, _, raw = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "How many Type 2 diabetes patients are there?"},
    )
    assert st == 200
    t1 = json.loads(raw)
    assert t1["c9"]["visual"]["render_mode"] == "KPI_CARD"
    assert t1["requested_export_format"] is None

    st, _, raw = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "Break down the current cohort by clinic"},
    )
    assert st == 200
    t2 = json.loads(raw)
    assert t2["advances_c5_state"] is True
    assert t2["c9"]["visual"]["render_mode"] == "PLOTLY_CHART"
    assert "care_site_name" in t2["c9"]["structured_evidence"]["preview_rows"][0]

    st, _, raw = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "Give me a spreadsheet for chart review"},
    )
    assert st == 200
    t3 = json.loads(raw)
    assert t3["advances_c5_state"] is True
    assert t3["c9"]["visual"]["render_mode"] == "TABLE_ONLY"
    assert any(c["raw_id"] == "LINE_LIST_GOVERNANCE" for c in t3["presented_caveats"])

    st_x3, _, x3_bytes = _http_call(
        base_url, f"/api/sessions/{sid}/turns/{t3['turn_seq']}/export.xlsx"
    )
    assert st_x3 == 200
    with zipfile.ZipFile(io.BytesIO(x3_bytes), "r") as zf:
        s1_text = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        s2_text = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "person_id" in s1_text
        assert "LINE_LIST_GOVERNANCE" in s2_text

    st, _, raw = _http_call(
        base_url,
        f"/api/sessions/{sid}/turns",
        method="POST",
        body={"user_query": "Export this table to Excel"},
    )
    assert st == 200
    t4 = json.loads(raw)
    assert t4["advances_c5_state"] is False
    assert t4["requested_export_format"] == "xlsx"
    assert t4["tier3"]["has_full_csv"] is True
    st_x4, _, _ = _http_call(base_url, f"/api/sessions/{sid}/turns/{t4['turn_seq']}/export.xlsx")
    assert st_x4 == 200
    st_get4, _, raw_get4 = _http_call(base_url, f"/api/sessions/{sid}/turns/{t4['turn_seq']}")
    assert st_get4 == 200
    assert json.loads(raw_get4)["requested_export_format"] is None

    # 2. KPI CHART_REQUEST preserves KPI_CARD + 4 chartable pivots
    sid_chart = "live-pr2-chart-kpi"
    st_c1, _, _ = _http_call(
        base_url,
        f"/api/sessions/{sid_chart}/turns",
        method="POST",
        body={"user_query": "How many patients have asthma?"},
    )
    assert st_c1 == 200
    st_c2, _, raw_c2 = _http_call(
        base_url,
        f"/api/sessions/{sid_chart}/turns",
        method="POST",
        body={"user_query": "Make a chart of this"},
    )
    assert st_c2 == 200
    c2 = json.loads(raw_c2)
    assert c2["advances_c5_state"] is False
    assert c2["c9"]["visual"]["render_mode"] == "KPI_CARD"
    assert [c["label"] for c in c2["follow_up_chips"]] == [
        "Show volume over time",
        "Break down by age band",
        "Break down by sex",
        "Break down by clinic",
    ]

    # 3. Empty-session export request -> AMBIGUOUS_CLARIFICATION + EMPTY_STATE + no download
    st_e, _, raw_e = _http_call(
        base_url,
        "/api/sessions/live-pr2-empty/turns",
        method="POST",
        body={"user_query": "Export this table to Excel"},
    )
    assert st_e == 200
    pe = json.loads(raw_e)
    assert pe["c9"]["status"] == "AMBIGUOUS_CLARIFICATION"
    assert pe["c9"]["visual"]["render_mode"] == "EMPTY_STATE"
    assert pe["requested_export_format"] is None
