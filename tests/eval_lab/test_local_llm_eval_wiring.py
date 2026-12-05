"""Hermetic offline unit tests for Phase 3C eval_lab 3-protocol Local Gemma 4 wiring."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from engine.contracts import (
    ConceptSetContract,
    ConfidenceBand,
    EvalSplit,
    GroundedConceptItem,
    OMOPDomain,
    ResponseStatus,
    RRFProvenanceRecord,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalTier,
    ConversationalOperation,
    LocalLLMConfig,
    OrchestratorLLMClient,
    SQLGenerationMode,
    TabularResultSet,
)
from engine.presentation import NarrativeSynthesisMode, PresentationLLMClient
from engine.terminology import (
    CandidateRow,
    ConceptResolver,
    PhraseCache,
    StubEmbedder,
    TerminologyLLMClient,
    load_environment_manifest,
)
from eval_lab import (
    BenchmarkCase,
    BenchmarkSuite,
    BenchmarkTier,
    EvaluationRunner,
    LLMProviderConfig,
    ManifestStateIsolationController,
    PlotlyCodegenLLMClient,
    RunLLMTelemetrySummary,
    StdlibHTTPLLMClient,
    build_local_gemma4_llm_client,
    build_local_gemma4_plotly_client,
    build_orchestrator_for_arm,
    get_champion_arm_spec,
)
from eval_lab.cli import _build_llm_clients, _build_parser
from eval_lab.isolation import compute_canonical_result_digest


def _openai_msg(
    content: str,
    *,
    reasoning_content: str | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 30,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    return {
        "id": "chatcmpl-eval-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@contextmanager
def _mock_openai_server(
    handler_fn: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests_seen: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                payload = {"object": "list", "data": [{"id": "gemma4-eval-test"}]}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8")
            req_json = json.loads(raw)
            requests_seen.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": req_json,
                }
            )
            status_code, resp_json = handler_fn(req_json)
            body = json.dumps(resp_json).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1", requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


class _StubTermRepo:
    def __init__(self, rows: list[CandidateRow]) -> None:
        self._rows = list(rows)

    def fetch_cohort_size(self) -> int:
        return 11_804

    def fetch_embeddings_fingerprint(self) -> str:
        return "unit-fp-1"

    def query_tier1_lexical(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        trigram_threshold: float = 0.25,
        word_similarity_threshold: float = 0.55,
    ) -> list[CandidateRow]:
        del phrase, domain, top_k, trigram_threshold, word_similarity_threshold
        return list(self._rows)

    def query_tier1_semantic(
        self,
        query_vector: Sequence[float],
        *,
        domain: OMOPDomain | None = None,
        top_k: int = 30,
        overfetch: int = 45,
        ef_search: int = 64,
    ) -> list[CandidateRow]:
        del query_vector, domain, top_k, overfetch, ef_search
        return list(self._rows)

    def query_tier2_athena(
        self,
        phrase: str,
        *,
        domain: OMOPDomain | None = None,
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
        domain: OMOPDomain,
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
    ) -> tuple[Any, ...]:
        del measurement_concept_ids
        return ()

    def fetch_active_concepts_by_exact_names(
        self,
        concept_names: Sequence[str],
        *,
        domain: OMOPDomain | None = None,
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


class _MockExecutionBackend:
    def __init__(self, tabular: TabularResultSet) -> None:
        self._tabular = tabular

    def verify_session_perimeter(self) -> dict[str, str]:
        return {"role": "clinicalprism_ro", "read_only": "on"}

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        del sql_text
        return {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 420.0,
                "Plan Rows": max(1, self._tabular.row_count),
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del sql_text, row_limit
        return self._tabular


def test_local_gemma4_adapters_satisfy_all_protocols_and_proxy_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_local_gemma4_llm_client & plotly wrapper satisfy all 4 protocols cleanly."""
    with pytest.raises(ValueError, match="StdlibHTTPLLMClient"):
        StdlibHTTPLLMClient(LLMProviderConfig(provider="local_gemma4"))

    def _handler(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code = (
            "```python\n"
            "import plotly.express as px\n"
            "fig = px.bar(PAYLOAD['rows'], x='arm', y='count')\n"
            "print(fig.to_json())\n"
            "```"
        )
        return 200, _openai_msg(
            f"<|channel>thought\nplan<channel|>{code}",
            reasoning_content="fast mode ignored",
            prompt_tokens=40,
            completion_tokens=20,
        )

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    secret_val = "test-only-dummy-token-value"

    with _mock_openai_server(_handler) as (base_url, reqs):
        cfg = LocalLLMConfig(base_url=base_url, api_key=secret_val)
        client = build_local_gemma4_llm_client(cfg)
        plotly_client = build_local_gemma4_plotly_client(client)

        assert isinstance(client, OrchestratorLLMClient)
        assert isinstance(client, PresentationLLMClient)
        assert isinstance(client, TerminologyLLMClient)
        assert isinstance(plotly_client, PlotlyCodegenLLMClient)
        assert secret_val not in repr(cfg)

        resp = plotly_client.generate_plotly_python(
            user_query="Count patients",
            columns=("arm", "count"),
            row_count=1,
            sample_rows=({"arm": "A", "count": 10},),
            stat_summary="[]",
        )
        assert "import plotly.express as px" in resp.python_code
        assert "<|channel>thought" not in resp.python_code
        assert resp.prompt_tokens == 40
        assert resp.completion_tokens == 20
        assert reqs[-1]["auth"] == f"Bearer {secret_val}"
        assert reqs[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_build_orchestrator_for_arm_wires_3_protocols_and_llm_audit_fallback(
    tmp_path: Path,
) -> None:
    """build_orchestrator_for_arm forwards 3 protocols, LLM_PRIMARY, & LLM_WITH_AUDIT_FALLBACK."""
    with _mock_openai_server(lambda _b: (200, _openai_msg("{}"))) as (base_url, _reqs):
        client = build_local_gemma4_llm_client(LocalLLMConfig(base_url=base_url))
        orch = build_orchestrator_for_arm(
            get_champion_arm_spec(),
            phrase_cache_path=tmp_path / "cache.sqlite3",
            llm_client=client,
            presentation_llm_client=client,
            terminology_llm_client=client,
            sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
            local_files_only=True,
        )
        try:
            assert orch._config.ablation.sql_generation_mode == SQLGenerationMode.LLM_PRIMARY
            assert orch._llm_client is client
            assert orch._presentation_llm_client is client
            assert orch._terminology_llm_client is client
            assert orch._presentation_config.narrative_mode == (
                NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
            )
            inner_resolver = orch._resolver._resolver
            assert inner_resolver._disambiguator._llm_client is client
            assert inner_resolver._disambiguator._fallback_on_llm_error is True
        finally:
            orch.close()


def test_evaluation_runner_and_cli_local_gemma4_vs_none_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI/runner wire local_gemma4 with telemetry while provider='none' is deterministic."""
    valid_sql = (
        "WITH cs_cond AS ("
        "SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826"
        ") "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs_cond AS cs ON cs.concept_id = mc.condition_concept_id"
    )
    sql_attempts = {"n": 0}
    term_calls = {"n": 0}

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Single cohort prevalence query.",
                        "inclusion_phrases": ["type 2 diabetes mellitus"],
                        "exclusion_phrases": [],
                        "arm_phrases": [],
                        "complement_arm_indices": [],
                        "outcome_phrase": None,
                        "min_age": None,
                        "max_age": None,
                        "allowed_gender_concept_ids": [],
                        "start_date": None,
                        "end_date": None,
                        "breakdown_dimensions": [],
                        "requested_granularity": None,
                        "requested_export_format": None,
                        "topic_pivot": False,
                        "out_of_scope": False,
                    }
                ),
                prompt_tokens=90,
                completion_tokens=40,
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            term_calls["n"] += 1
            # Pass 0 COLD hits invented ID -> exercises Stage 2 guardrail fallback + non-poisoning;
            # should NOT cache, so Pass 1 executes Stage 2 again and selects grounded 201826.
            if term_calls["n"] == 1:
                return 200, _openai_msg(
                    json.dumps(
                        {
                            "confidence_band": "HIGH",
                            "selected_concept_ids": [999999999],
                            "rationale": "Simulated invalid ID.",
                        }
                    ),
                    prompt_tokens=110,
                    completion_tokens=20,
                )
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "Grounded SNOMED Type 2 diabetes mellitus.",
                    }
                ),
                prompt_tokens=110,
                completion_tokens=25,
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            if usr_p["task"] == "generate_initial_sql":
                sql_attempts["n"] += 1
                # First SQL call fails AST (SELECT *) to force Stage 5 thinking repair escalation
                if sql_attempts["n"] == 1:
                    return 200, _openai_msg(
                        json.dumps({"sql": "SELECT * FROM analytics_mart.mart_conditions"}),
                        prompt_tokens=200,
                        completion_tokens=20,
                    )
                return 200, _openai_msg(
                    json.dumps({"sql": valid_sql, "rationale": "Valid PASS 1 SQL."}),
                    prompt_tokens=200,
                    completion_tokens=45,
                )
            assert body["chat_template_kwargs"]["enable_thinking"] is True
            return 200, _openai_msg(
                json.dumps({"sql": valid_sql, "rationale": "Repaired SQL with thinking."}),
                reasoning_content="Checked sargable predicates and avoided SELECT *.",
                prompt_tokens=220,
                completion_tokens=70,
            )
        if "Stage 6 Grounded Clinical Narrator" in sys_p:
            return 200, _openai_msg(
                "**Direct Answer:** Identified 819 patients with type 2 diabetes mellitus.\n\n"
                "**Key Findings & Caveats:** Single synthetic population snapshot.\n\n"
                "**Suggested Follow-Ups:**\n- Break down by care site.\n- View line list.",
                prompt_tokens=80,
                completion_tokens=35,
            )
        return 200, _openai_msg("{}")

    t2dm_row = CandidateRow(
        201826,
        "Type 2 diabetes mellitus",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "SNOMED",
        819,
        819,
        True,
        1.0,
        "type 2 diabetes mellitus",
    )
    tabular = TabularResultSet(
        column_names=("patient_count",),
        column_pg_types=("int8",),
        rows=((819,),),
        row_count=1,
        enforced_row_limit=1000,
    )
    digest = compute_canonical_result_digest(("patient_count",), ((819,),))
    suite = BenchmarkSuite(
        suite_id="dev_local_llm_unit",
        manifest_id="env-manifest-m2-fe1d49f51391",
        split=EvalSplit.DEV,
        cases=(
            BenchmarkCase(
                case_id="DEV-UNIT-01",
                manifest_id="env-manifest-m2-fe1d49f51391",
                tier=BenchmarkTier.T1,
                split=EvalSplit.DEV,
                user_query="How many patients have type 2 diabetes mellitus?",
                expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
                expected_operation=ConversationalOperation.NEW_ANALYSIS,
                expected_analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
                gold_concept_ids=(201826,),
                reference_row_count=1,
                reference_primary_metric=819.0,
                reference_result_digest=digest,
                valid_render_modes=(VisualRenderMode.KPI_CARD,),
            ),
        ),
    )

    with _mock_openai_server(_handler) as (base_url, _reqs):
        # 1. Verify CLI wiring cleanly without touching host Keychain
        keychain_flags: list[bool] = []

        def _fake_keychain_builder(
            config: LocalLLMConfig | None = None,
            *,
            resolve_keychain: bool = False,
            base_url: str | None = None,
            model_id: str | None = None,
            api_key: str | None = None,
        ) -> Any:
            del config, api_key
            keychain_flags.append(resolve_keychain)
            return build_local_gemma4_llm_client(
                LocalLLMConfig(
                    base_url=base_url or "http://127.0.0.1:18080/v1",
                    model_id=model_id or "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
                )
            )

        monkeypatch.setattr("eval_lab.cli.build_local_gemma4_llm_client", _fake_keychain_builder)
        parser = _build_parser()

        none_args = parser.parse_args(["run-dev", "--llm-provider", "none"])
        assert _build_llm_clients(none_args) == (None, None, None, None)
        assert keychain_flags == []

        gemma_args = parser.parse_args(
            [
                "run-dev",
                "--llm-provider",
                "local_gemma4",
                "--llm-base-url",
                base_url,
            ]
        )
        o_cli, p_cli, t_cli, pl_cli = _build_llm_clients(gemma_args)
        assert keychain_flags == [True]
        assert o_cli is p_cli and p_cli is t_cli
        assert isinstance(pl_cli, PlotlyCodegenLLMClient)

        # 2. Run 2-pass EvaluationRunner (COLD -> WARM) across all 3 local Gemma 4 protocols
        manifest = load_environment_manifest()
        iso = ManifestStateIsolationController(manifest=manifest)
        ws = iso.create_run_workspace(base_dir=tmp_path / "runs", run_id="gemma4-unit")
        resolver = ConceptResolver(
            manifest=manifest,
            repository=_StubTermRepo([t2dm_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(ws.phrase_cache_path),
            llm_client=o_cli,
            fallback_on_llm_error=True,
        )
        runner = EvaluationRunner(
            isolation=iso,
            backend=_MockExecutionBackend(tabular),
            concept_resolver=resolver,
            llm_client=o_cli,
            presentation_llm_client=p_cli,
            terminology_llm_client=t_cli,
            plotly_llm_client=pl_cli,
            sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
        )
        try:
            _, pass_runs = runner.run_champion_passes(suite, workspace=ws, repeats=2)
        finally:
            resolver.close()

        cold_run, warm_run = pass_runs
        assert isinstance(cold_run.llm_telemetry, RunLLMTelemetrySummary)
        assert isinstance(warm_run.llm_telemetry, RunLLMTelemetrySummary)
        assert cold_run.llm_telemetry.thinking_escalated_turns == 1
        assert cold_run.llm_telemetry.total_thinking_calls == 1
        assert cold_run.llm_telemetry.stage2_guardrail_fallback_count == 1
        assert cold_run.llm_telemetry.total_guardrail_fallback_count >= 1
        assert warm_run.llm_telemetry.stage2_guardrail_fallback_count == 0
        assert warm_run.metrics[0].execution_accuracy == 1

        cold_metrics_json = json.loads(
            ws.artifact_path("champion_pass0_cold_metrics.json").read_text(encoding="utf-8")
        )
        assert cold_metrics_json["llm_telemetry"]["thinking_escalated_turns"] == 1
        telem_file = json.loads(
            ws.artifact_path("champion_llm_telemetry.json").read_text(encoding="utf-8")
        )
        assert len(telem_file["passes"]) == 2
        assert telem_file["passes"][0]["cache_mode"] == "COLD"
        assert telem_file["passes"][1]["cache_mode"] == "WARM"

    # 3. Verify --llm-provider none style deterministic runner leaves zero LLM calls/tokens
    ws_det = iso.create_run_workspace(base_dir=tmp_path / "runs_det", run_id="det-unit")
    fallback_contract = ConceptSetContract(
        concept_set_id="cs-t2dm",
        entity_span="type 2 diabetes mellitus",
        confidence_band=ConfidenceBand.HIGH,
        matched_distinct_person_count=819,
        resolved_descendant_count=1,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        concepts=(
            GroundedConceptItem(
                concept_id=201826,
                concept_name="Type 2 diabetes mellitus",
                domain_id=OMOPDomain.CONDITION,
                vocabulary_id="SNOMED",
                standard_concept="S",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=201826,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032,
                matched_synonym="type 2 diabetes mellitus",
            ),
        ),
    )

    class _DetResolver:
        def resolve_phrase(self, phrase: str, **kwargs: Any) -> Any:
            del phrase, kwargs

            class _Res:
                contract = fallback_contract
                cache_hit = False

            return _Res()

    det_runner = EvaluationRunner(
        isolation=iso,
        backend=_MockExecutionBackend(tabular),
        concept_resolver=_DetResolver(),
    )
    _, det_passes = det_runner.run_champion_passes(suite, workspace=ws_det, repeats=1)
    assert det_passes[0].llm_telemetry is None
    assert det_passes[0].metrics[0].total_tokens == 0
    assert not ws_det.artifact_path("champion_llm_telemetry.json").exists()


def test_low02_plotly_codegen_retries_503_unwraps_urlerror_timeout_and_logs_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plotly codegen shares _chat_completion retry, URLError(TimeoutError), & telemetry."""
    from urllib.error import URLError

    from engine.orchestrator import LocalLLMTimeoutError, LocalOpenAICompatLLMClient
    from eval_lab.llm_adapter import LocalGemma4PlotlyCodegenClient

    attempts = {"n": 0}

    def _busy_then_ok(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        attempts["n"] += 1
        if attempts["n"] < 3:
            return 503, {"error": "server temporarily busy"}
        return 200, _openai_msg(
            "<|channel>thought\ndraw fig\n<channel|>"
            "```python\nfig = {'data': [], 'layout': {}}\n```",
            prompt_tokens=64,
            completion_tokens=18,
        )

    with _mock_openai_server(_busy_then_ok) as (base_url, reqs):
        base_client = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=base_url),
            transient_retry_backoffs_s=(0.01, 0.01),
        )
        plotly_client = LocalGemma4PlotlyCodegenClient(base_client)
        resp = plotly_client.generate_plotly_python(
            user_query="Show T2DM count",
            columns=("patient_count",),
            row_count=1,
            sample_rows=({"patient_count": 819},),
            stat_summary="count=819",
        )
        assert "fig = {'data': [], 'layout': {}}" in resp.python_code
        assert resp.prompt_tokens == 64
        assert resp.completion_tokens == 18
        assert len(reqs) == 3
        calls = base_client.drain_turn_calls()
        assert len(calls) == 1
        assert calls[0].stage_name == "a4_plotly_codegen"
        assert calls[0].method == "generate_plotly_python"
        assert calls[0].prompt_tokens == 64
        assert calls[0].completion_tokens == 18

    def _raise_url_timeout(self_opener: Any, req: Any, timeout: float = 30.0) -> Any:
        del self_opener, req, timeout
        raise URLError(TimeoutError("timed out"))

    monkeypatch.setattr("urllib.request.OpenerDirector.open", _raise_url_timeout)
    plotly_timeout = LocalGemma4PlotlyCodegenClient(
        LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url="http://127.0.0.1:18080/v1"),
            transient_retry_backoffs_s=(),
        )
    )
    with pytest.raises(LocalLLMTimeoutError):
        plotly_timeout.generate_plotly_python(
            user_query="Show T2DM count",
            columns=("patient_count",),
            row_count=1,
            sample_rows=({"patient_count": 819},),
            stat_summary="count=819",
        )


def test_medium03_eval_runner_retains_tokens_on_llm_response_error_fallbacks(
    tmp_path: Path,
) -> None:
    """_aggregate_run_llm_telemetry retains Stage 1/2/4/5 tokens across HTTP 200 malformed JSON."""
    from engine.orchestrator import LocalOpenAICompatLLMClient
    from eval_lab.runner import _aggregate_run_llm_telemetry

    manifest = load_environment_manifest(Path("manifests/environment_manifest.json"))
    iso = ManifestStateIsolationController(manifest=manifest)
    ws = iso.create_run_workspace(base_dir=tmp_path / "runs_m3", run_id="m3-eval")
    digest = compute_canonical_result_digest(("patient_count",), ((819,),))
    suite = BenchmarkSuite(
        suite_id="m3_eval",
        manifest_id=manifest.manifest_id,
        split=EvalSplit.DEV,
        cases=(
            BenchmarkCase(
                case_id="DEV-M3-01",
                manifest_id=manifest.manifest_id,
                tier=BenchmarkTier.T1,
                split=EvalSplit.DEV,
                user_query="How many patients have type 2 diabetes mellitus?",
                expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
                expected_operation=ConversationalOperation.NEW_ANALYSIS,
                expected_analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
                gold_concept_ids=(201826,),
                reference_row_count=1,
                reference_primary_metric=819.0,
                reference_result_digest=digest,
                valid_render_modes=(VisualRenderMode.KPI_CARD,),
            ),
        ),
    )

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            # HTTP 200 malformed JSON -> triggers LocalLLMResponseError + deterministic fallback
            return 200, _openai_msg("not json", prompt_tokens=150, completion_tokens=40)
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "Exact.",
                    }
                ),
                prompt_tokens=90,
                completion_tokens=20,
            )
        return 200, _openai_msg(
            json.dumps(
                {
                    "sql": (
                        "SELECT COUNT(DISTINCT person_id) AS patient_count "
                        "FROM analytics_mart.mart_conditions"
                    ),
                    "rationale": "Valid.",
                }
            ),
            prompt_tokens=200,
            completion_tokens=35,
        )

    class _MockRepo:
        def fetch_cohort_size(self) -> int:
            return 11_804

        def fetch_embeddings_fingerprint(self) -> str:
            return "unit-fp"

        def query_tier1_lexical(self, phrase: str, **kwargs: Any) -> list[CandidateRow]:
            del phrase, kwargs
            return [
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
                    "type 2 diabetes mellitus",
                )
            ]

        def query_tier1_semantic(self, query_vector: Any, **kwargs: Any) -> list[CandidateRow]:
            del query_vector, kwargs
            return self.query_tier1_lexical("t2dm")

        def query_tier2_athena(self, phrase: str, **kwargs: Any) -> list[CandidateRow]:
            del phrase, kwargs
            return []

        def fetch_standard_descendant_ids(
            self,
            ancestor_ids: Sequence[int],
            **kwargs: Any,
        ) -> tuple[int, ...]:
            del kwargs
            return tuple(ancestor_ids)

        def fetch_atc_rxnorm_ingredients(
            self,
            atc_concept_ids: Sequence[int],
            **kwargs: Any,
        ) -> list[CandidateRow]:
            del atc_concept_ids, kwargs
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
            domain: OMOPDomain,
            included_concept_ids: Sequence[int],
            **kwargs: Any,
        ) -> int:
            del domain, included_concept_ids, kwargs
            return 819

        def fetch_measurement_unit_stats(
            self,
            measurement_concept_ids: Sequence[int],
        ) -> tuple[Any, ...]:
            del measurement_concept_ids
            return ()

        def fetch_active_concepts_by_exact_names(
            self,
            exact_names: Sequence[str],
            *,
            domains: Sequence[OMOPDomain] = (),
        ) -> list[CandidateRow]:
            del exact_names, domains
            return []

        def fetch_concept_person_counts(
            self,
            concept_ids: Sequence[int],
        ) -> dict[int, tuple[int, int]]:
            del concept_ids
            return {201826: (819, 819)}

    class _MockExec:
        def verify_session_perimeter(self) -> dict[str, str]:
            return {
                "current_user": "clinicalprism_ro",
                "default_transaction_read_only": "on",
                "statement_timeout": "15s",
                "lock_timeout": "5s",
                "work_mem": "32MB",
            }

        def explain_json(self, sql_text: str) -> dict[str, Any]:
            del sql_text
            return {"Plan": {"Node Type": "Limit", "Total Cost": 100.0, "Plan Rows": 1}}

        def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
            del sql_text, row_limit
            return TabularResultSet(
                column_names=("patient_count",),
                rows=((819,),),
                row_count=1,
                enforced_row_limit=5000,
            )

    with _mock_openai_server(_handler) as (base_url, _):
        cli = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            repository=_MockRepo(),
            embedder=StubEmbedder(),
            manifest=manifest,
            cache=PhraseCache(None),
            llm_client=cli,
        )
        try:
            runner = EvaluationRunner(
                isolation=iso,
                backend=_MockExec(),
                concept_resolver=resolver,
                llm_client=cli,
                terminology_llm_client=cli,
                sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
            )
            _, pass_runs = runner.run_champion_passes(suite, workspace=ws, repeats=1)
        finally:
            resolver.close()

    telem = pass_runs[0].llm_telemetry
    assert telem is not None
    assert telem.total_prompt_tokens == 150 + 90 + 200
    assert telem.total_completion_tokens == 40 + 20 + 35
    assert telem.total_guardrail_fallback_count >= 1
    assert callable(_aggregate_run_llm_telemetry)
