"""Hermetic offline & adversarial mock-HTTP test suite for Phase 3A Local LLM integration."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from engine.contracts import (
    BasePopulationSpec,
    CacheMode,
    ConceptSetContract,
    ConfidenceBand,
    DatabaseSchema,
    DateWindow,
    DemographicBounds,
    EnvironmentManifest,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    SessionCohortState,
    SQLFailureBucket,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    ConversationalOperation,
    LocalLLMConfig,
    LocalLLMResponseError,
    LocalLLMTimeoutError,
    LocalLLMUnavailableError,
    LocalOpenAICompatLLMClient,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorLLMClient,
    OrchestratorTurnRequest,
    PlanMode,
    SQLGenerationMode,
    TabularResultSet,
    extract_json_object,
    extract_sql_response,
    is_loopback_url,
    strip_thinking_channels,
    validate_sql_ast,
)
from engine.orchestrator.exemplars import DEV_CLINICAL_SQL_EXEMPLARS
from engine.orchestrator.graph import _POPULATION_WIDE_CUE_RE, _dispatch_stage5b_analytics
from engine.orchestrator.local_llm import (
    DEFAULT_TIMEOUT_THINKING_S,
    STAGE45_SQL_SYSTEM_PROMPT_MART,
    STAGE45_SQL_SYSTEM_PROMPT_OMOP_CDM,
)
from engine.presentation import (
    FALLBACK_AUDIT_CAVEAT,
    NarrativeSynthesisMode,
    PresentationConfig,
    PresentationLLMClient,
    PresentationRequest,
    profile_tabular_result,
    route_visual,
    synthesize_grounded_narrative,
)
from engine.terminology import (
    CandidateRow,
    ClinicalDisambiguator,
    ConceptResolver,
    FusedCandidate,
    HybridTerminologyRetriever,
    MeasurementUnitStat,
    PhraseCache,
    StubEmbedder,
    TerminologyGuardrailError,
    TerminologyLLMClient,
)
from engine.terminology.extractor import analyze_entity_span
from engine.terminology.retriever import RetrievalBundle


def _make_manifest() -> EnvironmentManifest:
    return EnvironmentManifest(
        manifest_id="env-manifest-local-llm-unit",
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


def _c4(
    cid: str,
    span: str,
    *,
    domain: OMOPDomain = OMOPDomain.CONDITION,
    concept_ids: tuple[int, ...] = (201826,),
    matched_persons: int = 819,
    dominant_unit: int | None = None,
) -> ConceptSetContract:
    concepts = tuple(
        GroundedConceptItem(
            concept_id=c,
            vocabulary_id="SNOMED" if domain == OMOPDomain.CONDITION else "RxNorm",
            domain_id=domain,
            standard_concept="S",
            concept_name=f"{span} #{c}",
            include_descendants=True,
            include_mapped=False,
            is_excluded=False,
        )
        for c in concept_ids
    )
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=ConfidenceBand.HIGH,
        concepts=concepts,
        resolved_descendant_count=25,
        matched_distinct_person_count=matched_persons,
        dominant_unit_concept_id=dominant_unit,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=concept_ids[0],
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032,
                matched_synonym=span,
            ),
        ),
    )


class _StubBackend:
    def __init__(self, results: list[TabularResultSet] | None = None) -> None:
        self._results = list(results or [])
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
                "Total Cost": 1200.0,
                "Plan Rows": 10,
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "mart_conditions",
                        "Plan Rows": 10,
                        "Total Cost": 1200.0,
                    }
                ],
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del row_limit
        self.executed_sqls.append(sql_text)
        if len(self._results) > 1:
            return self._results.pop(0)
        if self._results:
            return self._results[0]
        return TabularResultSet(
            column_names=("patient_count", "cohort_pct"),
            rows=((819, 6.94),),
            row_count=1,
            enforced_row_limit=5_000,
        )


class _StubTermRepo:
    def __init__(self, rows: list[CandidateRow]) -> None:
        self._rows = rows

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
    ) -> tuple[MeasurementUnitStat, ...]:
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


@contextmanager
def _mock_openai_server(
    handler_fn: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    *,
    models_status: int = 200,
    models_payload: dict[str, Any] | None = None,
    delay_s: float = 0.0,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    recorded: list[dict[str, Any]] = []
    lock = threading.Lock()
    m_payload = models_payload or {
        "object": "list",
        "data": [{"id": "mlx-community/gemma-4-26B-A4B-it-qat-4bit", "object": "model"}],
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send(models_status, m_payload)
                return
            self._send(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                recorded.append(body)
            if delay_s > 0.0:
                time.sleep(delay_s)
            code, resp = handler_fn(body)
            self._send(code, resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1", recorded
    finally:
        server.shutdown()
        server.server_close()


def _openai_msg(
    content: str,
    *,
    reasoning_content: str | None = None,
    prompt_tokens: int = 50,
    completion_tokens: int = 15,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _closed_local_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


# ---------------------------------------------------------------------------
# 1. Config, Protocols, Proxy Bypass, Health Probe & Channel Stripping
# ---------------------------------------------------------------------------


def test_protocols_config_proxy_bypass_and_health_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LocalLLMConfig.from_env(
        {
            "CLINICALPRISM_LLM_BASE_URL": "http://127.0.0.1:18080/v1/",
            "CLINICALPRISM_LLM_MODEL_ID": "custom/medgemma-2-26b",
            "CLINICALPRISM_LLM_TIMEOUT_FAST_S": "22",
            "CLINICALPRISM_LLM_TIMEOUT_THINKING_S": "77",
            "CLINICALPRISM_LLM_HEALTH_TIMEOUT_S": "1.5",
            "CLINICALPRISM_LLM_HEALTH_TTL_S": "10",
        }
    )
    assert cfg.base_url == "http://127.0.0.1:18080/v1"
    assert cfg.model_id == "custom/medgemma-2-26b"
    assert cfg.timeout_fast_s == 22.0
    assert cfg.timeout_thinking_s == 77.0
    assert cfg.health_timeout_s == 1.5
    assert cfg.health_ttl_s == 10.0
    assert is_loopback_url(cfg.base_url) is True
    assert is_loopback_url("https://api.example.com/v1") is False

    # Ambient proxy must be bypassed for loopback endpoints
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

    with _mock_openai_server(lambda _b: (200, _openai_msg("ok"))) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url, health_ttl_s=60.0))
        assert isinstance(client, TerminologyLLMClient)
        assert isinstance(client, OrchestratorLLMClient)
        assert isinstance(client, PresentationLLMClient)

        h1 = client.check_health()
        assert h1.status == "ready"
        assert h1.advertised_model_id == "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
        h2 = client.check_health()
        assert h2.checked_at == h1.checked_at  # TTL cache hit

    # Unreachable closed port -> clean offline status
    offline_client = LocalOpenAICompatLLMClient(
        LocalLLMConfig(base_url=_closed_local_url(), health_timeout_s=0.5)
    )
    h_off = offline_client.check_health()
    assert h_off.status == "offline"
    assert h_off.error


def test_thinking_channel_stripping_and_extractors() -> None:
    cleaned1, emitted1 = strip_thinking_channels(
        '<|channel>thought\nchecking OMOP tables...\n<channel|>{"ok": true}'
    )
    assert emitted1 is True
    assert extract_json_object(cleaned1) == {"ok": True}

    cleaned2, emitted2 = strip_thinking_channels(
        "<think>step 1</think>\n```sql\nSELECT 1 AS patient_count;\n```"
    )
    assert emitted2 is True
    sql_text, _ = extract_sql_response(cleaned2)
    assert sql_text == "SELECT 1 AS patient_count"

    cleaned3, emitted3 = strip_thinking_channels("SELECT 2", reasoning_content="hidden chain")
    assert emitted3 is True
    assert cleaned3 == "SELECT 2"

    # Unclosed thought block with empty visible tail raises LocalLLMResponseError (ValueError)
    with pytest.raises(LocalLLMResponseError) as exc_info:
        strip_thinking_channels("<|channel>thought\ntruncated before answer")
    assert isinstance(exc_info.value, ValueError)


def test_new_pr2_exemplars_pass_layer1_ast_gate() -> None:
    ablation = OrchestratorAblationConfig()
    pr2_ids = {"dev_cohort_line_list", "dev_clinic_care_site_breakdown"}
    found = [ex for ex in DEV_CLINICAL_SQL_EXEMPLARS if ex.exemplar_id in pr2_ids]
    assert {ex.exemplar_id for ex in found} == pr2_ids
    for ex in found:
        ast_res = validate_sql_ast(ex.sql_text, ablation=ablation)
        assert ast_res.passed is True, f"{ex.exemplar_id}: {ast_res.violations}"


# ---------------------------------------------------------------------------
# 2. Full 4-Touchpoint Wire Protocol, Prefix Caching & Thinking Escalation
# ---------------------------------------------------------------------------


def test_end_to_end_agentic_thinking_escalation_prefix_cache_and_tokens() -> None:
    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )
    clinic_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT me.care_site_name, COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id "
        "JOIN analytics_mart.mart_encounters AS me "
        "ON me.visit_occurrence_id = mc.visit_occurrence_id "
        "GROUP BY me.care_site_name LIMIT 5000"
    )

    def _dispatch(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            q = usr_p["user_query"].casefold()
            if "clinic" in q:
                return 200, _openai_msg(
                    json.dumps(
                        {
                            "operation": "ADD_BREAKDOWN",
                            "analytical_tier": "TIER_1_DESCRIPTIVE",
                            "routing_rationale": "Clinic breakdown on active cohort.",
                            "inclusion_phrases": [],
                            "breakdown_dimensions": ["care_site"],
                        }
                    ),
                    prompt_tokens=110,
                    completion_tokens=25,
                )
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "New cohort count.",
                        "inclusion_phrases": ["type 2 diabetes mellitus"],
                    }
                ),
                prompt_tokens=120,
                completion_tokens=28,
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "Exact active SNOMED concept.",
                    }
                ),
                prompt_tokens=90,
                completion_tokens=18,
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            if usr_p["task"] == "generate_initial_sql":
                if "care_site" in json.dumps(usr_p["query_plan"]):
                    return 200, _openai_msg(
                        json.dumps({"sql": clinic_sql, "rationale": "Clinic SQL."}),
                        prompt_tokens=300,
                        completion_tokens=60,
                    )
                # Force Attempt 1 Layer 1 AST failure (SELECT *) to trigger thinking repair
                return 200, _openai_msg(
                    "<|channel>thought\nfast attempt\n<channel|>"
                    "SELECT * FROM analytics_mart.mart_conditions",
                    prompt_tokens=280,
                    completion_tokens=30,
                )
            # Attempt 2 repair with enable_thinking=True
            assert usr_p["task"] == "repair_failed_sql"
            assert "SELECT *" in usr_p["failed_sql"]
            assert usr_p["refiner_feedback"]
            return 200, _openai_msg(
                json.dumps({"sql": valid_sql, "rationale": "Removed SELECT *."}),
                reasoning_content="Verified AST rules and added concept_ancestor CTE.",
                prompt_tokens=340,
                completion_tokens=55,
            )
        if "Stage 6 Grounded Clinical Narrator" in sys_p:
            ctx = usr_p.get("structured_context", "")
            if "Prepared Excel" in ctx:
                return 200, _openai_msg(
                    "**Direct Answer:** Prepared Excel (.xlsx) export for 1 verified row(s) "
                    "across 2 columns.\n\n"
                    "**Key Findings & Caveats:** Export ready.\n\n"
                    "**Suggested Follow-Ups:**\n- Break down by clinic",
                    prompt_tokens=150,
                    completion_tokens=35,
                )
            if "care_site" in ctx.casefold() or "100" in ctx:
                return 200, _openai_msg(
                    "**Direct Answer:** Evaluated 100 patients across clinics.\n\n"
                    "**Key Findings & Caveats:** Clinic A had 100 patients.\n\n"
                    "**Suggested Follow-Ups:**\n- Export table to Excel",
                    prompt_tokens=150,
                    completion_tokens=35,
                )
            if "Prior cohort state" in ctx:
                return 200, _openai_msg(
                    "**Direct Answer:** Prior cohort state reviewed without SQL re-execution.\n\n"
                    "**Key Findings & Caveats:** Provenance matches the prior verified receipt.\n\n"
                    "**Suggested Follow-Ups:**\n- Export table to Excel",
                    prompt_tokens=130,
                    completion_tokens=30,
                )
            return 200, _openai_msg(
                "**Direct Answer:** Found 819 patients (6.94% of the cohort).\n\n"
                "**Key Findings & Caveats:** Single-row verified count.\n\n"
                "**Suggested Follow-Ups:**\n- Break down by clinic",
                prompt_tokens=140,
                completion_tokens=32,
            )
        raise AssertionError(f"Unexpected system prompt: {sys_p[:80]}")

    t2_row = CandidateRow(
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
    )
    repo = _StubTermRepo([t2_row])
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=repo,
        embedder=StubEmbedder(),
        cache=PhraseCache(None),
    )

    with _mock_openai_server(_dispatch) as (base_url, reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        # Wire real ConceptResolver with client as terminology_llm_client
        resolver_with_llm = ConceptResolver(
            manifest=_make_manifest(),
            repository=repo,
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=client,
            fallback_on_llm_error=True,
        )
        backend = _StubBackend(
            results=[
                TabularResultSet(
                    column_names=("patient_count", "cohort_pct"),
                    rows=((819, 6.94),),
                    row_count=1,
                    enforced_row_limit=5_000,
                ),
                TabularResultSet(
                    column_names=("care_site_name", "patient_count"),
                    rows=(("Clinic A", 100),),
                    row_count=1,
                    enforced_row_limit=5_000,
                ),
            ]
        )
        cfg = OrchestratorConfig(
            ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
        )
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver_with_llm,
            backend=backend,
            llm_client=client,
            presentation_llm_client=client,
            terminology_llm_client=client,
        ) as orch:
            # Turn 1: triggers Stage 1, Stage 2, Stage 4 (fast), Stage 5 repair (thinking), Stage 6
            r1 = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-e2e",
                    user_query="How many patients have type 2 diabetes mellitus?",
                    turn_index=0,
                    cache_mode=CacheMode.COLD,
                )
            )
            assert r1.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            assert r1.llm_telemetry is not None
            assert r1.llm_telemetry.execution_mode == "agentic"
            assert r1.llm_telemetry.thinking_escalated is True
            assert r1.llm_telemetry.thinking_call_count == 1
            assert r1.llm_telemetry.fast_call_count == 4
            assert len(r1.llm_telemetry.calls) == 5
            assert r1.prompt_tokens == 120 + 90 + 280 + 340 + 140
            assert r1.completion_tokens == 28 + 18 + 30 + 55 + 32

            # Verify wire flags: ONLY Stage 5 refine_sql had enable_thinking=True
            thinking_flags = [r["chat_template_kwargs"]["enable_thinking"] for r in reqs]
            assert thinking_flags == [False, False, False, True, False]

            # Verify byte-identical static system prefix between Stage 4 and Stage 5
            sql_sys_turn1_gen = reqs[2]["messages"][0]["content"]
            sql_sys_turn1_ref = reqs[3]["messages"][0]["content"]
            assert sql_sys_turn1_gen == sql_sys_turn1_ref

            # Turn 2: PR #2 clinic breakdown follow-up (reuses C4; passes breakdown_dimensions)
            r2 = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-e2e",
                    user_query="Break down this cohort by clinic",
                    turn_index=1,
                )
            )
            assert r2.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            assert r2.llm_telemetry is not None
            assert r2.llm_telemetry.thinking_escalated is False
            # Static SQL prefix remains byte-identical across turns
            sql_sys_turn2_gen = reqs[6]["messages"][0]["content"]
            assert sql_sys_turn2_gen == sql_sys_turn1_gen
            turn2_sql_user = json.loads(reqs[6]["messages"][1]["content"])
            assert "breakdown_dimensions=care_site" in turn2_sql_user["query_plan"]["plan_notes"]

            # Turn 3: 0-token deterministic fast paths (EXPORT_REQUEST) make 0 HTTP calls
            calls_before = len(reqs)
            r3 = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-e2e",
                    user_query="Export this table to Excel",
                    turn_index=2,
                )
            )
            assert r3.routing.operation == ConversationalOperation.EXPORT_REQUEST
            assert len(reqs) == calls_before
            assert r3.prompt_tokens == 0
            assert r3.completion_tokens == 0
            assert r3.llm_telemetry is not None
            assert r3.llm_telemetry.calls == ()

            calls_before_undo = len(reqs)
            r4 = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-e2e",
                    user_query="Undo the last step",
                    turn_index=3,
                )
            )
            assert r4.routing.operation == ConversationalOperation.UNDO_STEP
            assert r4.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            # Lossless UNDO_STEP uses ZERO LLM calls and ZERO tokens across all stages
            assert len(reqs) == calls_before_undo
            assert r4.prompt_tokens == 0
            assert r4.completion_tokens == 0
            assert r4.llm_telemetry is not None
            assert r4.llm_telemetry.calls == ()

            calls_before_explain = len(reqs)
            r5 = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-e2e",
                    user_query="Explain the previous query",
                    turn_index=4,
                )
            )
            assert r5.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
            assert len(reqs) == calls_before_explain
            assert r5.prompt_tokens == 0
            assert r5.completion_tokens == 0
            assert r5.llm_telemetry is not None
            assert r5.llm_telemetry.calls == ()

    resolver.close()


# ---------------------------------------------------------------------------
# 3. Stage 2 Zero-ID-Invention, Opt-In Fallback & Zero Cache Poisoning
# ---------------------------------------------------------------------------


def test_stage2_zero_id_invention_guardrail_and_no_cache_poisoning() -> None:
    row = CandidateRow(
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
    )
    repo = _StubTermRepo([row])
    embedder = StubEmbedder()
    retriever = HybridTerminologyRetriever(repo, embedder)
    cand = FusedCandidate(
        row=row,
        lexical_rank=1,
        vector_rank=1,
        lexical_score=1.0,
        cosine_similarity=1.0,
        frequency_prior=0.5,
        rrf_score=0.032,
        matched_synonym="T2DM",
        exact_match=True,
        tier=1,
    )
    bundle = RetrievalBundle(
        query_text="type 2 diabetes",
        domain_filter=OMOPDomain.CONDITION,
        tier_used=1,
        tier1_candidates=(cand,),
        tier2_candidates=(),
        active_candidates=(cand,),
    )
    entity = analyze_entity_span("type 2 diabetes")

    def _invented_id_handler(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, _openai_msg(
            json.dumps(
                {
                    "confidence_band": "HIGH",
                    "selected_concept_ids": [999999999],
                    "rationale": "Invented concept ID.",
                }
            ),
            prompt_tokens=60,
            completion_tokens=12,
        )

    with _mock_openai_server(_invented_id_handler) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))

        # Default fallback_on_llm_error=False STILL raises TerminologyGuardrailError!
        strict_disamb = ClinicalDisambiguator(repo, retriever, llm_client=client)
        with pytest.raises(TerminologyGuardrailError, match="Zero ID Invention"):
            strict_disamb.disambiguate(entity, bundle)

        # Opt-in fallback_on_llm_error=True recovers deterministically & NEVER poisons PhraseCache
        cache = PhraseCache(None)
        resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=repo,
            embedder=embedder,
            cache=cache,
            llm_client=client,
            fallback_on_llm_error=True,
        )
        res = resolver.resolve_phrase("type 2 diabetes", cache_mode=CacheMode.WARM)
        assert res.contract.concepts[0].concept_id == 201826
        assert res.llm_guardrail_fallback is True
        assert res.prompt_tokens == 60
        assert res.completion_tokens == 12
        assert cache.count() == 0  # Zero PhraseCache poisoning!
        resolver.close()


# ---------------------------------------------------------------------------
# 4. Honest LLM_PRIMARY SQL Failure (No Silent Deterministic Rescue)
# ---------------------------------------------------------------------------


def test_honest_llm_primary_no_deterministic_sql_rescue_on_exhaustion() -> None:
    def _bad_sql_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "New cohort.",
                        "inclusion_phrases": ["type 2 diabetes"],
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
            # Always return identical invalid SQL (SELECT *) to verify anti-stall rescue is OFF
            return 200, _openai_msg(
                json.dumps({"sql": "SELECT * FROM analytics_mart.mart_conditions"})
            )
        return 200, _openai_msg(
            "**Direct Answer:** Execution failed.\n\n**Key Findings & Caveats:** Failed.\n\n"
            "**Suggested Follow-Ups:**\n- Retry"
        )

    t2_row = CandidateRow(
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
    )
    resolver = ConceptResolver(
        manifest=_make_manifest(),
        repository=_StubTermRepo([t2_row]),
        embedder=StubEmbedder(),
        cache=PhraseCache(None),
    )
    with _mock_openai_server(_bad_sql_handler) as (base_url, reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver._disambiguator = ClinicalDisambiguator(  # noqa: SLF001
            resolver._repo,
            resolver._retriever,
            llm_client=client,
            fallback_on_llm_error=True,  # noqa: SLF001
        )
        backend = _StubBackend()
        cfg = OrchestratorConfig(
            ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
        )
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver,
            backend=backend,
            llm_client=client,
            presentation_llm_client=client,
            terminology_llm_client=client,
        ) as orch:
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-honest-fail",
                    user_query="How many patients have type 2 diabetes?",
                    turn_index=0,
                )
            )
            assert res.status == ResponseStatus.EXECUTION_FAILED
            assert backend.executed_sqls == []  # Zero silent deterministic SQL rescue!
            assert res.llm_telemetry is not None
            assert res.llm_telemetry.thinking_escalated is True
            assert res.llm_telemetry.thinking_call_count == 1
            # Stage 4 Attempt 1 + Stage 5 Attempt 2 (thinking)
            thinking_flags = [r["chat_template_kwargs"]["enable_thinking"] for r in reqs]
            assert True in thinking_flags
    resolver.close()


# ---------------------------------------------------------------------------
# 5. Stage 6 Numerical Audit Fallback + Explicit Offline / Timeout Failures
# ---------------------------------------------------------------------------


def test_stage6_numerical_audit_fallback_and_explicit_offline_timeout_failures() -> None:
    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )

    def _hallucinating_stage6(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count.",
                        "inclusion_phrases": ["type 2 diabetes"],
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
            return 200, _openai_msg(json.dumps({"sql": valid_sql}))
        # Stage 6 repeatedly fabricates "9,999 patients" on both synthesize and repair
        return 200, _openai_msg(
            "**Direct Answer:** Found 9,999 patients.\n\n"
            "**Key Findings & Caveats:** Fabricated count 9,999.\n\n"
            "**Suggested Follow-Ups:**\n- Break down by clinic"
        )

    t2_row = CandidateRow(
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
    )
    with _mock_openai_server(_hallucinating_stage6) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([t2_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=client,
            fallback_on_llm_error=True,
        )
        cfg = OrchestratorConfig(
            ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
        )
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver,
            backend=_StubBackend(),
            llm_client=client,
            presentation_llm_client=client,
            terminology_llm_client=client,
        ) as orch:
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-s6-fallback",
                    user_query="How many patients have type 2 diabetes?",
                    turn_index=0,
                )
            )
            assert res.status == ResponseStatus.SUCCESS_WITH_CAVEATS
            assert res.response_envelope is not None
            assert res.response_envelope.narrative.numerical_auditor_passed is True
            assert FALLBACK_AUDIT_CAVEAT in res.response_envelope.narrative.caveat_banners
            assert "819" in res.response_envelope.narrative.summary_markdown
            assert res.llm_telemetry is not None
            assert res.llm_telemetry.guardrail_fallback_count >= 1
        resolver.close()

    # Offline endpoint -> explicit EXECUTION_FAILED (zero silent deterministic SQL!)
    offline_client = LocalOpenAICompatLLMClient(
        LocalLLMConfig(base_url=_closed_local_url(), timeout_fast_s=1.0)
    )
    offline_backend = _StubBackend()
    cfg_agentic = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
    )
    with ClinicalPrismOrchestrator(
        config=cfg_agentic,
        backend=offline_backend,
        llm_client=offline_client,
        presentation_llm_client=offline_client,
        terminology_llm_client=offline_client,
    ) as orch_off:
        off_res = orch_off.run_turn(
            OrchestratorTurnRequest(
                session_id="sess-offline",
                user_query="How many patients have type 2 diabetes?",
                turn_index=0,
            )
        )
        assert off_res.status == ResponseStatus.EXECUTION_FAILED
        assert offline_backend.executed_sqls == []
        assert off_res.short_circuit_reason is not None
        assert "Local LLM" in off_res.short_circuit_reason
        assert off_res.llm_telemetry is not None
        assert off_res.llm_telemetry.calls == ()

    # Slow endpoint timeout -> explicit EXECUTION_FAILED + leak-free thread-local drain
    def _stage1_ok_then_slow_stage2(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count.",
                        "inclusion_phrases": ["type 2 diabetes"],
                    }
                )
            )
        time.sleep(0.35)
        return 200, _openai_msg("{}")

    with _mock_openai_server(_stage1_ok_then_slow_stage2) as (slow_url, _reqs):
        slow_client = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=slow_url, timeout_fast_s=0.15, timeout_thinking_s=0.5)
        )
        slow_resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([t2_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=slow_client,
            fallback_on_llm_error=True,
        )
        slow_backend = _StubBackend()
        with ClinicalPrismOrchestrator(
            config=cfg_agentic,
            concept_resolver=slow_resolver,
            backend=slow_backend,
            llm_client=slow_client,
            presentation_llm_client=slow_client,
            terminology_llm_client=slow_client,
        ) as orch_slow:
            # Verify LocalLLMTimeoutError propagates cleanly out of Stage 2 (not swallowed!)
            timeout_res = orch_slow.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-timeout",
                    user_query="How many patients have type 2 diabetes?",
                    turn_index=0,
                )
            )
            assert timeout_res.status == ResponseStatus.EXECUTION_FAILED
            assert slow_backend.executed_sqls == []
            assert "timed out" in (timeout_res.short_circuit_reason or "").casefold()
            assert timeout_res.llm_telemetry is not None
            # Only Stage 1 call was completed before Stage 2 timed out
            assert len(timeout_res.llm_telemetry.calls) == 1
            # Subsequent deterministic-only fast path must have ZERO leaked Stage 1 calls
            assert slow_client.drain_turn_calls() == ()
        slow_resolver.close()

    # Slow Stage 5 thinking repair timeout -> explicit EXECUTION_FAILED (zero deterministic rescue)
    def _stage5_slow_repair(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count.",
                        "inclusion_phrases": ["type 2 diabetes"],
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
            time.sleep(0.35)
            return 200, _openai_msg(json.dumps({"sql": valid_sql}))
        return 200, _openai_msg("{}")

    with _mock_openai_server(_stage5_slow_repair) as (s5_url, _s5_reqs):
        s5_client = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=s5_url, timeout_fast_s=1.0, timeout_thinking_s=0.15)
        )
        s5_resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([t2_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=s5_client,
            fallback_on_llm_error=True,
        )
        s5_backend = _StubBackend()
        with ClinicalPrismOrchestrator(
            config=cfg_agentic,
            concept_resolver=s5_resolver,
            backend=s5_backend,
            llm_client=s5_client,
            presentation_llm_client=s5_client,
            terminology_llm_client=s5_client,
        ) as orch_s5:
            s5_res = orch_s5.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-s5-timeout",
                    user_query="How many patients have type 2 diabetes?",
                    turn_index=0,
                )
            )
            assert s5_res.status == ResponseStatus.EXECUTION_FAILED
            assert s5_backend.executed_sqls == []
            assert "timed out" in (s5_res.short_circuit_reason or "").casefold()
            assert s5_res.llm_telemetry is not None
            # Stage 1 + Stage 2 + Stage 4 Attempt 1 ran before Stage 5 Attempt 2 timed out
            assert len(s5_res.llm_telemetry.calls) == 3
            assert s5_client.drain_turn_calls() == ()
        s5_resolver.close()

    # Verify LocalLLMUnavailableError & LocalLLMTimeoutError are NOT ValueError subclasses
    assert not issubclass(LocalLLMUnavailableError, ValueError)
    assert not issubclass(LocalLLMTimeoutError, ValueError)
    assert issubclass(LocalLLMResponseError, ValueError)


def test_out_of_scope_and_empty_span_guard_vs_population_wide_query() -> None:
    """Out-of-scope flag & empty-span NEW_ANALYSIS abstain cleanly without running SQL."""
    all_pop_sql = (
        "SELECT COUNT(DISTINCT mps.person_id) AS patient_count, "
        "100.0 AS cohort_pct FROM analytics_mart.mart_patient_summary AS mps"
    )

    def _oos_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            q = usr_p["user_query"].casefold()
            if "weather" in q:
                return 200, _openai_msg(
                    json.dumps(
                        {
                            "operation": "NEW_ANALYSIS",
                            "analytical_tier": "TIER_1_DESCRIPTIVE",
                            "routing_rationale": "Weather query is non-clinical.",
                            "inclusion_phrases": [],
                            "out_of_scope": True,
                        }
                    )
                )
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Empty clinical spans.",
                        "inclusion_phrases": [],
                        "out_of_scope": False,
                    }
                )
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            return 200, _openai_msg(json.dumps({"sql": all_pop_sql}))
        return 200, _openai_msg(
            "**Direct Answer:** Checked 819 patients.\n\n"
            "**Key Findings & Caveats:** Grounded.\n\n"
            "**Suggested Follow-Ups:**\n- Break down by clinic"
        )

    t2_row = CandidateRow(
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
    )
    cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
    )
    with _mock_openai_server(_oos_handler) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([t2_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=client,
            fallback_on_llm_error=True,
        )
        backend = _StubBackend()
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver,
            backend=backend,
            llm_client=client,
            presentation_llm_client=None,
            terminology_llm_client=client,
        ) as orch:
            r_oos = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-oos-1",
                    user_query="What is the weather in Boston?",
                    turn_index=0,
                )
            )
            assert r_oos.status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE
            assert r_oos.sql_receipts == ()
            assert backend.executed_sqls == []

            # Defense-in-depth: out_of_scope=False with empty clinical spans still abstains
            r_guard = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-oos-2",
                    user_query="What is the current stock price of Pfizer?",
                    turn_index=0,
                )
            )
            assert r_guard.status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE
            assert r_guard.sql_receipts == ()
            assert backend.executed_sqls == []

            # Explicit population-wide query still executes normally
            r_pop = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-oos-3",
                    user_query="How many total patients are in the dataset?",
                    turn_index=0,
                )
            )
            assert r_pop.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            assert len(backend.executed_sqls) == 1
        resolver.close()


def test_stage2_concept_class_id_drug_and_attempt2_truncation_attempt3_recovery() -> None:
    """Verify concept_class_id in Stage 2 drug payload & Attempt 2->3 thinking recovery."""
    valid_drug_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 1503297) "
        "SELECT COUNT(DISTINCT md.person_id) AS patient_count "
        "FROM analytics_mart.mart_drug_exposures AS md "
        "JOIN cs ON cs.concept_id = md.drug_concept_id"
    )
    repair_calls = {"n": 0}

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count metformin users.",
                        "inclusion_phrases": ["metformin"],
                    }
                )
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            assert any(c.get("concept_class_id") == "Ingredient" for c in usr_p["candidates"])
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [1503297],
                        "rationale": "RxNorm Ingredient 1503297 rolls up Clinical Drugs.",
                    }
                )
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            if usr_p["task"] == "generate_initial_sql":
                return 200, _openai_msg("SELECT * FROM analytics_mart.mart_drug_exposures")
            repair_calls["n"] += 1
            assert body["max_tokens"] == 4096
            assert body["chat_template_kwargs"]["enable_thinking"] is True
            if repair_calls["n"] == 1:
                # Simulate Attempt 2 mid-thought empty visible content
                return 200, _openai_msg(
                    "",
                    reasoning_content="Thinking truncated before emitting SQL.",
                    prompt_tokens=300,
                    completion_tokens=4096,
                )
            return 200, _openai_msg(
                json.dumps({"sql": valid_drug_sql, "rationale": "Repaired on Attempt 3."}),
                reasoning_content="Checked AST and selected distinct patients.",
                prompt_tokens=320,
                completion_tokens=110,
            )
        return 200, _openai_msg("{}")

    metformin_row = CandidateRow(
        1503297,
        "metformin",
        "Drug",
        "RxNorm",
        "Ingredient",
        "S",
        "RxNorm",
        0,
        393,
        True,
        1.0,
        "metformin",
    )
    cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
    )
    with _mock_openai_server(_handler) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([metformin_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=client,
            fallback_on_llm_error=True,
        )
        backend = _StubBackend()
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver,
            backend=backend,
            llm_client=client,
            presentation_llm_client=None,
            terminology_llm_client=client,
        ) as orch:
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-attempt3-recovery",
                    user_query="How many patients take metformin?",
                    turn_index=0,
                )
            )
            assert res.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
            assert len(res.sql_receipts) == 3
            assert res.sql_receipts[-1].attempt_number == 3
            assert res.sql_receipts[-1].execution_succeeded is True
            assert res.llm_telemetry is not None
            assert res.llm_telemetry.thinking_escalated is True
            assert res.llm_telemetry.guardrail_fallback_count == 1
            refine_calls = [c for c in res.llm_telemetry.calls if c.method == "refine_sql"]
            assert len(refine_calls) == 2
            assert refine_calls[0].thinking_enabled is True
            assert refine_calls[0].emitted_reasoning is True
            assert refine_calls[0].guardrail_fallback is True
            assert refine_calls[1].thinking_enabled is True
            assert refine_calls[1].guardrail_fallback is False
        resolver.close()

    for sql_prompt in (STAGE45_SQL_SYSTEM_PROMPT_MART, STAGE45_SQL_SYSTEM_PROMPT_OMOP_CDM):
        for tok in (
            "COMPARE_ARMS_EXTRACT",
            "value_as_number",
            "TREATMENT_PATHWAY_EXTRACT",
            "step_index",
            "ingredient_name",
            "SURVIVAL_EXTRACT",
            "duration_days",
            "event_flag",
            "CATEGORICAL_CONTINGENCY_EXTRACT",
            "TEMPORAL_TREND",
            "year_month",
            "rate_per_1000",
        ):
            assert tok in sql_prompt


def test_stage5b_missing_extract_column_returns_execution_failed_gracefully() -> None:
    """Missing Stage 5B extract columns must return EXECUTION_FAILED instead of crashing."""
    pathway_sql_missing_step = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT mc.person_id, mce.era_name AS subsequent_era_name, mce.era_duration_days "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id "
        "JOIN analytics_mart.mart_clinical_eras AS mce ON mce.person_id = mc.person_id "
        "ORDER BY mc.person_id, mce.era_start_date LIMIT 1000"
    )

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_2_INFERENTIAL",
                        "routing_rationale": "Treatment pathway sequence query.",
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
            return 200, _openai_msg(
                json.dumps({"sql": pathway_sql_missing_step, "rationale": "Missing step_index."})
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
    bad_tab = TabularResultSet(
        column_names=("person_id", "subsequent_era_name", "era_duration_days"),
        rows=((1, "Metformin", 30),),
        row_count=1,
        enforced_row_limit=1000,
    )
    cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(sql_generation_mode=SQLGenerationMode.LLM_PRIMARY)
    )
    with _mock_openai_server(_handler) as (base_url, _reqs):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            manifest=_make_manifest(),
            repository=_StubTermRepo([t2dm_row]),
            embedder=StubEmbedder(),
            cache=PhraseCache(None),
            llm_client=client,
            fallback_on_llm_error=True,
        )
        backend = _StubBackend([bad_tab])
        with ClinicalPrismOrchestrator(
            config=cfg,
            concept_resolver=resolver,
            backend=backend,
            llm_client=client,
            presentation_llm_client=None,
            terminology_llm_client=client,
        ) as orch:
            res = orch.run_turn(
                OrchestratorTurnRequest(
                    session_id="sess-s5b-missing-col",
                    user_query="What are the treatment pathways for type 2 diabetes mellitus?",
                    turn_index=0,
                )
            )
            assert res.status == ResponseStatus.EXECUTION_FAILED
            assert res.short_circuit_reason is not None
            assert "Stage 5B statistical compute failed" in res.short_circuit_reason
            assert res.statistical_results == ()
        resolver.close()


def test_transient_503_backoff_recovery_and_non_retryable_fail_fast() -> None:
    """Transient 503/429/socket-drop retries cleanly; 401 & ConnectionRefused fail fast."""
    assert DEFAULT_TIMEOUT_THINKING_S == 120.0

    # 1. Transient 503 x2 -> 200 on Attempt 3
    attempts_503 = {"n": 0}

    def _busy_then_ok(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        attempts_503["n"] += 1
        if attempts_503["n"] < 3:
            return 503, {"error": "server busy clearing aborted stream"}
        return 200, _openai_msg(
            json.dumps(
                {
                    "operation": "NEW_ANALYSIS",
                    "analytical_tier": "TIER_1_DESCRIPTIVE",
                    "routing_rationale": "Recovered after transient 503.",
                    "inclusion_phrases": ["type 2 diabetes mellitus"],
                }
            )
        )

    with _mock_openai_server(_busy_then_ok) as (busy_url, busy_reqs):
        cli_ok = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=busy_url),
            transient_retry_backoffs_s=(0.01, 0.01),
        )
        res = cli_ok.route_intent(user_query="Count diabetes", prior_state=None)
        assert res.operation == ConversationalOperation.NEW_ANALYSIS
        assert len(busy_reqs) == 3

    # 2. Non-retryable 401 fails fast on Attempt 1 (zero retries)
    def _unauth(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 401, {"error": "unauthorized"}

    with _mock_openai_server(_unauth) as (unauth_url, unauth_reqs):
        cli_401 = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=unauth_url),
            transient_retry_backoffs_s=(5.0, 5.0),
        )
        t0 = time.perf_counter()
        with pytest.raises(LocalLLMUnavailableError, match="HTTP 401"):
            cli_401.route_intent(user_query="Count diabetes", prior_state=None)
        assert time.perf_counter() - t0 < 1.0
        assert len(unauth_reqs) == 1

    # 3. ConnectionRefused fails immediately without sleeping through backoff schedule
    cli_closed = LocalOpenAICompatLLMClient(
        LocalLLMConfig(base_url=_closed_local_url()),
        transient_retry_backoffs_s=(5.0, 5.0),
    )
    t1 = time.perf_counter()
    with pytest.raises(LocalLLMUnavailableError):
        cli_closed.route_intent(user_query="Count diabetes", prior_state=None)
    assert time.perf_counter() - t1 < 1.0


def test_high01_stage6_transport_propagation_and_zero_llm_fast_paths() -> None:
    """Stage 6 re-raises transport errors while EXPLAIN/CHART/EXPORT run with 0 LLM calls."""
    assert LocalLLMUnavailableError("offline").is_transport_error is True
    assert LocalLLMTimeoutError("timed out").is_transport_error is True
    assert LocalLLMResponseError("bad json").is_transport_error is False

    pres_cfg = PresentationConfig(narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK)
    concept_sets = (_c4("cs-t2dm", "type 2 diabetes mellitus"),)
    pres_req = PresentationRequest(
        response_id="resp-h1",
        trace_id="trace-h1",
        session_id="sess-h1",
        turn_index=0,
        user_query="How many patients have T2DM?",
        status=ResponseStatus.SUCCESS,
        column_names=("patient_count",),
        rows=((819,),),
        concept_sets=concept_sets,
        config=pres_cfg,
    )
    analysis = profile_tabular_result(
        query_hash="b" * 64,
        column_names=("patient_count",),
        rows=((819,),),
        concept_sets=concept_sets,
        config=pres_cfg,
    )
    decision = route_visual(analysis, pres_req)

    class _TransportFailPresClient:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def synthesize_narrative(self, **kwargs: Any) -> Any:
            del kwargs
            raise self._exc

        def repair_narrative(self, **kwargs: Any) -> Any:
            del kwargs
            raise self._exc

    with pytest.raises(LocalLLMUnavailableError):
        synthesize_grounded_narrative(
            pres_req,
            analysis=analysis,
            decision=decision,
            caveat_banners=(),
            evidence_citations=(),
            llm_client=_TransportFailPresClient(LocalLLMUnavailableError("connection lost")),  # type: ignore[arg-type]
        )

    with pytest.raises(LocalLLMTimeoutError):
        synthesize_grounded_narrative(
            pres_req,
            analysis=analysis,
            decision=decision,
            caveat_banners=(),
            evidence_citations=(),
            llm_client=_TransportFailPresClient(LocalLLMTimeoutError("stage 6 timeout")),  # type: ignore[arg-type]
        )

    _narr, _aud, _pt, _ct, used_fb = synthesize_grounded_narrative(
        pres_req,
        analysis=analysis,
        decision=decision,
        caveat_banners=(),
        evidence_citations=(),
        llm_client=_TransportFailPresClient(LocalLLMResponseError("malformed content")),  # type: ignore[arg-type]
    )
    assert used_fb is True

    # Full orchestrator: Stage 6 transport failure returns EXECUTION_FAILED with Stage 1-5 tokens,
    # while EXPLAIN_PRIOR / CHART_REQUEST / EXPORT_REQUEST make ZERO HTTP calls.
    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )
    t2dm_row = CandidateRow(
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

    fail_stage6 = {"flag": False}

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "Count T2DM.",
                        "inclusion_phrases": ["type 2 diabetes mellitus"],
                    }
                ),
                prompt_tokens=101,
                completion_tokens=11,
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "Exact match.",
                    }
                ),
                prompt_tokens=82,
                completion_tokens=12,
            )
        if "Stage 4/5 PostgreSQL 18 Clinical SQL Planner" in sys_p:
            return 200, _openai_msg(
                json.dumps({"sql": valid_sql, "rationale": "Count query."}),
                prompt_tokens=203,
                completion_tokens=23,
            )
        assert "Stage 6 Grounded Clinical Narrator" in sys_p
        if fail_stage6["flag"]:
            return 503, {"error": "stage 6 overloaded"}
        return 200, _openai_msg(
            json.dumps(
                {
                    "summary_markdown": "Found **819** patients (**6.94%**).",
                    "rationale": "Grounded.",
                }
            ),
            prompt_tokens=94,
            completion_tokens=14,
        )

    with _mock_openai_server(_handler) as (base_url, reqs):
        client = LocalOpenAICompatLLMClient(
            LocalLLMConfig(base_url=base_url),
            transient_retry_backoffs_s=(0.01,),
        )
        resolver = ConceptResolver(
            repository=_StubTermRepo([t2dm_row]),
            embedder=StubEmbedder(),
            manifest=_make_manifest(),
            cache=PhraseCache(None),
            llm_client=client,
        )
        try:
            with ClinicalPrismOrchestrator(
                config=OrchestratorConfig(
                    ablation=OrchestratorAblationConfig(
                        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                    ),
                ),
                concept_resolver=resolver,
                backend=_StubBackend(),
                llm_client=client,
                presentation_llm_client=client,
                presentation_config=PresentationConfig(
                    narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
                ),
                terminology_llm_client=client,
            ) as orch:
                fail_stage6["flag"] = True
                failed_res = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-h1-fail",
                        user_query="How many patients have type 2 diabetes mellitus?",
                        turn_index=0,
                    )
                )
                assert failed_res.status == ResponseStatus.EXECUTION_FAILED
                assert failed_res.short_circuit_reason is not None
                assert "503" in failed_res.short_circuit_reason
                assert failed_res.prompt_tokens == 101 + 82 + 203
                assert failed_res.completion_tokens == 11 + 12 + 23
                assert failed_res.response_envelope is not None
                telem = failed_res.response_envelope.telemetry
                assert telem.prompt_tokens == failed_res.prompt_tokens
                assert telem.completion_tokens == failed_res.completion_tokens

                fail_stage6["flag"] = False
                ok_res = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-h1-ok",
                        user_query="How many patients have type 2 diabetes mellitus?",
                        turn_index=0,
                    )
                )
                assert ok_res.status in (
                    ResponseStatus.SUCCESS,
                    ResponseStatus.SUCCESS_WITH_CAVEATS,
                )
                before_fast = len(reqs)
                r_explain = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-h1-ok",
                        user_query="Explain the previous query",
                        turn_index=1,
                    )
                )
                r_chart = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-h1-ok",
                        user_query="Plot this as a chart",
                        turn_index=2,
                    )
                )
                r_export = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-h1-ok",
                        user_query="Export results to CSV",
                        turn_index=3,
                    )
                )
                assert r_explain.routing.operation == ConversationalOperation.EXPLAIN_PRIOR
                assert r_chart.routing.operation == ConversationalOperation.CHART_REQUEST
                assert r_export.routing.operation == ConversationalOperation.EXPORT_REQUEST
                assert len(reqs) == before_fast
                for fast_r in (r_explain, r_chart, r_export):
                    assert fast_r.prompt_tokens == 0
                    assert fast_r.completion_tokens == 0
                    assert fast_r.llm_telemetry is not None
                    assert fast_r.llm_telemetry.calls == ()
        finally:
            resolver.close()


def test_medium01_delimiter_and_sql_json_extraction_hardening() -> None:
    """First-to-last thinking tag stripping & JSON-before-SQL prose robustness."""
    multi_block = (
        "<|channel>thought\nfirst thought\n<channel|>prefix "
        '<|channel>thought\nsecond thought\n<channel|>{"sql": "SELECT 1 AS n"}'
    )
    cleaned, emitted = strip_thinking_channels(multi_block)
    assert emitted is True
    assert cleaned == '{"sql": "SELECT 1 AS n"}'

    stray_closing = "preface</think>\n<think>outer <think>inner</think> more</think>SELECT 2 AS n"
    cleaned2, emitted2 = strip_thinking_channels(stray_closing)
    assert emitted2 is True
    assert "<think>" not in cleaned2 and "</think>" not in cleaned2
    assert cleaned2.endswith("SELECT 2 AS n")

    trailing_stray, emitted3 = strip_thinking_channels("</think>SELECT 3 AS n")
    assert emitted3 is True
    assert trailing_stray == "SELECT 3 AS n"

    prose_before_json = (
        "I will inspect patients with diabetes.\n\n"
        '{"sql": "SELECT COUNT(DISTINCT person_id) AS n FROM analytics_mart.mart_conditions", '
        '"rationale": "Count distinct T2DM patients."}'
    )
    sql, rationale = extract_sql_response(prose_before_json)
    assert sql == "SELECT COUNT(DISTINCT person_id) AS n FROM analytics_mart.mart_conditions"
    assert rationale == "Count distinct T2DM patients."

    fenced_json = '```json\n{"sql": "SELECT 42 AS n;", "rationale": "Fenced JSON."}\n```'
    sql2, rationale2 = extract_sql_response(fenced_json)
    assert sql2 == "SELECT 42 AS n"
    assert rationale2 == "Fenced JSON."


def test_medium02_fail_closed_compare_arms_extract_llm_primary() -> None:
    """LLM_PRIMARY fails closed when COMPARE_ARMS_EXTRACT lacks arm/numeric columns."""
    query_plan = AnalyticalQueryPlan(
        plan_mode=PlanMode.COMPARE_ARMS_EXTRACT,
        analytical_tier=AnalyticalTier.TIER_2_INFERENTIAL,
        target_tables=("analytics_mart.mart_measurements",),
        enforced_row_limit=5000,
    )
    cohort_state = SessionCohortState(
        session_id="sess-cmp",
        state_version=1,
        base_population=BasePopulationSpec(
            observation_period_rule="all",
            date_bounds=DateWindow(),
            demographics=DemographicBounds(),
        ),
        turn_diff_summary="init",
    )
    bad_tabular = TabularResultSet(
        column_names=("only_text_col",),
        rows=(("arm_a",), ("arm_b",)),
        row_count=2,
        enforced_row_limit=5000,
    )

    with pytest.raises(ValueError, match="COMPARE_ARMS_EXTRACT"):
        _dispatch_stage5b_analytics(
            query_plan=query_plan,
            cohort_state=cohort_state,
            tabular_result=bad_tabular,
            query_hash="c" * 64,
            sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
        )

    stats_det = _dispatch_stage5b_analytics(
        query_plan=query_plan,
        cohort_state=cohort_state,
        tabular_result=bad_tabular,
        query_hash="c" * 64,
        sql_generation_mode=SQLGenerationMode.DETERMINISTIC_FIRST,
    )
    assert stats_det == ()


def test_medium03_consumed_tokens_retained_on_response_errors_and_fallbacks() -> None:
    """HTTP 200 malformed JSON tokens are preserved across Stage 1/4/5 and C9 telemetry."""
    bad_json_calls = {"n": 0}

    def _malformed_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        bad_json_calls["n"] += 1
        sys_p = body["messages"][0]["content"]
        if "Stage 1 Clinical Intent Router" in sys_p:
            return 200, _openai_msg("not-json-at-all", prompt_tokens=111, completion_tokens=22)
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [201826],
                        "rationale": "Matched.",
                    }
                ),
                prompt_tokens=90,
                completion_tokens=15,
            )
        # Stage 4 + Stage 5 x2 all emit malformed content with token usage
        return 200, _openai_msg(
            "NOT VALID SQL OR JSON %%%",
            prompt_tokens=140,
            completion_tokens=30,
        )

    t2dm_row = CandidateRow(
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

    with _mock_openai_server(_malformed_handler) as (base_url, _):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            repository=_StubTermRepo([t2dm_row]),
            embedder=StubEmbedder(),
            manifest=_make_manifest(),
            cache=PhraseCache(None),
            llm_client=client,
        )
        try:
            with ClinicalPrismOrchestrator(
                config=OrchestratorConfig(
                    ablation=OrchestratorAblationConfig(
                        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                    ),
                ),
                concept_resolver=resolver,
                backend=_StubBackend(),
                llm_client=client,
                presentation_llm_client=None,
                terminology_llm_client=client,
            ) as orch:
                res = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-m3",
                        user_query="How many patients have type 2 diabetes mellitus?",
                        turn_index=0,
                    )
                )
        finally:
            resolver.close()

    assert res.status == ResponseStatus.EXECUTION_FAILED
    assert res.llm_telemetry is not None
    # Stage 1 (111+22) + Stage 2 (90+15) + Stage 4 (140+30) + Stage 5 x2 (2*(140+30))
    assert res.prompt_tokens == 111 + 90 + 140 * 3
    assert res.completion_tokens == 22 + 15 + 30 * 3
    assert res.response_envelope is not None
    assert res.response_envelope.telemetry.prompt_tokens == res.prompt_tokens
    assert res.response_envelope.telemetry.completion_tokens == res.completion_tokens
    stage1_calls = [c for c in res.llm_telemetry.calls if c.stage_name == "stage1_router"]
    assert len(stage1_calls) == 1
    assert stage1_calls[0].guardrail_fallback is True
    assert any(
        w.stage_name == "stage1_router" and w.prompt_tokens == 111 for w in res.stage_waterfall
    )


def test_medium04_filter_clearing_oos_abstention_and_concept_free_clinical_cues() -> None:
    """Stage 1 nulls clear regex filter artifacts; OOS abstains; clinical cues run."""
    assert _POPULATION_WIDE_CUE_RE.search("How many total patients do we have?") is not None
    assert _POPULATION_WIDE_CUE_RE.search("What is the average age of patients?") is not None
    assert (
        _POPULATION_WIDE_CUE_RE.search("What is the overall 30-day readmission rate?") is not None
    )
    assert _POPULATION_WIDE_CUE_RE.search("What was Pfizer's monthly stock price in 2023?") is None

    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 3016723) "
        "SELECT COUNT(DISTINCT person_id) AS patient_count FROM analytics_mart.mart_measurements"
    )
    egfr_row = CandidateRow(
        3016723,
        "Glomerular filtration rate/1.73 sq M.predicted [Volume Rate/Area] in Serum or Plasma",
        "Measurement",
        "LOINC",
        "Lab Test",
        "S",
        "eGFR",
        410,
        410,
        True,
        1.0,
        "eGFR",
    )

    def _handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
        usr_p = json.loads(body["messages"][1]["content"])
        if "Stage 1 Clinical Intent Router" in sys_p:
            q = usr_p["user_query"].casefold()
            if "stock price" in q:
                return 200, _openai_msg(
                    json.dumps(
                        {
                            "operation": "NEW_ANALYSIS",
                            "analytical_tier": "TIER_1_DESCRIPTIVE",
                            "routing_rationale": "Financial non-clinical query.",
                            "inclusion_phrases": [],
                            "out_of_scope": False,
                        }
                    )
                )
            return 200, _openai_msg(
                json.dumps(
                    {
                        "operation": "NEW_ANALYSIS",
                        "analytical_tier": "TIER_1_DESCRIPTIVE",
                        "routing_rationale": "eGFR threshold under 60 is not an age limit.",
                        "inclusion_phrases": ["eGFR"],
                        "min_age": None,
                        "max_age": None,
                        "allowed_gender_concept_ids": [],
                        "requested_granularity": None,
                    }
                )
            )
        if "Stage 2 OMOP Concept Disambiguator" in sys_p:
            return 200, _openai_msg(
                json.dumps(
                    {
                        "confidence_band": "HIGH",
                        "selected_concept_ids": [3016723],
                        "rationale": "Exact eGFR match.",
                    }
                )
            )
        return 200, _openai_msg(json.dumps({"sql": valid_sql, "rationale": "Count eGFR."}))

    with _mock_openai_server(_handler) as (base_url, _):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            repository=_StubTermRepo([egfr_row]),
            embedder=StubEmbedder(),
            manifest=_make_manifest(),
            cache=PhraseCache(None),
            llm_client=client,
        )
        try:
            with ClinicalPrismOrchestrator(
                config=OrchestratorConfig(
                    ablation=OrchestratorAblationConfig(
                        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                    ),
                ),
                concept_resolver=resolver,
                backend=_StubBackend(),
                llm_client=client,
                presentation_llm_client=None,
                terminology_llm_client=client,
            ) as orch:
                # Regex extracts max_age=60 from "under 60"; Stage 1 age_max=None clears it!
                r_egfr = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-m4-egfr",
                        user_query="Show patients with eGFR under 60",
                        turn_index=0,
                    )
                )
                assert r_egfr.status in (
                    ResponseStatus.SUCCESS,
                    ResponseStatus.SUCCESS_WITH_CAVEATS,
                )
                assert r_egfr.cohort_state is not None
                assert r_egfr.cohort_state.base_population.demographics.max_age is None

                # "monthly stock price in 2023" has temporal cue without clinical terms -> ABSTAIN
                r_stock = orch.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-m4-stock",
                        user_query="What was Pfizer's monthly stock price in 2023?",
                        turn_index=0,
                    )
                )
                assert r_stock.status == ResponseStatus.ABSTAIN_OUT_OF_SCOPE
                assert r_stock.sql_receipts == ()
        finally:
            resolver.close()


def test_low01_explain_cost_policy_omits_timeout_wording() -> None:
    """EXPLAIN policy rejection omits 'timeout'; runtime statement timeout retains it."""
    valid_sql = (
        "WITH cs AS (SELECT DISTINCT ca.descendant_concept_id AS concept_id "
        "FROM vocab.concept_ancestor AS ca WHERE ca.ancestor_concept_id = 201826) "
        "SELECT COUNT(DISTINCT mc.person_id) AS patient_count "
        "FROM analytics_mart.mart_conditions AS mc "
        "JOIN cs ON cs.concept_id = mc.condition_concept_id"
    )
    t2dm_row = CandidateRow(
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

    class _HighCostExplainBackend(_StubBackend):
        def explain_json(self, sql_text: str) -> dict[str, Any]:
            del sql_text
            return {
                "Plan": {
                    "Node Type": "Seq Scan",
                    "Relation Name": "mart_conditions",
                    "Total Cost": 9_999_999.0,
                    "Plan Rows": 1_000_000,
                }
            }

    class _TimeoutBackend(_StubBackend):
        def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
            import psycopg

            del sql_text, row_limit
            raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    def _sql_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        sys_p = body["messages"][0]["content"]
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
                        "rationale": "Exact match.",
                    }
                )
            )
        return 200, _openai_msg(json.dumps({"sql": valid_sql, "rationale": "SQL."}))

    with _mock_openai_server(_sql_handler) as (base_url, _):
        client = LocalOpenAICompatLLMClient(LocalLLMConfig(base_url=base_url))
        resolver = ConceptResolver(
            repository=_StubTermRepo([t2dm_row]),
            embedder=StubEmbedder(),
            manifest=_make_manifest(),
            cache=PhraseCache(None),
            llm_client=client,
        )
        try:
            with ClinicalPrismOrchestrator(
                config=OrchestratorConfig(
                    ablation=OrchestratorAblationConfig(
                        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                    ),
                ),
                concept_resolver=resolver,
                backend=_HighCostExplainBackend(),
                llm_client=client,
                presentation_llm_client=None,
                terminology_llm_client=client,
            ) as orch_explain:
                r_exp = orch_explain.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-l1-exp",
                        user_query="How many patients have type 2 diabetes mellitus?",
                        turn_index=0,
                    )
                )
                assert r_exp.status == ResponseStatus.EXECUTION_FAILED
                assert (
                    r_exp.sql_receipts[0].failure_bucket
                    == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                )
                assert r_exp.sql_receipts[0].explain_plan is not None
                assert "timeout" not in (r_exp.short_circuit_reason or "").casefold()
                assert "explain" in (r_exp.short_circuit_reason or "").casefold()
                assert r_exp.response_envelope is not None
                assert (
                    "timeout" not in r_exp.response_envelope.narrative.summary_markdown.casefold()
                )

            with ClinicalPrismOrchestrator(
                config=OrchestratorConfig(
                    ablation=OrchestratorAblationConfig(
                        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY
                    ),
                ),
                concept_resolver=resolver,
                backend=_TimeoutBackend(),
                llm_client=client,
                presentation_llm_client=None,
                terminology_llm_client=client,
            ) as orch_to:
                r_to = orch_to.run_turn(
                    OrchestratorTurnRequest(
                        session_id="sess-l1-to",
                        user_query="How many patients have type 2 diabetes mellitus?",
                        turn_index=0,
                    )
                )
                assert r_to.status == ResponseStatus.EXECUTION_FAILED
                assert (
                    r_to.sql_receipts[0].failure_bucket
                    == SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                )
                assert "timeout" in (r_to.short_circuit_reason or "").casefold()
        finally:
            resolver.close()
