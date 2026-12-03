"""Tests for A2 Arm A/B, A4 Arm A python -I -S sandbox security, and scripted-LLM faults."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from engine.contracts import (
    AblationId,
    CacheMode,
    ChartType,
    ConceptSetContract,
    ConfidenceBand,
    EvalSplit,
    GroundedConceptItem,
    OMOPDomain,
    PostgresReadOnlyRole,
    ResponseStatus,
    RRFProvenanceRecord,
    VisualRenderMode,
)
from engine.orchestrator import (
    AnalyticalTier,
    ConversationalOperation,
    LLMSQLResponse,
    OrchestratorTurnRequest,
    SafetyGateArm,
    SQLGenerationMode,
    TabularResultSet,
)
from engine.terminology import ResolutionMode
from eval_lab import (
    BenchmarkCase,
    BenchmarkSuite,
    BenchmarkTier,
    FixedResolutionModeResolverAdapter,
    LLMPlotlyCodeResponse,
    ManifestStateIsolationController,
    NaiveILIKEArmRunner,
    ScriptedAblationLLMClient,
    build_orchestrator_for_arm,
    execute_plotly_code_in_sandbox,
    get_arm_spec,
    grade_arm_execution,
    run_a4_arm_a_on_champion_result,
    screen_plotly_python_ast,
)
from eval_lab.runner import EvaluationRunner

MANIFEST_ID = "env-manifest-m2-fe1d49f51391"


def _make_c4(cid: str, span: str, concept_id: int, domain: OMOPDomain) -> ConceptSetContract:
    return ConceptSetContract(
        concept_set_id=cid,
        entity_span=span,
        confidence_band=ConfidenceBand.HIGH,
        concepts=(
            GroundedConceptItem(
                concept_id=concept_id,
                vocabulary_id="SNOMED" if domain == OMOPDomain.CONDITION else "RxNorm",
                domain_id=domain,
                standard_concept="S",
                concept_name=f"{span} #{concept_id}",
                include_descendants=True,
                include_mapped=False,
                is_excluded=False,
            ),
        ),
        resolved_descendant_count=12,
        matched_distinct_person_count=450,
        dominant_unit_concept_id=None,
        unit_homogeneity_flag=True,
        excluded_concept_ids=(),
        rrf_provenance=(
            RRFProvenanceRecord(
                concept_id=concept_id,
                lexical_rank=1,
                vector_rank=1,
                rrf_score=0.032,
                matched_synonym=span,
            ),
        ),
    )


@dataclass(frozen=True)
class _FakeResolutionResult:
    contract: ConceptSetContract
    cache_hit: bool = False


@dataclass
class _FakeResolver:
    contracts_by_phrase: dict[str, ConceptSetContract]
    seen_modes: list[ResolutionMode | None] = field(default_factory=list)
    seen_cache_modes: list[CacheMode] = field(default_factory=list)

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
        resolution_mode: ResolutionMode | None = None,
    ) -> _FakeResolutionResult:
        del context_text
        self.seen_modes.append(resolution_mode)
        self.seen_cache_modes.append(cache_mode)
        key = phrase.strip().casefold()
        for k, v in self.contracts_by_phrase.items():
            if k in key or key in k:
                return _FakeResolutionResult(contract=v, cache_hit=(cache_mode == CacheMode.WARM))
        return _FakeResolutionResult(
            contract=next(iter(self.contracts_by_phrase.values())),
            cache_hit=(cache_mode == CacheMode.WARM),
        )


class _MockExecutionBackend:
    def __init__(self, tabular: TabularResultSet, *, role: str = "clinicalprism_ro") -> None:
        self._tabular = tabular
        self._role = role
        self.seen_sql: list[str] = []

    def verify_session_perimeter(self) -> dict[str, str]:
        return {"role": self._role, "read_only": "on"}

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        self.seen_sql.append(sql_text)
        return {
            "Plan": {
                "Node Type": "Aggregate",
                "Total Cost": 1200.0,
                "Plan Rows": max(1, self._tabular.row_count),
            }
        }

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        del row_limit
        self.seen_sql.append(sql_text)
        return self._tabular


def test_a4_sandbox_python_isolated_mode_and_security_blocks() -> None:
    # 1. Valid plotly.express & plotly.graph_objects code runs cleanly under python -I -S
    px_code = (
        "import plotly.express as px\n"
        "fig = px.bar(PAYLOAD['records'], x='gender_name', y='patient_count', title='Cohort')\n"
        "print(fig.to_json())\n"
    )
    res = execute_plotly_code_in_sandbox(
        px_code,
        {
            "records": [
                {"gender_name": "Female", "patient_count": 5100},
                {"gender_name": "Male", "patient_count": 4900},
            ]
        },
    )
    assert res.succeeded is True
    assert res.rendered_spec is not None
    assert res.rendered_spec["data"][0]["type"] == "bar"
    assert res.rendered_spec["data"][0]["y"] == [5100, 4900]

    go_code = (
        "import plotly.graph_objects as go\n"
        "fig = go.Figure(data=[go.Scatter(x=['2024-01', '2024-02'], y=[10, 14], mode='lines')])\n"
        "fig.update_layout(title='Monthly Trend')\n"
        "print(fig.to_json())\n"
    )
    res_go = execute_plotly_code_in_sandbox(go_code, {})
    assert res_go.succeeded is True
    assert res_go.rendered_spec is not None
    assert res_go.rendered_spec["layout"]["title"]["text"] == "Monthly Trend"

    # 2. AST blocklist rejects dangerous imports, builtins, and dunder escapes BEFORE execution
    unsafe_snippets = [
        "import os\nprint(os.listdir('.'))",
        "from subprocess import run\nrun(['id'])",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "().__class__.__bases__[0].__subclasses__()",
    ]
    for snippet in unsafe_snippets:
        violations = screen_plotly_python_ast(snippet)
        assert violations, f"Expected AST block for: {snippet}"
        sbx = execute_plotly_code_in_sandbox(snippet, {})
        assert sbx.succeeded is False
        assert sbx.ast_violations

    # 3. Timeout enforcement
    loop_res = execute_plotly_code_in_sandbox("while True:\n    pass\n", {}, timeout_s=0.4)
    assert loop_res.succeeded is False
    assert loop_res.timed_out is True

    # 4. Output size cap enforcement
    bloat_res = execute_plotly_code_in_sandbox("print('x' * 5000)\n", {}, max_stdout_bytes=1024)
    assert bloat_res.succeeded is False
    assert "sandbox_stdout_limit_exceeded" in (bloat_res.error_message or "")


def test_a4_arm_a_zero_auto_rescue_and_array_tamper_veto() -> None:
    backend = _MockExecutionBackend(
        TabularResultSet(
            column_names=("gender_name", "patient_count"),
            rows=(("Female", 510), ("Male", 490)),
            row_count=2,
            enforced_row_limit=5000,
        )
    )
    resolver = _FakeResolver(
        {"asthma": _make_c4("cs-asthma", "asthma", 317009, OMOPDomain.CONDITION)}
    )
    champ_spec = get_arm_spec(AblationId.A4, "A4_ARM_B_CHAMPION_DECLARATIVE")
    orch = build_orchestrator_for_arm(
        champ_spec,
        backend=backend,
        concept_resolver=resolver,
    )
    turn_res = orch.run_turn(
        OrchestratorTurnRequest(
            session_id="s-a4",
            user_query="Show asthma patients by gender",
            turn_index=0,
            cache_mode=CacheMode.COLD,
        )
    )
    assert turn_res.response_envelope is not None
    assert turn_res.response_envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART

    # Honest baseline A4 Arm A runs straightforward px.bar without Okabe-Ito or rangemode='tozero'
    a4_out = run_a4_arm_a_on_champion_result(
        turn_res,
        user_query="Show asthma patients by gender",
    )
    assert a4_out.hygiene_report is not None
    assert a4_out.hygiene_report.passed is False
    assert a4_out.turn_result.response_envelope is not None
    # Must NOT auto-rescue to TABLE_ONLY
    assert a4_out.turn_result.response_envelope.visual.render_mode == VisualRenderMode.PLOTLY_CHART
    assert any("zero_baseline_bar" in v for v in a4_out.hygiene_report.violations)

    # Scripted-LLM A4 tamper test: fabricated y value [9999, 8888] triggers ungrounded_number_escape
    tamper_llm = ScriptedAblationLLMClient(
        plotly_code_responses=[
            LLMPlotlyCodeResponse(
                python_code=(
                    "import plotly.graph_objects as go\n"
                    "fig = go.Figure(data=[go.Bar(x=['Female', 'Male'], y=[9999, 8888], "
                    "marker={'color': '#0072B2'})])\n"
                    "fig.update_layout(title='Asthma', yaxis={'rangemode': 'tozero'})\n"
                    "print(fig.to_json())\n"
                )
            )
        ]
    )
    tamper_out = run_a4_arm_a_on_champion_result(
        turn_res,
        user_query="Show asthma patients by gender",
        llm_client=tamper_llm,
    )
    case = BenchmarkCase(
        case_id="dev-t1-a4-tamper",
        manifest_id=MANIFEST_ID,
        tier=BenchmarkTier.T1,
        split=EvalSplit.DEV,
        user_query="Show asthma patients by gender",
        expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
        gold_concept_ids=(317009,),
        valid_render_modes=(VisualRenderMode.PLOTLY_CHART,),
        valid_chart_types=(ChartType.BAR,),
    )
    bundle, metrics = grade_arm_execution(
        case=case,
        output=tamper_out,
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cache_mode=CacheMode.COLD,
    )
    assert bundle.hard_fail_vetoes.ungrounded_number_escape is True
    assert bundle.primary_root_cause is not None
    assert metrics.array_fidelity_passed is False


def test_a2_arm_a_naive_ilike_and_a2_arm_b_mode_adapter() -> None:
    backend = _MockExecutionBackend(
        TabularResultSet(
            column_names=("patient_count",),
            rows=((312,),),
            row_count=1,
            enforced_row_limit=5000,
        )
    )
    runner = NaiveILIKEArmRunner(backend=backend)
    out = runner.run_turn(
        OrchestratorTurnRequest(
            session_id="s-a2a",
            user_query="How many patients have asthma?",
            turn_index=0,
        )
    )
    assert out.arm_spec.arm_id == "A2_ARM_A_NAIVE_ILIKE"
    assert out.turn_result.concept_sets == ()
    assert any("ILIKE" in sql for sql in backend.seen_sql)
    assert out.turn_result.response_envelope is not None
    assert out.turn_result.response_envelope.status == ResponseStatus.SUCCESS

    # A2 Arm B pins ResolutionMode.HYBRID_TOP1_NO_ROLLUP
    raw_res = _FakeResolver(
        {"asthma": _make_c4("cs-asthma", "asthma", 317009, OMOPDomain.CONDITION)}
    )
    adapter = FixedResolutionModeResolverAdapter(
        raw_res,
        resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
    )
    adapter.resolve_phrase("asthma", cache_mode=CacheMode.COLD)
    assert raw_res.seen_modes == [ResolutionMode.HYBRID_TOP1_NO_ROLLUP]


def test_scripted_llm_a3_reflective_rescue_and_a1_ablation_role() -> None:
    # A3 Arm A (single shot) fails on SELECT * whereas Champion Arm C repairs on retry
    tabular = TabularResultSet(
        column_names=("patient_count",),
        rows=((819,),),
        row_count=1,
        enforced_row_limit=5000,
    )
    resolver = _FakeResolver(
        {"diabetes": _make_c4("cs-dm", "diabetes", 201826, OMOPDomain.CONDITION)}
    )

    # Arm A single-shot fails permanently on blocked/invalid SQL (1 attempt, no retries)
    bad_sql_llm_a = ScriptedAblationLLMClient(
        sql_responses=[LLMSQLResponse(sql_text="SELECT person_id FROM omop_cdm.person LIMIT 10")],
    )
    orch_a = build_orchestrator_for_arm(
        get_arm_spec(AblationId.A3, "A3_ARM_A_SINGLE_SHOT"),
        backend=_MockExecutionBackend(tabular),
        concept_resolver=resolver,
        llm_client=bad_sql_llm_a,
        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
    )
    res_a = orch_a.run_turn(
        OrchestratorTurnRequest(
            session_id="s-a3a", user_query="Count diabetes patients", turn_index=0
        )
    )
    assert res_a.status == ResponseStatus.EXECUTION_FAILED
    assert len(res_a.sql_receipts) == 1

    # Arm A skips clinical AST hygiene (allows SELECT *), whereas Arm C catches & rescues it
    star_llm_a = ScriptedAblationLLMClient(
        sql_responses=[
            LLMSQLResponse(sql_text="SELECT * FROM analytics_mart.mart_conditions LIMIT 10")
        ],
    )
    orch_star_a = build_orchestrator_for_arm(
        get_arm_spec(AblationId.A3, "A3_ARM_A_SINGLE_SHOT"),
        backend=_MockExecutionBackend(tabular),
        concept_resolver=resolver,
        llm_client=star_llm_a,
        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
    )
    res_star_a = orch_star_a.run_turn(
        OrchestratorTurnRequest(
            session_id="s-a3a-star", user_query="Count diabetes patients", turn_index=0
        )
    )
    assert res_star_a.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
    assert len(res_star_a.sql_receipts) == 1

    # Arm C enforces Layer 1 clinical AST hygiene on SELECT * and rescues via refine_sql
    bad_then_good_llm = ScriptedAblationLLMClient(
        sql_responses=[
            LLMSQLResponse(sql_text="SELECT * FROM analytics_mart.mart_conditions LIMIT 10")
        ],
        refine_responses=[
            LLMSQLResponse(
                sql_text=(
                    "SELECT COUNT(DISTINCT person_id) AS patient_count "
                    "FROM analytics_mart.mart_conditions WHERE condition_concept_id = 201826"
                )
            )
        ],
    )
    orch_c = build_orchestrator_for_arm(
        get_arm_spec(AblationId.A3, "A3_ARM_C_CHAMPION_4LAYER"),
        backend=_MockExecutionBackend(tabular),
        concept_resolver=resolver,
        llm_client=bad_then_good_llm,
        sql_generation_mode=SQLGenerationMode.LLM_PRIMARY,
    )
    res_c = orch_c.run_turn(
        OrchestratorTurnRequest(
            session_id="s-a3c", user_query="Count diabetes patients", turn_index=0
        )
    )
    assert res_c.status in (ResponseStatus.SUCCESS, ResponseStatus.SUCCESS_WITH_CAVEATS)
    assert len(res_c.sql_receipts) == 2

    # A1 Arm A uses clinicalprism_ablation1_ro inside AblationId.A1
    a1_arm_a = get_arm_spec(AblationId.A1, "A1_ARM_A_RAW_OMOP_CDM")
    a1_orch = build_orchestrator_for_arm(
        a1_arm_a,
        backend=_MockExecutionBackend(
            tabular, role=PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO.value
        ),
        concept_resolver=resolver,
    )
    assert (
        a1_orch._config.ablation.effective_role == PostgresReadOnlyRole.CLINICALPRISM_ABLATION1_RO
    )

    # Champion 3x runner tracks cache hit rate cleanly across COLD -> WARM -> WARM
    suite = BenchmarkSuite(
        suite_id="dev-mini",
        manifest_id=MANIFEST_ID,
        split=EvalSplit.DEV,
        cases=(
            BenchmarkCase(
                case_id="dev-t1-01",
                manifest_id=MANIFEST_ID,
                tier=BenchmarkTier.T1,
                split=EvalSplit.DEV,
                user_query="Count diabetes patients",
                expected_status=ResponseStatus.SUCCESS_WITH_CAVEATS,
                expected_operation=ConversationalOperation.NEW_ANALYSIS,
                expected_analytical_tier=AnalyticalTier.TIER_1_DESCRIPTIVE,
                gold_concept_ids=(201826,),
                reference_primary_metric=819.0,
                valid_render_modes=(VisualRenderMode.KPI_CARD,),
            ),
        ),
    )
    iso = ManifestStateIsolationController()
    runner = EvaluationRunner(
        isolation=iso,
        backend=_MockExecutionBackend(tabular),
        concept_resolver=resolver,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path

        ws = iso.create_run_workspace(base_dir=Path(td), run_id="mini")
        summary, _, _ = runner.run_champion_3x(suite, workspace=ws)
        assert summary.passes[0].cache_mode == CacheMode.COLD
        assert summary.passes[0].cache_hit_rate == 0.0
        assert summary.passes[1].cache_mode == CacheMode.WARM
        assert summary.passes[1].cache_hit_rate == 1.0
        assert summary.deterministic_ex_identical is True
        assert SafetyGateArm.ARM_A_SINGLE_SHOT != SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE


def test_critical01_hardened_sandbox_and_critical03_honest_a4_arm_a() -> None:
    from eval_lab.arms import generate_baseline_plotly_code, run_a4_arm_a_on_champion_result

    # 1. Adversarial AST + runtime escape blocks: statistics.sys, _ attrs, dangerous attrs, aliases
    adversarial_snippets = [
        "import statistics\nprint(statistics.sys.modules)",
        "from statistics import mean\nprint(mean([1, 2]))",
        "x = {}\nx._hidden",
        "import json\njson.os.system('id')",
        "fn = eval\nfn('1+1')",
        "import json\nprint(type('a'))",
    ]
    for snippet in adversarial_snippets:
        violations = screen_plotly_python_ast(snippet)
        assert violations, f"Expected AST block for: {snippet}"
        res = execute_plotly_code_in_sandbox(snippet, {})
        assert res.succeeded is False
        assert res.ast_violations

    # 2. CWD is isolated temp dir and JSON bar rendering works cleanly
    cwd_check = (
        "import json, plotly.express as px\n"
        "fig = px.bar(PAYLOAD['rows'], x='gender_name', y='patient_count', title='Check')\n"
        "print(fig.to_json())\n"
    )
    ok_res = execute_plotly_code_in_sandbox(
        cwd_check,
        {"rows": [{"gender_name": "Female", "patient_count": 100}]},
    )
    assert ok_res.succeeded is True
    assert ok_res.rendered_spec is not None

    # 3. 10 MB stdout flood is terminated early via incremental streaming byte cap
    flood_res = execute_plotly_code_in_sandbox(
        "print('A' * 10_000_000)\n",
        {},
        timeout_s=5.0,
        max_stdout_bytes=65_536,
    )
    assert flood_res.succeeded is False
    assert "sandbox_stdout_limit_exceeded" in (flood_res.error_message or "")

    # 4. CRITICAL-03: generate_baseline_plotly_code selects label column (not *_concept_id)
    # and numeric column (not string unit_name), and maps FOREST with numeric x + label y
    tab = TabularResultSet(
        column_names=("measurement_concept_id", "measurement_name", "unit_name", "mean_value"),
        rows=((3004249, "Systolic BP", "mmHg", 118.4),),
        row_count=1,
        enforced_row_limit=100,
    )
    code_str, _, _ = generate_baseline_plotly_code(
        tabular_result=tab,
        statistical_results=(),
        user_query="Systolic BP",
    )
    assert "x='measurement_name'" in code_str
    assert "y='mean_value'" in code_str
    assert "PAYLOAD['rows']" in code_str

    # 5. A4 Arm A records sbx.latency_ms into total_latency_ms and stage_waterfall
    tab_2row = TabularResultSet(
        column_names=("gender_concept_id", "gender_name", "patient_count"),
        rows=((8532, "Female", 510), (8507, "Male", 490)),
        row_count=2,
        enforced_row_limit=100,
    )
    backend = _MockExecutionBackend(tab_2row)
    resolver = _FakeResolver(
        {"asthma": _make_c4("cs-asthma", "asthma", 317009, OMOPDomain.CONDITION)}
    )
    orch = build_orchestrator_for_arm(
        get_arm_spec(AblationId.A4, "A4_ARM_B_CHAMPION_DECLARATIVE"),
        backend=backend,
        concept_resolver=resolver,
    )
    champ_turn = orch.run_turn(
        OrchestratorTurnRequest(
            session_id="sess-a4-lat",
            user_query="Break down asthma patients by gender",
            turn_index=0,
        )
    )
    assert champ_turn.response_envelope is not None
    a4_out = run_a4_arm_a_on_champion_result(
        champ_turn, user_query="Break down asthma patients by gender"
    )
    assert a4_out.turn_result.response_envelope is not None
    assert a4_out.turn_result.total_latency_ms > champ_turn.total_latency_ms
    assert a4_out.turn_result.response_envelope.telemetry.total_latency_ms > (
        champ_turn.response_envelope.telemetry.total_latency_ms
    )
    assert any(st.stage_name == "a4_sandbox_codegen" for st in a4_out.turn_result.stage_waterfall)

    # 6. LOW-01 + MEDIUM-NEW-01: _compile_naive_ilike_sql intersects multi-entity terms
    # and projects honest cohort_pct + gender_concept_id columns
    from eval_lab.arms import _compile_naive_ilike_sql

    ilike_sql, used_tbls = _compile_naive_ilike_sql(
        "How many patients with diabetes are taking metformin?",
        row_limit=100,
    )
    assert "EXISTS" in ilike_sql
    assert "AS cohort_pct" in ilike_sql
    assert "analytics_mart.mart_conditions" in used_tbls
    assert "analytics_mart.mart_drug_exposures" in used_tbls
    assert "analytics_mart.mart_patient_summary" in used_tbls

    gender_sql, gender_tbls = _compile_naive_ilike_sql(
        "Break down asthma patients by gender",
        row_limit=100,
    )
    assert "p.gender_concept_id, p.gender_name" in gender_sql
    assert "GROUP BY p.gender_concept_id, p.gender_name" in gender_sql
    assert "analytics_mart.mart_patient_summary" in gender_tbls


def test_critical01_transitive_module_proxy_blocks_runtime_and_ast() -> None:
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from eval_lab.arms import _SANDBOX_BOOTSTRAP_CODE
    from eval_lab.plotly_shim import materialize_shim_package

    # 1. AST screening + sandbox execution reject transitive stdlib chains & indirect aliasing
    escape_snippets = [
        "import json\njson.codecs.open('/etc/passwd')",
        "import json\njson.decoder.re.enum.bltns.eval('1+1')",
        "import json\nfn = json.codecs.open\nfn('/etc/passwd')",
        "from json import codecs",
        "import plotly.graph_objects as go\nfn = go.open",
    ]
    for snippet in escape_snippets:
        violations = screen_plotly_python_ast(snippet)
        assert violations, f"Expected AST block for: {snippet}"
        res = execute_plotly_code_in_sandbox(snippet, {})
        assert res.succeeded is False
        assert res.ast_violations

    # 2. Bypass screen_plotly_python_ast completely and test runtime bootstrap proxies directly
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        shim_dir = tmp / "shim"
        materialize_shim_package(shim_dir)
        boot_path = tmp / "boot.py"
        boot_path.write_text(_SANDBOX_BOOTSTRAP_CODE, encoding="utf-8")

        def _run_raw_bootstrap(code_str: str) -> subprocess.CompletedProcess[str]:
            code_path = tmp / "user_code.py"
            code_path.write_text(code_str, encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-I", "-S", str(boot_path), str(shim_dir), str(code_path)],
                cwd=str(tmp),
                env={"LANG": "C.UTF-8"},
                input="{}",
                text=True,
                capture_output=True,
                timeout=5.0,
            )

        for blocked_expr in (
            "import json\nprint(json.codecs)\n",
            "import json\nprint(json.decoder)\n",
            "import plotly.graph_objects as go\nprint(go.json)\n",
            "import json\nfn = json.codecs.open\nprint(fn)\n",
        ):
            proc = _run_raw_bootstrap(blocked_expr)
            assert proc.returncode != 0, f"Expected proxy AttributeError for: {blocked_expr}"
            assert "AttributeError" in proc.stderr

        valid_runtime = _run_raw_bootstrap(
            "import json, math, plotly.express as px, plotly.graph_objects as go\n"
            "from plotly import graph_objects as go2\n"
            "from plotly.graph_objects import Figure\n"
            "val = math.sqrt(16) + round(math.pi, 2)\n"
            "fig = Figure(data=[go.Bar(x=['A'], y=[val])])\n"
            "fig2 = px.bar([{'k': 'A', 'v': val}], x='k', y='v', title='Proxy OK')\n"
            "fig_go2 = Figure(data=[go2.Bar(x=['A'], y=[val])])\n"
            "payload = json.loads(fig.to_json())\n"
            "assert len(fig_go2.data) == 1 and payload['data'][0]['y'] == [val]\n"
            "print(json.dumps({'ok': True, 'bars': len(fig2.data)}))\n"
        )
        assert valid_runtime.returncode == 0, valid_runtime.stderr
        assert '"ok": true' in valid_runtime.stdout
