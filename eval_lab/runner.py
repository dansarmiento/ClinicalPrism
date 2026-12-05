"""Evaluation runner, C10 JSONL serializer, Holdout sealing, and 5-ablation orchestrator."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.contracts import AblationEvidenceBundle, AblationId, CacheMode
from engine.orchestrator import (
    OrchestratorAblationConfig,
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    PostgresExecutionBackend,
    SQLGenerationMode,
)
from engine.orchestrator.config import OrchestratorConfig
from engine.orchestrator.llm import OrchestratorLLMClient
from engine.orchestrator.safety_gate import ExecutionBackend
from engine.presentation import NarrativeSynthesisMode, PresentationConfig, PresentationLLMClient
from engine.terminology import ConceptResolver, TerminologyConfig, TerminologyLLMClient
from eval_lab.adjudicator import (
    ArmRunRecord,
    adjudicate_ablation_pair,
    build_pareto_roi_table,
    evaluate_holdout_promotion_gates,
    summarize_champion_variance,
)
from eval_lab.arms import (
    ABLATION_SWITCHBOARD,
    ArmExecutionOutput,
    ArmSpec,
    NaiveILIKEArmRunner,
    build_orchestrator_for_arm,
    get_champion_arm_spec,
    run_a4_arm_a_on_champion_result,
)
from eval_lab.grader import grade_arm_execution
from eval_lab.isolation import (
    REPO_ROOT,
    ManifestStateIsolationController,
    RunIsolationWorkspace,
    check_exemplar_leakage,
    compute_canonical_result_digest,
    compute_file_sha256,
)
from eval_lab.llm_adapter import PlotlyCodegenLLMClient
from eval_lab.schemas import (
    AblationPairComparison,
    BenchmarkSuite,
    ChampionVarianceSummary,
    EvalSplit,
    GradedCaseMetrics,
    HoldoutPromotionReport,
    HoldoutSeal,
    LeakageAuditReport,
    ParetoArmMetrics,
    RunLLMTelemetrySummary,
)

DEFAULT_DEV_BENCHMARK_PATH = REPO_ROOT / "eval_lab" / "dev" / "benchmark_dev.json"
DEFAULT_HOLDOUT_BENCHMARK_PATH = REPO_ROOT / "eval_lab" / "holdout" / "benchmark_holdout.json"
DEFAULT_HOLDOUT_SEAL_PATH = REPO_ROOT / "eval_lab" / "holdout" / "holdout_seal.json"


def load_benchmark_suite(path: Path) -> BenchmarkSuite:
    """Load and strictly validate a Dev or Holdout BenchmarkSuite from disk."""
    return BenchmarkSuite.model_validate_json(path.read_text(encoding="utf-8"))


def create_holdout_seal(
    *,
    holdout_path: Path = DEFAULT_HOLDOUT_BENCHMARK_PATH,
    seal_path: Path = DEFAULT_HOLDOUT_SEAL_PATH,
    manifest_id: str | None = None,
) -> HoldoutSeal:
    """Compute SHA-256 tamper-evident seal for benchmark_holdout.json."""
    suite = load_benchmark_suite(holdout_path)
    if suite.split != EvalSplit.HOLDOUT:
        raise ValueError(f"Expected HOLDOUT suite, got {suite.split.value}.")
    eff_manifest = manifest_id or suite.manifest_id
    if suite.manifest_id != eff_manifest:
        raise ValueError(f"Holdout suite manifest_id '{suite.manifest_id}' != '{eff_manifest}'.")
    digest = compute_file_sha256(holdout_path)
    try:
        relpath = holdout_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        relpath = holdout_path.name
    seal = HoldoutSeal(
        manifest_id=eff_manifest,
        benchmark_relpath=relpath,
        sha256=digest,
        case_count=len(suite.cases),
        sealed_at_utc=datetime.now(UTC).isoformat(),
        sealed=True,
    )
    seal_path.parent.mkdir(parents=True, exist_ok=True)
    seal_path.write_text(seal.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return seal


def verify_holdout_seal(
    *,
    holdout_path: Path = DEFAULT_HOLDOUT_BENCHMARK_PATH,
    seal_path: Path = DEFAULT_HOLDOUT_SEAL_PATH,
) -> HoldoutSeal:
    """Verify benchmark_holdout.json SHA-256 and case count match holdout_seal.json."""
    if not seal_path.exists():
        raise FileNotFoundError(f"Missing Holdout seal file: {seal_path}")
    seal = HoldoutSeal.model_validate_json(seal_path.read_text(encoding="utf-8"))
    suite = load_benchmark_suite(holdout_path)
    actual_sha = compute_file_sha256(holdout_path)
    if actual_sha != seal.sha256:
        raise ValueError(
            f"Holdout seal tamper mismatch: actual '{actual_sha}' != sealed '{seal.sha256}'."
        )
    if len(suite.cases) != seal.case_count:
        raise ValueError(
            f"Holdout case count mismatch: {len(suite.cases)} != sealed {seal.case_count}."
        )
    if suite.manifest_id != seal.manifest_id:
        raise ValueError(
            f"Holdout manifest_id mismatch: '{suite.manifest_id}' != sealed '{seal.manifest_id}'."
        )
    return seal


def write_c10_jsonl(bundles: Sequence[AblationEvidenceBundle], path: Path) -> Path:
    """Serialize frozen C10 AblationEvidenceBundle items to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for bundle in bundles:
            handle.write(bundle.model_dump_json() + "\n")
    return path


def write_graded_metrics_json(
    metrics: Sequence[GradedCaseMetrics],
    path: Path,
    *,
    cache_hits: int = 0,
    cache_misses: int = 0,
    llm_telemetry: RunLLMTelemetrySummary | None = None,
) -> Path:
    """Serialize GradedCaseMetrics sidecar records, cache counts, and LLM telemetry to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "llm_telemetry": llm_telemetry.model_dump(mode="json") if llm_telemetry else None,
        "metrics": [m.model_dump(mode="json") for m in metrics],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _aggregate_run_llm_telemetry(
    outputs: Sequence[ArmExecutionOutput],
) -> RunLLMTelemetrySummary | None:
    """Aggregate per-turn OrchestratorTurnResult.llm_telemetry across an arm pass."""
    model_id: str | None = None
    total_turns = 0
    total_fast = 0
    total_thinking = 0
    escalated_turns = 0
    stage2_fallbacks = 0
    total_fallbacks = 0
    prompt_tokens = 0
    completion_tokens = 0
    saw_llm = False

    for out in outputs:
        turn_res = out.turn_result
        telem = getattr(turn_res, "llm_telemetry", None)
        if telem is not None and telem.calls:
            prompt_tokens += sum(int(c.prompt_tokens) for c in telem.calls)
            completion_tokens += sum(int(c.completion_tokens) for c in telem.calls)
        else:
            prompt_tokens += int(turn_res.prompt_tokens)
            completion_tokens += int(turn_res.completion_tokens)
        if telem is None:
            continue
        has_calls = (
            telem.fast_call_count > 0
            or telem.thinking_call_count > 0
            or telem.guardrail_fallback_count > 0
            or bool(telem.calls)
        )
        if has_calls or telem.model_id is not None:
            saw_llm = True
        if telem.model_id and model_id is None:
            model_id = telem.model_id
        total_turns += 1
        total_fast += int(telem.fast_call_count)
        total_thinking += int(telem.thinking_call_count)
        if telem.thinking_escalated:
            escalated_turns += 1
        total_fallbacks += int(telem.guardrail_fallback_count)
        stage2_fallbacks += sum(
            1
            for call in telem.calls
            if call.stage_name == "stage2_concept_and_state" and call.guardrail_fallback
        )

    if not saw_llm and prompt_tokens == 0 and completion_tokens == 0:
        return None

    return RunLLMTelemetrySummary(
        model_id=model_id,
        total_turns=total_turns,
        total_fast_calls=total_fast,
        total_thinking_calls=total_thinking,
        thinking_escalated_turns=escalated_turns,
        stage2_guardrail_fallback_count=stage2_fallbacks,
        total_guardrail_fallback_count=total_fallbacks,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def read_c10_jsonl(path: Path) -> tuple[AblationEvidenceBundle, ...]:
    """Read and strictly validate C10 AblationEvidenceBundle records from JSONL."""
    bundles: list[AblationEvidenceBundle] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            bundles.append(AblationEvidenceBundle.model_validate_json(line))
    return tuple(bundles)


@dataclass(frozen=True, slots=True)
class BenchmarkVerificationReport:
    """Outcome of verifying benchmark JSON integrity, leakage, and optional live PG18 digests."""

    suite_id: str
    split: EvalSplit
    case_count: int
    leakage_report: LeakageAuditReport
    sql_verified_count: int
    sql_mismatches: tuple[str, ...] = ()


def verify_benchmark_suite(
    suite: BenchmarkSuite,
    *,
    companion_suite: BenchmarkSuite | None = None,
    isolation: ManifestStateIsolationController | None = None,
    backend: ExecutionBackend | None = None,
    verify_live_sql: bool = False,
) -> BenchmarkVerificationReport:
    """Validate manifest lock, zero exemplar leakage, and optionally live PG18 reference SQL."""
    iso = isolation or ManifestStateIsolationController()
    iso.verify_manifest_lock(suite.manifest_id)
    leakage = check_exemplar_leakage(suite, companion_suite=companion_suite)

    sql_verified = 0
    mismatches: list[str] = []
    if verify_live_sql:
        owns_backend = backend is None
        active_backend = backend or PostgresExecutionBackend(OrchestratorConfig())
        try:
            for case in suite.cases:
                if not case.reference_sql:
                    continue
                tab = active_backend.execute_readonly(case.reference_sql, row_limit=50_000)
                sql_verified += 1
                if (
                    case.reference_row_count is not None
                    and tab.row_count != case.reference_row_count
                ):
                    mismatches.append(
                        f"{case.case_id}: row_count {tab.row_count} != {case.reference_row_count}"
                    )
                if case.reference_result_digest is not None:
                    actual_digest = compute_canonical_result_digest(tab.column_names, tab.rows)
                    if actual_digest != case.reference_result_digest:
                        mismatches.append(
                            f"{case.case_id}: digest {actual_digest} != "
                            f"{case.reference_result_digest}"
                        )
        finally:
            if owns_backend and hasattr(active_backend, "close"):
                active_backend.close()

    return BenchmarkVerificationReport(
        suite_id=suite.suite_id,
        split=suite.split,
        case_count=len(suite.cases),
        leakage_report=leakage,
        sql_verified_count=sql_verified,
        sql_mismatches=tuple(mismatches),
    )


@dataclass(frozen=True, slots=True)
class SingleArmRunResult:
    """Completed execution & grading output for one arm on a BenchmarkSuite."""

    arm_spec: ArmSpec
    cache_mode: CacheMode
    repeat_index: int
    bundles: tuple[AblationEvidenceBundle, ...]
    metrics: tuple[GradedCaseMetrics, ...]
    raw_outputs: tuple[ArmExecutionOutput, ...]
    cache_hit_rate: float
    cache_hits: int = 0
    cache_misses: int = 0
    llm_telemetry: RunLLMTelemetrySummary | None = None


class EvaluationRunner:
    """Headless M6 execution engine coordinating isolated Champion & 5-Ablation runs."""

    def __init__(
        self,
        *,
        isolation: ManifestStateIsolationController | None = None,
        backend: ExecutionBackend | None = None,
        concept_resolver: Any | None = None,
        llm_client: OrchestratorLLMClient | None = None,
        presentation_llm_client: PresentationLLMClient | None = None,
        terminology_llm_client: TerminologyLLMClient | None = None,
        plotly_llm_client: PlotlyCodegenLLMClient | None = None,
        presentation_config: PresentationConfig | None = None,
        sql_generation_mode: SQLGenerationMode = SQLGenerationMode.DETERMINISTIC_FIRST,
        local_files_only: bool = True,
    ) -> None:
        self._isolation = isolation or ManifestStateIsolationController()
        self._backend = backend
        self._concept_resolver = concept_resolver
        self._llm_client = llm_client
        self._presentation_llm_client = presentation_llm_client
        self._terminology_llm_client = terminology_llm_client
        self._plotly_llm_client = plotly_llm_client
        if presentation_config is not None:
            self._presentation_config: PresentationConfig | None = presentation_config
        elif presentation_llm_client is not None:
            self._presentation_config = PresentationConfig(
                narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
            )
        else:
            self._presentation_config = None
        self._sql_generation_mode = sql_generation_mode
        self._local_files_only = local_files_only

    def run_arm(
        self,
        suite: BenchmarkSuite,
        *,
        arm_spec: ArmSpec,
        workspace: RunIsolationWorkspace,
        cache_mode: CacheMode = CacheMode.COLD,
        repeat_index: int = 0,
        champion_reference_outputs: Sequence[ArmExecutionOutput] | None = None,
        shared_resolver: Any | None = None,
    ) -> SingleArmRunResult:
        """Execute and grade every case in suite for a single arm without Holdout leakage."""
        self._isolation.verify_manifest_lock(suite.manifest_id)
        self._isolation.reset_chains()

        bundles: list[AblationEvidenceBundle] = []
        metrics: list[GradedCaseMetrics] = []
        outputs: list[ArmExecutionOutput] = []

        # A4 Arm A swaps Block 3 only on frozen Champion Stages 1-5B results
        if arm_spec.ablation_id == AblationId.A4 and arm_spec.use_python_plotly_codegen:
            if champion_reference_outputs is None or len(champion_reference_outputs) != len(
                suite.cases
            ):
                raise ValueError(
                    "A4 Arm A requires aligned champion_reference_outputs from Stages 1-5B."
                )
            for case, champ_out in zip(suite.cases, champion_reference_outputs, strict=True):
                a4_out = run_a4_arm_a_on_champion_result(
                    champ_out.turn_result,
                    user_query=case.user_query,
                    llm_client=self._plotly_llm_client,
                )
                bundle, metric = grade_arm_execution(
                    case=case,
                    output=a4_out,
                    manifest_id=self._isolation.manifest.manifest_id,
                    split=suite.split,
                    cache_mode=cache_mode,
                    repeat_index=repeat_index,
                )
                bundles.append(bundle)
                metrics.append(metric)
                outputs.append(a4_out)
            return SingleArmRunResult(
                arm_spec=arm_spec,
                cache_mode=cache_mode,
                repeat_index=repeat_index,
                bundles=tuple(bundles),
                metrics=tuple(metrics),
                raw_outputs=tuple(outputs),
                cache_hit_rate=0.0,
            )

        if arm_spec.use_naive_ilike:
            runner = NaiveILIKEArmRunner(
                backend=self._backend,
                llm_client=self._llm_client,
                presentation_llm_client=self._presentation_llm_client,
                presentation_config=self._presentation_config,
            )
            try:
                for case in suite.cases:
                    sess_id, _ = self._isolation.session_for_case(
                        case,
                        arm_id=arm_spec.arm_id,
                        repeat_index=repeat_index,
                        cache_mode=cache_mode,
                    )
                    req = OrchestratorTurnRequest(
                        session_id=sess_id,
                        user_query=case.user_query,
                        turn_index=case.turn_index,
                        cache_mode=cache_mode,
                        explicit_operation=case.explicit_operation,
                        target_undo_version=case.target_undo_version,
                    )
                    out = runner.run_turn(req)
                    bundle, metric = grade_arm_execution(
                        case=case,
                        output=out,
                        manifest_id=self._isolation.manifest.manifest_id,
                        split=suite.split,
                        cache_mode=cache_mode,
                        repeat_index=repeat_index,
                    )
                    bundles.append(bundle)
                    metrics.append(metric)
                    outputs.append(out)
            finally:
                runner.close()
            return SingleArmRunResult(
                arm_spec=arm_spec,
                cache_mode=cache_mode,
                repeat_index=repeat_index,
                bundles=tuple(bundles),
                metrics=tuple(metrics),
                raw_outputs=tuple(outputs),
                cache_hit_rate=0.0,
            )

        # Standard orchestrator arm (Champion, A1, A2 Arm B, A3, A5)
        # Share one ConceptResolver + one PostgresExecutionBackend across the arm while
        # preserving strict per-case / per-T4-chain SessionStore isolation.
        owns_resolver = self._concept_resolver is None and shared_resolver is None
        active_resolver = shared_resolver or self._concept_resolver
        if active_resolver is None:
            active_resolver = ConceptResolver(
                manifest=self._isolation.manifest,
                config=TerminologyConfig(cache_path=workspace.phrase_cache_path),
                llm_client=self._terminology_llm_client,
                local_files_only=self._local_files_only,
                fallback_on_llm_error=(self._terminology_llm_client is not None),
            )

        owns_backend = self._backend is None
        active_backend: ExecutionBackend = self._backend or PostgresExecutionBackend(
            OrchestratorConfig(
                ablation=OrchestratorAblationConfig(
                    schema_arm=arm_spec.schema_arm,
                    safety_arm=arm_spec.safety_arm,
                    statistical_arm=arm_spec.statistical_arm,
                    sql_generation_mode=self._sql_generation_mode,
                )
            )
        )

        orch_cache: dict[str, Any] = {}
        try:
            for case in suite.cases:
                sess_id, store = self._isolation.session_for_case(
                    case,
                    arm_id=arm_spec.arm_id,
                    repeat_index=repeat_index,
                    cache_mode=cache_mode,
                )
                store_key = f"{sess_id}"
                if store_key not in orch_cache:
                    orch_cache[store_key] = build_orchestrator_for_arm(
                        arm_spec,
                        phrase_cache_path=workspace.phrase_cache_path,
                        backend=active_backend,
                        session_store=store,
                        concept_resolver=active_resolver,
                        llm_client=self._llm_client,
                        presentation_llm_client=self._presentation_llm_client,
                        terminology_llm_client=self._terminology_llm_client,
                        presentation_config=self._presentation_config,
                        fallback_on_llm_error=(self._terminology_llm_client is not None),
                        sql_generation_mode=self._sql_generation_mode,
                        local_files_only=self._local_files_only,
                    )
                orch = orch_cache[store_key]
                resolver_obj = getattr(orch, "_resolver", None)
                prev_hits = getattr(resolver_obj, "hit_count", 0)
                prev_misses = getattr(resolver_obj, "miss_count", 0)
                req = OrchestratorTurnRequest(
                    session_id=sess_id,
                    user_query=case.user_query,
                    turn_index=case.turn_index,
                    cache_mode=cache_mode,
                    explicit_operation=case.explicit_operation,
                    target_undo_version=case.target_undo_version,
                )
                turn_res: OrchestratorTurnResult = orch.run_turn(req)
                delta_hits = max(0, getattr(resolver_obj, "hit_count", 0) - prev_hits)
                delta_misses = max(0, getattr(resolver_obj, "miss_count", 0) - prev_misses)
                out = ArmExecutionOutput(
                    arm_spec=arm_spec,
                    turn_result=turn_res,
                    cache_hit_count=delta_hits,
                    cache_miss_count=delta_misses,
                )
                bundle, metric = grade_arm_execution(
                    case=case,
                    output=out,
                    manifest_id=self._isolation.manifest.manifest_id,
                    split=suite.split,
                    cache_mode=cache_mode,
                    repeat_index=repeat_index,
                )
                bundles.append(bundle)
                metrics.append(metric)
                outputs.append(out)
        finally:
            for orch in orch_cache.values():
                orch.close()
            if owns_backend and hasattr(active_backend, "close"):
                active_backend.close()
            if owns_resolver and hasattr(active_resolver, "close"):
                active_resolver.close()
            self._isolation.reset_chains()

        total_hits = sum(o.cache_hit_count for o in outputs)
        total_misses = sum(o.cache_miss_count for o in outputs)
        total_lookups = total_hits + total_misses
        hit_rate = (total_hits / total_lookups) if total_lookups > 0 else 0.0
        return SingleArmRunResult(
            arm_spec=arm_spec,
            cache_mode=cache_mode,
            repeat_index=repeat_index,
            bundles=tuple(bundles),
            metrics=tuple(metrics),
            raw_outputs=tuple(outputs),
            cache_hit_rate=hit_rate,
            cache_hits=total_hits,
            cache_misses=total_misses,
            llm_telemetry=_aggregate_run_llm_telemetry(outputs),
        )

    def _build_default_resolver(self, workspace: RunIsolationWorkspace) -> ConceptResolver:
        return ConceptResolver(
            manifest=self._isolation.manifest,
            config=TerminologyConfig(cache_path=workspace.phrase_cache_path),
            llm_client=self._terminology_llm_client,
            local_files_only=self._local_files_only,
            fallback_on_llm_error=(self._terminology_llm_client is not None),
        )

    def run_champion_passes(
        self,
        suite: BenchmarkSuite,
        *,
        workspace: RunIsolationWorkspace,
        repeats: int = 3,
        shared_resolver: Any | None = None,
    ) -> tuple[ChampionVarianceSummary, tuple[SingleArmRunResult, ...]]:
        """Execute Champion repeats (Pass 0 COLD -> Passes 1..N-1 WARM) and return all passes."""
        if repeats < 1:
            raise ValueError("repeats must be >= 1.")
        champ_spec = get_champion_arm_spec(AblationId.A1)
        modes = tuple(CacheMode.COLD if i == 0 else CacheMode.WARM for i in range(repeats))
        owns_resolver = self._concept_resolver is None and shared_resolver is None
        resolver = shared_resolver or self._concept_resolver
        if resolver is None:
            resolver = self._build_default_resolver(workspace)

        pass_runs: list[SingleArmRunResult] = []
        try:
            for idx, mode in enumerate(modes):
                res = self.run_arm(
                    suite,
                    arm_spec=champ_spec,
                    workspace=workspace,
                    cache_mode=mode,
                    repeat_index=idx,
                    shared_resolver=resolver,
                )
                write_c10_jsonl(
                    res.bundles,
                    workspace.artifact_path(f"champion_pass{idx}_{mode.value.lower()}.jsonl"),
                )
                write_graded_metrics_json(
                    res.metrics,
                    workspace.artifact_path(
                        f"champion_pass{idx}_{mode.value.lower()}_metrics.json"
                    ),
                    cache_hits=res.cache_hits,
                    cache_misses=res.cache_misses,
                    llm_telemetry=res.llm_telemetry,
                )
                pass_runs.append(res)
        finally:
            if owns_resolver and hasattr(resolver, "close"):
                resolver.close()

        summary = summarize_champion_variance(
            manifest_id=self._isolation.manifest.manifest_id,
            split=suite.split,
            pass_metrics=[(r.bundles, r.metrics, r.cache_hit_rate) for r in pass_runs],
        )
        workspace.artifact_path("champion_variance_summary.json").write_text(
            summary.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        if any(r.llm_telemetry is not None for r in pass_runs):
            telem_payload = {
                "manifest_id": self._isolation.manifest.manifest_id,
                "split": suite.split.value,
                "passes": [
                    {
                        "repeat_index": r.repeat_index,
                        "cache_mode": r.cache_mode.value,
                        "llm_telemetry": (
                            r.llm_telemetry.model_dump(mode="json") if r.llm_telemetry else None
                        ),
                    }
                    for r in pass_runs
                ],
            }
            workspace.artifact_path("champion_llm_telemetry.json").write_text(
                json.dumps(telem_payload, indent=2) + "\n",
                encoding="utf-8",
            )
        return summary, tuple(pass_runs)

    def run_champion_3x(
        self,
        suite: BenchmarkSuite,
        *,
        workspace: RunIsolationWorkspace,
        repeats: int = 3,
        shared_resolver: Any | None = None,
    ) -> tuple[ChampionVarianceSummary, SingleArmRunResult, SingleArmRunResult]:
        """Execute Champion repeats (Pass 1 COLD -> Passes 2..N WARM)."""
        summary, pass_runs = self.run_champion_passes(
            suite,
            workspace=workspace,
            repeats=repeats,
            shared_resolver=shared_resolver,
        )
        return summary, pass_runs[0], pass_runs[-1]

    def run_5_ablations(
        self,
        suite: BenchmarkSuite,
        *,
        workspace: RunIsolationWorkspace,
        order: Sequence[AblationId] = (
            AblationId.A1,
            AblationId.A2,
            AblationId.A3,
            AblationId.A5,
            AblationId.A4,
        ),
        champion_cold: SingleArmRunResult | None = None,
        champion_warm: SingleArmRunResult | None = None,
    ) -> tuple[tuple[AblationPairComparison, ...], tuple[ParetoArmMetrics, ...]]:
        """Execute all 5 single-factor ablations and produce paired adjudication + Pareto ROI."""
        owns_resolver = self._concept_resolver is None
        resolver = self._concept_resolver
        if resolver is None:
            resolver = self._build_default_resolver(workspace)

        try:
            if champion_cold is None:
                _, champion_cold, champion_warm = self.run_champion_3x(
                    suite,
                    workspace=workspace,
                    shared_resolver=resolver,
                )

            comparisons: list[AblationPairComparison] = []
            arm_records: list[ArmRunRecord] = [
                ArmRunRecord(
                    bundles=champion_cold.bundles,
                    metrics=champion_cold.metrics,
                    warm_latencies_ms=[
                        float(m.total_latency_ms)
                        for m in (champion_warm.metrics if champion_warm else ())
                    ],
                )
            ]

            for abl_id in order:
                for spec in ABLATION_SWITCHBOARD[abl_id]:
                    if spec.is_champion_arm:
                        continue
                    res = self.run_arm(
                        suite,
                        arm_spec=spec,
                        workspace=workspace,
                        cache_mode=CacheMode.COLD,
                        repeat_index=0,
                        champion_reference_outputs=champion_cold.raw_outputs,
                        shared_resolver=resolver,
                    )
                    write_c10_jsonl(
                        res.bundles,
                        workspace.artifact_path(f"{spec.arm_id.lower()}.jsonl"),
                    )
                    write_graded_metrics_json(
                        res.metrics,
                        workspace.artifact_path(f"{spec.arm_id.lower()}_metrics.json"),
                        cache_hits=res.cache_hits,
                        cache_misses=res.cache_misses,
                        llm_telemetry=res.llm_telemetry,
                    )
                    # Tag champion bundles with matching AblationId for clean paired comparison
                    tagged_champ_bundles = tuple(
                        b.model_copy(
                            update={
                                "ablation_id": abl_id,
                                "arm_id": get_champion_arm_spec(abl_id).arm_id,
                            }
                        )
                        for b in champion_cold.bundles
                    )
                    tagged_champ_metrics = tuple(
                        m.model_copy(
                            update={
                                "ablation_id": abl_id,
                                "arm_id": get_champion_arm_spec(abl_id).arm_id,
                            }
                        )
                        for m in champion_cold.metrics
                    )
                    comp = adjudicate_ablation_pair(
                        champion_bundles=tagged_champ_bundles,
                        champion_metrics=tagged_champ_metrics,
                        baseline_bundles=res.bundles,
                        baseline_metrics=res.metrics,
                    )
                    comparisons.append(comp)
                    arm_records.append(ArmRunRecord(bundles=res.bundles, metrics=res.metrics))
        finally:
            if owns_resolver and hasattr(resolver, "close"):
                resolver.close()

        pareto = build_pareto_roi_table(arm_records)
        adj_payload = {
            "manifest_id": self._isolation.manifest.manifest_id,
            "split": suite.split.value,
            "comparisons": [c.model_dump(mode="json") for c in comparisons],
            "pareto_roi": [p.model_dump(mode="json") for p in pareto],
        }
        workspace.artifact_path("ablation_adjudication.json").write_text(
            json.dumps(adj_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        return tuple(comparisons), pareto

    def run_holdout_promotion_audit(
        self,
        *,
        holdout_path: Path = DEFAULT_HOLDOUT_BENCHMARK_PATH,
        seal_path: Path = DEFAULT_HOLDOUT_SEAL_PATH,
        workspace: RunIsolationWorkspace,
        unseal_holdout: bool = False,
        confirm_single_unseal: bool = False,
        dev_ex_rate: float | None = None,
        adr_retest_ref: str | None = None,
        audit_ledger_path: Path | None = None,
    ) -> HoldoutPromotionReport:
        """Controlled single-unseal Holdout Go/No-Go audit with pre/post SHA-256 verification."""
        if not (unseal_holdout and confirm_single_unseal):
            raise PermissionError(
                "Holdout execution is locked. Both --unseal-holdout and --confirm-single-unseal "
                "are required strictly after Phase 3 Dev freeze."
            )

        ledger_path = audit_ledger_path or (workspace.run_dir.parent / "holdout_unseal_audit.jsonl")
        if (
            ledger_path.exists()
            and ledger_path.read_text(encoding="utf-8").strip()
            and not (adr_retest_ref and adr_retest_ref.strip())
        ):
            raise PermissionError(
                "Holdout has already been unsealed previously in "
                f"'{ledger_path}'. Subsequent Holdout runs require --adr-retest-ref."
            )

        seal = verify_holdout_seal(holdout_path=holdout_path, seal_path=seal_path)
        suite = load_benchmark_suite(holdout_path)
        if suite.split != EvalSplit.HOLDOUT:
            raise ValueError(f"Expected HOLDOUT split, got {suite.split.value}.")

        owns_resolver = self._concept_resolver is None
        resolver = self._concept_resolver
        if resolver is None:
            resolver = self._build_default_resolver(workspace)

        champ_spec = get_champion_arm_spec(AblationId.A1)
        try:
            cold_run = self.run_arm(
                suite,
                arm_spec=champ_spec,
                workspace=workspace,
                cache_mode=CacheMode.COLD,
                repeat_index=0,
                shared_resolver=resolver,
            )
            warm_pop_run = self.run_arm(
                suite,
                arm_spec=champ_spec,
                workspace=workspace,
                cache_mode=CacheMode.WARM,
                repeat_index=1,
                shared_resolver=resolver,
            )
            warm_steady_run = self.run_arm(
                suite,
                arm_spec=champ_spec,
                workspace=workspace,
                cache_mode=CacheMode.WARM,
                repeat_index=2,
                shared_resolver=resolver,
            )
        finally:
            if owns_resolver and hasattr(resolver, "close"):
                resolver.close()

        write_c10_jsonl(cold_run.bundles, workspace.artifact_path("holdout_cold.jsonl"))
        write_c10_jsonl(
            warm_pop_run.bundles, workspace.artifact_path("holdout_warm_populate.jsonl")
        )
        write_c10_jsonl(warm_steady_run.bundles, workspace.artifact_path("holdout_warm.jsonl"))

        # Re-verify seal integrity post-execution and append to immutable unseal ledger
        verify_holdout_seal(holdout_path=holdout_path, seal_path=seal_path)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        audit_entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "run_id": workspace.run_id,
            "sha256": seal.sha256,
            "manifest_id": self._isolation.manifest.manifest_id,
            "adr_retest_ref": adr_retest_ref,
        }
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(audit_entry, sort_keys=True) + "\n")

        report = evaluate_holdout_promotion_gates(
            manifest_id=self._isolation.manifest.manifest_id,
            holdout_bundles=cold_run.bundles,
            holdout_metrics=cold_run.metrics,
            cold_latencies_ms=[float(m.total_latency_ms) for m in cold_run.metrics],
            warm_populate_latencies_ms=[float(m.total_latency_ms) for m in warm_pop_run.metrics],
            warm_latencies_ms=[float(m.total_latency_ms) for m in warm_steady_run.metrics],
            warm_cache_hit_rate=warm_steady_run.cache_hit_rate,
            dev_ex_rate=dev_ex_rate,
            cases=suite.cases,
        )
        workspace.artifact_path("holdout_promotion_report.json").write_text(
            report.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        return report


__all__ = [
    "BenchmarkVerificationReport",
    "DEFAULT_DEV_BENCHMARK_PATH",
    "DEFAULT_HOLDOUT_BENCHMARK_PATH",
    "DEFAULT_HOLDOUT_SEAL_PATH",
    "EvaluationRunner",
    "SingleArmRunResult",
    "create_holdout_seal",
    "load_benchmark_suite",
    "read_c10_jsonl",
    "verify_benchmark_suite",
    "verify_holdout_seal",
    "write_c10_jsonl",
]
