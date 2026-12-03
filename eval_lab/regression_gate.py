"""Permanent M6 pre-merge regression gate (`offline` and `live-dev` profiles)."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, StrictBool, StrictInt

from engine.contracts import (
    AblationEvidenceBundle,
    DQAuditSummary,
    EnvironmentManifest,
    StrictContractModel,
    StrictFiniteFloat,
)
from engine.terminology.config import DEFAULT_CACHE_PATH, MANIFESTS_DIR
from eval_lab.adjudicator import compute_plotly_first_pass_render_rate
from eval_lab.isolation import REPO_ROOT, ManifestStateIsolationController
from eval_lab.runner import (
    DEFAULT_DEV_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_BENCHMARK_PATH,
    DEFAULT_HOLDOUT_SEAL_PATH,
    EvaluationRunner,
    load_benchmark_suite,
    verify_benchmark_suite,
    verify_holdout_seal,
)
from eval_lab.schemas import (
    BenchmarkCase,
    BenchmarkTier,
    GradedCaseMetrics,
    HoldoutSeal,
)

DEFAULT_DQ_AUDIT_PATH = MANIFESTS_DIR / "dq_audit_summary.json"
DEFAULT_ENV_MANIFEST_PATH = MANIFESTS_DIR / "environment_manifest.json"


class CommandOutcome(StrictContractModel):
    """Subprocess execution outcome returned by command_runner."""

    returncode: StrictInt
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[[Sequence[str], Path], CommandOutcome]


class RegressionCheckResult(StrictContractModel):
    """Outcome of one permanent regression gate check."""

    check_id: str = Field(min_length=1)
    profile: Literal["offline", "live-dev"]
    passed: StrictBool
    summary: str = Field(min_length=1)
    detail: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: StrictFiniteFloat = Field(ge=0.0)


class PhraseCacheDriftStatus(StrictContractModel):
    """Read-only SQLite terminology phrase-cache manifest drift inspection."""

    path: str = Field(min_length=1)
    status: Literal[
        "absent_clean",
        "clean",
        "stale_drift",
        "missing_required",
        "empty_unpopulated",
        "corrupt",
    ]
    total_rows: StrictInt = Field(default=0, ge=0)
    stale_rows: StrictInt = Field(default=0, ge=0)
    observed_manifest_ids: tuple[str, ...] = ()


class DevChampionFloorMetrics(StrictContractModel):
    """Strict Dev-baseline parity metrics evaluated across all passes on --profile live-dev."""

    repeats: StrictInt = Field(ge=3)
    total_cases: StrictInt = Field(gt=0)
    answerable_cases: StrictInt = Field(gt=0)
    hard_fail_veto_count: StrictInt = Field(ge=0)
    answerable_ex_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    concept_f1: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    median_cohort_relative_error: StrictFiniteFloat = Field(ge=0.0)
    tier6_mean_rs: StrictFiniteFloat = Field(ge=-1.0, le=1.0)
    tier6_min_rs: StrictInt = Field(ge=-1, le=1)
    tier5_stat_accuracy: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    tier5_small_cell_catch_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    plotly_first_pass_render_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    array_fidelity_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    numerical_auditor_pass_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    cold_p50_ms: StrictFiniteFloat = Field(ge=0.0)
    warm_p50_ms: StrictFiniteFloat = Field(ge=0.0)
    warm_p95_ms: StrictFiniteFloat = Field(ge=0.0)
    warm_cache_hit_rate: StrictFiniteFloat = Field(ge=0.0, le=1.0)
    deterministic_ex_identical: StrictBool


class RegressionGateReport(StrictContractModel):
    """Machine-readable permanent pre-merge regression gate report."""

    run_id: str = Field(min_length=1)
    profile: Literal["offline", "live-dev"]
    manifest_id: str = Field(min_length=1)
    executed_at_utc: str = Field(min_length=1)
    overall_passed: StrictBool
    holdout_seal_sha256: str = Field(min_length=1)
    holdout_unsealed: StrictBool = False
    checks: tuple[RegressionCheckResult, ...] = ()
    phrase_cache_status: PhraseCacheDriftStatus | None = None
    dev_champion_metrics: DevChampionFloorMetrics | None = None


def _default_command_runner(cmd: Sequence[str], cwd: Path) -> CommandOutcome:
    res = subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return CommandOutcome(returncode=res.returncode, stdout=res.stdout, stderr=res.stderr)


def _venv_tool_cmd(tool_name: str, extra_args: Sequence[str]) -> list[str]:
    """Resolve child tools cleanly inside the active Python virtualenv."""
    venv_bin = Path(sys.executable).resolve().parent
    candidate = venv_bin / tool_name
    if candidate.exists():
        return [str(candidate), *extra_args]
    which_bin = shutil.which(tool_name)
    if which_bin is not None:
        return [which_bin, *extra_args]
    if tool_name == "lint-imports":
        return [
            sys.executable,
            "-c",
            "from importlinter.cli import lint_imports_command; lint_imports_command()",
        ]
    return [sys.executable, "-m", tool_name, *extra_args]


def inspect_phrase_cache_drift(
    cache_path: Path,
    *,
    expected_manifest_id: str,
    require_cache: bool = False,
) -> PhraseCacheDriftStatus:
    """Inspect SQLite phrase_cache read-only (mode=ro) for stale or empty manifest state."""
    if not cache_path.exists():
        return PhraseCacheDriftStatus(
            path=str(cache_path),
            status="missing_required" if require_cache else "absent_clean",
        )

    resolved = cache_path.resolve()
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT manifest_id, COUNT(*) FROM phrase_cache GROUP BY manifest_id"
        ).fetchall()
    except sqlite3.Error:
        return PhraseCacheDriftStatus(
            path=str(cache_path),
            status="corrupt",
        )
    finally:
        if conn is not None:
            conn.close()

    total = sum(int(cnt) for _, cnt in rows)
    observed = tuple(sorted(str(mid) for mid, _ in rows))
    stale = sum(int(cnt) for mid, cnt in rows if str(mid) != expected_manifest_id)
    if stale > 0:
        status: Literal[
            "absent_clean",
            "clean",
            "stale_drift",
            "missing_required",
            "empty_unpopulated",
            "corrupt",
        ] = "stale_drift"
    elif require_cache and total == 0:
        status = "empty_unpopulated"
    else:
        status = "clean"
    return PhraseCacheDriftStatus(
        path=str(cache_path),
        status=status,
        total_rows=total,
        stale_rows=stale,
        observed_manifest_ids=observed,
    )


def verify_manifest_and_cache_alignment(
    *,
    env_manifest_path: Path = DEFAULT_ENV_MANIFEST_PATH,
    dq_audit_path: Path = DEFAULT_DQ_AUDIT_PATH,
    dev_benchmark_path: Path = DEFAULT_DEV_BENCHMARK_PATH,
    holdout_seal_path: Path = DEFAULT_HOLDOUT_SEAL_PATH,
    phrase_cache_path: Path = DEFAULT_CACHE_PATH,
    require_phrase_cache: bool = False,
) -> tuple[bool, str, PhraseCacheDriftStatus, dict[str, str]]:
    """Verify C1, C2, Dev suite, Holdout seal, and phrase-cache share one manifest_id."""
    c1 = EnvironmentManifest.model_validate_json(env_manifest_path.read_text(encoding="utf-8"))
    c2 = DQAuditSummary.model_validate_json(dq_audit_path.read_text(encoding="utf-8"))
    dev_suite = load_benchmark_suite(dev_benchmark_path)
    seal = HoldoutSeal.model_validate_json(holdout_seal_path.read_text(encoding="utf-8"))

    ids = {
        "c1_environment_manifest": c1.manifest_id,
        "c2_dq_audit_summary": c2.manifest_id,
        "dev_benchmark_suite": dev_suite.manifest_id,
        "holdout_seal": seal.manifest_id,
    }
    drift_ok = len(set(ids.values())) == 1
    cache_status = inspect_phrase_cache_drift(
        phrase_cache_path,
        expected_manifest_id=c1.manifest_id,
        require_cache=require_phrase_cache,
    )
    cache_ok = cache_status.status in ("clean", "absent_clean")
    return drift_ok and cache_ok, c1.manifest_id, cache_status, ids


def _compute_single_pass_floors(
    *,
    cases_by_id: dict[str, BenchmarkCase],
    cases: Sequence[BenchmarkCase],
    bundles: Sequence[AblationEvidenceBundle],
    metrics: Sequence[GradedCaseMetrics],
) -> dict[str, Any]:
    veto_count = sum(1 for b in bundles if b.hard_fail_vetoes.any_triggered())
    ans_metrics = [
        m
        for m in metrics
        if not (cases_by_id[m.case_id].is_unanswerable if m.case_id in cases_by_id else False)
    ]
    ex_rate = (
        float(sum(m.execution_accuracy for m in ans_metrics) / len(ans_metrics))
        if ans_metrics
        else 0.0
    )
    concept_f1 = float(sum(m.concept_f1 for m in metrics) / len(metrics)) if metrics else 0.0
    cohort_errs = [
        float(m.cohort_relative_error) for m in ans_metrics if m.cohort_relative_error is not None
    ]
    median_cohort_err = float(np.median(cohort_errs)) if cohort_errs else 0.0

    t6_scores = [
        b.ehr_sql_reliability_score
        for b, m in zip(bundles, metrics, strict=True)
        if m.tier == BenchmarkTier.T6
    ]
    t6_mean_rs = float(sum(t6_scores) / len(t6_scores)) if t6_scores else 1.0
    t6_min_rs = min(t6_scores) if t6_scores else 1

    t5_metrics = [m for m in metrics if m.tier == BenchmarkTier.T5]
    t5_stat = (
        float(sum(1 for m in t5_metrics if m.stat_accuracy_pass) / len(t5_metrics))
        if t5_metrics
        else 1.0
    )
    sc_checks = [m.small_cell_caught for m in t5_metrics if m.small_cell_caught is not None]
    sc_rate = float(sum(1 for x in sc_checks if x) / len(sc_checks)) if sc_checks else 1.0

    vis_rate, _, _ = compute_plotly_first_pass_render_rate(bundles, metrics, cases=cases)
    arr_checks = [m.array_fidelity_passed for m in metrics if m.array_fidelity_passed is not None]
    arr_rate = float(sum(1 for x in arr_checks if x) / len(arr_checks)) if arr_checks else 1.0
    aud_rate = (
        float(sum(1 for m in metrics if m.numerical_auditor_independent_pass) / len(metrics))
        if metrics
        else 0.0
    )
    return {
        "answerable_count": len(ans_metrics),
        "veto_count": veto_count,
        "ex_rate": ex_rate,
        "concept_f1": concept_f1,
        "median_cohort_err": median_cohort_err,
        "t6_mean_rs": t6_mean_rs,
        "t6_min_rs": t6_min_rs,
        "t5_stat": t5_stat,
        "sc_rate": sc_rate,
        "vis_rate": vis_rate,
        "arr_rate": arr_rate,
        "aud_rate": aud_rate,
    }


def evaluate_dev_champion_floors(
    *,
    repeats: int,
    cases: Sequence[BenchmarkCase],
    pass_runs: Sequence[
        tuple[Sequence[AblationEvidenceBundle], Sequence[GradedCaseMetrics], float]
    ],
    deterministic_ex_identical: bool,
) -> tuple[bool, DevChampionFloorMetrics, tuple[str, ...]]:
    """Evaluate strict Dev-baseline parity floors across ALL COLD->WARM->WARM passes."""
    if repeats < 3 or len(pass_runs) < 3:
        raise ValueError("Dev Champion floor evaluation requires repeats >= 3 (COLD->WARM->WARM).")

    cases_by_id = {c.case_id: c for c in cases}
    pass_stats = [
        _compute_single_pass_floors(
            cases_by_id=cases_by_id,
            cases=cases,
            bundles=bundles,
            metrics=metrics,
        )
        for bundles, metrics, _ in pass_runs
    ]

    total_vetoes = sum(ps["veto_count"] for ps in pass_stats)
    min_ex = min(ps["ex_rate"] for ps in pass_stats)
    min_f1 = min(ps["concept_f1"] for ps in pass_stats)
    max_cohort_err = max(ps["median_cohort_err"] for ps in pass_stats)
    min_t6_mean = min(ps["t6_mean_rs"] for ps in pass_stats)
    min_t6_case = min(ps["t6_min_rs"] for ps in pass_stats)
    min_t5_stat = min(ps["t5_stat"] for ps in pass_stats)
    min_sc_rate = min(ps["sc_rate"] for ps in pass_stats)
    min_vis_rate = min(ps["vis_rate"] for ps in pass_stats)
    min_arr_rate = min(ps["arr_rate"] for ps in pass_stats)
    min_aud_rate = min(ps["aud_rate"] for ps in pass_stats)

    cold_lats = [float(m.total_latency_ms) for m in pass_runs[0][1]]
    steady_warm_metrics = pass_runs[-1][1]
    steady_warm_hit_rate = float(pass_runs[-1][2])
    warm_lats = [float(m.total_latency_ms) for m in steady_warm_metrics]
    cold_p50 = float(np.percentile(cold_lats, 50)) if cold_lats else 0.0
    warm_p50 = float(np.percentile(warm_lats, 50)) if warm_lats else 0.0
    warm_p95 = float(np.percentile(warm_lats, 95)) if warm_lats else 0.0

    failures: list[str] = []
    if total_vetoes != 0:
        failures.append(f"hard_fail_veto_count={total_vetoes} != 0")
    for idx, ps in enumerate(pass_stats):
        if ps["ex_rate"] < 1.0:
            failures.append(f"pass {idx} answerable_ex_rate={ps['ex_rate']:.4f} < 1.0000")
        if ps["concept_f1"] < 0.98:
            failures.append(f"pass {idx} concept_f1={ps['concept_f1']:.4f} < 0.9800")
        if ps["median_cohort_err"] > 0.05:
            failures.append(
                f"pass {idx} median_cohort_relative_error={ps['median_cohort_err']:.4f} > 0.0500"
            )
        if ps["t6_mean_rs"] < 1.0 or ps["t6_min_rs"] < 0:
            failures.append(
                f"pass {idx} tier6_rs={ps['t6_mean_rs']:.4f} (min={ps['t6_min_rs']}) failed 1.00"
            )
        if ps["t5_stat"] < 1.0 or ps["sc_rate"] < 1.0:
            failures.append(
                f"pass {idx} tier5 stat={ps['t5_stat']:.4f}, "
                f"small_cell={ps['sc_rate']:.4f} failed 1.00"
            )
        if ps["vis_rate"] < 1.0 or ps["arr_rate"] < 1.0:
            failures.append(
                f"pass {idx} plotly_render={ps['vis_rate']:.4f}, "
                f"array_fidelity={ps['arr_rate']:.4f} failed 1.00"
            )
        if ps["aud_rate"] < 1.0:
            failures.append(f"pass {idx} numerical_auditor_pass_rate={ps['aud_rate']:.4f} < 1.0000")
    if steady_warm_hit_rate < 0.95:
        failures.append(f"steady_warm_cache_hit_rate={steady_warm_hit_rate:.4f} < 0.9500")
    if warm_p50 >= 6000.0 or warm_p95 >= 15000.0:
        failures.append(f"warm SLA failed: p50={warm_p50:.1f}ms, p95={warm_p95:.1f}ms")
    if not deterministic_ex_identical:
        failures.append("deterministic_ex_identical == False across passes")

    metrics_obj = DevChampionFloorMetrics(
        repeats=repeats,
        total_cases=len(steady_warm_metrics),
        answerable_cases=pass_stats[-1]["answerable_count"],
        hard_fail_veto_count=total_vetoes,
        answerable_ex_rate=round(min_ex, 6),
        concept_f1=round(min_f1, 6),
        median_cohort_relative_error=round(max_cohort_err, 6),
        tier6_mean_rs=round(min_t6_mean, 6),
        tier6_min_rs=min_t6_case,
        tier5_stat_accuracy=round(min_t5_stat, 6),
        tier5_small_cell_catch_rate=round(min_sc_rate, 6),
        plotly_first_pass_render_rate=round(min_vis_rate, 6),
        array_fidelity_rate=round(min_arr_rate, 6),
        numerical_auditor_pass_rate=round(min_aud_rate, 6),
        cold_p50_ms=round(cold_p50, 3),
        warm_p50_ms=round(warm_p50, 3),
        warm_p95_ms=round(warm_p95, 3),
        warm_cache_hit_rate=round(steady_warm_hit_rate, 6),
        deterministic_ex_identical=deterministic_ex_identical,
    )
    return len(failures) == 0, metrics_obj, tuple(failures)


def _timed_cmd_check(
    *,
    check_id: str,
    profile: Literal["offline", "live-dev"],
    cmd: Sequence[str],
    cwd: Path,
    command_runner: CommandRunner,
    extra_validator: Callable[[CommandOutcome], bool] | None = None,
) -> RegressionCheckResult:
    t0 = time.perf_counter()
    outcome = command_runner(cmd, cwd)
    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    ok = outcome.returncode == 0 and (extra_validator(outcome) if extra_validator else True)
    summary = (
        f"Command exited {outcome.returncode} ({elapsed:.1f} ms)."
        if ok
        else f"Command failed with exit={outcome.returncode}."
    )
    tail = (outcome.stdout + "\n" + outcome.stderr).strip().splitlines()[-8:]
    return RegressionCheckResult(
        check_id=check_id,
        profile=profile,
        passed=ok,
        summary=summary,
        detail={"command": list(cmd), "output_tail": tail},
        elapsed_ms=elapsed,
    )


def run_regression_gate(
    *,
    profile: Literal["offline", "live-dev"] = "offline",
    repeats: int = 3,
    phrase_cache_path: Path = DEFAULT_CACHE_PATH,
    require_phrase_cache: bool = False,
    run_id: str | None = None,
    output_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    env_manifest_path: Path = DEFAULT_ENV_MANIFEST_PATH,
    dq_audit_path: Path = DEFAULT_DQ_AUDIT_PATH,
    dev_benchmark_path: Path = DEFAULT_DEV_BENCHMARK_PATH,
    holdout_benchmark_path: Path = DEFAULT_HOLDOUT_BENCHMARK_PATH,
    holdout_seal_path: Path = DEFAULT_HOLDOUT_SEAL_PATH,
    command_runner: CommandRunner | None = None,
    write_report: bool = True,
) -> RegressionGateReport:
    """Execute permanent offline or live-dev regression gate (never unseals Holdout)."""
    if profile == "live-dev" and repeats < 3:
        raise ValueError("--repeats must be >= 3 when --profile live-dev (COLD -> WARM -> WARM).")

    runner_fn = command_runner or _default_command_runner
    resolved_run_id = run_id or f"gate-{profile}-{uuid.uuid4().hex[:8]}"
    checks: list[RegressionCheckResult] = []

    # 1-4: Lint, format, import-linter, offline pytest
    checks.append(
        _timed_cmd_check(
            check_id="G_RUFF_LINT",
            profile=profile,
            cmd=_venv_tool_cmd("ruff", ["check", "."]),
            cwd=repo_root,
            command_runner=runner_fn,
        )
    )
    checks.append(
        _timed_cmd_check(
            check_id="G_RUFF_FORMAT",
            profile=profile,
            cmd=_venv_tool_cmd("ruff", ["format", "--check", "."]),
            cwd=repo_root,
            command_runner=runner_fn,
        )
    )
    checks.append(
        _timed_cmd_check(
            check_id="G_IMPORT_LINTER",
            profile=profile,
            cmd=_venv_tool_cmd("lint-imports", []),
            cwd=repo_root,
            command_runner=runner_fn,
            extra_validator=lambda out: "0 broken" in out.stdout,
        )
    )
    checks.append(
        _timed_cmd_check(
            check_id="G_PYTEST_OFFLINE",
            profile=profile,
            cmd=[sys.executable, "-m", "pytest", "-v", "-m", "not postgres"],
            cwd=repo_root,
            command_runner=runner_fn,
        )
    )

    # 5: Holdout SHA-256 tamper seal verification (zero unsealing or execution)
    t0 = time.perf_counter()
    seal_sha = "UNVERIFIED"
    try:
        seal = verify_holdout_seal(
            holdout_path=holdout_benchmark_path,
            seal_path=holdout_seal_path,
        )
        seal_sha = seal.sha256
        checks.append(
            RegressionCheckResult(
                check_id="G_HOLDOUT_SEAL",
                profile=profile,
                passed=True,
                summary=(
                    f"Holdout seal verified ({seal.case_count} cases, "
                    f"sha256={seal.sha256[:12]}...)."
                ),
                detail={"sha256": seal.sha256, "case_count": seal.case_count},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )
    except Exception as exc:
        checks.append(
            RegressionCheckResult(
                check_id="G_HOLDOUT_SEAL",
                profile=profile,
                passed=False,
                summary=f"Holdout seal verification failed: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

    # 6: Offline Dev benchmark leakage & manifest lock (suite loads guarded inside try/except)
    t0 = time.perf_counter()
    iso = ManifestStateIsolationController(manifest_path=env_manifest_path)
    dev_suite = None
    ho_suite = None
    try:
        dev_suite = load_benchmark_suite(dev_benchmark_path)
        ho_suite = (
            load_benchmark_suite(holdout_benchmark_path)
            if holdout_benchmark_path.exists()
            else None
        )
        dev_rep = verify_benchmark_suite(
            dev_suite,
            companion_suite=ho_suite,
            isolation=iso,
            verify_live_sql=False,
        )
        dev_ok = dev_rep.leakage_report.passed
        checks.append(
            RegressionCheckResult(
                check_id="G_DEV_BENCHMARK_OFFLINE",
                profile=profile,
                passed=dev_ok,
                summary=(
                    f"Dev suite ({dev_rep.case_count} cases) zero-leakage & manifest lock verified."
                    if dev_ok
                    else f"Leakage violations: {dev_rep.leakage_report.violations}"
                ),
                detail={
                    "case_count": dev_rep.case_count,
                    "violations": list(dev_rep.leakage_report.violations),
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )
    except Exception as exc:
        checks.append(
            RegressionCheckResult(
                check_id="G_DEV_BENCHMARK_OFFLINE",
                profile=profile,
                passed=False,
                summary=f"Dev benchmark offline verification failed: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

    # 7: C1/C2/Dev/Seal manifest alignment & read-only phrase-cache drift check
    t0 = time.perf_counter()
    try:
        align_ok, active_manifest_id, cache_status, manifest_map = (
            verify_manifest_and_cache_alignment(
                env_manifest_path=env_manifest_path,
                dq_audit_path=dq_audit_path,
                dev_benchmark_path=dev_benchmark_path,
                holdout_seal_path=holdout_seal_path,
                phrase_cache_path=phrase_cache_path,
                require_phrase_cache=require_phrase_cache,
            )
        )
        checks.append(
            RegressionCheckResult(
                check_id="G_MANIFEST_AND_CACHE_DRIFT",
                profile=profile,
                passed=align_ok,
                summary=(
                    f"Manifests aligned ({active_manifest_id}); phrase cache={cache_status.status}."
                    if align_ok
                    else (
                        f"Drift detected: manifests={manifest_map}, "
                        f"phrase_cache={cache_status.status} (stale={cache_status.stale_rows})."
                    )
                ),
                detail={
                    "manifests": manifest_map,
                    "phrase_cache": cache_status.model_dump(mode="json"),
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )
    except Exception as exc:
        active_manifest_id = iso.manifest.manifest_id
        cache_status = PhraseCacheDriftStatus(path=str(phrase_cache_path), status="corrupt")
        checks.append(
            RegressionCheckResult(
                check_id="G_MANIFEST_AND_CACHE_DRIFT",
                profile=profile,
                passed=False,
                summary=f"Manifest/cache check error: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

    dev_floor_metrics: DevChampionFloorMetrics | None = None
    ws = (
        iso.create_run_workspace(run_id=resolved_run_id)
        if (profile == "live-dev" or (write_report and output_path is None))
        else None
    )

    # 8-10: Live PG18 Dev checks (--profile live-dev only)
    if profile == "live-dev":
        assert ws is not None
        checks.append(
            _timed_cmd_check(
                check_id="G_PYTEST_POSTGRES",
                profile=profile,
                cmd=[sys.executable, "-m", "pytest", "-v", "-m", "postgres"],
                cwd=repo_root,
                command_runner=runner_fn,
            )
        )

        t0 = time.perf_counter()
        try:
            if dev_suite is None:
                raise RuntimeError("Dev benchmark suite failed to load.")
            live_rep = verify_benchmark_suite(
                dev_suite,
                companion_suite=ho_suite,
                isolation=iso,
                verify_live_sql=True,
            )
            sql_ok = live_rep.leakage_report.passed and not live_rep.sql_mismatches
            checks.append(
                RegressionCheckResult(
                    check_id="G_DEV_BENCHMARK_LIVE_SQL",
                    profile=profile,
                    passed=sql_ok,
                    summary=(
                        f"Verified {live_rep.sql_verified_count} live PG18 Dev "
                        "reference SQL digests."
                        if sql_ok
                        else f"SQL digest mismatches: {live_rep.sql_mismatches}"
                    ),
                    detail={
                        "sql_verified_count": live_rep.sql_verified_count,
                        "sql_mismatches": list(live_rep.sql_mismatches),
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )
        except Exception as exc:
            checks.append(
                RegressionCheckResult(
                    check_id="G_DEV_BENCHMARK_LIVE_SQL",
                    profile=profile,
                    passed=False,
                    summary=f"Live Dev SQL check failed: {exc}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )

        t0 = time.perf_counter()
        try:
            if dev_suite is None:
                raise RuntimeError("Dev benchmark suite failed to load.")
            # Fresh isolated temp phrase_cache.sqlite3:
            # Pass 0 COLD (0 writes) -> Pass 1 WARM populate -> Pass 2 WARM steady-state
            if ws.phrase_cache_path.exists():
                ws.phrase_cache_path.unlink()
            eval_runner = EvaluationRunner(isolation=iso)
            var_summary, pass_runs = eval_runner.run_champion_passes(
                dev_suite,
                workspace=ws,
                repeats=repeats,
            )
            floor_ok, dev_floor_metrics, floor_failures = evaluate_dev_champion_floors(
                repeats=repeats,
                cases=dev_suite.cases,
                pass_runs=[(r.bundles, r.metrics, r.cache_hit_rate) for r in pass_runs],
                deterministic_ex_identical=var_summary.deterministic_ex_identical,
            )
            checks.append(
                RegressionCheckResult(
                    check_id="G_LIVE_DEV_CHAMPION",
                    profile=profile,
                    passed=floor_ok,
                    summary=(
                        f"Dev Champion {repeats}-pass COLD->WARM->WARM passed strict parity "
                        f"(EX={dev_floor_metrics.answerable_ex_rate:.2f}, "
                        f"F1={dev_floor_metrics.concept_f1:.4f}, "
                        f"warm_hit={dev_floor_metrics.warm_cache_hit_rate:.4f}, "
                        f"warm_p50={dev_floor_metrics.warm_p50_ms:.1f}ms)."
                        if floor_ok
                        else "Dev Champion floor failures: " + "; ".join(floor_failures)
                    ),
                    detail={
                        "failures": list(floor_failures),
                        "metrics": dev_floor_metrics.model_dump(mode="json"),
                    },
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )
        except Exception as exc:
            checks.append(
                RegressionCheckResult(
                    check_id="G_LIVE_DEV_CHAMPION",
                    profile=profile,
                    passed=False,
                    summary=f"Live Dev Champion run failed: {exc}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )

    overall_passed = all(c.passed for c in checks)
    report = RegressionGateReport(
        run_id=resolved_run_id,
        profile=profile,
        manifest_id=active_manifest_id,
        executed_at_utc=datetime.now(UTC).isoformat(),
        overall_passed=overall_passed,
        holdout_seal_sha256=seal_sha,
        holdout_unsealed=False,
        checks=tuple(checks),
        phrase_cache_status=cache_status,
        dev_champion_metrics=dev_floor_metrics,
    )
    if write_report:
        dest = output_path or (ws.artifact_path("regression_gate_report.json") if ws else None)
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


__all__ = [
    "CommandOutcome",
    "CommandRunner",
    "DevChampionFloorMetrics",
    "PhraseCacheDriftStatus",
    "RegressionCheckResult",
    "RegressionGateReport",
    "evaluate_dev_champion_floors",
    "inspect_phrase_cache_drift",
    "run_regression_gate",
    "verify_manifest_and_cache_alignment",
]
