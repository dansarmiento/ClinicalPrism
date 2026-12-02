"""Static AST hygiene, row-order determinism, and C7 JSON round-trip tests for engine/analytics."""

from __future__ import annotations

import ast
import random
import sys
from pathlib import Path

import pytest

from engine.analytics import (
    AnalyticsFamily,
    StatisticalComputeRequest,
    compute_statistical_results,
)
from engine.contracts import StatisticalComputeResult

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYTICS_DIR = REPO_ROOT / "engine" / "analytics"
HASH = "f" * 64

FORBIDDEN_EXECUTION_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
ALLOWED_EXTERNAL_TOP_LEVEL = sys.stdlib_module_names | {"numpy", "scipy", "pydantic"}


def test_engine_analytics_ast_hygiene_strict_isolation() -> None:
    """engine/analytics/**/*.py imports ONLY stdlib, numpy, scipy, pydantic, contracts, analytics;
    zero DB drivers, zero LLM SDKs, zero pandas/statsmodels/lifelines, and zero eval/exec.
    """
    py_files = sorted(ANALYTICS_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules in engine/analytics/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    top = name.split(".")[0]
                    is_allowed_internal = (
                        name == "engine.contracts"
                        or name.startswith("engine.contracts.")
                        or name == "engine.analytics"
                        or name.startswith("engine.analytics.")
                    )
                    assert top in ALLOWED_EXTERNAL_TOP_LEVEL or is_allowed_internal, (
                        f"Forbidden import '{name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                top = module.split(".")[0]
                is_allowed_internal = (
                    module == "engine.contracts"
                    or module.startswith("engine.contracts.")
                    or module == "engine.analytics"
                    or module.startswith("engine.analytics.")
                )
                assert top in ALLOWED_EXTERNAL_TOP_LEVEL or is_allowed_internal, (
                    f"Forbidden from-import '{module}' in {py_file.name}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in FORBIDDEN_EXECUTION_CALLS, (
                        f"Forbidden dynamic call '{node.func.id}()' in {py_file.name}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in FORBIDDEN_EXECUTION_CALLS, (
                        f"Forbidden dynamic attribute call '{node.func.attr}()' in {py_file.name}"
                    )


def _sample_requests() -> list[StatisticalComputeRequest]:
    return [
        StatisticalComputeRequest(
            family=AnalyticsFamily.GROUP_COMPARISON,
            query_hash=HASH,
            column_names=("arm_label", "value_as_number"),
            rows=tuple(
                [("Arm_A", 5.0 + 0.1 * i) for i in range(35)]
                + [("Arm_B", 6.2 + 0.12 * i) for i in range(35)]
            ),
        ),
        StatisticalComputeRequest(
            family=AnalyticsFamily.CATEGORICAL_ASSOCIATION,
            query_hash=HASH,
            column_names=("arm_label", "outcome_label"),
            rows=tuple(
                [("Exposed", "event")] * 20
                + [("Exposed", "no_event")] * 40
                + [("Control", "event")] * 10
                + [("Control", "no_event")] * 50
            ),
        ),
        StatisticalComputeRequest(
            family=AnalyticsFamily.SURVIVAL_ANALYSIS,
            query_hash=HASH,
            column_names=("group_id", "duration_days", "event_flag"),
            rows=tuple(
                [("Drug", 20.0 + i * 2.0, 1 if i % 2 == 0 else 0) for i in range(30)]
                + [("Placebo", 10.0 + i, 1) for i in range(30)]
            ),
        ),
        StatisticalComputeRequest(
            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
            query_hash=HASH,
            column_names=("year_month", "rate_per_1000"),
            rows=tuple((f"2024-{m:02d}", 10.0 + m * 1.5) for m in range(1, 13)),
        ),
        StatisticalComputeRequest(
            family=AnalyticsFamily.TREATMENT_PATHWAY,
            query_hash=HASH,
            column_names=("person_id", "step_index", "ingredient_name"),
            rows=tuple(
                item
                for pid in range(1, 25)
                for item in ((pid, 1, "Metformin"), (pid, 2, "Glipizide"))
            ),
        ),
    ]


@pytest.mark.parametrize("request_obj", _sample_requests(), ids=lambda r: r.family.value)
def test_row_order_permutation_invariance_and_c7_json_roundtrip(
    request_obj: StatisticalComputeRequest,
) -> None:
    """Shuffling input rows yields bitwise-identical C7 tuples that round-trip through JSON."""
    baseline = compute_statistical_results(request_obj)
    assert baseline

    shuffled_rows = list(request_obj.rows)
    random.Random(42).shuffle(shuffled_rows)
    permuted = compute_statistical_results(
        request_obj.model_copy(update={"rows": tuple(shuffled_rows)})
    )

    assert permuted == baseline
    for item in baseline:
        roundtripped = StatisticalComputeResult.model_validate_json(item.model_dump_json())
        assert roundtripped == item
