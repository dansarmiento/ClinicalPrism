"""Static AST hygiene and strict leaf-sibling isolation tests for engine/presentation."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESENTATION_DIR = REPO_ROOT / "engine" / "presentation"

FORBIDDEN_EXECUTION_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
ALLOWED_EXTERNAL_TOP_LEVEL = sys.stdlib_module_names | {"pydantic"}


def test_engine_presentation_ast_hygiene_strict_isolation() -> None:
    """engine/presentation/**/*.py imports ONLY stdlib, pydantic, contracts, presentation;
    zero plotly, pandas, numpy, scipy, psycopg, LLM SDKs, or eval/exec/compile.
    """
    py_files = sorted(PRESENTATION_DIR.rglob("*.py"))
    assert len(py_files) >= 9, "Expected full M5B modules in engine/presentation/"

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
                        or name == "engine.presentation"
                        or name.startswith("engine.presentation.")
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
                    or module == "engine.presentation"
                    or module.startswith("engine.presentation.")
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
                    is_re_compile = (
                        node.func.attr == "compile"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "re"
                    )
                    if not is_re_compile:
                        assert node.func.attr not in FORBIDDEN_EXECUTION_CALLS, (
                            f"Forbidden dynamic attribute call '{node.func.attr}()' "
                            f"in {py_file.name}"
                        )
