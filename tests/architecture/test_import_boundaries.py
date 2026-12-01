"""Automated enforcement of acyclic dependency direction, contract purity, and M0 governance."""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "engine" / "contracts"
DDL_SPEC_PATH = REPO_ROOT / "manifests" / "postgres_readonly_role.sql"


def test_import_linter_contracts_kept() -> None:
    """All declarative [tool.importlinter] contracts pass with exit code 0."""
    lint_imports_bin = shutil.which("lint-imports")
    cmd = (
        [lint_imports_bin]
        if lint_imports_bin is not None
        else [
            sys.executable,
            "-c",
            "from importlinter.cli import lint_imports_command; lint_imports_command()",
        ]
    )
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"lint-imports failed:\n{result.stdout}\n{result.stderr}"
    assert "Contracts:" in result.stdout
    assert "0 broken" in result.stdout


def test_engine_contracts_pure_imports_ast() -> None:
    """Every engine/contracts/**/*.py file must import ONLY stdlib, pydantic, or contracts."""
    allowed_top_level = sys.stdlib_module_names | {"pydantic"}

    py_files = sorted(CONTRACTS_DIR.rglob("*.py"))
    assert py_files, "Expected contract Python files in engine/contracts/"
    assert (CONTRACTS_DIR / "__init__.py") in py_files

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    is_internal_contract = alias.name == "engine.contracts" or (
                        alias.name.startswith("engine.contracts.")
                    )
                    assert top_pkg in allowed_top_level or is_internal_contract, (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                top_pkg = module.split(".")[0]
                is_internal_contract = module == "engine.contracts" or module.startswith(
                    "engine.contracts."
                )
                assert top_pkg in allowed_top_level or is_internal_contract, (
                    f"Forbidden from-import '{module}' in {py_file.name}"
                )


def test_postgres_readonly_role_ddl_governance_spec() -> None:
    """Static audit of manifests/postgres_readonly_role.sql (never executed against DB in M0)."""
    sql = DDL_SPEC_PATH.read_text(encoding="utf-8")

    # Four-schema isolation & public lockdown
    for schema in ("synthea_raw", "vocab", "omop_cdm", "analytics_mart"):
        assert f"CREATE SCHEMA IF NOT EXISTS {schema};" in sql
    assert "REVOKE ALL ON SCHEMA public FROM PUBLIC;" in sql
    assert "REVOKE CREATE ON SCHEMA public FROM PUBLIC;" in sql

    # Both governed read-only roles and session guardrails
    assert "clinicalprism_ro" in sql
    assert "clinicalprism_ablation1_ro" in sql
    assert "SET default_transaction_read_only = on;" in sql
    assert "SET statement_timeout = '15s';" in sql
    assert "SET lock_timeout = '5s';" in sql
    assert "SET work_mem = '32MB';" in sql
    assert "SET search_path = analytics_mart, vocab;" in sql
    assert "SET search_path = analytics_mart, omop_cdm, vocab;" in sql

    # Idempotent role attribute hardening outside IF NOT EXISTS DO blocks
    sql_outside_do = re.sub(r"DO\s+\$\$.*?\$\$\s*;", "", sql, flags=re.DOTALL | re.IGNORECASE)
    for role in ("clinicalprism_ro", "clinicalprism_ablation1_ro"):
        role_alter_match = re.search(
            rf"ALTER\s+ROLE\s+{role}\s+[^;]*\bNOSUPERUSER\b[^;]*;",
            sql_outside_do,
            flags=re.DOTALL | re.IGNORECASE,
        )
        assert role_alter_match is not None, f"Missing idempotent ALTER ROLE hardening for {role}"
        alter_stmt = role_alter_match.group(0)
        for attr in ("LOGIN", "NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOINHERIT"):
            assert re.search(rf"\b{attr}\b", alter_stmt, re.IGNORECASE)

    # Explicit isolation revokes, zero plaintext passwords, and negative GRANT audits
    assert "REVOKE ALL ON SCHEMA synthea_raw FROM clinicalprism_ro;" in sql
    assert "REVOKE ALL ON SCHEMA omop_cdm FROM clinicalprism_ro;" in sql
    assert "REVOKE ALL ON SCHEMA synthea_raw FROM clinicalprism_ablation1_ro;" in sql
    assert not re.search(r"\bPASSWORD\s+'", sql, re.IGNORECASE)

    sql_no_comments = re.sub(r"--[^\n]*", "", sql)
    statements = [stmt.strip() for stmt in sql_no_comments.split(";") if stmt.strip()]
    for stmt in statements:
        if re.search(r"\bGRANT\b", stmt, re.IGNORECASE):
            if re.search(r"\bclinicalprism_ro\b", stmt, re.IGNORECASE):
                assert not re.search(r"\bomop_cdm\b", stmt, re.IGNORECASE), (
                    f"Forbidden GRANT on omop_cdm to clinicalprism_ro: {stmt}"
                )
                assert not re.search(r"\bsynthea_raw\b", stmt, re.IGNORECASE), (
                    f"Forbidden GRANT on synthea_raw to clinicalprism_ro: {stmt}"
                )
            if re.search(r"\bclinicalprism_ablation1_ro\b", stmt, re.IGNORECASE):
                assert not re.search(r"\bsynthea_raw\b", stmt, re.IGNORECASE), (
                    f"Forbidden GRANT on synthea_raw to clinicalprism_ablation1_ro: {stmt}"
                )


def test_holdout_quarantine_and_gitignore_rules() -> None:
    """Verify holdout is excluded from search/indexing while remaining Git-trackable."""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    ignore = (REPO_ROOT / ".ignore").read_text(encoding="utf-8")
    rgignore = (REPO_ROOT / ".rgignore").read_text(encoding="utf-8")

    assert "data_platform/raw_data/" in gitignore
    assert ".env" in gitignore
    assert ".venv/" in gitignore
    # Holdout benchmark definitions must NOT be gitignored
    assert not any(line.strip().startswith("eval_lab/holdout") for line in gitignore.splitlines())

    assert "eval_lab/holdout/" in ignore
    assert "eval_lab/holdout/" in rgignore
