"""Strict AST import allowlists, dynamic-import/eval & DOM-XSS guards, and staging checks."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from desktop_ui.caveat_presenter import C2_PLAIN_ENGLISH_REGISTRY, map_c2_caveat
from desktop_ui.m6_evidence_loader import (
    ForbiddenArtifactPathError,
    M6EvidenceLoader,
    assert_safe_artifact_path,
    resolve_local_plotly_asset,
)
from scripts.stage_plotly_js import PLOTLY_PINNED_SHA256, stage_plotly_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP_UI_DIR = REPO_ROOT / "desktop_ui"
APP_JS_PATH = DESKTOP_UI_DIR / "static" / "app.js"
INDEX_HTML_PATH = DESKTOP_UI_DIR / "static" / "index.html"
INSTALL_HOOK_PATH = REPO_ROOT / "scripts" / "install_pre_push_gate.sh"
LAUNCH_SCRIPT_PATH = REPO_ROOT / "scripts" / "launch.sh"
DQ_MANIFEST_PATH = REPO_ROOT / "manifests" / "dq_audit_summary.json"

ALLOWED_STDLIB_MODULES = frozenset(sys.stdlib_module_names | {"__future__"}) - {"importlib"}
ALLOWED_NON_STDLIB_ROOTS = frozenset({"pydantic", "desktop_ui"})
ALLOWED_ENGINE_SUBMODULES = frozenset({"engine.contracts", "engine.orchestrator"})
FORBIDDEN_BUILTIN_CALLS = frozenset({"__import__", "eval", "exec", "compile"})

SPA_XSS_FORBIDDEN_PATTERNS: tuple[tuple[str, int], ...] = (
    (r"\binnerHTML\b", 0),
    (r"\bouterHTML\b", 0),
    (r"\binsertAdjacentHTML\b", 0),
    (r"\bdocument\.write\b", 0),
    (r"\beval\s*\(", 0),
    (r"\bFunction\s*\(", 0),
    (r"javascript:", re.IGNORECASE),
    (r"<[a-zA-Z][^>]*\bon[a-zA-Z]+\s*=", re.IGNORECASE),
)


def _is_module_allowed(full_mod: str) -> bool:
    if not full_mod:
        return False
    top = full_mod.split(".")[0]
    if top == "engine":
        for allowed in ALLOWED_ENGINE_SUBMODULES:
            if full_mod == allowed or full_mod.startswith(allowed + "."):
                return True
        return False
    if top in ALLOWED_NON_STDLIB_ROOTS:
        return True
    if top in ALLOWED_STDLIB_MODULES:
        return not full_mod.startswith("importlib.")
    return False


def assert_source_imports_allowed(source: str, filename: str = "<memory>") -> None:
    """Enforce strict module allowlist, relative containment, and zero dynamic import/eval calls."""
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert _is_module_allowed(alias.name), (
                    f"Disallowed import {alias.name!r} in {filename}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                # Relative imports are only allowed inside desktop_ui package.
                assert node.level == 1, f"Relative import level>{1} disallowed in {filename}"
                top = mod.split(".")[0] if mod else ""
                if top in ("eval_lab", "data_platform", "engine"):
                    raise AssertionError(f"Disallowed relative escape {mod!r} in {filename}")
                continue
            assert mod, f"Empty ImportFrom module disallowed in {filename}"
            if mod == "engine":
                for alias in node.names:
                    candidate = f"engine.{alias.name}"
                    assert _is_module_allowed(candidate), (
                        f"Disallowed engine submodule {candidate!r} in {filename}"
                    )
            else:
                assert _is_module_allowed(mod), f"Disallowed ImportFrom {mod!r} in {filename}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_BUILTIN_CALLS:
                raise AssertionError(f"Forbidden dynamic call {fn.id!r} in {filename}")
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                raise AssertionError(f"Forbidden dynamic call 'import_module' in {filename}")


def assert_spa_sources_safe(js_src: str, html_src: str) -> None:
    """Ensure neither app.js nor index.html contains DOM-XSS, eval, or inline event handlers."""
    for label, src in (("app.js", js_src), ("index.html", html_src)):
        for pat, flags in SPA_XSS_FORBIDDEN_PATTERNS:
            assert re.search(pat, src, flags=flags) is None, (
                f"Forbidden DOM-XSS pattern {pat!r} found in {label}"
            )


def test_desktop_ui_ast_imports_strictly_allowlisted() -> None:
    """Every desktop_ui/**/*.py file satisfies strict stdlib/contracts/orchestrator allowlist."""
    py_files = sorted(DESKTOP_UI_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules in desktop_ui/"
    for py_file in py_files:
        assert_source_imports_allowed(
            py_file.read_text(encoding="utf-8"),
            filename=str(py_file.relative_to(REPO_ROOT)),
        )


@pytest.mark.parametrize(
    "bad_source",
    [
        "import importlib\n",
        "from engine import terminology\n",
        "from engine.analytics import compute_statistical_results\n",
        "import eval_lab.dev\n",
        "from ..eval_lab import holdout\n",
        "importlib.import_module('eval_lab')\n",
        "__import__('engine.terminology')\n",
        "eval('1 + 1')\n",
        "exec('x = 1')\n",
        "compile('x = 1', '<x>', 'exec')\n",
    ],
)
def test_ast_allowlist_negative_probes(bad_source: str) -> None:
    with pytest.raises(AssertionError):
        assert_source_imports_allowed(bad_source, filename="negative_probe.py")


def test_spa_dom_xss_sink_forbiddance_and_sri() -> None:
    """app.js and index.html avoid all DOM-XSS sinks and enforce CDN SRI."""
    js_src = APP_JS_PATH.read_text(encoding="utf-8")
    html_src = INDEX_HTML_PATH.read_text(encoding="utf-8")
    assert_spa_sources_safe(js_src, html_src)
    assert "PLOTLY_CDN_SRI" in js_src
    assert "sha384-" in js_src
    assert 'crossOrigin = "anonymous"' in js_src
    assert "resetWorkspaceView" in js_src


@pytest.mark.parametrize(
    ("bad_js", "bad_html"),
    [
        ("el.innerHTML = userInput;", "<div></div>"),
        ("const fn = Function('return 1');", "<div></div>"),
        ("eval('alert(1)');", "<div></div>"),
        ("const u = 'javascript:alert(1)';", "<div></div>"),
        ("const ok = true;", '<button onclick="doEvil()">Go</button>'),
    ],
)
def test_spa_dom_xss_negative_probes(bad_js: str, bad_html: str) -> None:
    with pytest.raises(AssertionError):
        assert_spa_sources_safe(bad_js, bad_html)


def test_tier1_caveat_strip_has_zero_dismiss_controls() -> None:
    """Tier 1 caveat strip forbids dismiss/hide controls while allowing read-only DQ links."""
    html_src = INDEX_HTML_PATH.read_text(encoding="utf-8")
    js_src = APP_JS_PATH.read_text(encoding="utf-8")
    assert 'id="caveat-strip"' in html_src
    m = re.search(
        r"function renderNonSuppressibleCaveats\(.*?\n  \}",
        js_src,
        flags=re.DOTALL,
    )
    assert m is not None
    fn_body = m.group(0)
    assert "button" not in fn_body.casefold()
    assert "dismiss" not in fn_body.casefold()
    assert "hide" not in fn_body.casefold()
    assert "close" not in fn_body.casefold()
    assert 'href: "#tier3-dq"' in fn_body
    assert "ev.preventDefault()" in fn_body


def test_all_manifest_c2_caveats_map_to_plain_english_without_leaking_internals() -> None:
    """Every C2 caveat in manifests/dq_audit_summary.json maps cleanly to plain English."""
    dq_data = json.loads(DQ_MANIFEST_PATH.read_text(encoding="utf-8"))
    caveats = dq_data["caveats"]
    assert len(caveats) == 13
    for cav in caveats:
        cid = cav["caveat_id"]
        assert cid in C2_PLAIN_ENGLISH_REGISTRY
        presented = map_c2_caveat(cid, cav["message"])
        assert presented.kind == "dq_caveat"
        assert presented.raw_id == cid
        assert presented.inspect_target == "tier3_dq"
        assert "omop_cdm." not in presented.plain_english
        assert "warn_completeness_" not in presented.plain_english
        assert "warn_plausibility_" not in presented.plain_english

    # Unknown caveat ID fallback never drops the caveat
    unknown = map_c2_caveat("warn_custom_future_check", "Custom diagnostic check note.")
    assert unknown.kind == "dq_caveat"
    assert unknown.raw_id == "warn_custom_future_check"
    assert unknown.title == "Custom Future Check"
    assert unknown.plain_english == "Custom diagnostic check note."
    assert unknown.inspect_target == "tier3_dq"


def test_launch_script_portability_and_safety() -> None:
    """scripts/launch.sh validates args/env cleanly and forwards PGHOST/PGPORT to live mode."""
    assert LAUNCH_SCRIPT_PATH.is_file()
    assert os.access(LAUNCH_SCRIPT_PATH, os.X_OK), "scripts/launch.sh must be executable"
    src = LAUNCH_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "set -euo pipefail" in src
    assert "BASH_SOURCE[0]" in src
    assert 'PGHOST="${PGHOST:-127.0.0.1}"' in src
    assert 'PGPORT="${PGPORT:-5432}"' in src
    assert "export PGHOST PGPORT" in src
    assert 'os.environ["PGHOST"]' in src
    assert 'os.environ["PGPORT"]' in src
    assert "uv run --offline python" in src

    syntax_proc = subprocess.run(
        ["bash", "-n", str(LAUNCH_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_proc.returncode == 0, syntax_proc.stderr

    help_proc = subprocess.run(
        [str(LAUNCH_SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--demo" in help_proc.stdout
    assert "--no-open" in help_proc.stdout
    for bad_args, extra_env in (
        (["--port", "099999"], {}),
        (["--port", "0177777"], {}),
        (["--port", "0"], {}),
        (["--port", "abc"], {}),
        (["--no-open"], {"PGPORT": "notaport"}),
        (["--no-open"], {"PGPORT": "05432"}),
        (["--no-open"], {"PGHOST": "bad host"}),
    ):
        env = dict(os.environ)
        env.update(extra_env)
        bad_proc = subprocess.run(
            [str(LAUNCH_SCRIPT_PATH), *bad_args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode == 2, f"Expected exit 2 for {bad_args} {extra_env}"

    # Non-default valid PGHOST/PGPORT passes validation, probes target, and exits 1 (no fallback)
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = str(sock.getsockname()[1])
    unreach_env = dict(os.environ)
    unreach_env.update({"PGHOST": "127.0.0.1", "PGPORT": closed_port})
    unreach_proc = subprocess.run(
        [str(LAUNCH_SCRIPT_PATH), "--no-open"],
        env=unreach_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unreach_proc.returncode == 1
    assert f"not reachable at 127.0.0.1:{closed_port}" in unreach_proc.stderr
    assert "--demo" in unreach_proc.stderr

    # --demo remains unaffected by non-default PGHOST/PGPORT
    demo_env = dict(os.environ)
    demo_env.update({"PGHOST": "10.0.0.5", "PGPORT": "5433"})
    demo_help = subprocess.run(
        [str(LAUNCH_SCRIPT_PATH), "--demo", "--help"],
        env=demo_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert demo_help.returncode == 0, demo_help.stderr
    demo_bad_port = subprocess.run(
        [str(LAUNCH_SCRIPT_PATH), "--demo", "--port", "0"],
        env=demo_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert demo_bad_port.returncode == 2
    assert "--port" in demo_bad_port.stderr


def test_plotly_theme_okabe_ito_and_spa_render_guards() -> None:
    """HIGH-01, HIGH-03, MEDIUM-03, LOW-02: Okabe-Ito Plotly theme, opaque bg, purge, & anchor."""
    theme_path = DESKTOP_UI_DIR / "static" / "plotly_theme.json"
    themes = json.loads(theme_path.read_text(encoding="utf-8"))
    expected_okabe_ito = [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
        "#F0E442",
    ]
    for mode_key in ("m3_expressive_dark", "m3_expressive_light"):
        layout = themes[mode_key]["layout"]
        assert layout["colorway"][:7] == expected_okabe_ito
        assert not layout["paper_bgcolor"].startswith("rgba")
        assert not layout["plot_bgcolor"].startswith("rgba")
        raw_text = json.dumps(themes[mode_key]).casefold()
        assert "#ba1a1a" not in raw_text
        assert "#ffb4ab" not in raw_text

    js_src = APP_JS_PATH.read_text(encoding="utf-8")
    html_src = INDEX_HTML_PATH.read_text(encoding="utf-8")
    exporters_src = (DESKTOP_UI_DIR / "exporters.py").read_text(encoding="utf-8")

    assert "arm.arm_label" not in js_src
    assert "arm.label" in js_src
    assert "visualRenderToken" in js_src
    assert "purgePlotlyStage(stage)" in js_src
    assert '"rgba(0,0,0,0)"' not in js_src
    assert 'id="tier3-dq"' in html_src
    assert "register_namespace" not in exporters_src


def test_spa_auto_download_strictly_fresh_turn_only() -> None:
    """triggerAutoDownload fires strictly inside runQuery and never on historical/replay views."""
    js_src = APP_JS_PATH.read_text(encoding="utf-8")
    assert "function triggerAutoDownload(payload)" in js_src
    assert js_src.count("triggerAutoDownload(") == 2  # definition + single call in runQuery
    assert "!payload || payload.is_historical_view" in js_src
    run_q = re.search(r"async function runQuery\(.*?\n  \}", js_src, flags=re.DOTALL)
    assert run_q is not None and "triggerAutoDownload(payload);" in run_q.group(0)
    for fn_name in ("inspectHistoricalVersion", "undoToVersion", "renderTurnPayload"):
        fn_m = re.search(rf"function {fn_name}\(.*?\n  \}}", js_src, flags=re.DOTALL)
        assert fn_m is not None
        assert "triggerAutoDownload" not in fn_m.group(0)


def test_m6_loader_and_plotly_reject_traversal_symlinks_and_holdout(tmp_path: Path) -> None:
    """M6EvidenceLoader & resolve_local_plotly_asset enforce containment & Holdout quarantine."""
    allowed_root = tmp_path / "eval_cache"
    allowed_root.mkdir()
    holdout_dir = REPO_ROOT / "eval_lab" / "holdout"

    with pytest.raises(ForbiddenArtifactPathError):
        M6EvidenceLoader(artifact_root=holdout_dir)

    with pytest.raises(ForbiddenArtifactPathError):
        assert_safe_artifact_path(allowed_root / ".." / "escape.json", allowed_root)

    with pytest.raises(ForbiddenArtifactPathError):
        assert_safe_artifact_path(
            REPO_ROOT / "eval_lab" / "holdout" / "benchmark_holdout.json",
            REPO_ROOT,
        )

    symlink_path = allowed_root / "sneaky_link"
    symlink_path.symlink_to(holdout_dir)
    with pytest.raises(ForbiddenArtifactPathError):
        assert_safe_artifact_path(symlink_path, allowed_root)

    # Local Plotly symlink escaping parent dir or targeting Holdout -> ForbiddenArtifactPathError
    outside_js = tmp_path / "outside.js"
    outside_js.write_text("window.Plotly = {};", encoding="utf-8")
    cache_dir = tmp_path / "plotly_cache"
    cache_dir.mkdir()
    escape_link = cache_dir / "plotly.min.js"
    escape_link.symlink_to(outside_js)
    with pytest.raises(ForbiddenArtifactPathError):
        resolve_local_plotly_asset(escape_link)

    loader = M6EvidenceLoader(artifact_root=allowed_root)
    run_dir = allowed_root / "run-demo-1"
    run_dir.mkdir()
    with pytest.raises(ForbiddenArtifactPathError):
        loader.load_run("run-demo-1", c10_file="../secret.jsonl")
    with pytest.raises(ForbiddenArtifactPathError):
        loader.load_run("run-demo-1", c10_file="holdout_cold.jsonl")


def test_stage_plotly_js_pinned_default_and_install_hook_safety(tmp_path: Path) -> None:
    """stage_plotly_js.py enforces pinned SHA-256 by default and hook installer handles symlinks."""
    src = tmp_path / "local_plotly.min.js"
    payload = b"/* Plotly v2.35.2 mock */\nwindow.Plotly = { react: function() {} };\n"
    src.write_bytes(payload)
    dest = tmp_path / "cache" / "plotly.min.js"

    # Default expected_sha256 is pinned to PLOTLY_PINNED_SHA256
    assert len(PLOTLY_PINNED_SHA256) == 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_plotly_bundle(output_path=dest, source_file=src)

    staged = stage_plotly_bundle(output_path=dest, source_file=src, expected_sha256=None)
    assert staged.is_file()
    assert staged.read_bytes() == payload
    assert (dest.parent / "plotly_stage_meta.json").is_file()

    hook_script = INSTALL_HOOK_PATH.read_text(encoding="utf-8")
    assert '[ -L "$HOOK_PATH" ]' in hook_script
    assert 'rm -f "$HOOK_PATH"' in hook_script
    assert "--output .cache/eval_lab/pre_push_gate_report.json" in hook_script
