"""Manifest locking, session/cache isolation, canonical digests, and leakage audits."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from engine.contracts import CacheMode, EnvironmentManifest
from engine.orchestrator import DEV_CLINICAL_SQL_EXEMPLARS, InMemorySessionStore
from engine.terminology import load_environment_manifest
from eval_lab.schemas import BenchmarkCase, BenchmarkSuite, BenchmarkTier, LeakageAuditReport

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_CACHE_ROOT = REPO_ROOT / ".cache" / "eval_lab"
_CONCEPT_ID_RE = re.compile(r"\b(\d{5,9})\b")
_WS_RE = re.compile(r"\s+")


def _normalize_cell(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value == 0.0:
            return 0.0
        rounded = round(value, 6)
        if rounded.is_integer():
            return int(rounded)
        return rounded
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return _WS_RE.sub(" ", str(value).strip())


def compute_canonical_result_digest(
    column_names: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> str:
    """Compute an order-insensitive canonical SHA-256 digest of tabular SQL results."""
    norm_cols = [c.strip().casefold() for c in column_names]
    col_order = sorted(range(len(norm_cols)), key=lambda idx: norm_cols[idx])
    ordered_cols = [norm_cols[idx] for idx in col_order]

    norm_rows: list[list[Any]] = []
    for row in rows:
        reordered = [_normalize_cell(row[idx]) for idx in col_order]
        norm_rows.append(reordered)

    sort_key = lambda r: json.dumps(r, sort_keys=True, ensure_ascii=True)  # noqa: E731
    sorted_rows = sorted(norm_rows, key=sort_key)
    payload = {"columns": ordered_cols, "rows": sorted_rows}
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class RunIsolationWorkspace:
    """Isolated disk workspace for a single M6 evaluation run under .cache/eval_lab/."""

    run_id: str
    run_dir: Path
    phrase_cache_path: Path

    def artifact_path(self, filename: str) -> Path:
        return self.run_dir / filename


class ManifestStateIsolationController:
    """Enforces frozen C1 manifest parity, per-case session reset, and cache isolation."""

    def __init__(
        self,
        *,
        manifest: EnvironmentManifest | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        self._manifest = manifest or load_environment_manifest(manifest_path)
        self._chain_stores: dict[str, InMemorySessionStore] = {}
        self._chain_sessions: dict[str, str] = {}

    @property
    def manifest(self) -> EnvironmentManifest:
        return self._manifest

    def verify_manifest_lock(self, expected_manifest_id: str) -> None:
        """Fail loudly if loaded C1 EnvironmentManifest drifts from benchmark expectation."""
        if self._manifest.manifest_id != expected_manifest_id:
            raise ValueError(
                f"Manifest drift detected: active C1 '{self._manifest.manifest_id}' != "
                f"expected '{expected_manifest_id}'."
            )

    def create_run_workspace(
        self,
        *,
        base_dir: Path | None = None,
        run_id: str | None = None,
    ) -> RunIsolationWorkspace:
        """Provision a fresh isolated directory and SQLite phrase cache under .cache/eval_lab/."""
        root = base_dir or DEFAULT_EVAL_CACHE_ROOT
        resolved_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        run_dir = root / resolved_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return RunIsolationWorkspace(
            run_id=resolved_id,
            run_dir=run_dir,
            phrase_cache_path=run_dir / "phrase_cache.sqlite3",
        )

    def reset_chains(self) -> None:
        """Clear all retained Tier 4 chain stores between arms, passes, or splits."""
        for store in self._chain_stores.values():
            store.close()
        self._chain_stores.clear()
        self._chain_sessions.clear()

    def session_for_case(
        self,
        case: BenchmarkCase,
        *,
        arm_id: str,
        repeat_index: int,
        cache_mode: CacheMode,
    ) -> tuple[str, InMemorySessionStore]:
        """Return isolated (session_id, SessionStore): fresh per query, retained within T4 chain."""
        if case.tier == BenchmarkTier.T4 and case.chain_id is not None:
            chain_key = f"{arm_id}:{repeat_index}:{cache_mode.value}:{case.chain_id}"
            if case.turn_index == 0 or chain_key not in self._chain_stores:
                if chain_key in self._chain_stores:
                    self._chain_stores[chain_key].close()
                self._chain_stores[chain_key] = InMemorySessionStore()
                self._chain_sessions[chain_key] = (
                    f"sess-{arm_id}-r{repeat_index}-{cache_mode.value}-{case.chain_id}"
                )
            return self._chain_sessions[chain_key], self._chain_stores[chain_key]

        session_id = f"sess-{arm_id}-r{repeat_index}-{cache_mode.value}-{case.case_id}"
        return session_id, InMemorySessionStore()


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().casefold())


def _extract_exemplar_concept_ids(sql_text: str) -> set[int]:
    return {int(m.group(1)) for m in _CONCEPT_ID_RE.finditer(sql_text) if int(m.group(1)) > 0}


def check_exemplar_leakage(
    suite: BenchmarkSuite,
    *,
    companion_suite: BenchmarkSuite | None = None,
) -> LeakageAuditReport:
    """Verify zero query/concept-pair leakage from benchmark cases into Dev-only exemplars."""
    violations: list[str] = []
    exemplar_blobs = [
        _normalize_text(f"{ex.title} {ex.sql_text} {ex.notes}") for ex in DEV_CLINICAL_SQL_EXEMPLARS
    ]
    exemplar_concept_sets = [
        _extract_exemplar_concept_ids(ex.sql_text) for ex in DEV_CLINICAL_SQL_EXEMPLARS
    ]

    for case in suite.cases:
        norm_q = _normalize_text(case.user_query)
        norm_cid = case.case_id.strip().casefold()
        for ex, blob, ex_cids in zip(
            DEV_CLINICAL_SQL_EXEMPLARS,
            exemplar_blobs,
            exemplar_concept_sets,
            strict=True,
        ):
            if norm_cid in blob:
                violations.append(
                    f"Case ID '{case.case_id}' leaked into exemplar '{ex.exemplar_id}'."
                )
            if len(norm_q) >= 16 and norm_q in blob:
                violations.append(
                    f"Query text for '{case.case_id}' leaked verbatim into '{ex.exemplar_id}'."
                )
            if (
                case.split.value == "HOLDOUT"
                and len(case.gold_concept_ids) >= 1
                and set(case.gold_concept_ids).issubset(ex_cids)
            ):
                verb = "appears jointly" if len(case.gold_concept_ids) >= 2 else "appears"
                violations.append(
                    f"Holdout case '{case.case_id}' gold concept tuple {case.gold_concept_ids} "
                    f"{verb} in exemplar '{ex.exemplar_id}'."
                )

    if companion_suite is not None:
        other_queries = {_normalize_text(c.user_query): c.case_id for c in companion_suite.cases}
        other_ids = {c.case_id for c in companion_suite.cases}
        for case in suite.cases:
            if case.case_id in other_ids:
                violations.append(
                    f"Duplicate case_id '{case.case_id}' shared between {suite.split.value} "
                    f"and {companion_suite.split.value}."
                )
            nq = _normalize_text(case.user_query)
            if nq in other_queries:
                violations.append(
                    f"Duplicate query text between {case.case_id} and {other_queries[nq]}."
                )

    return LeakageAuditReport(
        passed=(len(violations) == 0),
        checked_exemplar_count=len(DEV_CLINICAL_SQL_EXEMPLARS),
        checked_case_count=len(suite.cases),
        violations=tuple(violations),
    )


__all__ = [
    "DEFAULT_EVAL_CACHE_ROOT",
    "ManifestStateIsolationController",
    "RunIsolationWorkspace",
    "check_exemplar_leakage",
    "compute_canonical_result_digest",
    "compute_file_sha256",
]
