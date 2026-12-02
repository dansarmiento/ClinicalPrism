"""Stage 3: C1+RRF+Index-keyed lazy SQLite / in-memory phrase cache with COLD isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from engine.contracts import CacheMode, ConceptSetContract, EnvironmentManifest, OMOPDomain
from engine.terminology.config import PIPELINE_RULES_VERSION, ResolutionMode, RRFConfig

_CACHE_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS phrase_cache (
    cache_key   TEXT PRIMARY KEY,
    manifest_id TEXT NOT NULL,
    c4_json     TEXT NOT NULL,
    created_at  TEXT NOT NULL
)
"""


def build_cache_key(
    *,
    manifest: EnvironmentManifest,
    embedding_model_id: str,
    embedding_model_revision: str,
    embeddings_fingerprint: str = "untracked",
    rrf_config: RRFConfig | None = None,
    procedure_min_levels_limit: int = 3,
    pipeline_rules_version: str = PIPELINE_RULES_VERSION,
    llm_mode: str,
    resolution_mode: ResolutionMode,
    normalized_phrase: str,
    domain_hint: OMOPDomain | None,
) -> str:
    """Compute SHA-256 cache key auto-invalidating on C1/index/embeddings/RRF/rules drift."""
    cfg = rrf_config or RRFConfig()
    payload = {
        "manifest_id": manifest.manifest_id,
        "omop_vocab_release": manifest.omop_vocab_release,
        "postgres_index_inventory_hash": manifest.postgres_index_inventory_hash,
        "embedding_model_id": embedding_model_id,
        "embedding_model_revision": embedding_model_revision,
        "embeddings_fingerprint": embeddings_fingerprint,
        "rrf_config": asdict(cfg),
        "procedure_min_levels_limit": int(procedure_min_levels_limit),
        "pipeline_rules_version": pipeline_rules_version,
        "llm_mode": llm_mode,
        "resolution_mode": resolution_mode.value,
        "normalized_phrase": " ".join(normalized_phrase.split()).casefold(),
        "domain_hint": domain_hint.value if domain_hint is not None else None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PhraseCache:
    """Lazy-opening deterministic sqlite3 phrase cache (disk or :memory:) with COLD isolation."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path
        self._conn: sqlite3.Connection | None = None

    @property
    def cache_path(self) -> Path | None:
        return self._cache_path

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._cache_path))
        else:
            self._conn = sqlite3.connect(":memory:")
        with self._conn:
            self._conn.execute(_CACHE_SCHEMA_DDL)
        return self._conn

    def get(
        self,
        cache_key: str,
        *,
        cache_mode: CacheMode = CacheMode.WARM,
        expected_manifest_id: str | None = None,
    ) -> ConceptSetContract | None:
        """Return re-validated C4 on WARM hit; strictly no-op on COLD; evict corrupted rows."""
        if cache_mode == CacheMode.COLD:
            return None

        conn = self._ensure_conn()
        cur = conn.execute(
            "SELECT manifest_id, c4_json FROM phrase_cache WHERE cache_key = ?",
            (cache_key,),
        )
        row = cur.fetchone()
        if row is None:
            return None

        stored_manifest_id, raw_json = str(row[0]), str(row[1])
        if expected_manifest_id is not None and stored_manifest_id != expected_manifest_id:
            with conn:
                conn.execute("DELETE FROM phrase_cache WHERE cache_key = ?", (cache_key,))
            return None

        try:
            return ConceptSetContract.model_validate_json(raw_json)
        except (ValueError, ValidationError):
            with conn:
                conn.execute("DELETE FROM phrase_cache WHERE cache_key = ?", (cache_key,))
            return None

    def put(
        self,
        cache_key: str,
        *,
        manifest_id: str,
        contract: ConceptSetContract,
        cache_mode: CacheMode = CacheMode.WARM,
    ) -> None:
        """Persist validated C4 JSON on WARM mode; strictly no-op on CacheMode.COLD."""
        if cache_mode == CacheMode.COLD:
            return

        conn = self._ensure_conn()
        now_iso = datetime.now(UTC).isoformat()
        with conn:
            conn.execute(
                """
                INSERT INTO phrase_cache (cache_key, manifest_id, c4_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    manifest_id = excluded.manifest_id,
                    c4_json = excluded.c4_json,
                    created_at = excluded.created_at
                """,
                (cache_key, manifest_id, contract.model_dump_json(), now_iso),
            )

    def count(self) -> int:
        """Return total number of cached entries (0 without opening disk DB if untouched)."""
        if self._conn is None:
            if self._cache_path is None or not self._cache_path.exists():
                return 0
            conn = self._ensure_conn()
        else:
            conn = self._conn
        cur = conn.execute("SELECT COUNT(*) FROM phrase_cache")
        return int(cur.fetchone()[0])

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
