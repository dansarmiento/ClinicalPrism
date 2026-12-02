"""Biomedical SapBERT embedder, deterministic stub, and vocab.concept_embeddings builder."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import psycopg
from pgvector import Vector

from engine.terminology.config import (
    SAPBERT_EMBEDDING_DIM,
    SAPBERT_MAX_TOKEN_LENGTH,
    SAPBERT_MODEL_ID,
    SAPBERT_MODEL_REVISION,
    SAPBERT_POOLING_METHOD,
    TerminologyConfig,
    require_role_password,
)

_PINNED_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# DDL for vocab.concept_embeddings (owned by clinicalprism_admin; auto-granted SELECT to RO).
# toast_tuple_target=8160 + STORAGE PLAIN keeps 3,080-byte vector(768) values inline inside 8 KB
# pages, eliminating TOAST detoast overhead and giving PG18 accurate heap-page cost estimates.
CONCEPT_EMBEDDINGS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS vocab.concept_embeddings (
    concept_id               INTEGER PRIMARY KEY,
    concept_name             TEXT NOT NULL,
    domain_id                VARCHAR(20) NOT NULL,
    vocabulary_id            VARCHAR(20) NOT NULL,
    concept_class_id         VARCHAR(20) NOT NULL,
    standard_concept         VARCHAR(1) NOT NULL CHECK (standard_concept IN ('S', 'C')),
    concept_synonym_names    TEXT NOT NULL DEFAULT '',
    direct_person_count      BIGINT NOT NULL DEFAULT 0,
    descendant_person_count  BIGINT NOT NULL DEFAULT 0,
    is_direct_cohort_concept BOOLEAN NOT NULL DEFAULT FALSE,
    embedded_text            TEXT NOT NULL,
    embedding_model_id       TEXT NOT NULL,
    embedding_model_revision TEXT NOT NULL,
    embedding                vocab.vector(768) NOT NULL,
    built_at                 TIMESTAMPTZ NOT NULL DEFAULT NOW()
) WITH (toast_tuple_target = 8160);
"""

CONCEPT_EMBEDDINGS_STORAGE_DDLS: tuple[str, ...] = (
    "ALTER TABLE vocab.concept_embeddings SET (toast_tuple_target = 8160)",
    "ALTER TABLE vocab.concept_embeddings ALTER COLUMN embedding SET STORAGE PLAIN",
)

# Domain-partial HNSW indexes strictly exclude LOINC/SNOMED 'Answer' rows and non-clinical domains.
CONCEPT_EMBEDDINGS_INDEX_DDLS: tuple[tuple[str, str], ...] = (
    (
        "idx_concept_embeddings_hnsw_condition",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_condition
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id = 'Condition' AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_drug",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_drug
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id = 'Drug' AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_measurement",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_measurement
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id = 'Measurement' AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_procedure",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_procedure
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id = 'Procedure' AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_observation",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_observation
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id = 'Observation' AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_other",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_other
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id NOT IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation')
              AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_hnsw_all",
        """
        CREATE INDEX idx_concept_embeddings_hnsw_all
            ON vocab.concept_embeddings
            USING hnsw (embedding vocab.vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            WHERE domain_id IN ('Condition', 'Drug', 'Measurement', 'Procedure', 'Observation')
              AND concept_class_id <> 'Answer'
        """,
    ),
    (
        "idx_concept_embeddings_atc_name_trgm",
        """
        CREATE INDEX idx_concept_embeddings_atc_name_trgm
            ON vocab.concept_embeddings
            USING gin (concept_name vocab.gin_trgm_ops)
            WHERE standard_concept = 'C'
        """,
    ),
    (
        "idx_concept_embeddings_atc_synonym_trgm",
        """
        CREATE INDEX idx_concept_embeddings_atc_synonym_trgm
            ON vocab.concept_embeddings
            USING gin (concept_synonym_names vocab.gin_trgm_ops)
            WHERE standard_concept = 'C'
        """,
    ),
)

_ACTIVE_STANDARD_SOURCE_SQL = """
SELECT
    mac.concept_id,
    mac.concept_name,
    mac.domain_id,
    mac.vocabulary_id,
    mac.concept_class_id,
    c.standard_concept,
    COALESCE(mac.concept_synonym_names, '') AS concept_synonym_names,
    mac.direct_person_count,
    mac.descendant_person_count,
    mac.is_direct_cohort_concept
FROM analytics_mart.mart_active_concepts AS mac
JOIN vocab.concept AS c
  ON c.concept_id = mac.concept_id
ORDER BY mac.concept_id
"""

# Joins vocab.concept_ancestor.descendant_concept_id directly to mart_drug_exposures.drug_concept_id
# so multi-ingredient combination drugs are counted accurately via COUNT(DISTINCT mde.person_id).
_ACTIVE_ATC_CLASS_SOURCE_SQL = """
WITH atc_cohort_stats AS (
    SELECT
        c.concept_id,
        c.concept_name,
        c.domain_id,
        c.vocabulary_id,
        c.concept_class_id,
        c.standard_concept,
        COUNT(DISTINCT mde.person_id)::bigint AS descendant_person_count
    FROM analytics_mart.mart_drug_exposures AS mde
    JOIN vocab.concept_ancestor AS ca
      ON ca.descendant_concept_id = mde.drug_concept_id
    JOIN vocab.concept AS c
      ON c.concept_id = ca.ancestor_concept_id
     AND c.vocabulary_id = 'ATC'
     AND c.standard_concept = 'C'
     AND c.invalid_reason IS NULL
    GROUP BY
        c.concept_id,
        c.concept_name,
        c.domain_id,
        c.vocabulary_id,
        c.concept_class_id,
        c.standard_concept
),
atc_synonyms AS (
    SELECT
        a.concept_id,
        COALESCE(
            STRING_AGG(DISTINCT cs.concept_synonym_name, ' | ' ORDER BY cs.concept_synonym_name),
            ''
        ) AS concept_synonym_names
    FROM atc_cohort_stats AS a
    LEFT JOIN vocab.concept_synonym AS cs
      ON cs.concept_id = a.concept_id
    GROUP BY a.concept_id
)
SELECT
    a.concept_id,
    a.concept_name,
    a.domain_id,
    a.vocabulary_id,
    a.concept_class_id,
    a.standard_concept,
    COALESCE(s.concept_synonym_names, '') AS concept_synonym_names,
    0::bigint AS direct_person_count,
    a.descendant_person_count,
    FALSE AS is_direct_cohort_concept
FROM atc_cohort_stats AS a
LEFT JOIN atc_synonyms AS s
  ON s.concept_id = a.concept_id
ORDER BY a.concept_id
"""


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for biomedical text embedding providers."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def pooling_method(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Return L2-normalized embedding vectors matching the input sequence length."""
        ...


@dataclass(frozen=True, slots=True)
class ConceptEmbeddingSourceRow:
    """Canonical concept row staged for SapBERT embedding and PG18 upsert."""

    concept_id: int
    concept_name: str
    domain_id: str
    vocabulary_id: str
    concept_class_id: str
    standard_concept: str
    concept_synonym_names: str
    direct_person_count: int
    descendant_person_count: int
    is_direct_cohort_concept: bool


@dataclass(frozen=True, slots=True)
class IndexBuildSummary:
    """Summary emitted by build_concept_embeddings_index."""

    model_id: str
    model_revision: str
    pooling_method: str
    embedding_dim: int
    device: str
    total_rows: int
    standard_s_rows: int
    atc_c_rows: int
    counts_by_domain: dict[str, int]
    created_indexes: tuple[str, ...]
    elapsed_seconds: float


def format_embedded_text(
    concept_name: str,
    concept_synonym_names: str = "",
    *,
    max_chars: int = 256,
) -> str:
    """Return clean canonical concept_name matching SapBERT pretraining (no multilingual blobs).

    `concept_synonym_names` is retained in `vocab.concept_embeddings` for lexical GIN trigram
    matching, while dense SapBERT vectors embed the canonical English concept name cleanly.
    """
    del concept_synonym_names
    canonical = " ".join(concept_name.split()).strip()
    return canonical[:max_chars]


def format_pgvector_literal(vec: Sequence[float], expected_dim: int = SAPBERT_EMBEDDING_DIM) -> str:
    """Validate finiteness/dimension and serialize via pgvector.Vector for ::vocab.vector casts."""
    if len(vec) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dim vector, got {len(vec)}.")
    floats = [float(x) for x in vec]
    for idx, val in enumerate(floats):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite vector element at index {idx}: {val!r}")
    return Vector(floats).to_text()


def validate_pinned_revision(revision: str) -> str:
    """Enforce a 40-character hexadecimal Hugging Face commit SHA (never 'main')."""
    if not _PINNED_SHA_RE.fullmatch(revision):
        raise ValueError(
            f"Model revision must be a pinned 40-char lowercase hex SHA, got {revision!r}."
        )
    return revision


class SapBERTEmbedder:
    """Pinned local SapBERT encoder using explicit [CLS] last_hidden_state[:, 0] pooling.

    Defaults to `local_files_only=True` so runtime inference is offline-first and never triggers
    unexpected network downloads. Pass `local_files_only=False` explicitly for initial index build.
    """

    def __init__(
        self,
        *,
        model_id: str = SAPBERT_MODEL_ID,
        model_revision: str = SAPBERT_MODEL_REVISION,
        max_token_length: int = SAPBERT_MAX_TOKEN_LENGTH,
        batch_size: int = 64,
        local_files_only: bool = True,
        device: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._model_revision = validate_pinned_revision(model_revision)
        self._max_token_length = max_token_length
        self._batch_size = batch_size
        self._local_files_only = local_files_only
        self._requested_device = device
        self._device: str | None = None
        self._tokenizer = None
        self._model = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def pooling_method(self) -> str:
        return SAPBERT_POOLING_METHOD

    @property
    def dimension(self) -> int:
        return SAPBERT_EMBEDDING_DIM

    @property
    def local_files_only(self) -> bool:
        return self._local_files_only

    @property
    def device(self) -> str:
        self._ensure_loaded()
        assert self._device is not None
        return self._device

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._requested_device is not None:
            resolved_device = self._requested_device
        elif torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            revision=self._model_revision,
            local_files_only=self._local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            self._model_id,
            revision=self._model_revision,
            use_safetensors=True,
            local_files_only=self._local_files_only,
        )
        self._model.to(resolved_device)
        self._model.eval()
        self._device = resolved_device

    def embed_texts(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Encode texts via SapBERT outputs.last_hidden_state[:, 0] with L2 normalization."""
        if not texts:
            return ()
        self._ensure_loaded()
        import torch
        import torch.nn.functional as functional

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        all_vectors: list[tuple[float, ...]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_token_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                # SapBERT canonical pooling: [CLS] token from last_hidden_state (NOT pooler_output)
                cls_embeddings = outputs.last_hidden_state[:, 0]
                normalized = functional.normalize(cls_embeddings.float(), p=2, dim=-1)
                cpu_rows = normalized.cpu().tolist()
                for row in cpu_rows:
                    if len(row) != SAPBERT_EMBEDDING_DIM:
                        raise RuntimeError(
                            f"Unexpected SapBERT embedding dim {len(row)} "
                            f"(expected {SAPBERT_EMBEDDING_DIM})."
                        )
                    all_vectors.append(tuple(float(v) for v in row))
        return tuple(all_vectors)


class StubEmbedder:
    """Deterministic offline 768-dim char-3gram + token-hash embedder for hermetic unit tests."""

    def __init__(
        self,
        *,
        model_id: str = "stub/deterministic-biomed-768",
        model_revision: str = "0" * 40,
        dimension: int = SAPBERT_EMBEDDING_DIM,
    ) -> None:
        self._model_id = model_id
        self._model_revision = validate_pinned_revision(model_revision)
        self._dimension = dimension

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def pooling_method(self) -> str:
        return "stub_deterministic_hash"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_single(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dimension
        normalized = " ".join(_TOKEN_RE.findall(text.casefold()))
        features: list[str] = []
        for token in normalized.split():
            features.append(f"tok:{token}")
            padded = f"^{token}$"
            for idx in range(max(1, len(padded) - 2)):
                features.append(f"tri:{padded[idx : idx + 3]}")
        if not features:
            features.append("empty")

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return tuple(vec)
        return tuple(v / norm for v in vec)

    def embed_texts(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(self._embed_single(t) for t in texts)


def build_concept_embeddings_index(
    config: TerminologyConfig | None = None,
    *,
    embedder: EmbeddingBackend | None = None,
    local_files_only: bool = False,
) -> IndexBuildSummary:
    """Populate vocab.concept_embeddings and build HNSW + ATC trigram indexes as admin."""
    cfg = config or TerminologyConfig()
    start_ts = time.perf_counter()

    backend: EmbeddingBackend = embedder or SapBERTEmbedder(
        model_id=cfg.model_id,
        model_revision=cfg.model_revision,
        max_token_length=cfg.max_token_length,
        batch_size=cfg.batch_size,
        local_files_only=local_files_only,
    )
    validate_pinned_revision(backend.model_revision)
    if backend.dimension != cfg.embedding_dim:
        raise ValueError(
            f"Embedder dimension {backend.dimension} != configured {cfg.embedding_dim}."
        )

    admin_password = require_role_password(cfg.db.admin_role)
    conninfo = cfg.db.conninfo(
        user=cfg.db.admin_role,
        password=admin_password,
        dbname=cfg.db.dbname,
    )

    with psycopg.connect(conninfo) as conn:
        with conn.cursor() as cur:
            # Explicitly set search_path on clinicalprism_admin sessions for vocab.* operators
            cur.execute("SET search_path = analytics_mart, vocab")
            cur.execute(CONCEPT_EMBEDDINGS_TABLE_DDL)
            for storage_ddl in CONCEPT_EMBEDDINGS_STORAGE_DDLS:
                cur.execute(storage_ddl)
            cur.execute("DROP INDEX IF EXISTS vocab.idx_concept_embeddings_domain_std")

            cur.execute(_ACTIVE_STANDARD_SOURCE_SQL)
            standard_rows = [
                ConceptEmbeddingSourceRow(
                    concept_id=int(r[0]),
                    concept_name=str(r[1]),
                    domain_id=str(r[2]),
                    vocabulary_id=str(r[3]),
                    concept_class_id=str(r[4]),
                    standard_concept=str(r[5]),
                    concept_synonym_names=str(r[6]),
                    direct_person_count=int(r[7]),
                    descendant_person_count=int(r[8]),
                    is_direct_cohort_concept=bool(r[9]),
                )
                for r in cur.fetchall()
            ]

            cur.execute(_ACTIVE_ATC_CLASS_SOURCE_SQL)
            atc_rows = [
                ConceptEmbeddingSourceRow(
                    concept_id=int(r[0]),
                    concept_name=str(r[1]),
                    domain_id=str(r[2]),
                    vocabulary_id=str(r[3]),
                    concept_class_id=str(r[4]),
                    standard_concept=str(r[5]),
                    concept_synonym_names=str(r[6]),
                    direct_person_count=int(r[7]),
                    descendant_person_count=int(r[8]),
                    is_direct_cohort_concept=bool(r[9]),
                )
                for r in cur.fetchall()
            ]

        standard_ids = {row.concept_id for row in standard_rows}
        atc_only_rows = [row for row in atc_rows if row.concept_id not in standard_ids]
        all_rows = [*standard_rows, *atc_only_rows]
        if not all_rows:
            raise RuntimeError(
                "No source rows found in analytics_mart.mart_active_concepts; cannot build index."
            )

        # H-2: Embed clean canonical concept_name (never multilingual pipe-joined synonym blobs)
        embedded_texts = [format_embedded_text(row.concept_name) for row in all_rows]
        vectors = backend.embed_texts(embedded_texts)
        if len(vectors) != len(all_rows):
            raise RuntimeError(
                f"Embedding count mismatch: {len(vectors)} vectors for {len(all_rows)} rows."
            )

        payload_rows = [
            (
                row.concept_id,
                row.concept_name,
                row.domain_id,
                row.vocabulary_id,
                row.concept_class_id,
                row.standard_concept,
                row.concept_synonym_names,
                row.direct_person_count,
                row.descendant_person_count,
                row.is_direct_cohort_concept,
                text,
                backend.model_id,
                backend.model_revision,
                format_pgvector_literal(vec, expected_dim=cfg.embedding_dim),
            )
            for row, text, vec in zip(all_rows, embedded_texts, vectors, strict=True)
        ]

        with conn.cursor() as cur:
            # Drop HNSW/trigram indexes prior to bulk refresh (load-first, index-second)
            for idx_name, _ in CONCEPT_EMBEDDINGS_INDEX_DDLS:
                cur.execute(f"DROP INDEX IF EXISTS vocab.{idx_name}")

            cur.execute("TRUNCATE TABLE vocab.concept_embeddings")
            cur.executemany(
                """
                INSERT INTO vocab.concept_embeddings (
                    concept_id,
                    concept_name,
                    domain_id,
                    vocabulary_id,
                    concept_class_id,
                    standard_concept,
                    concept_synonym_names,
                    direct_person_count,
                    descendant_person_count,
                    is_direct_cohort_concept,
                    embedded_text,
                    embedding_model_id,
                    embedding_model_revision,
                    embedding
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vocab.vector
                )
                """,
                payload_rows,
            )

            created_indexes: list[str] = []
            for idx_name, ddl_template in CONCEPT_EMBEDDINGS_INDEX_DDLS:
                cur.execute(
                    ddl_template.format(
                        m=cfg.hnsw_m,
                        ef_construction=cfg.hnsw_ef_construction,
                    )
                )
                created_indexes.append(idx_name)

        conn.commit()

    # Run VACUUM ANALYZE outside a transaction block so PG18 planner stats are fresh.
    with psycopg.connect(conninfo, autocommit=True) as vac_conn, vac_conn.cursor() as cur:
        cur.execute("SET search_path = analytics_mart, vocab")
        cur.execute("VACUUM ANALYZE vocab.concept_embeddings")

        cur.execute(
            """
            SELECT domain_id, COUNT(*)
            FROM vocab.concept_embeddings
            GROUP BY domain_id
            ORDER BY COUNT(*) DESC, domain_id ASC
            """
        )
        counts_by_domain = {str(domain): int(cnt) for domain, cnt in cur.fetchall()}

    device_name = backend.device if isinstance(backend, SapBERTEmbedder) else "cpu-stub"
    elapsed = round(time.perf_counter() - start_ts, 3)

    return IndexBuildSummary(
        model_id=backend.model_id,
        model_revision=backend.model_revision,
        pooling_method=backend.pooling_method,
        embedding_dim=backend.dimension,
        device=device_name,
        total_rows=len(all_rows),
        standard_s_rows=len(standard_rows),
        atc_c_rows=len(atc_only_rows),
        counts_by_domain=counts_by_domain,
        created_indexes=tuple(created_indexes),
        elapsed_seconds=elapsed,
    )
