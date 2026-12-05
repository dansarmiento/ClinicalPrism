"""Thread-safe turn ledger decoupling monotonic turn_seq from C5 state_version."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import Field, StrictBool, StrictInt

from desktop_ui.models import SessionSummary
from engine.contracts import (
    StageTelemetryEntry,
    StrictContractModel,
    TriModalResponseEnvelope,
)
from engine.orchestrator import (
    AnalyticalQueryPlan,
    AttemptDiagnostic,
    IntentRoutingDecision,
    TabularResultSet,
    TurnLLMTelemetry,
)


class StoredTurnRecord(StrictContractModel):
    """Immutable turn record persisted in TurnLedger keyed by monotonic (session_id, turn_seq)."""

    session_id: str = Field(min_length=1)
    turn_seq: StrictInt = Field(ge=1)
    c5_state_version: StrictInt | None = Field(default=None, ge=1)
    parent_c5_version: StrictInt | None = Field(default=None, ge=1)
    advances_c5_state: StrictBool = False
    turn_index: StrictInt = Field(ge=0)
    user_query: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    response_envelope: TriModalResponseEnvelope
    routing: IntentRoutingDecision | None = None
    query_plan: AnalyticalQueryPlan | None = None
    stage_waterfall: tuple[StageTelemetryEntry, ...] = ()
    attempt_diagnostics: tuple[AttemptDiagnostic, ...] = ()
    tabular_result: TabularResultSet | None = None
    llm_telemetry: TurnLLMTelemetry | None = None
    short_circuit_reason: str | None = None


@runtime_checkable
class TurnLedger(Protocol):
    """Thread-safe persistence boundary for UI turn history."""

    def save_turn(self, record: StoredTurnRecord) -> None: ...

    def get_turn(self, session_id: str, turn_seq: int) -> StoredTurnRecord | None: ...

    def get_turn_by_c5_version(
        self, session_id: str, c5_state_version: int
    ) -> StoredTurnRecord | None: ...

    def get_latest_c5_version(self, session_id: str) -> int | None: ...

    def list_turns(self, session_id: str) -> tuple[StoredTurnRecord, ...]: ...

    def get_latest_turn(self, session_id: str) -> StoredTurnRecord | None: ...

    def list_sessions(self) -> tuple[SessionSummary, ...]: ...

    def next_turn_index(self, session_id: str) -> int: ...

    def next_turn_seq(self, session_id: str) -> int: ...

    def close(self) -> None: ...


def _summarize_sessions(
    records_by_session: dict[str, list[StoredTurnRecord]],
) -> tuple[SessionSummary, ...]:
    summaries: list[SessionSummary] = []
    for sid, records in records_by_session.items():
        if not records:
            continue
        ordered = sorted(records, key=lambda r: r.turn_seq)
        latest = ordered[-1]
        c5_vers = [
            r.c5_state_version
            for r in ordered
            if r.advances_c5_state and r.c5_state_version is not None
        ]
        summaries.append(
            SessionSummary(
                session_id=sid,
                latest_turn_seq=latest.turn_seq,
                latest_c5_version=max(c5_vers) if c5_vers else None,
                turn_count=len(ordered),
                updated_at=latest.created_at,
                latest_query=latest.user_query,
            )
        )
    summaries.sort(key=lambda s: s.updated_at, reverse=True)
    return tuple(summaries)


class InMemoryTurnLedger:
    """Thread-safe in-memory TurnLedger for demo mode and offline tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[int, StoredTurnRecord]] = {}

    def save_turn(self, record: StoredTurnRecord) -> None:
        with self._lock:
            bucket = self._records.setdefault(record.session_id, {})
            bucket[record.turn_seq] = record

    def get_turn(self, session_id: str, turn_seq: int) -> StoredTurnRecord | None:
        with self._lock:
            return self._records.get(session_id, {}).get(turn_seq)

    def get_turn_by_c5_version(
        self, session_id: str, c5_state_version: int
    ) -> StoredTurnRecord | None:
        with self._lock:
            bucket = self._records.get(session_id, {})
            for seq in sorted(bucket, reverse=True):
                rec = bucket[seq]
                if rec.advances_c5_state and rec.c5_state_version == c5_state_version:
                    return rec
            return None

    def get_latest_c5_version(self, session_id: str) -> int | None:
        with self._lock:
            bucket = self._records.get(session_id, {})
            vers = [
                r.c5_state_version
                for r in bucket.values()
                if r.advances_c5_state and r.c5_state_version is not None
            ]
            return max(vers) if vers else None

    def list_turns(self, session_id: str) -> tuple[StoredTurnRecord, ...]:
        with self._lock:
            bucket = self._records.get(session_id, {})
            return tuple(bucket[seq] for seq in sorted(bucket))

    def get_latest_turn(self, session_id: str) -> StoredTurnRecord | None:
        with self._lock:
            bucket = self._records.get(session_id, {})
            if not bucket:
                return None
            return bucket[max(bucket)]

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        with self._lock:
            grouped = {sid: list(bucket.values()) for sid, bucket in self._records.items()}
            return _summarize_sessions(grouped)

    def next_turn_index(self, session_id: str) -> int:
        with self._lock:
            bucket = self._records.get(session_id, {})
            if not bucket:
                return 0
            return max(r.turn_index for r in bucket.values()) + 1

    def next_turn_seq(self, session_id: str) -> int:
        with self._lock:
            bucket = self._records.get(session_id, {})
            return (max(bucket) + 1) if bucket else 1

    def close(self) -> None:
        return None


class SQLiteTurnLedger:
    """Thread-safe indexed SQLite TurnLedger for local live mode persistence."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    def _ensure_conn(self) -> sqlite3.Connection:
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteTurnLedger is closed.")
            if self._conn is not None:
                return self._conn
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)

            existing = {row[1] for row in conn.execute("PRAGMA table_info(ui_turns)").fetchall()}
            if existing and "turn_seq" not in existing:
                conn.execute("DROP TABLE ui_turns")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ui_turns (
                    session_id TEXT NOT NULL,
                    turn_seq INTEGER NOT NULL,
                    turn_index INTEGER NOT NULL,
                    c5_state_version INTEGER,
                    parent_c5_version INTEGER,
                    advances_c5_state INTEGER NOT NULL DEFAULT 0,
                    user_query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, turn_seq)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ui_turns_c5_version
                ON ui_turns (session_id, c5_state_version, advances_c5_state)
                """
            )
            conn.commit()
            self._conn = conn
            return conn

    def save_turn(self, record: StoredTurnRecord) -> None:
        with self._lock:
            conn = self._ensure_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO ui_turns (
                    session_id,
                    turn_seq,
                    turn_index,
                    c5_state_version,
                    parent_c5_version,
                    advances_c5_state,
                    user_query,
                    status,
                    created_at,
                    record_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.session_id,
                    record.turn_seq,
                    record.turn_index,
                    record.c5_state_version,
                    record.parent_c5_version,
                    1 if record.advances_c5_state else 0,
                    record.user_query,
                    record.response_envelope.status.value,
                    record.created_at,
                    record.model_dump_json(),
                ),
            )
            conn.commit()

    def get_turn(self, session_id: str, turn_seq: int) -> StoredTurnRecord | None:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT record_json FROM ui_turns WHERE session_id = ? AND turn_seq = ?",
                (session_id, turn_seq),
            ).fetchone()
            if row is None:
                return None
            return StoredTurnRecord.model_validate_json(row[0])

    def get_turn_by_c5_version(
        self, session_id: str, c5_state_version: int
    ) -> StoredTurnRecord | None:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                """
                SELECT record_json FROM ui_turns
                WHERE session_id = ? AND c5_state_version = ? AND advances_c5_state = 1
                ORDER BY turn_seq DESC LIMIT 1
                """,
                (session_id, c5_state_version),
            ).fetchone()
            if row is None:
                return None
            return StoredTurnRecord.model_validate_json(row[0])

    def get_latest_c5_version(self, session_id: str) -> int | None:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                """
                SELECT MAX(c5_state_version) FROM ui_turns
                WHERE session_id = ? AND advances_c5_state = 1 AND c5_state_version IS NOT NULL
                """,
                (session_id,),
            ).fetchone()
            if row is None or row[0] is None:
                return None
            return int(row[0])

    def list_turns(self, session_id: str) -> tuple[StoredTurnRecord, ...]:
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                "SELECT record_json FROM ui_turns WHERE session_id = ? ORDER BY turn_seq ASC",
                (session_id,),
            ).fetchall()
            return tuple(StoredTurnRecord.model_validate_json(row[0]) for row in rows)

    def get_latest_turn(self, session_id: str) -> StoredTurnRecord | None:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT record_json FROM ui_turns WHERE session_id = ? "
                "ORDER BY turn_seq DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return StoredTurnRecord.model_validate_json(row[0])

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        """Summarize sessions strictly from scalar index columns without JSON deserialization."""
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                """
                SELECT
                    t.session_id,
                    t.turn_seq,
                    agg.latest_c5_version,
                    agg.turn_count,
                    t.created_at,
                    t.user_query
                FROM ui_turns AS t
                JOIN (
                    SELECT
                        session_id,
                        MAX(turn_seq) AS max_turn_seq,
                        COUNT(*) AS turn_count,
                        MAX(CASE WHEN advances_c5_state = 1 THEN c5_state_version ELSE NULL END)
                            AS latest_c5_version
                    FROM ui_turns
                    GROUP BY session_id
                ) AS agg
                  ON t.session_id = agg.session_id AND t.turn_seq = agg.max_turn_seq
                ORDER BY t.created_at DESC
                """
            ).fetchall()
            return tuple(
                SessionSummary(
                    session_id=str(sid),
                    latest_turn_seq=int(max_seq),
                    latest_c5_version=int(latest_c5) if latest_c5 is not None else None,
                    turn_count=int(cnt),
                    updated_at=str(created_at),
                    latest_query=str(query),
                )
                for sid, max_seq, latest_c5, cnt, created_at, query in rows
            )

    def next_turn_index(self, session_id: str) -> int:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT MAX(turn_index) FROM ui_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None or row[0] is None:
                return 0
            return int(row[0]) + 1

    def next_turn_seq(self, session_id: str) -> int:
        with self._lock:
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT MAX(turn_seq) FROM ui_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None or row[0] is None:
                return 1
            return int(row[0]) + 1

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(UTC).isoformat()


__all__ = [
    "InMemoryTurnLedger",
    "SQLiteTurnLedger",
    "StoredTurnRecord",
    "TurnLedger",
    "utc_now_iso",
]
