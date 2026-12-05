"""Stage 2: Versioned C5 SessionCohortState state machine, locked C4 retention & store."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from engine.contracts import (
    BasePopulationSpec,
    CohortFilterCriterion,
    ComparisonArmSpec,
    ConceptSetContract,
    ConfidenceBand,
    DateWindow,
    DemographicBounds,
    OMOPDomain,
    ResponseStatus,
    SessionCohortState,
    SQLSafetyExecutionReceipt,
    StatisticalComputeResult,
    StrictContractModel,
    TemporalGranularity,
    VisualRenderMode,
)
from engine.orchestrator.router import TurnDirective
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    AttemptDiagnostic,
    ConversationalOperation,
    IntentRoutingDecision,
    TabularResultSet,
)

DEFAULT_OBSERVATION_PERIOD_RULE = (
    "Active Synthea v3.3.0 Massachusetts 10K observation_period (clamped <= 2026-12-01)"
)

PhraseResolverFn = Callable[[str, str | None], ConceptSetContract]


class PriorTurnSnapshot(StrictContractModel):
    """Immutable snapshot of a completed turn for EXPLAIN_PRIOR and UNDO_STEP."""

    state_version: int
    cohort_state: SessionCohortState
    concept_sets: tuple[ConceptSetContract, ...] = ()
    sql_receipts: tuple[SQLSafetyExecutionReceipt, ...] = ()
    query_plan: AnalyticalQueryPlan | None = None
    routing: IntentRoutingDecision
    outcome_concept_set: ConceptSetContract | None = None
    attempt_diagnostics: tuple[AttemptDiagnostic, ...] = ()
    user_query: str | None = None
    tabular_result: TabularResultSet | None = None
    statistical_results: tuple[StatisticalComputeResult, ...] = ()
    render_mode: VisualRenderMode | None = None


@dataclass(frozen=True, slots=True)
class Stage2TransitionResult:
    """Outcome of Stage 2 C5 transition & Phase 3 concept resolution/reuse."""

    short_circuit_status: ResponseStatus | None
    short_circuit_reason: str | None
    cohort_state: SessionCohortState | None
    active_concept_sets: tuple[ConceptSetContract, ...]
    outcome_concept_set: ConceptSetContract | None = None
    newly_resolved_count: int = 0
    reused_locked_count: int = 0
    prior_snapshot_for_explain: PriorTurnSnapshot | None = None
    prior_snapshot_for_readonly: PriorTurnSnapshot | None = None
    restored_snapshot_for_undo: PriorTurnSnapshot | None = None


@runtime_checkable
class SessionStore(Protocol):
    """Persistence boundary for versioned C5 state DAG and locked C4 registries."""

    def get_latest_state(self, session_id: str) -> SessionCohortState | None: ...

    def get_state_version(
        self, session_id: str, state_version: int
    ) -> SessionCohortState | None: ...

    def list_versions(self, session_id: str) -> tuple[SessionCohortState, ...]: ...

    def save_turn_snapshot(self, session_id: str, snapshot: PriorTurnSnapshot) -> None: ...

    def get_turn_snapshot(
        self, session_id: str, state_version: int
    ) -> PriorTurnSnapshot | None: ...

    def get_latest_turn_snapshot(self, session_id: str) -> PriorTurnSnapshot | None: ...

    def get_locked_concept_sets(self, session_id: str) -> dict[str, ConceptSetContract]: ...

    def lock_concept_sets(
        self, session_id: str, concept_sets: Sequence[ConceptSetContract]
    ) -> None: ...

    def close(self) -> None: ...


class InMemorySessionStore:
    """Default zero-I/O in-memory store for C5 version DAG and locked C4 contracts."""

    def __init__(self) -> None:
        self._snapshots: dict[str, dict[int, PriorTurnSnapshot]] = {}
        self._locked_c4: dict[str, dict[str, ConceptSetContract]] = {}

    def get_latest_state(self, session_id: str) -> SessionCohortState | None:
        versions = self._snapshots.get(session_id)
        if not versions:
            return None
        latest_ver = max(versions)
        return versions[latest_ver].cohort_state

    def get_state_version(self, session_id: str, state_version: int) -> SessionCohortState | None:
        snap = self.get_turn_snapshot(session_id, state_version)
        return snap.cohort_state if snap is not None else None

    def list_versions(self, session_id: str) -> tuple[SessionCohortState, ...]:
        versions = self._snapshots.get(session_id)
        if not versions:
            return ()
        return tuple(versions[v].cohort_state for v in sorted(versions))

    def save_turn_snapshot(self, session_id: str, snapshot: PriorTurnSnapshot) -> None:
        bucket = self._snapshots.setdefault(session_id, {})
        bucket[snapshot.state_version] = snapshot

    def get_turn_snapshot(self, session_id: str, state_version: int) -> PriorTurnSnapshot | None:
        return self._snapshots.get(session_id, {}).get(state_version)

    def get_latest_turn_snapshot(self, session_id: str) -> PriorTurnSnapshot | None:
        versions = self._snapshots.get(session_id)
        if not versions:
            return None
        return versions[max(versions)]

    def get_locked_concept_sets(self, session_id: str) -> dict[str, ConceptSetContract]:
        return dict(self._locked_c4.get(session_id, {}))

    def lock_concept_sets(
        self, session_id: str, concept_sets: Sequence[ConceptSetContract]
    ) -> None:
        bucket = self._locked_c4.setdefault(session_id, {})
        for cs in concept_sets:
            bucket[cs.concept_set_id] = cs

    def close(self) -> None:
        return None


class SQLiteSessionStore:
    """Lazy-opened SQLite store for CLI/desktop persistence (never mutates PostgreSQL)."""

    def __init__(self, db_path: Path | None) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._closed = False

    def _ensure_conn(self) -> sqlite3.Connection | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("SQLiteSessionStore is closed.")
            if self._db_path is None:
                return None
            if self._conn is not None:
                return self._conn
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_snapshots (
                    session_id TEXT NOT NULL,
                    state_version INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, state_version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_concept_sets (
                    session_id TEXT NOT NULL,
                    concept_set_id TEXT NOT NULL,
                    contract_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, concept_set_id)
                )
                """
            )
            conn.commit()
            self._conn = conn
            return conn

    def get_latest_state(self, session_id: str) -> SessionCohortState | None:
        snap = self.get_latest_turn_snapshot(session_id)
        return snap.cohort_state if snap is not None else None

    def get_state_version(self, session_id: str, state_version: int) -> SessionCohortState | None:
        snap = self.get_turn_snapshot(session_id, state_version)
        return snap.cohort_state if snap is not None else None

    def list_versions(self, session_id: str) -> tuple[SessionCohortState, ...]:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return ()
            rows = conn.execute(
                "SELECT snapshot_json FROM session_snapshots WHERE session_id = ? "
                "ORDER BY state_version ASC",
                (session_id,),
            ).fetchall()
            return tuple(PriorTurnSnapshot.model_validate_json(row[0]).cohort_state for row in rows)

    def save_turn_snapshot(self, session_id: str, snapshot: PriorTurnSnapshot) -> None:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return
            conn.execute(
                """
                INSERT OR REPLACE INTO session_snapshots
                    (session_id, state_version, snapshot_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    snapshot.state_version,
                    snapshot.model_dump_json(),
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()

    def get_turn_snapshot(self, session_id: str, state_version: int) -> PriorTurnSnapshot | None:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return None
            row = conn.execute(
                "SELECT snapshot_json FROM session_snapshots "
                "WHERE session_id = ? AND state_version = ?",
                (session_id, state_version),
            ).fetchone()
            if row is None:
                return None
            return PriorTurnSnapshot.model_validate_json(row[0])

    def get_latest_turn_snapshot(self, session_id: str) -> PriorTurnSnapshot | None:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return None
            row = conn.execute(
                "SELECT snapshot_json FROM session_snapshots "
                "WHERE session_id = ? ORDER BY state_version DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return PriorTurnSnapshot.model_validate_json(row[0])

    def get_locked_concept_sets(self, session_id: str) -> dict[str, ConceptSetContract]:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return {}
            rows = conn.execute(
                "SELECT concept_set_id, contract_json FROM session_concept_sets "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            return {
                str(cid): ConceptSetContract.model_validate_json(payload) for cid, payload in rows
            }

    def lock_concept_sets(
        self, session_id: str, concept_sets: Sequence[ConceptSetContract]
    ) -> None:
        with self._lock:
            conn = self._ensure_conn()
            if conn is None or not concept_sets:
                return
            conn.executemany(
                """
                INSERT OR REPLACE INTO session_concept_sets
                    (session_id, concept_set_id, contract_json)
                VALUES (?, ?, ?)
                """,
                [(session_id, cs.concept_set_id, cs.model_dump_json()) for cs in concept_sets],
            )
            conn.commit()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def _find_locked_match(
    phrase: str,
    locked_registry: dict[str, ConceptSetContract],
) -> ConceptSetContract | None:
    """Match phrase against locked HIGH-confidence C4 contracts without re-querying Phase 3."""
    needle = phrase.strip().casefold()
    if not needle:
        return None
    for cs in locked_registry.values():
        if cs.confidence_band != ConfidenceBand.HIGH:
            continue
        if cs.entity_span.casefold() == needle:
            return cs
        for item in cs.concepts:
            if not item.is_excluded and item.concept_name.casefold() == needle:
                return cs
    return None


def _short_circuit_for_band(band: ConfidenceBand) -> ResponseStatus | None:
    if band == ConfidenceBand.AMBIGUOUS:
        return ResponseStatus.AMBIGUOUS_CLARIFICATION
    if band == ConfidenceBand.ZERO_COHORT:
        return ResponseStatus.ZERO_COHORT
    if band == ConfidenceBand.ABSTAIN:
        return ResponseStatus.ABSTAIN_OUT_OF_SCOPE
    return None


def _merge_base_population(
    prior_base: BasePopulationSpec | None,
    directive: TurnDirective,
    *,
    reset: bool,
) -> tuple[BasePopulationSpec, list[str]]:
    diffs: list[str] = []
    if reset or prior_base is None:
        min_age = directive.min_age
        max_age = directive.max_age
        genders = directive.allowed_gender_concept_ids
        races: tuple[int, ...] = ()
        start_d = directive.start_date
        end_d = directive.end_date
        obs_rule = DEFAULT_OBSERVATION_PERIOD_RULE
    else:
        min_age = (
            directive.min_age if directive.min_age is not None else prior_base.demographics.min_age
        )
        max_age = (
            directive.max_age if directive.max_age is not None else prior_base.demographics.max_age
        )
        genders = (
            directive.allowed_gender_concept_ids
            if directive.allowed_gender_concept_ids
            else prior_base.demographics.allowed_gender_concept_ids
        )
        races = prior_base.demographics.allowed_race_concept_ids
        start_d = (
            directive.start_date
            if directive.start_date is not None
            else prior_base.date_bounds.start_date
        )
        end_d = (
            directive.end_date
            if directive.end_date is not None
            else prior_base.date_bounds.end_date
        )
        obs_rule = prior_base.observation_period_rule

    if directive.min_age is not None or directive.max_age is not None:
        diffs.append(f"age=[{min_age or '*'}..{max_age or '*'}]")
    if directive.allowed_gender_concept_ids:
        diffs.append(f"gender_concept_ids={list(genders)}")
    if directive.start_date is not None or directive.end_date is not None:
        diffs.append(f"date_window=[{start_d or '*'}..{end_d or '*'}]")

    return (
        BasePopulationSpec(
            observation_period_rule=obs_rule,
            date_bounds=DateWindow(start_date=start_d, end_date=end_d),
            demographics=DemographicBounds(
                min_age=min_age,
                max_age=max_age,
                allowed_gender_concept_ids=genders,
                allowed_race_concept_ids=races,
            ),
        ),
        diffs,
    )


def _select_active_unit_id(
    concept_sets: Sequence[ConceptSetContract],
    prior_unit_id: int | None,
) -> int | None:
    for cs in concept_sets:
        if (
            any(c.domain_id == OMOPDomain.MEASUREMENT for c in cs.concepts)
            and cs.dominant_unit_concept_id is not None
        ):
            return cs.dominant_unit_concept_id
    return prior_unit_id


class SessionCohortStateManager:
    """Stage 2 versioned C5 state machine enforcing locked C4 retention & short-circuits."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store

    def apply_turn(
        self,
        *,
        session_id: str,
        user_query: str,
        directive: TurnDirective,
        resolve_phrase: PhraseResolverFn,
    ) -> Stage2TransitionResult:
        """Advance or inspect C5 SessionCohortState, short-circuiting on Phase 3 refusals."""
        op = directive.routing.operation
        latest_state = self._store.get_latest_state(session_id)
        locked_registry = self._store.get_locked_concept_sets(session_id)

        # 1. EXPLAIN_PRIOR: read-only inspection, zero Phase 3 or SQL execution.
        if op == ConversationalOperation.EXPLAIN_PRIOR:
            latest_snap = self._store.get_latest_turn_snapshot(session_id)
            if latest_snap is None:
                return Stage2TransitionResult(
                    short_circuit_status=ResponseStatus.EXECUTION_FAILED,
                    short_circuit_reason=(
                        "No prior verified query exists in this session to explain."
                    ),
                    cohort_state=None,
                    active_concept_sets=(),
                )
            return Stage2TransitionResult(
                short_circuit_status=None,
                short_circuit_reason=None,
                cohort_state=latest_snap.cohort_state,
                active_concept_sets=latest_snap.concept_sets,
                reused_locked_count=len(latest_snap.concept_sets),
                prior_snapshot_for_explain=latest_snap,
            )

        # 1B. CHART_REQUEST / EXPORT_REQUEST: non-advancing read-only over latest verified rows.
        if op in (
            ConversationalOperation.CHART_REQUEST,
            ConversationalOperation.EXPORT_REQUEST,
        ):
            latest_snap = self._store.get_latest_turn_snapshot(session_id)
            if (
                latest_snap is None
                or latest_snap.tabular_result is None
                or latest_snap.tabular_result.row_count == 0
            ):
                return Stage2TransitionResult(
                    short_circuit_status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                    short_circuit_reason=(
                        "No active verified result table exists in this session to chart or "
                        "export. Run a clinical cohort query first."
                    ),
                    cohort_state=latest_state,
                    active_concept_sets=latest_snap.concept_sets if latest_snap else (),
                )
            return Stage2TransitionResult(
                short_circuit_status=None,
                short_circuit_reason=None,
                cohort_state=latest_snap.cohort_state,
                active_concept_sets=latest_snap.concept_sets,
                outcome_concept_set=latest_snap.outcome_concept_set,
                reused_locked_count=len(latest_snap.concept_sets),
                prior_snapshot_for_readonly=latest_snap,
            )

        # 1C. LINE_LIST empty-cohort guard (never dump full patient database without a cohort).
        turn_has_filter = any(
            [
                directive.min_age is not None,
                directive.max_age is not None,
                bool(directive.allowed_gender_concept_ids),
                directive.start_date is not None,
                directive.end_date is not None,
            ]
        )
        turn_has_clinical = bool(
            directive.inclusion_phrases
            or directive.exclusion_phrases
            or directive.arm_phrases
            or directive.outcome_phrase
        )
        effective_prior = None if directive.topic_pivot_detected else latest_state
        prior_has_clinical = False
        prior_has_filter = False
        if effective_prior is not None:
            latest_snap_for_ll = self._store.get_latest_turn_snapshot(session_id)
            prior_has_clinical = bool(
                effective_prior.inclusion_criteria
                or effective_prior.exclusion_criteria
                or effective_prior.comparison_arms
                or (
                    latest_snap_for_ll is not None
                    and latest_snap_for_ll.outcome_concept_set is not None
                )
            )
            p_dem = effective_prior.base_population.demographics
            p_dates = effective_prior.base_population.date_bounds
            prior_has_filter = any(
                [
                    p_dem.min_age is not None,
                    p_dem.max_age is not None,
                    bool(p_dem.allowed_gender_concept_ids),
                    bool(p_dem.allowed_race_concept_ids),
                    p_dates.start_date is not None,
                    p_dates.end_date is not None,
                ]
            )
        if (
            op == ConversationalOperation.LINE_LIST
            and not turn_has_clinical
            and not turn_has_filter
            and not prior_has_clinical
            and not prior_has_filter
        ):
            return Stage2TransitionResult(
                short_circuit_status=ResponseStatus.AMBIGUOUS_CLARIFICATION,
                short_circuit_reason=(
                    "No active cohort is defined yet. Please specify a clinical cohort "
                    "before requesting a patient-level chart-review line list."
                ),
                cohort_state=latest_state,
                active_concept_sets=(),
            )

        # 2. UNDO_STEP: lossless branching (new state_version = latest + 1, parent_version = target)
        if op == ConversationalOperation.UNDO_STEP:
            if latest_state is None:
                return Stage2TransitionResult(
                    short_circuit_status=ResponseStatus.EXECUTION_FAILED,
                    short_circuit_reason="Cannot undo: session has no prior state versions.",
                    cohort_state=None,
                    active_concept_sets=(),
                )
            target_version = directive.routing.requested_undo_version or latest_state.parent_version
            if (
                target_version is None
                or target_version <= 0
                or target_version >= latest_state.state_version
            ):
                return Stage2TransitionResult(
                    short_circuit_status=ResponseStatus.EXECUTION_FAILED,
                    short_circuit_reason=(
                        f"Cannot undo from v{latest_state.state_version}: "
                        f"no valid prior target version ({target_version})."
                    ),
                    cohort_state=latest_state,
                    active_concept_sets=(),
                )
            target_snap = self._store.get_turn_snapshot(session_id, target_version)
            if target_snap is None:
                return Stage2TransitionResult(
                    short_circuit_status=ResponseStatus.EXECUTION_FAILED,
                    short_circuit_reason=(
                        f"Target version v{target_version} not found in SessionStore."
                    ),
                    cohort_state=latest_state,
                    active_concept_sets=(),
                )
            target_state = target_snap.cohort_state
            new_version = latest_state.state_version + 1
            restored_state = SessionCohortState(
                session_id=session_id,
                state_version=new_version,
                parent_version=target_version,
                base_population=target_state.base_population,
                index_event_anchor=target_state.index_event_anchor,
                active_concept_set_ids=target_state.active_concept_set_ids,
                inclusion_criteria=target_state.inclusion_criteria,
                exclusion_criteria=target_state.exclusion_criteria,
                comparison_arms=target_state.comparison_arms,
                active_granularity=target_state.active_granularity,
                active_unit_concept_id=target_state.active_unit_concept_id,
                turn_diff_summary=(
                    f"Rolled back from v{latest_state.state_version} to v{target_version} "
                    f"(restored {len(target_state.inclusion_criteria)} inclusion, "
                    f"{len(target_state.exclusion_criteria)} exclusion criteria)."
                ),
            )
            restored_c4s = [
                locked_registry[cid]
                for cid in restored_state.active_concept_set_ids
                if cid in locked_registry
            ]
            active_c4s = tuple(restored_c4s) if restored_c4s else target_snap.concept_sets
            if target_snap.outcome_concept_set is not None and all(
                c.concept_set_id != target_snap.outcome_concept_set.concept_set_id
                for c in active_c4s
            ):
                active_c4s = (*active_c4s, target_snap.outcome_concept_set)
            return Stage2TransitionResult(
                short_circuit_status=None,
                short_circuit_reason=None,
                cohort_state=restored_state,
                active_concept_sets=active_c4s,
                outcome_concept_set=target_snap.outcome_concept_set,
                reused_locked_count=len(active_c4s),
                restored_snapshot_for_undo=target_snap,
            )

        # 3. Resolve new phrases while reusing locked C4 sets on inherited spans.
        is_reset = (
            op == ConversationalOperation.NEW_ANALYSIS
            or latest_state is None
            or directive.topic_pivot_detected
        )
        reuse_allowed = not is_reset

        newly_resolved: list[ConceptSetContract] = []
        reused_count = 0
        resolved_inc: list[ConceptSetContract] = []
        resolved_exc: list[ConceptSetContract] = []
        resolved_arms: list[ConceptSetContract] = []
        outcome_c4: ConceptSetContract | None = None
        turn_phrase_cache: dict[str, ConceptSetContract] = {}

        total_entities = (
            len(directive.inclusion_phrases)
            + len(directive.exclusion_phrases)
            + len(directive.arm_phrases)
            + (1 if directive.outcome_phrase else 0)
        )

        def _resolve_or_reuse(phrase: str) -> ConceptSetContract:
            nonlocal reused_count
            norm_key = phrase.strip().casefold()
            if norm_key in turn_phrase_cache:
                reused_count += 1
                return turn_phrase_cache[norm_key]
            if reuse_allowed:
                cached = _find_locked_match(phrase, locked_registry)
                if cached is not None:
                    reused_count += 1
                    turn_phrase_cache[norm_key] = cached
                    return cached
            # On multi-entity turns (e.g., HbA1c + diabetic + metformin vs insulin), scope
            # context_text to the isolated entity span so cross-clause words like "levels"
            # cannot contaminate M3 domain inference.
            ctx = phrase if total_entities > 1 else user_query
            fresh = resolve_phrase(phrase, ctx)
            newly_resolved.append(fresh)
            turn_phrase_cache[norm_key] = fresh
            return fresh

        for phrase in directive.inclusion_phrases:
            resolved_inc.append(_resolve_or_reuse(phrase))
        for phrase in directive.exclusion_phrases:
            resolved_exc.append(_resolve_or_reuse(phrase))
        for phrase in directive.arm_phrases:
            resolved_arms.append(_resolve_or_reuse(phrase))
        if directive.outcome_phrase:
            outcome_c4 = _resolve_or_reuse(directive.outcome_phrase)
        elif op == ConversationalOperation.LINE_LIST and not is_reset:
            latest_snap = self._store.get_latest_turn_snapshot(session_id)
            if latest_snap is not None and latest_snap.outcome_concept_set is not None:
                outcome_c4 = latest_snap.outcome_concept_set
                if outcome_c4.confidence_band == ConfidenceBand.HIGH:
                    locked_registry[outcome_c4.concept_set_id] = outcome_c4

        all_turn_c4s = [*resolved_inc, *resolved_exc, *resolved_arms]
        if outcome_c4 is not None:
            all_turn_c4s.append(outcome_c4)

        # Hard Phase 3 Refusal Short-Circuit Check (never mutate C5 on refusal!).
        # Empty exclusion sets (A \ ∅ = A) must NOT abort the active inclusion cohort.
        required_turn_c4s = [*resolved_inc, *resolved_arms]
        if outcome_c4 is not None:
            required_turn_c4s.append(outcome_c4)
        for cs in required_turn_c4s:
            sc_status = _short_circuit_for_band(cs.confidence_band)
            if sc_status is not None:
                return Stage2TransitionResult(
                    short_circuit_status=sc_status,
                    short_circuit_reason=(
                        f"Phase 3 returned {cs.confidence_band.value} for '{cs.entity_span}'."
                    ),
                    cohort_state=latest_state,
                    active_concept_sets=tuple(all_turn_c4s),
                    newly_resolved_count=len(newly_resolved),
                    reused_locked_count=reused_count,
                )
        for cs in resolved_exc:
            if cs.confidence_band in (ConfidenceBand.AMBIGUOUS, ConfidenceBand.ABSTAIN):
                sc_status = _short_circuit_for_band(cs.confidence_band)
                return Stage2TransitionResult(
                    short_circuit_status=sc_status,
                    short_circuit_reason=(
                        f"Phase 3 returned {cs.confidence_band.value} for exclusion "
                        f"'{cs.entity_span}'."
                    ),
                    cohort_state=latest_state,
                    active_concept_sets=tuple(all_turn_c4s),
                    newly_resolved_count=len(newly_resolved),
                    reused_locked_count=reused_count,
                )

        active_exc = [cs for cs in resolved_exc if cs.confidence_band == ConfidenceBand.HIGH]
        empty_exc = [cs for cs in resolved_exc if cs.confidence_band == ConfidenceBand.ZERO_COHORT]

        # Lock ONLY newly verified HIGH-confidence C4 contracts in SessionStore.
        high_newly_resolved = [
            cs for cs in newly_resolved if cs.confidence_band == ConfidenceBand.HIGH
        ]
        if high_newly_resolved:
            self._store.lock_concept_sets(session_id, high_newly_resolved)
            for cs in high_newly_resolved:
                locked_registry[cs.concept_set_id] = cs

        # 4. Build immutable next SessionCohortState version.
        if latest_state is None:
            next_version = 1
            parent_version: int | None = None
        else:
            next_version = latest_state.state_version + 1
            parent_version = latest_state.state_version

        base_pop, mod_diffs = _merge_base_population(
            latest_state.base_population if latest_state else None,
            directive,
            reset=is_reset,
        )

        if is_reset:
            inclusion_criteria = [
                CohortFilterCriterion(
                    criterion_id=f"inc-{cs.concept_set_id}",
                    concept_set_id=cs.concept_set_id,
                    label=cs.entity_span,
                )
                for cs in resolved_inc
            ]
            exclusion_criteria = [
                CohortFilterCriterion(
                    criterion_id=f"exc-{cs.concept_set_id}",
                    concept_set_id=cs.concept_set_id,
                    label=cs.entity_span,
                )
                for cs in active_exc
            ]
            comparison_arms: list[ComparisonArmSpec] = []
            granularity = directive.routing.requested_granularity or TemporalGranularity.NONE
            prior_unit = None
            diff_parts: list[str] = []
            if directive.topic_pivot_detected and latest_state is not None:
                diff_parts.append(
                    f"Topic-pivot reset from v{latest_state.state_version}; cleared prior criteria"
                )
            else:
                diff_parts.append("Initialized cohort v1")
        else:
            assert latest_state is not None
            inclusion_criteria = list(latest_state.inclusion_criteria)
            existing_inc_ids = {c.concept_set_id for c in inclusion_criteria}
            for cs in resolved_inc:
                if cs.concept_set_id not in existing_inc_ids:
                    inclusion_criteria.append(
                        CohortFilterCriterion(
                            criterion_id=f"inc-{cs.concept_set_id}",
                            concept_set_id=cs.concept_set_id,
                            label=cs.entity_span,
                        )
                    )
                    existing_inc_ids.add(cs.concept_set_id)

            exclusion_criteria = list(latest_state.exclusion_criteria)
            existing_exc_ids = {c.concept_set_id for c in exclusion_criteria}
            for cs in active_exc:
                if cs.concept_set_id not in existing_exc_ids:
                    exclusion_criteria.append(
                        CohortFilterCriterion(
                            criterion_id=f"exc-{cs.concept_set_id}",
                            concept_set_id=cs.concept_set_id,
                            label=cs.entity_span,
                        )
                    )
                    existing_exc_ids.add(cs.concept_set_id)

            comparison_arms = list(latest_state.comparison_arms)
            if op == ConversationalOperation.LINE_LIST or (
                op == ConversationalOperation.ADD_BREAKDOWN
                and directive.routing.requested_granularity is None
            ):
                granularity = TemporalGranularity.NONE
            else:
                granularity = (
                    directive.routing.requested_granularity or latest_state.active_granularity
                )
            prior_unit = latest_state.active_unit_concept_id
            diff_parts = [f"Extended v{latest_state.state_version} ({op.value})"]
            if op == ConversationalOperation.LINE_LIST:
                diff_parts.append("mode=COHORT_LINE_LIST")

        if resolved_arms:
            comp_set = set(directive.complement_arm_indices)

            def _complement_label(cs: ConceptSetContract) -> str:
                dom = next((c.domain_id for c in cs.concepts if not c.is_excluded), None)
                if dom in (OMOPDomain.CONDITION, OMOPDomain.PROCEDURE):
                    return f"Without {cs.entity_span}"
                return f"Not on {cs.entity_span}"

            comparison_arms = [
                ComparisonArmSpec(
                    arm_id=f"arm-{idx + 1}",
                    label=(_complement_label(cs) if idx in comp_set else cs.entity_span),
                    concept_set_ids=(cs.concept_set_id,),
                )
                for idx, cs in enumerate(resolved_arms)
            ]

        active_ids: list[str] = []
        for item in (*inclusion_criteria, *exclusion_criteria):
            if item.concept_set_id not in active_ids:
                active_ids.append(item.concept_set_id)
        for arm in comparison_arms:
            for cid in arm.concept_set_ids:
                if cid not in active_ids:
                    active_ids.append(cid)
        if outcome_c4 is not None and outcome_c4.concept_set_id not in active_ids:
            active_ids.append(outcome_c4.concept_set_id)

        active_unit_id = _select_active_unit_id(all_turn_c4s, prior_unit)

        if resolved_inc:
            diff_parts.append("included=[" + ", ".join(cs.entity_span for cs in resolved_inc) + "]")
        if active_exc:
            diff_parts.append("excluded=[" + ", ".join(cs.entity_span for cs in active_exc) + "]")
        if empty_exc:
            diff_parts.append(
                "empty_exclusions=["
                + ", ".join(f"{cs.entity_span} (n=0; A\\∅=A)" for cs in empty_exc)
                + "]"
            )
        if comparison_arms:
            diff_parts.append("arms=[" + " vs ".join(arm.label for arm in comparison_arms) + "]")
        if outcome_c4 is not None:
            diff_parts.append(f"outcome={outcome_c4.entity_span}")
        if directive.routing.breakdown_dimensions:
            diff_parts.append("breakdown=" + ",".join(directive.routing.breakdown_dimensions))
        if granularity != TemporalGranularity.NONE:
            diff_parts.append(f"granularity={granularity.value}")
        diff_parts.extend(mod_diffs)

        new_state = SessionCohortState(
            session_id=session_id,
            state_version=next_version,
            parent_version=parent_version,
            base_population=base_pop,
            index_event_anchor=None if is_reset else latest_state.index_event_anchor,
            active_concept_set_ids=tuple(active_ids),
            inclusion_criteria=tuple(inclusion_criteria),
            exclusion_criteria=tuple(exclusion_criteria),
            comparison_arms=tuple(comparison_arms),
            active_granularity=granularity,
            active_unit_concept_id=active_unit_id,
            turn_diff_summary="; ".join(diff_parts),
        )

        active_c4s = tuple(locked_registry[cid] for cid in active_ids if cid in locked_registry)
        return Stage2TransitionResult(
            short_circuit_status=None,
            short_circuit_reason=None,
            cohort_state=new_state,
            active_concept_sets=active_c4s,
            outcome_concept_set=outcome_c4,
            newly_resolved_count=len(newly_resolved),
            reused_locked_count=reused_count,
        )


__all__ = [
    "DEFAULT_OBSERVATION_PERIOD_RULE",
    "InMemorySessionStore",
    "PhraseResolverFn",
    "PriorTurnSnapshot",
    "SQLiteSessionStore",
    "SessionCohortStateManager",
    "SessionStore",
    "Stage2TransitionResult",
]
