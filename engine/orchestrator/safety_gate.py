"""4-Layer PostgreSQL Safety Gate & Bounded Max-3 Reflective Retry Loop (Milestone M4)."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

import psycopg
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import Scope, build_scope

from engine.contracts import (
    CohortSanityStatus,
    ConceptSetContract,
    ConfidenceBand,
    DatabaseSchema,
    ExplainPlanSummary,
    OMOPDomain,
    PostgresReadOnlyRole,
    SQLFailureBucket,
    SQLSafetyExecutionReceipt,
)
from engine.orchestrator.config import (
    ALWAYS_BLOCKED_SEQ_SCAN_TABLES,
    LARGE_EVENT_MART_TABLES,
    SMALL_SUMMARY_MART_TABLES,
    ExplainCostGateConfig,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    SchemaTargetArm,
    require_role_password,
)
from engine.orchestrator.types import (
    AnalyticalQueryPlan,
    ASTValidationResult,
    AttemptDiagnostic,
    ExplainCheckResult,
    PlanMode,
    SafetyGateOutcome,
    SanityCheckResult,
    ScalarValue,
    TabularResultSet,
)

SQLRefiner = Callable[[str, AttemptDiagnostic], str | None]

# Mirror frozen C6 regexes verbatim + comment-separated variants so blocked-schema redaction
# guarantees 100% Pydantic parity even against `synthea_raw/*comment*/.patients`.
_SYNTHEA_RAW_PREFIX_RE = re.compile(
    r'(?:\b|"|\')synthea_raw(?:"|\')?(?:\s|/\*.*?\*/|--[^\n]*(?:\n|$))*\.',
    re.IGNORECASE | re.DOTALL,
)
_OMOP_CDM_PREFIX_RE = re.compile(
    r'(?:\b|"|\')omop_cdm(?:"|\')?(?:\s|/\*.*?\*/|--[^\n]*(?:\n|$))*\.',
    re.IGNORECASE | re.DOTALL,
)

_FORBIDDEN_SCHEMAS: frozenset[str] = frozenset(
    {"synthea_raw", "pg_catalog", "information_schema", "pg_temp", "public"}
)

_FORBIDDEN_FUNCTION_PREFIXES: tuple[str, ...] = ("pg_", "lo_", "dblink", "to_reg")
_FORBIDDEN_FUNCTION_SUBSTRINGS: tuple[str, ...] = (
    "_to_xml",
    "xmlschema",
    "cursor_to_xml",
)
_FORBIDDEN_EXACT_FUNCTIONS: frozenset[str] = frozenset(
    {
        "set_config",
        "current_setting",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "table_to_xml",
        "table_to_xml_and_xmlschema",
        "schema_to_xml",
        "database_to_xml",
        "cursor_to_xml",
        "xpath",
        "xpath_exists",
        "txid_current",
        "copy",
        "current_user",
        "session_user",
        "user",
        "current_role",
        "current_database",
        "current_catalog",
        "current_schema",
        "current_schemas",
        "version",
        "inet_server_addr",
        "inet_server_port",
        "inet_client_addr",
        "inet_client_port",
        "has_table_privilege",
        "has_schema_privilege",
        "has_database_privilege",
        "has_any_column_privilege",
        "has_column_privilege",
        "has_function_privilege",
        "generate_series",
        "exploding_generate_series",
    }
)
_FORBIDDEN_SESSION_KEYWORD_COLUMNS: frozenset[str] = frozenset(
    {
        "current_user",
        "session_user",
        "user",
        "current_role",
        "current_database",
        "current_catalog",
        "current_schema",
    }
)
_FORBIDDEN_OID_TYPES: frozenset[str] = frozenset(
    {
        "regclass",
        "regproc",
        "regprocedure",
        "regoper",
        "regoperator",
        "regtype",
        "regrole",
        "regnamespace",
        "regconfig",
        "regdictionary",
    }
)
_COMPOSITE_JSON_FUNCTIONS: frozenset[str] = frozenset({"row_to_json", "to_json", "to_jsonb"})
_SAFE_TABLE_VALUED_FUNCTIONS: frozenset[str] = frozenset(
    {"unnest", "json_array_elements", "jsonb_array_elements"}
)

_DISALLOWED_AST_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Command,
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Alter,
    exp.Drop,
    exp.TruncateTable,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Set,
    exp.Grant,
    exp.Copy,
    exp.Analyze,
    exp.Pragma,
    exp.Into,
    exp.Lock,
)

# Pre-parse guard for PostgreSQL statements that sqlglot may parse into Command or fail oddly.
_DISALLOWED_STATEMENT_PREFIX_RE = re.compile(
    r"^\s*(?:DO\b|CALL\b|COPY\b|BEGIN\b|COMMIT\b|ROLLBACK\b|SAVEPOINT\b|RELEASE\b|"
    r"SET\b|RESET\b|LOCK\b|PREPARE\b|EXECUTE\b|DEALLOCATE\b|VACUUM\b|ANALYZE\b|"
    r"EXPLAIN\b|GRANT\b|REVOKE\b|TRUNCATE\b|INSERT\b|UPDATE\b|DELETE\b|MERGE\b|"
    r"CREATE\b|ALTER\b|DROP\b|DISCARD\b|LISTEN\b|NOTIFY\b)",
    re.IGNORECASE,
)

_CONCEPT_OR_PERSON_FILTER_RE = re.compile(r"\b(?:[a-z0-9_]+_concept_id|person_id)\b", re.IGNORECASE)
_ISO_DATE_LITERAL_RE = re.compile(r"'(20\d{2}-\d{2}-\d{2})'")
_LARGE_EVENT_MART_BARE_NAMES: frozenset[str] = frozenset(
    t.split(".", 1)[1] for t in LARGE_EVENT_MART_TABLES
)
_SMALL_SUMMARY_MART_BARE_NAMES: frozenset[str] = frozenset(
    t.split(".", 1)[1] for t in SMALL_SUMMARY_MART_TABLES
)
_ALWAYS_BLOCKED_SEQ_SCAN_BARE_NAMES: frozenset[str] = frozenset(
    t.split(".", 1)[1] for t in ALWAYS_BLOCKED_SEQ_SCAN_TABLES
)
_ZERO_COUNT_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "patient_count",
        "person_count",
        "distinct_persons",
        "distinct_patients",
        "event_count",
        "n_patients",
        "n_persons",
        "cohort_count",
        "count",
        "affected_persons",
        "incident_patients",
        "exposed_patient_count",
        "readmission_count",
        "procedure_count",
        "visit_count",
    }
)
_COUNT_COLUMN_SUFFIXES: tuple[str, ...] = ("_count", "_patients", "_persons")
_DENOMINATOR_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "active_person_count",
        "active_person_years",
        "total_person_years",
        "denominator",
        "denom_count",
        "population_count",
        "total_patients",
        "total_persons",
    }
)
_NUMERIC_METRIC_COLUMN_PREFIXES: tuple[str, ...] = (
    "value_as_number",
    "mean_",
    "median_",
    "avg_",
    "p50_",
    "rate_",
    "prevalence_",
    "incidence_",
    "readmission_",
    "duration_",
)
_NUMERIC_METRIC_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "avg",
        "mean",
        "median",
        "p50",
        "rate",
        "pct",
        "value",
        "value_as_number",
    }
)
_NUMERIC_METRIC_COLUMN_SUFFIXES: tuple[str, ...] = (
    "_avg",
    "_mean",
    "_median",
    "_p50",
    "_rate",
    "_pct",
)
_UNIT_SUMMARY_EXACT_NAMES: frozenset[str] = frozenset(
    {"avg", "mean", "median", "p50", "value", "value_as_number"}
)
_UNIT_SUMMARY_PREFIXES: tuple[str, ...] = (
    "value_as_number",
    "mean_",
    "median_",
    "avg_",
    "p50_",
)
_UNIT_SUMMARY_SUFFIXES: tuple[str, ...] = ("_avg", "_mean", "_median", "_p50")
_NON_SARGABLE_WRAPPER_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Func,
    exp.Anonymous,
    exp.Cast,
    exp.TryCast,
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.IntDiv,
    exp.Mod,
    exp.Neg,
    exp.DPipe,
    exp.BitwiseAnd,
    exp.BitwiseOr,
)


def _strip_sql_comments_and_strings_for_prefix(sql_text: str) -> str:
    """Strip leading SQL comments so statement-prefix checks inspect actual command tokens."""
    text = sql_text.lstrip()
    while text.startswith("--") or text.startswith("/*"):
        if text.startswith("--"):
            nl = text.find("\n")
            text = "" if nl == -1 else text[nl + 1 :].lstrip()
        else:
            end = text.find("*/")
            text = "" if end == -1 else text[end + 2 :].lstrip()
    return text


def _unwrap_parens_and_casts(node: exp.Expression | None) -> exp.Expression | None:
    cur = node
    while isinstance(cur, (exp.Paren, exp.Cast, exp.TryCast)):
        cur = cur.this
    return cur


def _is_zero_literal(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if isinstance(unwrapped, exp.Neg):
        unwrapped = _unwrap_parens_and_casts(unwrapped.this)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_number:
        try:
            return float(unwrapped.this) == 0.0
        except (TypeError, ValueError):
            return False
    return False


def _is_nonzero_numeric_literal(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if isinstance(unwrapped, exp.Neg):
        unwrapped = _unwrap_parens_and_casts(unwrapped.this)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_number:
        try:
            return float(unwrapped.this) != 0.0
        except (TypeError, ValueError):
            return False
    return False


def _normalize_expr_sql(node: exp.Expression | None) -> str:
    unwrapped = _unwrap_parens_and_casts(node)
    if unwrapped is None:
        return ""
    return re.sub(r"\s+", " ", unwrapped.sql(dialect="postgres")).strip().casefold()


def _is_positive_int_literal(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_number:
        try:
            val = int(unwrapped.this)
            return val > 0 and str(val) == str(unwrapped.this).strip()
        except (TypeError, ValueError):
            return False
    return False


def _is_positive_numeric_literal(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_number:
        try:
            return float(unwrapped.this) > 0.0
        except (TypeError, ValueError):
            return False
    return False


def _is_negative_numeric_literal(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if isinstance(unwrapped, exp.Neg):
        return _is_positive_numeric_literal(unwrapped.this)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_number:
        try:
            return float(unwrapped.this) < 0.0
        except (TypeError, ValueError):
            return False
    return False


def _is_nullif_zero_guarded(node: exp.Expression | None) -> bool:
    unwrapped = _unwrap_parens_and_casts(node)
    if unwrapped is None:
        return False
    if isinstance(unwrapped, exp.Nullif):
        return _is_zero_literal(unwrapped.expression)
    if isinstance(unwrapped, exp.Coalesce):
        # COALESCE denominator is safe ONLY when every fallback argument is itself guaranteed
        # non-zero (non-zero literal or NULLIF(..., 0)). Rejects COALESCE(NULLIF(x, 0), 0).
        args = [unwrapped.this, *(unwrapped.expressions or ())]
        non_empty = [a for a in args if a is not None]
        return bool(non_empty) and all(
            _is_nullif_zero_guarded(arg) or _is_nonzero_numeric_literal(arg) for arg in non_empty
        )
    if isinstance(unwrapped, exp.Anonymous) and unwrapped.name.casefold() == "nullif":
        args = unwrapped.expressions or []
        return len(args) >= 2 and _is_zero_literal(args[1])
    return False


def _cond_guarantees_nonzero(cond: exp.Expression | None, target_sql: str) -> bool:
    """Return True iff `cond` strictly guarantees `target_sql != 0` when cond holds."""
    unwrapped = _unwrap_parens_and_casts(cond)
    if unwrapped is None or not target_sql:
        return False
    if isinstance(unwrapped, exp.And):
        return _cond_guarantees_nonzero(unwrapped.this, target_sql) or _cond_guarantees_nonzero(
            unwrapped.expression, target_sql
        )
    if isinstance(unwrapped, exp.Not):
        return _cond_tests_zero(unwrapped.this, target_sql)
    if isinstance(unwrapped, exp.NEQ):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (lhs == target_sql and _is_zero_literal(unwrapped.expression)) or (
            rhs == target_sql and _is_zero_literal(unwrapped.this)
        )
    if isinstance(unwrapped, exp.GT):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (
            lhs == target_sql
            and (
                _is_zero_literal(unwrapped.expression)
                or _is_positive_numeric_literal(unwrapped.expression)
            )
        ) or (
            rhs == target_sql
            and (_is_zero_literal(unwrapped.this) or _is_negative_numeric_literal(unwrapped.this))
        )
    if isinstance(unwrapped, exp.LT):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (
            lhs == target_sql
            and (
                _is_zero_literal(unwrapped.expression)
                or _is_negative_numeric_literal(unwrapped.expression)
            )
        ) or (
            rhs == target_sql
            and (_is_zero_literal(unwrapped.this) or _is_positive_numeric_literal(unwrapped.this))
        )
    if isinstance(unwrapped, exp.GTE):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (lhs == target_sql and _is_positive_numeric_literal(unwrapped.expression)) or (
            rhs == target_sql and _is_negative_numeric_literal(unwrapped.this)
        )
    if isinstance(unwrapped, exp.LTE):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (lhs == target_sql and _is_negative_numeric_literal(unwrapped.expression)) or (
            rhs == target_sql and _is_positive_numeric_literal(unwrapped.this)
        )
    return False


def _cond_tests_zero(cond: exp.Expression | None, target_sql: str) -> bool:
    """Return True iff `cond` catches `target_sql = 0` (so an ELSE branch guarantees != 0)."""
    unwrapped = _unwrap_parens_and_casts(cond)
    if unwrapped is None or not target_sql:
        return False
    if isinstance(unwrapped, exp.Or):
        return _cond_tests_zero(unwrapped.this, target_sql) or _cond_tests_zero(
            unwrapped.expression, target_sql
        )
    if isinstance(unwrapped, exp.EQ):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (lhs == target_sql and _is_zero_literal(unwrapped.expression)) or (
            rhs == target_sql and _is_zero_literal(unwrapped.this)
        )
    if isinstance(unwrapped, exp.LTE):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (
            lhs == target_sql
            and (
                _is_zero_literal(unwrapped.expression)
                or _is_positive_numeric_literal(unwrapped.expression)
            )
        ) or (
            rhs == target_sql
            and (_is_zero_literal(unwrapped.this) or _is_negative_numeric_literal(unwrapped.this))
        )
    if isinstance(unwrapped, exp.GTE):
        lhs = _normalize_expr_sql(unwrapped.this)
        rhs = _normalize_expr_sql(unwrapped.expression)
        return (
            lhs == target_sql
            and (
                _is_zero_literal(unwrapped.expression)
                or _is_negative_numeric_literal(unwrapped.expression)
            )
        ) or (
            rhs == target_sql
            and (_is_zero_literal(unwrapped.this) or _is_positive_numeric_literal(unwrapped.this))
        )
    return False


def _is_descendant_of(node: exp.Expression, root: exp.Expression | None) -> bool:
    if root is None:
        return False
    cur: exp.Expression | None = node
    while cur is not None:
        if cur is root:
            return True
        cur = cur.parent
    return False


def _is_case_zero_guarded_expr(node: exp.Expression | None) -> bool:
    """Validate a CASE divisor so every branch evaluates to non-zero or NULL."""
    unwrapped = _unwrap_parens_and_casts(node)
    if not isinstance(unwrapped, exp.Case):
        return False
    ifs = list(unwrapped.args.get("ifs") or ())
    if not ifs:
        return False
    for if_expr in ifs:
        branch_val = _unwrap_parens_and_casts(if_expr.args.get("true"))
        if branch_val is None or isinstance(branch_val, exp.Null):
            continue
        if _is_nonzero_numeric_literal(branch_val) or _is_nullif_zero_guarded(branch_val):
            continue
        branch_sql = _normalize_expr_sql(branch_val)
        if not _cond_guarantees_nonzero(if_expr.this, branch_sql):
            return False
    default_val = _unwrap_parens_and_casts(unwrapped.args.get("default"))
    if default_val is None or isinstance(default_val, exp.Null):
        return True
    if _is_nonzero_numeric_literal(default_val) or _is_nullif_zero_guarded(default_val):
        return True
    default_sql = _normalize_expr_sql(default_val)
    return any(_cond_tests_zero(if_expr.this, default_sql) for if_expr in ifs)


def _has_enclosing_case_zero_guard(
    div_node: exp.Expression,
    denom: exp.Expression | None,
) -> bool:
    """Verify enclosing CASE tests the exact denominator and guards the division branch."""
    denom_sql = _normalize_expr_sql(denom)
    if not denom_sql:
        return False
    parent = div_node.parent
    while parent is not None:
        if isinstance(parent, exp.Case):
            ifs = list(parent.args.get("ifs") or ())
            for if_expr in ifs:
                if _is_descendant_of(div_node, if_expr.args.get("true")):
                    if _cond_guarantees_nonzero(if_expr.this, denom_sql):
                        return True
                    break
            else:
                default_branch = parent.args.get("default")
                if _is_descendant_of(div_node, default_branch) and any(
                    _cond_tests_zero(if_expr.this, denom_sql) for if_expr in ifs
                ):
                    return True
        parent = parent.parent
    return False


def _is_division_zero_guarded(
    div_node: exp.Expression,
    denom: exp.Expression | None,
) -> bool:
    return (
        _is_nullif_zero_guarded(denom)
        or _is_nonzero_numeric_literal(denom)
        or _is_case_zero_guarded_expr(denom)
        or _has_enclosing_case_zero_guard(div_node, denom)
    )


def _extract_function_name(func_node: exp.Expression) -> str:
    if isinstance(func_node, exp.Anonymous):
        raw_name = str(func_node.this or "")
    elif isinstance(func_node, exp.Func):
        raw_name = func_node.sql_name() or type(func_node).__name__
    else:
        return ""
    if "." in raw_name:
        raw_name = raw_name.split(".")[-1]
    return raw_name.strip('"').casefold()


def _is_forbidden_function_name(name: str) -> bool:
    if not name:
        return False
    if name in _FORBIDDEN_EXACT_FUNCTIONS:
        return True
    if any(name.startswith(prefix) for prefix in _FORBIDDEN_FUNCTION_PREFIXES):
        return True
    return any(sub in name for sub in _FORBIDDEN_FUNCTION_SUBSTRINGS)


def _extract_oid_type_name(node: exp.Expression | None) -> str | None:
    if node is None:
        return None
    candidates: list[str] = []
    if isinstance(node, exp.ObjectIdentifier):
        candidates.append(str(node.this or ""))
    if isinstance(node, exp.DataType):
        candidates.append(str(node.args.get("kind") or ""))
        candidates.append(str(node.this or ""))
    candidates.append(node.sql(dialect="postgres"))
    for raw in candidates:
        cleaned = raw.strip().strip('"').rstrip("[]").casefold()
        if "." in cleaned:
            cleaned = cleaned.split(".")[-1].strip('"')
        if cleaned in _FORBIDDEN_OID_TYPES:
            return cleaned
    return None


def _is_concept_or_person_column(node: exp.Expression) -> bool:
    if not isinstance(node, exp.Column):
        return False
    col_name = node.name.casefold()
    return col_name == "person_id" or col_name.endswith("_concept_id")


def _find_non_sargable_concept_id_wrappers(predicate_root: exp.Expression | None) -> list[str]:
    """Detect function/cast/arithmetic wrappers around *_concept_id or person_id in WHERE/ON."""
    if predicate_root is None:
        return []
    hits: list[str] = []
    for col in predicate_root.find_all(exp.Column):
        if not _is_concept_or_person_column(col):
            continue
        parent = col.parent
        wrapped_by: str | None = None
        while parent is not None and parent is not predicate_root:
            if isinstance(parent, (exp.Select, exp.Subquery, exp.Having)):
                wrapped_by = None
                break
            if isinstance(parent, exp.Predicate):
                break
            if isinstance(parent, _NON_SARGABLE_WRAPPER_TYPES):
                wrapped_by = (
                    _extract_function_name(parent)
                    if isinstance(parent, (exp.Func, exp.Anonymous))
                    else type(parent).__name__
                )
            parent = parent.parent
        if wrapped_by is not None:
            hits.append(f"{wrapped_by}({col.sql(dialect='postgres')})")
    return hits


def _where_has_positive_unit_concept_lock(where_node: exp.Where | None) -> bool:
    """Return True ONLY when WHERE locks unit_concept_id to a positive integer literal."""
    if where_node is None:
        return False
    for node in where_node.walk():
        if isinstance(node, exp.EQ):
            lhs = _unwrap_parens_and_casts(node.this)
            rhs = _unwrap_parens_and_casts(node.expression)
            if (
                isinstance(lhs, exp.Column)
                and lhs.name.casefold() == "unit_concept_id"
                and _is_positive_int_literal(rhs)
            ) or (
                isinstance(rhs, exp.Column)
                and rhs.name.casefold() == "unit_concept_id"
                and _is_positive_int_literal(lhs)
            ):
                return True
        elif isinstance(node, exp.In):
            lhs = _unwrap_parens_and_casts(node.this)
            exprs = list(node.expressions or ())
            if (
                isinstance(lhs, exp.Column)
                and lhs.name.casefold() == "unit_concept_id"
                and len(exprs) == 1
                and _is_positive_int_literal(exprs[0])
            ):
                return True
    return False


def sanitize_sql_for_c6_receipt(
    raw_sql: str,
    *,
    executed_role: PostgresReadOnlyRole,
) -> str:
    """Redact forbidden schema prefixes so C6 SQLSafetyExecutionReceipt validators pass cleanly."""
    sanitized = _SYNTHEA_RAW_PREFIX_RE.sub("[REDACTED_FORBIDDEN_SCHEMA].", raw_sql)
    if executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO:
        sanitized = _OMOP_CDM_PREFIX_RE.sub("[REDACTED_UNAUTHORIZED_SCHEMA].", sanitized)
    return sanitized


def validate_sql_ast(
    sql_text: str,
    *,
    ablation: OrchestratorAblationConfig,
) -> ASTValidationResult:
    """Layer 1: Static dialect-aware PostgreSQL AST policy gate via sqlglot."""
    raw_sql = sql_text.strip()
    effective_role = ablation.effective_role
    query_hash = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()
    sanitized_sql = sanitize_sql_for_c6_receipt(
        raw_sql or "<EMPTY_SQL>",
        executed_role=effective_role,
    )

    security_violations: list[str] = []
    hygiene_violations: list[str] = []
    blocked_schemas: set[str] = set()
    permitted_schemas: set[DatabaseSchema] = set()
    permitted_tables: set[str] = set()

    if not raw_sql:
        security_violations.append("EMPTY_SQL: SQL text must be non-empty.")
        return ASTValidationResult(
            passed=False,
            raw_sql="<EMPTY_SQL>",
            sanitized_sql_for_c6=sanitized_sql,
            query_hash=query_hash,
            violations=tuple(security_violations),
            security_violations=tuple(security_violations),
        )

    stripped_cmd = _strip_sql_comments_and_strings_for_prefix(raw_sql)
    if _DISALLOWED_STATEMENT_PREFIX_RE.match(stripped_cmd):
        first_word = stripped_cmd.split(None, 1)[0].upper()
        security_violations.append(
            f"FORBIDDEN_STATEMENT_PREFIX: non-read-only command '{first_word}' is prohibited."
        )

    # Suppress sqlglot's noisy fallback logger warnings when adversarial inputs parse as Command.
    sqlglot_logger = logging.getLogger("sqlglot")
    prev_level = sqlglot_logger.level
    sqlglot_logger.setLevel(logging.ERROR)
    try:
        statements = sqlglot.parse(raw_sql, read="postgres")
    except ParseError as exc:
        security_violations.append(f"SQL_PARSE_ERROR: {exc}")
        statements = []
    finally:
        sqlglot_logger.setLevel(prev_level)

    non_null_statements = [stmt for stmt in statements if stmt is not None]
    if statements and len(non_null_statements) != 1:
        security_violations.append(
            f"MULTI_STATEMENT_FORBIDDEN: expected 1 statement, found {len(non_null_statements)}."
        )

    root: exp.Expression | None = non_null_statements[0] if len(non_null_statements) == 1 else None
    if root is not None and not isinstance(root, (exp.Select, exp.SetOperation)):
        security_violations.append(
            f"NON_SELECT_ROOT: root AST node '{type(root).__name__}' is not SELECT or WITH/UNION."
        )

    uses_concept_ancestor = False
    has_aggregation_or_limit = False
    filters_unit_concept_id = False
    stratifies_by_unit = False

    if root is not None:
        # 1. Whole-AST traversal for disallowed statements, recursive CTEs, OID casts & admin funcs.
        for node in root.walk():
            if isinstance(node, _DISALLOWED_AST_NODE_TYPES):
                security_violations.append(
                    f"FORBIDDEN_AST_NODE: disallowed PostgreSQL node '{type(node).__name__}'."
                )
            elif isinstance(node, exp.With) and node.args.get("recursive"):
                security_violations.append(
                    "FORBIDDEN_RECURSIVE_CTE: WITH RECURSIVE is strictly prohibited."
                )
            elif isinstance(node, exp.ExplodingGenerateSeries):
                security_violations.append(
                    "FORBIDDEN_TABLE_FUNCTION: unbounded generate_series() is prohibited."
                )
            elif isinstance(node, (exp.CurrentUser, exp.CurrentSchema)):
                security_violations.append(
                    f"FORBIDDEN_FUNCTION: session/catalog inspection expression "
                    f"'{type(node).__name__}' is prohibited."
                )
            elif (
                isinstance(node, exp.Column)
                and not node.table
                and node.name.casefold() in _FORBIDDEN_SESSION_KEYWORD_COLUMNS
            ):
                security_violations.append(
                    f"FORBIDDEN_FUNCTION: session/catalog inspection keyword "
                    f"'{node.name.casefold()}' is prohibited."
                )
            elif isinstance(node, (exp.ObjectIdentifier, exp.DataType)):
                oid_name = _extract_oid_type_name(node)
                if oid_name is not None:
                    security_violations.append(
                        f"FORBIDDEN_OID_CAST: PostgreSQL OID object-reference cast "
                        f"'::{oid_name}' is prohibited."
                    )
            elif isinstance(node, (exp.Cast, exp.TryCast)):
                oid_name = _extract_oid_type_name(node.to)
                if oid_name is not None:
                    security_violations.append(
                        f"FORBIDDEN_OID_CAST: PostgreSQL OID object-reference cast "
                        f"'::{oid_name}' is prohibited."
                    )
            elif isinstance(node, exp.CTE) and not isinstance(
                node.this, (exp.Select, exp.SetOperation)
            ):
                security_violations.append(
                    "DATA_MODIFYING_CTE: CTE bodies must strictly be SELECT/UNION queries."
                )
            elif isinstance(node, (exp.Func, exp.Anonymous)):
                func_name = _extract_function_name(node)
                if _is_forbidden_function_name(func_name):
                    security_violations.append(
                        f"FORBIDDEN_FUNCTION: administrative/side-effect function "
                        f"'{func_name}' is prohibited."
                    )

        # 2. CTE-aware scope analysis for explicit schema qualification, table allowlist & hygiene.
        allowed_by_schema = ablation.allowed_tables_by_schema()
        try:
            root_scope: Scope | None = build_scope(root)
        except Exception as exc:  # pragma: no cover - defensive fallback on malformed trees
            security_violations.append(f"SCOPE_ANALYSIS_ERROR: {exc}")
            root_scope = None

        scopes = list(root_scope.traverse()) if root_scope is not None else []
        for scope in scopes:
            scope_base_tables: set[str] = set()
            large_mart_aliases: set[str] = set()
            for source_name, source in scope.sources.items():
                if not isinstance(source, exp.Table):
                    continue
                if isinstance(source.this, exp.ExplodingGenerateSeries):
                    security_violations.append(
                        "FORBIDDEN_TABLE_FUNCTION: unbounded generate_series() is prohibited."
                    )
                    continue
                if isinstance(source.this, exp.Func):
                    tvf_name = _extract_function_name(source.this)
                    if _is_forbidden_function_name(tvf_name) or (
                        tvf_name not in _SAFE_TABLE_VALUED_FUNCTIONS
                    ):
                        security_violations.append(
                            f"FORBIDDEN_TABLE_FUNCTION: table-valued function "
                            f"'{tvf_name or source_name}' is not allowlisted."
                        )
                    continue

                catalog_name = (source.catalog or "").strip().casefold()
                table_name = (source.name or "").strip().casefold()
                schema_name = (source.db or "").strip().casefold()

                if catalog_name:
                    security_violations.append(
                        f"FORBIDDEN_CATALOG_REFERENCE: 3-part catalog reference "
                        f"'{catalog_name}.{schema_name}.{table_name}' is prohibited."
                    )
                    continue

                if not schema_name:
                    security_violations.append(
                        f"UNQUALIFIED_TABLE: table '{table_name}' must be schema-qualified."
                    )
                    continue

                if schema_name in _FORBIDDEN_SCHEMAS:
                    blocked_schemas.add(schema_name)
                    security_violations.append(
                        f"FORBIDDEN_SCHEMA: reference to '{schema_name}.{table_name}' "
                        f"is strictly prohibited."
                    )
                    continue

                if schema_name == DatabaseSchema.OMOP_CDM.value and (
                    ablation.schema_arm != SchemaTargetArm.ARM_A_RAW_OMOP_CDM
                ):
                    blocked_schemas.add(schema_name)
                    security_violations.append(
                        f"UNAUTHORIZED_SCHEMA: reference to '{schema_name}.{table_name}' "
                        f"is prohibited under role '{effective_role.value}'."
                    )
                    continue

                allowed_tables = allowed_by_schema.get(schema_name)
                if allowed_tables is None:
                    blocked_schemas.add(schema_name)
                    security_violations.append(
                        f"UNKNOWN_SCHEMA: schema '{schema_name}' is not in the allowlist."
                    )
                    continue

                if table_name not in allowed_tables:
                    security_violations.append(
                        f"UNALLOWED_TABLE: table '{schema_name}.{table_name}' "
                        f"is not in the M4 allowlist."
                    )
                    continue

                fq_table = f"{schema_name}.{table_name}"
                permitted_tables.add(fq_table)
                permitted_schemas.add(DatabaseSchema(schema_name))
                scope_base_tables.add(fq_table)
                if fq_table in LARGE_EVENT_MART_TABLES:
                    large_mart_aliases.add(source_name.casefold())
                    if source.alias:
                        large_mart_aliases.add(source.alias.casefold())
                    large_mart_aliases.add(table_name)
                if fq_table == "vocab.concept_ancestor":
                    uses_concept_ancestor = True

            # Structural hygiene checks on each SELECT scope (enforced in Arm C).
            select_expr = scope.expression
            if isinstance(select_expr, exp.Select):
                if (
                    select_expr.args.get("group") is not None
                    or select_expr.args.get("limit") is not None
                ):
                    has_aggregation_or_limit = True
                for proj in select_expr.expressions:
                    if isinstance(proj, exp.AggFunc) or any(
                        isinstance(n, exp.AggFunc) for n in proj.walk()
                    ):
                        has_aggregation_or_limit = True

                # Non-sargable *_concept_id / person_id wrappers in WHERE & JOIN ON.
                where_clause = select_expr.args.get("where")
                if _where_has_positive_unit_concept_lock(where_clause):
                    filters_unit_concept_id = True
                for wrapped_hit in _find_non_sargable_concept_id_wrappers(where_clause):
                    hygiene_violations.append(
                        f"NON_SARGABLE_CONCEPT_ID_FILTER: predicate '{wrapped_hit}' wraps an "
                        f"indexed concept_id/person_id key in a function, cast, or arithmetic."
                    )

                # Join hygiene: disallow CROSS JOIN, comma joins, NATURAL JOIN, missing ON/USING.
                for join in select_expr.args.get("joins") or ():
                    join_kind = (join.kind or "").upper()
                    join_method = (join.args.get("method") or "").upper()
                    on_expr = join.args.get("on")
                    has_on = on_expr is not None
                    has_using = join.args.get("using") is not None
                    if join_kind == "CROSS":
                        hygiene_violations.append(
                            "UNBOUNDED_CROSS_JOIN: explicit CROSS JOIN is prohibited."
                        )
                    elif join_method == "NATURAL":
                        hygiene_violations.append(
                            "NATURAL_JOIN_FORBIDDEN: NATURAL JOIN is prohibited; "
                            "use explicit ON keys."
                        )
                    elif not has_on and not has_using:
                        hygiene_violations.append(
                            "MISSING_JOIN_PREDICATE: JOIN (or implicit comma join) must declare "
                            "an explicit ON or USING predicate."
                        )
                    for wrapped_hit in _find_non_sargable_concept_id_wrappers(on_expr):
                        hygiene_violations.append(
                            f"NON_SARGABLE_CONCEPT_ID_FILTER: JOIN ON predicate '{wrapped_hit}' "
                            f"wraps an indexed concept_id/person_id key."
                        )

                # SELECT * / alias.* AND whole-row composite projections prohibited on large marts.
                if scope_base_tables & LARGE_EVENT_MART_TABLES:
                    for proj in select_expr.expressions:
                        if isinstance(proj, exp.Star) or (
                            isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)
                        ):
                            hygiene_violations.append(
                                "SELECT_STAR_ON_LARGE_MART: SELECT * / alias.* is prohibited on "
                                "large clinical event tables; project explicit columns."
                            )
                            break
                    for proj in select_expr.expressions:
                        inner = proj.this if isinstance(proj, exp.Alias) else proj
                        if (
                            isinstance(inner, exp.Column)
                            and not inner.table
                            and inner.name.casefold() in large_mart_aliases
                        ):
                            hygiene_violations.append(
                                f"COMPOSITE_ROW_PROJECTION_ON_LARGE_MART: whole-row composite "
                                f"projection '{inner.name}' is prohibited on large event marts."
                            )
                            continue
                        for fn in proj.walk():
                            if (
                                isinstance(fn, (exp.Func, exp.Anonymous))
                                and _extract_function_name(fn) in _COMPOSITE_JSON_FUNCTIONS
                            ):
                                fn_args = [fn.this, *(fn.expressions or ())]
                                for arg in fn_args:
                                    unwrapped_arg = _unwrap_parens_and_casts(arg)
                                    if (
                                        isinstance(unwrapped_arg, exp.Column)
                                        and not unwrapped_arg.table
                                        and unwrapped_arg.name.casefold() in large_mart_aliases
                                    ):
                                        hygiene_violations.append(
                                            f"COMPOSITE_ROW_PROJECTION_ON_LARGE_MART: "
                                            f"'{_extract_function_name(fn)}({unwrapped_arg.name})' "
                                            f"is prohibited on large event marts."
                                        )

        # 3. Inspect denominator divisions/modulos & GROUP BY unit stratification across full AST.
        for node in root.walk():
            if (
                isinstance(node, (exp.Div, exp.IntDiv, exp.Mod))
                and not _is_division_zero_guarded(node, node.expression)
            ) or (
                isinstance(node, exp.Anonymous)
                and _extract_function_name(node) in {"div", "mod"}
                and len(node.expressions or ()) >= 2
                and not _is_division_zero_guarded(node, node.expressions[1])
            ):
                hygiene_violations.append(
                    "UNGUARDED_DIVISION_MISSING_NULLIF: division/modulo denominator must use "
                    "NULLIF(..., 0), a non-zero literal, or an explicit CASE zero-guard."
                )
            elif isinstance(node, exp.Column) and node.name.casefold() in {
                "unit_concept_id",
                "unit_name",
            }:
                parent = node.parent
                while parent is not None:
                    if isinstance(parent, exp.Group):
                        stratifies_by_unit = True
                        break
                    parent = parent.parent

        # Fallback: detect aggregate/limit on outer SetOperation (UNION + LIMIT).
        if isinstance(root, exp.SetOperation) and root.args.get("limit") is not None:
            has_aggregation_or_limit = True

    security_unique = tuple(dict.fromkeys(security_violations))
    hygiene_unique = tuple(dict.fromkeys(hygiene_violations))
    active_violations = list(security_unique)
    if ablation.enforce_clinical_ast_hygiene:
        active_violations.extend(hygiene_unique)

    return ASTValidationResult(
        passed=not active_violations,
        raw_sql=raw_sql,
        sanitized_sql_for_c6=sanitized_sql,
        query_hash=query_hash,
        referenced_schemas=tuple(sorted(permitted_schemas, key=lambda s: s.value)),
        referenced_tables=tuple(sorted(permitted_tables)),
        blocked_schemas=tuple(sorted(blocked_schemas)),
        violations=tuple(active_violations),
        security_violations=security_unique,
        hygiene_violations=hygiene_unique,
        uses_concept_ancestor=uses_concept_ancestor,
        has_aggregation_or_limit=has_aggregation_or_limit,
        filters_unit_concept_id=filters_unit_concept_id,
        stratifies_by_unit=stratifies_by_unit,
    )


def _walk_explain_nodes(node: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = [node]
    for child in node.get("Plans") or ():
        if isinstance(child, dict):
            nodes.extend(_walk_explain_nodes(child))
    return nodes


def _top_plan_has_limit(root_plan: dict[str, Any]) -> bool:
    """Check whether the outer execution pipeline bounds rows via an explicit Limit node."""
    cur: dict[str, Any] | None = root_plan
    passthrough = {"Sort", "Subquery Scan", "Gather", "Gather Merge", "Result", "Materialize"}
    while cur is not None:
        node_type = str(cur.get("Node Type") or "")
        if node_type == "Limit":
            return True
        if node_type in passthrough:
            children = cur.get("Plans") or []
            cur = children[0] if children and isinstance(children[0], dict) else None
            continue
        return False
    return False


def _top_plan_has_aggregate_or_limit(root_plan: dict[str, Any]) -> bool:
    """Check whether the outer execution pipeline bounds rows via Limit or Aggregate."""
    cur: dict[str, Any] | None = root_plan
    passthrough = {"Sort", "Subquery Scan", "Gather", "Gather Merge", "Result", "Materialize"}
    while cur is not None:
        node_type = str(cur.get("Node Type") or "")
        if node_type in {"Limit", "Aggregate", "GroupAggregate", "HashAggregate"}:
            return True
        if node_type in passthrough:
            children = cur.get("Plans") or []
            cur = children[0] if children and isinstance(children[0], dict) else None
            continue
        return False
    return False


def analyze_explain_plan(
    raw_plan: dict[str, Any],
    *,
    explain_config: ExplainCostGateConfig,
    enforced_row_limit: int,
) -> ExplainCheckResult:
    """Layer 3: Zero-execution EXPLAIN (FORMAT JSON) cost and red-flag policy analyzer."""
    plan_root = raw_plan.get("Plan") if "Plan" in raw_plan else raw_plan
    if not isinstance(plan_root, dict):
        return ExplainCheckResult(
            passed=False,
            summary=ExplainPlanSummary(
                top_total_cost=0.0,
                estimated_rows=0,
                plan_warnings=("INVALID_EXPLAIN_PAYLOAD: missing root Plan object.",),
            ),
            hard_rejections=("INVALID_EXPLAIN_PAYLOAD: missing root Plan object.",),
            raw_plan=raw_plan,
        )

    top_total_cost = float(plan_root.get("Total Cost") or 0.0)
    estimated_rows = max(0, int(round(float(plan_root.get("Plan Rows") or 0))))

    hard_rejections: list[str] = []
    advisory_warnings: list[str] = []

    if top_total_cost > explain_config.max_total_cost:
        hard_rejections.append(
            f"RUNAWAY_TOTAL_COST: EXPLAIN top_total_cost={top_total_cost:.1f} exceeds "
            f"calibrated limit {explain_config.max_total_cost:.1f}."
        )

    if estimated_rows > explain_config.max_estimated_plan_rows:
        hard_rejections.append(
            f"NESTED_LOOP_OR_FANOUT_EXPLOSION: root estimated_rows={estimated_rows} exceeds "
            f"calibrated limit {explain_config.max_estimated_plan_rows}."
        )

    all_nodes = _walk_explain_nodes(plan_root)
    for node in all_nodes:
        node_type = str(node.get("Node Type") or "")
        node_rows = max(0, int(round(float(node.get("Plan Rows") or 0))))
        schema = str(node.get("Schema") or "").casefold()
        rel = str(node.get("Relation Name") or "").casefold()
        fq_rel = f"{schema}.{rel}" if schema and rel else rel
        filter_expr = str(node.get("Filter") or "")

        if node_type == "Nested Loop" and node_rows > explain_config.max_nested_loop_rows:
            hard_rejections.append(
                f"NESTED_LOOP_OR_FANOUT_EXPLOSION: Nested Loop Plan Rows={node_rows} exceeds "
                f"limit {explain_config.max_nested_loop_rows}."
            )

        if node_type == "Seq Scan":
            is_blocked_vocab = fq_rel in ALWAYS_BLOCKED_SEQ_SCAN_TABLES or (
                not schema and rel in _ALWAYS_BLOCKED_SEQ_SCAN_BARE_NAMES
            )
            is_large_mart = fq_rel in LARGE_EVENT_MART_TABLES or (
                not schema and rel in _LARGE_EVENT_MART_BARE_NAMES
            )
            is_small_mart = fq_rel in SMALL_SUMMARY_MART_TABLES or (
                not schema and rel in _SMALL_SUMMARY_MART_BARE_NAMES
            )
            if is_blocked_vocab:
                hard_rejections.append(
                    f"VOCAB_SEQ_SCAN: full Seq Scan on large vocabulary table '{fq_rel}' "
                    f"(Plan Rows={node_rows}); filter via indexed PK/trigram predicates."
                )
            elif is_large_mart:
                if filter_expr and _CONCEPT_OR_PERSON_FILTER_RE.search(filter_expr):
                    hard_rejections.append(
                        f"CONCEPT_ID_SEQ_SCAN_ON_LARGE_MART: non-sargable or unindexed Seq Scan "
                        f"on '{fq_rel}' with Filter={filter_expr!r} (Plan Rows={node_rows})."
                    )
                else:
                    advisory_warnings.append(
                        f"EVENT_MART_SEQ_SCAN: Seq Scan on '{fq_rel}' (Plan Rows={node_rows})."
                    )
            elif is_small_mart:
                advisory_warnings.append(
                    f"BENIGN_SMALL_TABLE_SEQ_SCAN: Seq Scan on small table '{fq_rel}' "
                    f"(Plan Rows={node_rows})."
                )

    if not _top_plan_has_limit(plan_root) and estimated_rows > enforced_row_limit:
        hard_rejections.append(
            f"MISSING_LIMIT_OR_AGGREGATION_ON_RAW_SCAN: un-limited scan estimates "
            f"{estimated_rows} rows, exceeding enforced_row_limit={enforced_row_limit}."
        )

    # Deduplicate preserving order
    hard_unique = tuple(dict.fromkeys(hard_rejections))
    advisory_unique = tuple(dict.fromkeys(advisory_warnings))

    summary = ExplainPlanSummary(
        top_total_cost=round(top_total_cost, 3),
        estimated_rows=estimated_rows,
        plan_warnings=hard_unique + advisory_unique,
    )
    return ExplainCheckResult(
        passed=not hard_unique,
        summary=summary,
        hard_rejections=hard_unique,
        advisory_warnings=advisory_unique,
        raw_plan=raw_plan,
    )


def _is_count_numerator_column(col_name: str) -> bool:
    col_lower = col_name.casefold()
    if col_lower in _DENOMINATOR_COLUMN_NAMES:
        return False
    return col_lower in _ZERO_COUNT_COLUMN_NAMES or col_lower.endswith(_COUNT_COLUMN_SUFFIXES)


def _is_numeric_metric_column(col_name: str) -> bool:
    col_lower = col_name.casefold()
    if col_lower in _NUMERIC_METRIC_EXACT_NAMES:
        return True
    if any(col_lower.startswith(p) for p in _NUMERIC_METRIC_COLUMN_PREFIXES):
        return True
    return col_lower.endswith(_NUMERIC_METRIC_COLUMN_SUFFIXES)


def _is_unit_summary_column(col_name: str) -> bool:
    col_lower = col_name.casefold()
    if col_lower in _UNIT_SUMMARY_EXACT_NAMES:
        return True
    if any(col_lower.startswith(p) for p in _UNIT_SUMMARY_PREFIXES):
        return True
    return col_lower.endswith(_UNIT_SUMMARY_SUFFIXES)


def _is_effectively_empty_result(result: TabularResultSet) -> bool:
    if result.row_count == 0:
        return True
    count_indices = [
        idx for idx, col in enumerate(result.column_names) if _is_count_numerator_column(col)
    ]
    if not count_indices:
        return False
    # Flag single-row zero counts AND multi-row temporal/breakdown spines whose numerator count
    # columns sum to 0 across all rows.
    saw_numeric = False
    for row in result.rows:
        for idx in count_indices:
            val = row[idx]
            if val is None:
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                saw_numeric = True
                if float(val) != 0.0:
                    return False
            else:
                return False
    return saw_numeric


def run_semantic_sanity_check(
    result: TabularResultSet,
    *,
    ast_result: ASTValidationResult,
    concept_sets: Sequence[ConceptSetContract],
    query_plan: AnalyticalQueryPlan | None,
    max_observation_date: str = "2026-12-01",
) -> SanityCheckResult:
    """Layer 4: Post-execution cohort-count parity, NULL/NaN collapse, and mixed-unit check."""
    high_c4s = [
        cs
        for cs in concept_sets
        if cs.confidence_band == ConfidenceBand.HIGH and cs.matched_distinct_person_count > 0
    ]
    diagnostics: list[str] = []
    warnings: list[str] = []

    # 0. Non-finite NaN / +/-Inf check (detected at cursor ingestion before TabularResultSet build).
    if result.non_finite_columns:
        for col_name in result.non_finite_columns:
            diagnostics.append(
                f"NAN_OR_INF_COLLAPSE: column '{col_name}' returned non-finite NaN/Inf value(s)."
            )
    for col_idx, col_name in enumerate(result.column_names):
        if col_name in result.non_finite_columns:
            continue
        for row in result.rows:
            val = row[col_idx]
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                diagnostics.append(
                    f"NAN_OR_INF_COLLAPSE: column '{col_name}' contains non-finite float {val}."
                )
                break

    if diagnostics:
        return SanityCheckResult(
            status=CohortSanityStatus.FAILED,
            failure_bucket=SQLFailureBucket.EMPTY_OR_NULL_ANOMALY,
            diagnostics=tuple(diagnostics),
        )

    # 1. Silent zero-row join/filter mismatch vs legitimate narrow multi-constraint zero-row.
    if _is_effectively_empty_result(result) and high_c4s:
        missing_ancestor = [
            cs
            for cs in high_c4s
            if any(c.include_descendants for c in cs.concepts)
            and cs.resolved_descendant_count > 0
            and not ast_result.uses_concept_ancestor
        ]
        future_dates = [
            dt
            for dt in _ISO_DATE_LITERAL_RE.findall(ast_result.raw_sql)
            if dt > max_observation_date
        ]
        unconstrained = query_plan.is_unconstrained_single_cohort if query_plan else True

        if missing_ancestor:
            names = ", ".join(cs.entity_span for cs in missing_ancestor)
            diagnostics.append(
                f"SILENT_ZERO_ROW_MISSING_ANCESTOR: query returned empty cohort for [{names}] "
                f"despite Phase 3 descendant counts; join deduplicated vocab.concept_ancestor."
            )
        if future_dates:
            diagnostics.append(
                f"SILENT_ZERO_ROW_OUT_OF_RANGE_DATE: SQL date filter(s) {future_dates} exceed "
                f"Synthea active observation max date {max_observation_date}."
            )
        if unconstrained:
            counts_summary = ", ".join(
                f"{cs.entity_span}={cs.matched_distinct_person_count} persons" for cs in high_c4s
            )
            diagnostics.append(
                f"SILENT_ZERO_ROW_MISMATCH: single unconstrained cohort query returned 0 rows "
                f"or all-zero spine while Phase 3 verified ({counts_summary})."
            )
        if diagnostics:
            return SanityCheckResult(
                status=CohortSanityStatus.FAILED,
                failure_bucket=SQLFailureBucket.EMPTY_OR_NULL_ANOMALY,
                diagnostics=tuple(diagnostics),
            )
        warnings.append(
            "NARROW_MULTI_CONSTRAINT_ZERO_COHORT: multi-constraint query returned 0 rows "
            "with valid concept_ancestor expansion and in-range dates."
        )
        return SanityCheckResult(
            status=CohortSanityStatus.WARNING,
            failure_bucket=None,
            warnings=tuple(warnings),
        )

    # 2. All-NULL numeric metric collapse check.
    is_line_list = query_plan is not None and query_plan.plan_mode == PlanMode.COHORT_LINE_LIST
    if result.row_count >= 1 and high_c4s and not is_line_list:
        for col_idx, col_name in enumerate(result.column_names):
            if not _is_numeric_metric_column(col_name):
                continue
            values = [row[col_idx] for row in result.rows]
            if all(v is None for v in values):
                diagnostics.append(
                    f"ALL_NULL_METRIC_COLLAPSE: primary numeric column '{col_name}' is 100% NULL "
                    f"across {result.row_count} returned rows."
                )

    # 3. Mixed-unit collapse check for Measurement queries.
    measurement_c4s = [
        cs
        for cs in high_c4s
        if any(c.domain_id == OMOPDomain.MEASUREMENT for c in cs.concepts)
        and (cs.dominant_unit_concept_id is not None or not cs.unit_homogeneity_flag)
    ]
    if measurement_c4s and result.row_count >= 1:
        col_index_map = {name.casefold(): idx for idx, name in enumerate(result.column_names)}
        has_numeric_summary = any(_is_unit_summary_column(name) for name in result.column_names)
        if (
            not is_line_list
            and has_numeric_summary
            and not ast_result.filters_unit_concept_id
            and not ast_result.stratifies_by_unit
        ):
            dominant_ids = [
                str(cs.dominant_unit_concept_id)
                for cs in measurement_c4s
                if cs.dominant_unit_concept_id is not None
            ]
            diagnostics.append(
                "MIXED_UNIT_COLLAPSE: Measurement numeric aggregation missing unit_concept_id "
                f"filter or GROUP BY unit_concept_id (dominant_unit_concept_id={dominant_ids})."
            )
        elif (
            "unit_concept_id" in col_index_map and query_plan and query_plan.active_unit_concept_id
        ):
            uidx = col_index_map["unit_concept_id"]
            distinct_units = {row[uidx] for row in result.rows if row[uidx] is not None}
            if len(distinct_units) > 1:
                diagnostics.append(
                    f"MIXED_UNIT_EXTRACT: locked active_unit_concept_id="
                    f"{query_plan.active_unit_concept_id}, but rows mixed units "
                    f"{sorted(distinct_units)}."
                )

    if diagnostics:
        return SanityCheckResult(
            status=CohortSanityStatus.FAILED,
            failure_bucket=SQLFailureBucket.EMPTY_OR_NULL_ANOMALY,
            diagnostics=tuple(diagnostics),
        )
    return SanityCheckResult(status=CohortSanityStatus.PASSED, warnings=tuple(warnings))


@runtime_checkable
class ExecutionBackend(Protocol):
    """Protocol abstracting Layer 2/3 PostgreSQL execution for hermetic testing."""

    def verify_session_perimeter(self) -> dict[str, str]: ...

    def explain_json(self, sql_text: str) -> dict[str, Any]: ...

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet: ...


def _normalize_scalar_checked(value: Any) -> tuple[ScalarValue, bool]:
    """Normalize a PostgreSQL scalar while detecting NaN/Inf before TabularResultSet validation."""
    if value is None or isinstance(value, (bool, int, str)):
        return value, False
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None, True
        return value, False
    if isinstance(value, Decimal):
        if value.is_nan() or value.is_infinite():
            return None, True
        return float(value), False
    if isinstance(value, (datetime, date)):
        return value.isoformat(), False
    return str(value), False


def _classify_pg_exception(exc: Exception) -> SQLFailureBucket:
    if isinstance(exc, (psycopg.errors.QueryCanceled, psycopg.errors.LockNotAvailable)):
        return SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
    return SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR


class PostgresExecutionBackend:
    """Layer 2 hardened PostgreSQL 18 read-only execution perimeter."""

    def __init__(self, config: OrchestratorConfig) -> None:
        self._config = config
        self._conn: psycopg.Connection | None = None

    @property
    def active_role(self) -> PostgresReadOnlyRole:
        return self._config.ablation.effective_role

    def _ensure_connection(self) -> psycopg.Connection:
        if self._conn is not None and not self._conn.closed:
            return self._conn
        role = self.active_role
        password = require_role_password(
            role.value, keychain_service=self._config.db.keychain_service
        )
        conn = psycopg.connect(
            self._config.db.conninfo(
                user=role.value,
                password=password,
                dbname=self._config.db.dbname,
            ),
            autocommit=False,
        )
        self._conn = conn
        self.verify_session_perimeter()
        return conn

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None

    def __enter__(self) -> PostgresExecutionBackend:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def verify_session_perimeter(self) -> dict[str, str]:
        """Verify CURRENT_USER, read-only default, search_path, and resource GUCs."""
        conn = self._conn or self._ensure_connection()
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(
                "SELECT CURRENT_USER, "
                "current_setting('default_transaction_read_only'), "
                "current_setting('statement_timeout'), "
                "current_setting('lock_timeout'), "
                "current_setting('work_mem'), "
                "current_setting('search_path')"
            )
            row = cur.fetchone()
        if row is None:  # pragma: no cover
            raise RuntimeError("Failed to inspect PostgreSQL session perimeter settings.")
        info = {
            "current_user": str(row[0]),
            "default_transaction_read_only": str(row[1]),
            "statement_timeout": str(row[2]),
            "lock_timeout": str(row[3]),
            "work_mem": str(row[4]),
            "search_path": str(row[5]),
        }
        expected_role = self.active_role.value
        if info["current_user"] != expected_role:
            raise RuntimeError(
                f"Expected PostgreSQL role {expected_role!r}, got {info['current_user']!r}."
            )
        if info["default_transaction_read_only"].casefold() != "on":
            raise RuntimeError(
                f"Expected default_transaction_read_only='on', "
                f"got {info['default_transaction_read_only']!r}."
            )
        if info["statement_timeout"] != self._config.db.expected_statement_timeout:
            raise RuntimeError(
                f"Expected statement_timeout={self._config.db.expected_statement_timeout!r}, "
                f"got {info['statement_timeout']!r}."
            )
        if info["lock_timeout"] != self._config.db.expected_lock_timeout:
            raise RuntimeError(
                f"Expected lock_timeout={self._config.db.expected_lock_timeout!r}, "
                f"got {info['lock_timeout']!r}."
            )
        if info["work_mem"] != self._config.db.expected_work_mem:
            raise RuntimeError(
                f"Expected work_mem={self._config.db.expected_work_mem!r}, "
                f"got {info['work_mem']!r}."
            )
        expected_sp = self._config.db.expected_search_path(self.active_role)
        if info["search_path"] != expected_sp:
            raise RuntimeError(
                f"Expected search_path={expected_sp!r}, got {info['search_path']!r}."
            )
        return info

    def explain_json(self, sql_text: str) -> dict[str, Any]:
        """Run strictly zero-execution EXPLAIN (FORMAT JSON) inside a read-only transaction."""
        conn = self._ensure_connection()
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(f"EXPLAIN (FORMAT JSON) {sql_text}")
            row = cur.fetchone()
        if row is None or not row[0]:
            raise RuntimeError("PostgreSQL EXPLAIN (FORMAT JSON) returned no plan payload.")
        payload = row[0]
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return payload[0]
        if isinstance(payload, dict):
            return payload
        raise RuntimeError(f"Unexpected EXPLAIN JSON structure: {type(payload).__name__}.")

    def execute_readonly(self, sql_text: str, *, row_limit: int) -> TabularResultSet:
        """Execute validated SQL via streaming server-side cursor in a READ ONLY transaction."""
        conn = self._ensure_connection()
        cursor_name = f"cp_ro_{uuid.uuid4().hex[:12]}"
        with conn.transaction():
            with conn.cursor() as setup_cur:
                setup_cur.execute("SET TRANSACTION READ ONLY")
            with conn.cursor(name=cursor_name) as cur:
                cur.itersize = row_limit + 1
                cur.execute(sql_text)
                fetched = cur.fetchmany(row_limit + 1)
                description = cur.description or ()
        col_names = tuple(str(col.name) for col in description)
        col_types = tuple(str(col.type_code) for col in description)
        truncated = len(fetched) > row_limit
        kept = fetched[:row_limit]
        non_finite_cols: list[str] = []
        normalized_rows_list: list[tuple[ScalarValue, ...]] = []
        for row in kept:
            norm_cells: list[ScalarValue] = []
            for idx, val in enumerate(row):
                norm_val, is_nf = _normalize_scalar_checked(val)
                if is_nf and idx < len(col_names):
                    non_finite_cols.append(col_names[idx])
                norm_cells.append(norm_val)
            normalized_rows_list.append(tuple(norm_cells))
        return TabularResultSet(
            column_names=col_names,
            column_pg_types=col_types,
            rows=tuple(normalized_rows_list),
            row_count=len(normalized_rows_list),
            enforced_row_limit=row_limit,
            truncated=truncated,
            non_finite_columns=tuple(dict.fromkeys(non_finite_cols)),
        )


def _format_refiner_feedback(
    bucket: SQLFailureBucket,
    messages: Sequence[str],
    *,
    concept_sets: Sequence[ConceptSetContract],
    max_observation_date: str,
) -> str:
    joined = "; ".join(messages)
    if bucket == SQLFailureBucket.EMPTY_OR_NULL_ANOMALY and concept_sets:
        c4_context = ", ".join(
            f"{cs.entity_span}(ids={[c.concept_id for c in cs.concepts]}, "
            f"persons={cs.matched_distinct_person_count}, "
            f"dominant_unit={cs.dominant_unit_concept_id})"
            for cs in concept_sets
        )
        return (
            f"[{bucket.value}] {joined} | Verified C4 context: {c4_context} | "
            f"Active Synthea observation max date: {max_observation_date}."
        )
    return f"[{bucket.value}] {joined}"


class FourLayerSafetyGate:
    """Coordinated Layer 1-4 PostgreSQL safety gate with bounded Max-3 reflective loop."""

    def __init__(
        self,
        config: OrchestratorConfig,
        backend: ExecutionBackend,
    ) -> None:
        self._config = config
        self._backend = backend

    def _build_failure_attempt(
        self,
        *,
        attempt_number: int,
        is_last_attempt: bool,
        max_attempts: int,
        ast_res: ASTValidationResult,
        explain_res: ExplainCheckResult | None,
        sanity_res: SanityCheckResult | None,
        root_bucket: SQLFailureBucket,
        messages: Sequence[str],
        concept_sets: Sequence[ConceptSetContract],
        enforced_row_limit: int,
        row_count: int,
        elapsed_ms: float,
    ) -> tuple[SQLSafetyExecutionReceipt, AttemptDiagnostic]:
        receipt_bucket = (
            SQLFailureBucket.UNRECOVERABLE_AFTER_MAX_RETRIES
            if is_last_attempt and max_attempts > 1
            else root_bucket
        )
        sanity_status = sanity_res.status if sanity_res is not None else CohortSanityStatus.SKIPPED
        receipt = SQLSafetyExecutionReceipt(
            receipt_id=f"c6-{uuid.uuid4().hex[:12]}",
            attempt_number=attempt_number,
            sql_text=ast_res.sanitized_sql_for_c6,
            query_hash=ast_res.query_hash,
            executed_role=self._config.ablation.effective_role,
            referenced_schemas=ast_res.referenced_schemas,
            referenced_tables=ast_res.referenced_tables,
            ast_passed=ast_res.passed,
            ast_violations=ast_res.violations,
            explain_plan=explain_res.summary if explain_res else None,
            cohort_sanity_status=sanity_status,
            failure_bucket=receipt_bucket,
            execution_succeeded=False,
            enforced_row_limit=enforced_row_limit,
            row_count=row_count,
            elapsed_ms=elapsed_ms,
        )
        feedback = _format_refiner_feedback(
            root_bucket,
            messages,
            concept_sets=concept_sets,
            max_observation_date=self._config.synthea_max_observation_date,
        )
        diag = AttemptDiagnostic(
            attempt_number=attempt_number,
            receipt=receipt,
            ast_result=ast_res,
            explain_result=explain_res,
            sanity_result=sanity_res,
            root_cause_bucket=root_bucket,
            refiner_feedback=feedback,
        )
        return receipt, diag

    def execute_with_retries(
        self,
        initial_sql: str,
        *,
        enforced_row_limit: int,
        concept_sets: Sequence[ConceptSetContract] = (),
        query_plan: AnalyticalQueryPlan | None = None,
        refiner: SQLRefiner | None = None,
    ) -> SafetyGateOutcome:
        """Validate, cost-check, execute, and sanity-check SQL with bounded retries."""
        ablation = self._config.ablation
        role = ablation.effective_role
        max_attempts = ablation.max_attempts

        receipts: list[SQLSafetyExecutionReceipt] = []
        attempts: list[AttemptDiagnostic] = []
        current_sql = initial_sql

        for attempt_number in range(1, max_attempts + 1):
            start_ts = time.perf_counter()
            is_last_attempt = attempt_number == max_attempts

            # Layer 1: Static AST Policy Gate
            ast_res = validate_sql_ast(current_sql, ablation=ablation)
            if not ast_res.passed:
                elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
                root_bucket = SQLFailureBucket.SYNTAX_OR_SCHEMA_ERROR
                receipt, diag = self._build_failure_attempt(
                    attempt_number=attempt_number,
                    is_last_attempt=is_last_attempt,
                    max_attempts=max_attempts,
                    ast_res=ast_res,
                    explain_res=None,
                    sanity_res=None,
                    root_bucket=root_bucket,
                    messages=ast_res.violations,
                    concept_sets=concept_sets,
                    enforced_row_limit=enforced_row_limit,
                    row_count=0,
                    elapsed_ms=elapsed_ms,
                )
                receipts.append(receipt)
                attempts.append(diag)
                if not is_last_attempt and refiner is not None:
                    next_sql = refiner(current_sql, diag)
                    if next_sql and next_sql.strip() and next_sql.strip() != current_sql.strip():
                        current_sql = next_sql
                        continue
                return SafetyGateOutcome(
                    succeeded=False,
                    tabular_result=None,
                    receipts=tuple(receipts),
                    attempts=tuple(attempts),
                    terminal_root_cause_bucket=root_bucket,
                )

            # Layer 3: Zero-Execution EXPLAIN (FORMAT JSON) Gate (Arm C only)
            explain_res: ExplainCheckResult | None = None
            if ablation.enable_explain_gate:
                try:
                    raw_plan = self._backend.explain_json(ast_res.raw_sql)
                except Exception as exc:
                    elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
                    root_bucket = _classify_pg_exception(exc)
                    receipt, diag = self._build_failure_attempt(
                        attempt_number=attempt_number,
                        is_last_attempt=is_last_attempt,
                        max_attempts=max_attempts,
                        ast_res=ast_res,
                        explain_res=None,
                        sanity_res=None,
                        root_bucket=root_bucket,
                        messages=[f"PG_EXPLAIN_ERROR: {exc}"],
                        concept_sets=concept_sets,
                        enforced_row_limit=enforced_row_limit,
                        row_count=0,
                        elapsed_ms=elapsed_ms,
                    )
                    receipts.append(receipt)
                    attempts.append(diag)
                    if not is_last_attempt and refiner is not None:
                        next_sql = refiner(current_sql, diag)
                        if (
                            next_sql
                            and next_sql.strip()
                            and next_sql.strip() != current_sql.strip()
                        ):
                            current_sql = next_sql
                            continue
                    return SafetyGateOutcome(
                        succeeded=False,
                        tabular_result=None,
                        receipts=tuple(receipts),
                        attempts=tuple(attempts),
                        terminal_root_cause_bucket=root_bucket,
                    )

                explain_res = analyze_explain_plan(
                    raw_plan,
                    explain_config=self._config.explain,
                    enforced_row_limit=enforced_row_limit,
                )
                if not explain_res.passed:
                    elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
                    root_bucket = SQLFailureBucket.COST_OR_TIMEOUT_REJECTION
                    receipt, diag = self._build_failure_attempt(
                        attempt_number=attempt_number,
                        is_last_attempt=is_last_attempt,
                        max_attempts=max_attempts,
                        ast_res=ast_res,
                        explain_res=explain_res,
                        sanity_res=None,
                        root_bucket=root_bucket,
                        messages=explain_res.hard_rejections,
                        concept_sets=concept_sets,
                        enforced_row_limit=enforced_row_limit,
                        row_count=0,
                        elapsed_ms=elapsed_ms,
                    )
                    receipts.append(receipt)
                    attempts.append(diag)
                    if not is_last_attempt and refiner is not None:
                        next_sql = refiner(current_sql, diag)
                        if (
                            next_sql
                            and next_sql.strip()
                            and next_sql.strip() != current_sql.strip()
                        ):
                            current_sql = next_sql
                            continue
                    return SafetyGateOutcome(
                        succeeded=False,
                        tabular_result=None,
                        receipts=tuple(receipts),
                        attempts=tuple(attempts),
                        terminal_root_cause_bucket=root_bucket,
                    )

            # Layer 2: Read-Only PostgreSQL Execution + Row Cap
            try:
                tabular = self._backend.execute_readonly(
                    ast_res.raw_sql, row_limit=enforced_row_limit
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
                root_bucket = _classify_pg_exception(exc)
                receipt, diag = self._build_failure_attempt(
                    attempt_number=attempt_number,
                    is_last_attempt=is_last_attempt,
                    max_attempts=max_attempts,
                    ast_res=ast_res,
                    explain_res=explain_res,
                    sanity_res=None,
                    root_bucket=root_bucket,
                    messages=[f"PG_EXECUTION_ERROR: {exc}"],
                    concept_sets=concept_sets,
                    enforced_row_limit=enforced_row_limit,
                    row_count=0,
                    elapsed_ms=elapsed_ms,
                )
                receipts.append(receipt)
                attempts.append(diag)
                if not is_last_attempt and refiner is not None:
                    next_sql = refiner(current_sql, diag)
                    if next_sql and next_sql.strip() and next_sql.strip() != current_sql.strip():
                        current_sql = next_sql
                        continue
                return SafetyGateOutcome(
                    succeeded=False,
                    tabular_result=None,
                    receipts=tuple(receipts),
                    attempts=tuple(attempts),
                    terminal_root_cause_bucket=root_bucket,
                )

            # Layer 4: Post-Execution Semantic Sanity Check (Arm C only)
            if ablation.enable_sanity_gate:
                sanity_res = run_semantic_sanity_check(
                    tabular,
                    ast_result=ast_res,
                    concept_sets=concept_sets,
                    query_plan=query_plan,
                    max_observation_date=self._config.synthea_max_observation_date,
                )
            else:
                sanity_res = SanityCheckResult(
                    status=CohortSanityStatus.SKIPPED,
                    failure_bucket=None,
                )

            elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)

            if sanity_res.status == CohortSanityStatus.FAILED:
                root_bucket = sanity_res.failure_bucket or SQLFailureBucket.EMPTY_OR_NULL_ANOMALY
                receipt, diag = self._build_failure_attempt(
                    attempt_number=attempt_number,
                    is_last_attempt=is_last_attempt,
                    max_attempts=max_attempts,
                    ast_res=ast_res,
                    explain_res=explain_res,
                    sanity_res=sanity_res,
                    root_bucket=root_bucket,
                    messages=sanity_res.diagnostics,
                    concept_sets=concept_sets,
                    enforced_row_limit=enforced_row_limit,
                    row_count=tabular.row_count,
                    elapsed_ms=elapsed_ms,
                )
                receipts.append(receipt)
                attempts.append(diag)
                if not is_last_attempt and refiner is not None:
                    next_sql = refiner(current_sql, diag)
                    if next_sql and next_sql.strip() and next_sql.strip() != current_sql.strip():
                        current_sql = next_sql
                        continue
                return SafetyGateOutcome(
                    succeeded=False,
                    tabular_result=None,
                    receipts=tuple(receipts),
                    attempts=tuple(attempts),
                    terminal_root_cause_bucket=root_bucket,
                )

            # Success!
            receipt = SQLSafetyExecutionReceipt(
                receipt_id=f"c6-{uuid.uuid4().hex[:12]}",
                attempt_number=attempt_number,
                sql_text=ast_res.sanitized_sql_for_c6,
                query_hash=ast_res.query_hash,
                executed_role=role,
                referenced_schemas=ast_res.referenced_schemas,
                referenced_tables=ast_res.referenced_tables,
                ast_passed=True,
                ast_violations=(),
                explain_plan=explain_res.summary if explain_res else None,
                cohort_sanity_status=sanity_res.status,
                failure_bucket=None,
                execution_succeeded=True,
                enforced_row_limit=enforced_row_limit,
                row_count=tabular.row_count,
                elapsed_ms=elapsed_ms,
            )
            diag = AttemptDiagnostic(
                attempt_number=attempt_number,
                receipt=receipt,
                ast_result=ast_res,
                explain_result=explain_res,
                sanity_result=sanity_res,
                root_cause_bucket=None,
                refiner_feedback="",
            )
            receipts.append(receipt)
            attempts.append(diag)
            return SafetyGateOutcome(
                succeeded=True,
                tabular_result=tabular,
                receipts=tuple(receipts),
                attempts=tuple(attempts),
                terminal_root_cause_bucket=None,
            )

        raise RuntimeError("Unreachable safety gate loop termination.")  # pragma: no cover


__all__ = [
    "ExecutionBackend",
    "FourLayerSafetyGate",
    "PostgresExecutionBackend",
    "SQLRefiner",
    "analyze_explain_plan",
    "run_semantic_sanity_check",
    "sanitize_sql_for_c6_receipt",
    "validate_sql_ast",
]
