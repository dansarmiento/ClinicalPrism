"""Subsystem 1: Zero-pandas pure-Python DataFrame Profiler (frozen C8 + ProfileAnalysis)."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from engine.contracts import (
    ColumnProfile,
    ColumnSemanticRole,
    ConceptSetContract,
    DataFrameProfile,
    NumericDigest,
    OMOPDomain,
    SessionCohortState,
)
from engine.presentation.types import (
    CategorySummary,
    PresentationConfig,
    ProfileAnalysis,
    ScalarValue,
)

UCUM_UNIT_LABELS: dict[int, str] = {
    8505: "h",
    8512: "d",
    8519: "L",
    8541: "/min",
    8554: "%",
    8576: "mg/L",
    8582: "cm",
    8653: "degC",
    8713: "g/dL",
    8749: "mg",
    8753: "mmol/L",
    8840: "mg/dL",
    8861: "ug/dL",
    8876: "mmHg",
    8961: "U/L",
    9117: "mL/min/1.73m2",
    9444: "yr",
    9529: "kg",
    9531: "kg/m2",
}

ORDINAL_AGE_BAND_ORDER: tuple[str, ...] = (
    "0-17",
    "18-34",
    "35-49",
    "50-64",
    "65-74",
    "75+",
)

_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_YMD_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:[T\s].*)?$")
_QUARTER_RE = re.compile(r"^\d{4}-Q[1-4]$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^(19\d{2}|20\d{2})$")
_RANGE_BUCKET_RE = re.compile(r"^(?:\d+\s*[-–]\s*\d+|\d+\+)$")

_PATHWAY_TOKENS = (
    "step_index",
    "pathway",
    "line_of_therapy",
    "treatment_line",
    "source_node",
    "target_node",
    "transition",
    "ingredient_sequence",
    "from_step",
    "to_step",
)
_CI_TOKENS = (
    "ci_low",
    "ci_high",
    "lower_ci",
    "upper_ci",
    "ci_lower",
    "ci_upper",
    "lower_bound",
    "upper_bound",
    "ci95",
    "margin_of_error",
    "q25",
    "q75",
    "iqr_low",
    "iqr_high",
)
_TEMPORAL_TOKENS = (
    "year_month",
    "date",
    "month",
    "quarter",
    "period",
    "week",
    "timestamp",
)
_NON_TEMPORAL_DURATION_TOKENS = (
    "age_years",
    "observation_days",
    "duration_days",
    "year_of_birth",
    "days_since",
    "followup_days",
    "lookback_days",
    "gap_days",
)
_ORDINAL_TOKENS = (
    "age_band",
    "age_group",
    "band",
    "bracket",
    "decile",
    "quartile",
    "severity_grade",
    "stage",
)
_KEY_ID_SUFFIXES = ("_concept_id", "_occurrence_id", "_era_id", "_event_id")
_EXACT_KEY_ID_NAMES = frozenset(
    {
        "person_id",
        "visit_occurrence_id",
        "unit_concept_id",
        "provider_id",
        "care_site_id",
        "location_id",
        "arm_id",
        "concept_id",
    }
)
_UNIT_COL_NAMES = frozenset({"unit_concept_id", "unit_name", "unit_source_value"})

_COUNT_OR_RATE_TOKENS = (
    "count",
    "cnt",
    "total_",
    "persons",
    "patients",
    "encounters",
    "visits",
    "events",
    "rate",
    "pct",
    "percent",
    "prevalence",
    "incidence",
    "proportion",
    "share",
    "ratio",
    "readmission",
    "mortality",
    "deaths",
    "person_time",
    "person_years",
)
_ADDITIVE_INCLUDE_TOKENS = (
    "count",
    "cnt",
    "patients",
    "persons",
    "encounters",
    "visits",
    "events",
    "deaths",
    "cases",
    "total",
    "sum",
    "person_time",
    "person_years",
)
_NON_ADDITIVE_EXCLUDE_TOKENS = (
    "rate",
    "pct",
    "percent",
    "prevalence",
    "incidence",
    "proportion",
    "share",
    "ratio",
    "mean",
    "avg",
    "average",
    "median",
    "sd",
    "std",
    "iqr",
    "min",
    "max",
    "per_1000",
    "per_100",
    "per_person",
)


def sanitize_scalar(value: Any) -> ScalarValue:
    """Normalize arbitrary Python/PostgreSQL scalar values into finite JSON-safe primitives."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        if value.is_nan() or value.is_infinite():
            return None
        if value == value.to_integral_value():
            return int(value)
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return str(value)


def is_identifier_column(name: str) -> bool:
    """Return True for OMOP surrogate/concept/unit identifier columns."""
    low = name.strip().casefold()
    return low in _EXACT_KEY_ID_NAMES or low.endswith(_KEY_ID_SUFFIXES)


def _is_numeric_scalar(value: ScalarValue) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_additive_column_name(col_name: str) -> bool:
    low = col_name.strip().casefold()
    if any(tok in low for tok in _NON_ADDITIVE_EXCLUDE_TOKENS):
        return False
    if low == "n" or low.endswith("_n") or low.startswith("n_"):
        return True
    return any(tok in low for tok in _ADDITIVE_INCLUDE_TOKENS)


def _classify_column_role(name: str, non_null_values: Sequence[ScalarValue]) -> ColumnSemanticRole:
    low = name.strip().casefold()

    if any(tok in low for tok in _PATHWAY_TOKENS):
        return ColumnSemanticRole.PATHWAY_FLOW

    if any(tok in low for tok in _CI_TOKENS):
        return ColumnSemanticRole.CI_OR_BOUND

    if is_identifier_column(low) or low in ("unit_name", "unit_source_value"):
        return ColumnSemanticRole.NOMINAL_CATEGORICAL

    if not any(tok in low for tok in _NON_TEMPORAL_DURATION_TOKENS) and (
        any(tok in low for tok in _TEMPORAL_TOKENS) or low == "year"
    ):
        return ColumnSemanticRole.TEMPORAL

    if any(tok in low for tok in _ORDINAL_TOKENS):
        return ColumnSemanticRole.ORDINAL_BAND

    str_vals = [str(v).strip() for v in non_null_values if isinstance(v, str) and v.strip()]
    if str_vals and len(str_vals) == len(non_null_values):
        if all(
            _YM_RE.match(s) or _YMD_RE.match(s) or _QUARTER_RE.match(s) or _YEAR_RE.match(s)
            for s in str_vals
        ):
            return ColumnSemanticRole.TEMPORAL
        if all(s in ORDINAL_AGE_BAND_ORDER or _RANGE_BUCKET_RE.match(s) for s in str_vals):
            return ColumnSemanticRole.ORDINAL_BAND

    all_numeric = bool(non_null_values) and all(_is_numeric_scalar(v) for v in non_null_values)
    if (
        any(tok in low for tok in _COUNT_OR_RATE_TOKENS)
        or low == "n"
        or low.endswith("_n")
        or low.startswith("n_")
        or low.startswith("num_")
    ) and (all_numeric or not non_null_values):
        return ColumnSemanticRole.COUNT_OR_RATE

    if all_numeric:
        return ColumnSemanticRole.CONTINUOUS_NUMERIC

    return ColumnSemanticRole.NOMINAL_CATEGORICAL


def _extract_year_month(value: ScalarValue) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    m_ym = _YM_RE.match(text)
    if m_ym:
        return f"{m_ym.group(1)}-{m_ym.group(2)}"
    m_ymd = _YMD_RE.match(text)
    if m_ymd:
        return f"{m_ymd.group(1)}-{m_ymd.group(2)}"
    return None


def detect_missing_calendar_months(values: Sequence[ScalarValue]) -> tuple[str, ...]:
    """Detect missing contiguous YYYY-MM calendar months when >= 2 monthly points exist."""
    raw_strs = [str(v).strip() for v in values if isinstance(v, str) and v.strip()]
    if len(raw_strs) < 2:
        return ()

    ym_pairs: list[tuple[int, int]] = []
    is_pure_ym = all(_YM_RE.match(s) is not None for s in raw_strs)
    is_monthly_ymd = all(
        (m := _YMD_RE.match(s)) is not None and m.group(3) == "01" for s in raw_strs
    )
    if not (is_pure_ym or is_monthly_ymd):
        return ()

    for s in raw_strs:
        ym = _extract_year_month(s)
        if ym is None:
            return ()
        year_s, month_s = ym.split("-")
        ym_pairs.append((int(year_s), int(month_s)))

    observed = set(ym_pairs)
    if len(observed) < 2:
        return ()

    min_ym = min(observed)
    max_ym = max(observed)
    span_months = (max_ym[0] - min_ym[0]) * 12 + (max_ym[1] - min_ym[1]) + 1
    if span_months <= 1 or span_months > 2400:
        return ()

    missing: list[str] = []
    cur_y, cur_m = min_ym
    while (cur_y, cur_m) <= max_ym:
        if (cur_y, cur_m) not in observed:
            missing.append(f"{cur_y:04d}-{cur_m:02d}")
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return tuple(missing)


def _detect_missing_calendar_months(values: Sequence[ScalarValue]) -> tuple[str, ...]:
    return detect_missing_calendar_months(values)


def _infer_column_unit_label(col_name: str, homogeneous_unit_label: str | None) -> str | None:
    low = col_name.strip().casefold()
    if any(tok in low for tok in ("_pct", "percent", "share_pct")):
        return "%"
    if "per_1000" in low:
        return "per 1,000"
    if "per_100" in low:
        return "per 100"
    if "prevalence" in low or "incidence" in low or "rate" in low or "proportion" in low:
        return "rate"
    if "days" in low or low.endswith("_day"):
        return "days"
    if "age_years" in low or "person_years" in low or low.endswith("_years"):
        return "years"
    if "mmhg" in low or "systolic" in low or "diastolic" in low:
        return homogeneous_unit_label or "mmHg"
    if "hba1c" in low:
        return homogeneous_unit_label or "%"
    if homogeneous_unit_label and any(
        tok in low for tok in ("value", "mean", "median", "avg", "result", "measure", "level")
    ):
        return homogeneous_unit_label
    if any(tok in low for tok in ("patient_count", "person_count", "patients", "persons")):
        return "patients"
    if any(tok in low for tok in ("encounter_count", "visit_count", "encounters", "visits")):
        return "encounters"
    if any(tok in low for tok in ("count", "cnt", "events")) or low == "n":
        return "count"
    return homogeneous_unit_label


def _check_unit_homogeneity(
    *,
    col_names: tuple[str, ...],
    col_values: list[list[ScalarValue]],
    continuous_col_indices: tuple[int, ...],
    row_count: int,
    concept_sets: tuple[ConceptSetContract, ...],
    cohort_state: SessionCohortState | None,
) -> tuple[bool, bool, int | None, str | None]:
    """Return (checked, homogeneous, homogeneous_unit_concept_id, resolved_unit_label)."""
    cols_lower = {c.casefold(): idx for idx, c in enumerate(col_names)}
    uid_idx = cols_lower.get("unit_concept_id")
    uname_idx = cols_lower.get("unit_name")
    usrc_idx = cols_lower.get("unit_source_value")
    name_col_idx = uname_idx if uname_idx is not None else usrc_idx

    has_meas_c4 = any(
        item.domain_id == OMOPDomain.MEASUREMENT and not item.is_excluded
        for cs in concept_sets
        for item in cs.concepts
    )
    c4_dom_units = {
        cs.dominant_unit_concept_id
        for cs in concept_sets
        if cs.dominant_unit_concept_id is not None
    }
    c4_inhomogeneous = any(not cs.unit_homogeneity_flag for cs in concept_sets)
    c5_unit_id = cohort_state.active_unit_concept_id if cohort_state is not None else None

    # 1. If the returned SQL table carries a `unit_concept_id` column, judge homogeneity
    #    strictly from the returned rows (honoring SQL WHERE unit_concept_id = <id> locks).
    if uid_idx is not None:
        if row_count == 0:
            return (True, True, None, None)

        if continuous_col_indices:
            eval_rows = [
                r_idx
                for r_idx in range(row_count)
                if any(_is_numeric_scalar(col_values[c_i][r_idx]) for c_i in continuous_col_indices)
            ]
            if not eval_rows:
                eval_rows = list(range(row_count))
        else:
            eval_rows = list(range(row_count))

        eval_uids = [col_values[uid_idx][r_idx] for r_idx in eval_rows]
        pos_ids = {int(v) for v in eval_uids if _is_numeric_scalar(v) and int(v) > 0}
        has_missing_or_zero = any(
            v is None or not _is_numeric_scalar(v) or int(v) <= 0 for v in eval_uids
        )
        if len(pos_ids) != 1 or has_missing_or_zero:
            return (True, False, None, None)
        unit_id = next(iter(pos_ids))

        unit_label: str | None = None
        if name_col_idx is not None:
            u_vals = [col_values[name_col_idx][r_idx] for r_idx in eval_rows]
            non_empty = {str(v).strip() for v in u_vals if v is not None and str(v).strip()}
            has_missing_name = any(v is None or not str(v).strip() for v in u_vals)
            if len(non_empty) > 1 or (len(non_empty) == 1 and has_missing_name):
                return (True, False, None, None)
            if len(non_empty) == 1:
                unit_label = next(iter(non_empty))

        if unit_label is None:
            unit_label = UCUM_UNIT_LABELS.get(unit_id)
        return (True, True, unit_id, unit_label)

    # 2. No `unit_concept_id` column in SQL result: check explicit unit label column if present.
    unit_label = None
    if name_col_idx is not None and row_count > 0:
        u_vals = col_values[name_col_idx]
        non_empty = {str(v).strip() for v in u_vals if v is not None and str(v).strip()}
        has_missing_name = any(v is None or not str(v).strip() for v in u_vals)
        if len(non_empty) > 1 or (len(non_empty) == 1 and has_missing_name):
            return (True, False, None, None)
        if len(non_empty) == 1:
            unit_label = next(iter(non_empty))

    # Pure demographic / patient_count tables without continuous measurements should never be
    # blocked by an inhomogeneous measurement C4 attached upstream.
    if not continuous_col_indices and name_col_idx is None:
        return (False, True, None, None)

    checked = (
        name_col_idx is not None
        or has_meas_c4
        or bool(c4_dom_units)
        or c4_inhomogeneous
        or c5_unit_id is not None
    )
    if not checked:
        return (False, True, None, None)

    # Prefer active C5 session unit lock before falling back to C4 homogeneity flags.
    if c5_unit_id is not None:
        if unit_label is None:
            unit_label = UCUM_UNIT_LABELS.get(c5_unit_id)
        return (True, True, c5_unit_id, unit_label)

    if c4_inhomogeneous or len(c4_dom_units) > 1:
        return (True, False, None, None)

    unit_id = next(iter(c4_dom_units)) if len(c4_dom_units) == 1 else None
    if unit_label is None and unit_id is not None:
        unit_label = UCUM_UNIT_LABELS.get(unit_id)

    return (True, True, unit_id, unit_label)


def _find_primary_label_column(columns: Sequence[ColumnProfile]) -> str | None:
    for role in (
        ColumnSemanticRole.ORDINAL_BAND,
        ColumnSemanticRole.NOMINAL_CATEGORICAL,
        ColumnSemanticRole.TEMPORAL,
    ):
        for col in columns:
            if col.semantic_role == role and not is_identifier_column(col.name):
                return col.name
    return None


def _is_chronological_str_list(values: Sequence[str]) -> bool:
    return bool(values) and all(
        _YM_RE.match(v) or _YMD_RE.match(v) or _QUARTER_RE.match(v) or _YEAR_RE.match(v)
        for v in values
    )


def profile_tabular_result(
    *,
    query_hash: str,
    column_names: Sequence[str],
    rows: Sequence[Sequence[Any]],
    truncated: bool = False,
    concept_sets: tuple[ConceptSetContract, ...] = (),
    cohort_state: SessionCohortState | None = None,
    config: PresentationConfig | None = None,
) -> ProfileAnalysis:
    """Profile raw rows deterministically into frozen C8 DataFrameProfile + ProfileAnalysis."""
    cfg = config or PresentationConfig()
    clean_cols = tuple(str(c) for c in column_names)
    col_count = len(clean_cols)
    row_count = len(rows)

    normalized_rows_list: list[tuple[ScalarValue, ...]] = []
    col_values: list[list[ScalarValue]] = [[] for _ in range(col_count)]

    for raw_row in rows:
        norm_row = tuple(sanitize_scalar(raw_row[i]) for i in range(col_count))
        normalized_rows_list.append(norm_row)
        for i, val in enumerate(norm_row):
            col_values[i].append(val)

    normalized_rows = tuple(normalized_rows_list)

    col_roles: list[ColumnSemanticRole] = []
    for idx, col_name in enumerate(clean_cols):
        non_null = [v for v in col_values[idx] if v is not None]
        col_roles.append(_classify_column_role(col_name, non_null))

    continuous_col_indices = tuple(
        i for i, role in enumerate(col_roles) if role == ColumnSemanticRole.CONTINUOUS_NUMERIC
    )

    unit_checked, unit_homogeneous, homogeneous_uid, resolved_unit_label = _check_unit_homogeneity(
        col_names=clean_cols,
        col_values=col_values,
        continuous_col_indices=continuous_col_indices,
        row_count=row_count,
        concept_sets=concept_sets,
        cohort_state=cohort_state,
    )

    col_profiles: list[ColumnProfile] = []
    roles_by_col: dict[str, ColumnSemanticRole] = {}
    is_additive: dict[str, bool] = {}
    missing_months_all: list[str] = []
    temporal_vals_all: list[str] = []
    unit_labels_by_col: dict[str, str] = {}

    for idx, col_name in enumerate(clean_cols):
        vals = col_values[idx]
        non_null = [v for v in vals if v is not None]
        null_count = row_count - len(non_null)
        null_rate = (float(null_count) / float(row_count)) if row_count > 0 else 0.0
        distinct_count = len(set(non_null))
        max_label_length = max((len(str(v)) for v in non_null), default=0)

        role = col_roles[idx]
        roles_by_col[col_name] = role

        col_uid: int | None = None
        if (
            unit_homogeneous
            and homogeneous_uid is not None
            and role == ColumnSemanticRole.CONTINUOUS_NUMERIC
        ):
            col_uid = homogeneous_uid

        col_profiles.append(
            ColumnProfile(
                name=col_name,
                semantic_role=role,
                null_count=null_count,
                null_rate=null_rate,
                distinct_count=distinct_count,
                max_label_length=max_label_length,
                unit_concept_id=col_uid,
            )
        )

        is_additive[col_name] = role in (
            ColumnSemanticRole.COUNT_OR_RATE,
            ColumnSemanticRole.CONTINUOUS_NUMERIC,
        ) and _is_additive_column_name(col_name)

        if role == ColumnSemanticRole.TEMPORAL:
            for v in non_null:
                s = str(v).strip()
                if s and s not in temporal_vals_all:
                    temporal_vals_all.append(s)
            gaps = _detect_missing_calendar_months(non_null)
            for g in gaps:
                if g not in missing_months_all:
                    missing_months_all.append(g)

        if role in (ColumnSemanticRole.COUNT_OR_RATE, ColumnSemanticRole.CONTINUOUS_NUMERIC):
            inferred_u = _infer_column_unit_label(
                col_name,
                resolved_unit_label if unit_homogeneous else None,
            )
            if inferred_u:
                unit_labels_by_col[col_name] = inferred_u

    temporal_col_idx: int | None = next(
        (i for i, cp in enumerate(col_profiles) if cp.semantic_role == ColumnSemanticRole.TEMPORAL),
        None,
    )

    digests: list[NumericDigest] = []
    column_sums: dict[str, float] = {}
    small_cell_indices_set: set[int] = set()
    small_cell_labels: list[str] = []
    primary_label_col = _find_primary_label_column(col_profiles)
    primary_label_idx = clean_cols.index(primary_label_col) if primary_label_col else None

    for idx, cp in enumerate(col_profiles):
        if cp.semantic_role not in (
            ColumnSemanticRole.CONTINUOUS_NUMERIC,
            ColumnSemanticRole.COUNT_OR_RATE,
        ):
            continue
        numeric_pairs = [
            (r_idx, float(v))
            for r_idx, v in enumerate(col_values[idx])
            if _is_numeric_scalar(v) and math.isfinite(float(v))
        ]
        if not numeric_pairs:
            digests.append(NumericDigest(column_name=cp.name))
            continue

        num_vals = [v for _, v in numeric_pairs]
        min_v = min(num_vals)
        max_v = max(num_vals)
        total_sum = sum(num_vals)
        column_sums[cp.name] = total_sum

        delta_v = max_v - min_v
        if temporal_col_idx is not None and len(numeric_pairs) >= 2:
            t_pairs = [
                (str(col_values[temporal_col_idx][r_idx]), val)
                for r_idx, val in numeric_pairs
                if col_values[temporal_col_idx][r_idx] is not None
            ]
            if len(t_pairs) >= 2 and _is_chronological_str_list([tp[0] for tp in t_pairs]):
                t_sorted = sorted(t_pairs, key=lambda item: item[0])
                delta_v = t_sorted[-1][1] - t_sorted[0][1]

        share_pct: float | None = None
        if row_count > 1 and is_additive.get(cp.name, False) and min_v >= 0.0 and total_sum > 0.0:
            share_pct = min(100.0, max(0.0, round((max_v / total_sum) * 100.0, 4)))

        digests.append(
            NumericDigest(
                column_name=cp.name,
                min_value=min_v,
                max_value=max_v,
                delta=delta_v,
                share_pct=share_pct,
            )
        )

        if is_additive.get(cp.name, False):
            for r_idx, val in numeric_pairs:
                if 0.0 < val < float(cfg.small_cell_threshold):
                    small_cell_indices_set.add(r_idx)
                    lbl = (
                        str(normalized_rows[r_idx][primary_label_idx])
                        if primary_label_idx is not None
                        and normalized_rows[r_idx][primary_label_idx] is not None
                        else f"row_{r_idx}"
                    )
                    if lbl not in small_cell_labels:
                        small_cell_labels.append(lbl)

    category_summaries: list[CategorySummary] = []
    if primary_label_col is not None and primary_label_idx is not None and row_count > 0:
        for idx, cp in enumerate(col_profiles):
            if cp.semantic_role not in (
                ColumnSemanticRole.CONTINUOUS_NUMERIC,
                ColumnSemanticRole.COUNT_OR_RATE,
            ):
                continue
            cat_totals: dict[str, float] = {}
            cat_counts: dict[str, int] = {}
            for r_idx in range(row_count):
                cat_v = normalized_rows[r_idx][primary_label_idx]
                met_v = normalized_rows[r_idx][idx]
                if cat_v is None or not _is_numeric_scalar(met_v):
                    continue
                cat_key = str(cat_v)
                cat_totals[cat_key] = cat_totals.get(cat_key, 0.0) + float(met_v)
                cat_counts[cat_key] = cat_counts.get(cat_key, 0) + 1
            additive_col = is_additive.get(cp.name, False)
            if cat_totals and (additive_col or all(cnt == 1 for cnt in cat_counts.values())):
                ranked = sorted(cat_totals.items(), key=lambda kv: (-kv[1], kv[0]))
                top_lbl, top_val = ranked[0]
                bot_lbl, bot_val = ranked[-1]
                cat_sum = sum(cat_totals.values()) if additive_col else None
                category_summaries.append(
                    CategorySummary(
                        category_column=primary_label_col,
                        metric_column=cp.name,
                        top_label=top_lbl,
                        top_value=top_val,
                        bottom_label=bot_lbl,
                        bottom_value=bot_val,
                        total_sum=cat_sum,
                    )
                )

    if any(
        roles_by_col.get(cs.metric_column) == ColumnSemanticRole.CONTINUOUS_NUMERIC
        for cs in category_summaries
    ):
        category_summaries.sort(
            key=lambda cs: (
                0
                if roles_by_col.get(cs.metric_column) == ColumnSemanticRole.CONTINUOUS_NUMERIC
                else 1
            )
        )

    safe_hash = query_hash if len(query_hash) == 64 else ("0" * 64)
    profile = DataFrameProfile(
        profile_id=f"prof-{safe_hash[:12]}",
        query_hash=safe_hash,
        row_count=row_count,
        column_count=col_count,
        truncated=truncated,
        columns=tuple(col_profiles),
        time_series_gap_flag=bool(missing_months_all),
        unit_homogeneity_checked=unit_checked,
        unit_homogeneous=unit_homogeneous,
        homogeneous_unit_concept_id=homogeneous_uid,
        pre_computed_numeric_digest=tuple(digests),
    )

    return ProfileAnalysis(
        profile=profile,
        normalized_rows=normalized_rows,
        column_names=clean_cols,
        resolved_unit_label=resolved_unit_label if unit_homogeneous else None,
        unit_labels_by_column=unit_labels_by_col,
        missing_calendar_months=tuple(sorted(missing_months_all)),
        temporal_values=tuple(temporal_vals_all),
        small_cell_row_indices=tuple(sorted(small_cell_indices_set)),
        small_cell_labels=tuple(small_cell_labels),
        column_sums=column_sums,
        category_summaries=tuple(category_summaries),
        is_additive_metric=is_additive,
    )


__all__ = [
    "ORDINAL_AGE_BAND_ORDER",
    "UCUM_UNIT_LABELS",
    "detect_missing_calendar_months",
    "is_identifier_column",
    "profile_tabular_result",
    "sanitize_scalar",
]
