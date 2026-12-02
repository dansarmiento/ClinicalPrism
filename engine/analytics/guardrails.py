"""Universal clinical-epidemiology guardrails, deterministic IDs, and bounded CI helpers."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import optimize, stats

from engine.analytics.types import AnalyticsComputeConfig, ScalarValue
from engine.contracts import (
    ConfidenceInterval95,
    GroupSummaryStats,
    StatGuardrail,
    StatTestFamily,
)

Z_975: float = float(stats.norm.ppf(0.975))

_REFERENCE_ARM_PREFIXES: tuple[str, ...] = (
    "not on ",
    "without ",
    "not taking ",
    "unexposed",
    "control",
    "placebo",
    "non-user",
    "non_user",
    "no ",
)


def is_reference_arm_label(label: str) -> bool:
    """Return True when a group label denotes an unexposed/control/complement reference arm."""
    low = label.strip().casefold()
    return any(low == pref.strip() or low.startswith(pref) for pref in _REFERENCE_ARM_PREFIXES)


def order_group_labels(
    observed: Sequence[str],
    expected_groups: Sequence[str] = (),
) -> tuple[str, ...]:
    """Deterministically order group labels across all multi-arm families.

    1. When caller supplies expected_groups, preserve exact expected_groups order (materializing
       zero-count absent arms), followed by any extra observed labels sorted alphabetically.
    2. Otherwise for 2 arms, place active/exposed arm before complement/control reference arm;
       if indistinguishable, sort alphabetically.
    3. Otherwise sort alphabetically.
    """
    if expected_groups:
        ordered: list[str] = []
        seen: set[str] = set()
        for lbl in expected_groups:
            cleaned = lbl.strip()
            if cleaned and cleaned not in seen:
                ordered.append(cleaned)
                seen.add(cleaned)
        for lbl in sorted(set(observed)):
            if lbl not in seen:
                ordered.append(lbl)
                seen.add(lbl)
        return tuple(ordered)

    unique = sorted(set(observed))
    if len(unique) == 2:
        a, b = unique[0], unique[1]
        if is_reference_arm_label(a) and not is_reference_arm_label(b):
            return (b, a)
        return (a, b)
    return tuple(unique)


def make_compute_id(
    query_hash: str,
    test_family: StatTestFamily,
    discriminator: str = "primary",
) -> str:
    """Build a deterministic 12-hex SHA-256 compute identifier."""
    payload = f"{query_hash}|{test_family.value}|{discriminator}".encode()
    return f"stat-{hashlib.sha256(payload).hexdigest()[:12]}"


def to_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Cast a Python or NumPy numeric scalar to a strictly finite native Python float."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} cannot be boolean.")
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
    else:
        raise ValueError(f"{field_name} must be numeric, got {type(value).__name__}.")
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {result!r}.")
    return 0.0 if result == 0.0 else result


def to_optional_finite_float(value: Any) -> float | None:
    """Return a finite native Python float or None when value is null/non-finite/unparseable."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
        if not math.isfinite(result):
            return None
        return 0.0 if result == 0.0 else result
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            result = float(text)
        except ValueError:
            return None
        if not math.isfinite(result):
            return None
        return 0.0 if result == 0.0 else result
    return None


def resolve_column_index(
    column_names: Sequence[str],
    explicit: str | None,
    candidates: Sequence[str],
    *,
    required: bool = True,
    role_label: str = "column",
) -> int | None:
    """Resolve a column index case-insensitively by explicit name or prioritized candidates."""
    lower_map = {name.strip().casefold(): idx for idx, name in enumerate(column_names)}
    if explicit is not None:
        key = explicit.strip().casefold()
        if key in lower_map:
            return lower_map[key]
        if required:
            raise ValueError(
                f"Explicit {role_label} '{explicit}' not found in columns {tuple(column_names)}."
            )
        return None
    for cand in candidates:
        key = cand.strip().casefold()
        if key in lower_map:
            return lower_map[key]
    if required:
        raise ValueError(
            f"Could not resolve {role_label} from candidates {tuple(candidates)} "
            f"in columns {tuple(column_names)}."
        )
    return None


def extract_row_label(value: ScalarValue) -> str | None:
    """Normalize a categorical/group scalar into a non-empty string label."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    text = str(value).strip()
    return text if text else None


def evaluate_guardrails(
    group_summaries: Sequence[GroupSummaryStats],
    config: AnalyticsComputeConfig,
) -> tuple[StatGuardrail, ...]:
    """Enforce universal clinical-epidemiology guardrails across all 5 statistical families."""
    flags: list[StatGuardrail] = [StatGuardrail.OBSERVATIONAL_NON_CAUSAL]
    if not group_summaries or any(g.n < config.small_cell_threshold for g in group_summaries):
        flags.append(StatGuardrail.SMALL_CELL_BLOCKED)
    elif any(g.n < config.low_power_threshold for g in group_summaries):
        flags.append(StatGuardrail.LOW_POWER)
    return tuple(flags)


def apply_bh_fdr(raw_p_values: Sequence[float]) -> tuple[float, ...]:
    """Apply deterministic Benjamini-Hochberg FDR adjustment via SciPy."""
    if not raw_p_values:
        return ()
    arr = np.asarray([min(1.0, max(0.0, to_finite_float(p))) for p in raw_p_values], dtype=float)
    adjusted = stats.false_discovery_control(arr, method="bh")
    return tuple(min(1.0, max(0.0, to_finite_float(val))) for val in adjusted)


def wilson_score_ci_95(k: int, n: int) -> tuple[float, float]:
    """Closed-form Wilson score 95% CI for a binomial proportion k / n in [0.0, 1.0]."""
    if n <= 0:
        return (0.0, 1.0)
    p = float(k) / float(n)
    z2 = Z_975 * Z_975
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half_width = (
        Z_975 * math.sqrt((p * (1.0 - p) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    ) / denom
    lo = min(max(0.0, center - half_width), p)
    hi = max(min(1.0, center + half_width), p)
    return (to_finite_float(lo), to_finite_float(hi))


def newcombe_rank_biserial_ci_95(
    u1_stat: float,
    n1: int,
    n2: int,
) -> ConfidenceInterval95:
    """Newcombe (2006) Method 5 Wilson-AUC 95% CI mapped onto rank-biserial r = 2*U1/(n1*n2) - 1.

    Uses identical group_1 vs group_2 orientation as r_rb = 2*(U1/(n1*n2)) - 1, stays strictly
    finite inside [-1.0, 1.0] even at complete separation (r_rb = +/-1.0), and guarantees
    -1.0 <= lower <= r_rb <= upper <= 1.0.
    """
    denom = float(n1 * n2)
    theta_hat = min(1.0, max(0.0, float(u1_stat) / denom))
    r_hat = 2.0 * theta_hat - 1.0
    m_star = max(0.0, 0.5 * float(n1 + n2) - 1.0)
    z2 = Z_975 * Z_975

    def _var_term(theta: float) -> float:
        if theta <= 0.0 or theta >= 1.0:
            return 0.0
        factor = 1.0 + m_star * (((1.0 - theta) / (2.0 - theta)) + (theta / (1.0 + theta)))
        return (z2 * theta * (1.0 - theta) / denom) * factor

    def _objective(theta: float) -> float:
        return (theta_hat - theta) ** 2 - _var_term(theta)

    if theta_hat <= 0.0:
        theta_lo = 0.0
    else:
        # At theta=0: objective = theta_hat^2 > 0; at theta=theta_hat: objective = -var < 0
        if _objective(0.0) * _objective(theta_hat) < 0.0:
            theta_lo = float(optimize.brentq(_objective, 0.0, theta_hat, xtol=1e-12, maxiter=200))
        else:
            theta_lo = 0.0

    if theta_hat >= 1.0:
        theta_hi = 1.0
    else:
        if _objective(theta_hat) * _objective(1.0) < 0.0:
            theta_hi = float(optimize.brentq(_objective, theta_hat, 1.0, xtol=1e-12, maxiter=200))
        else:
            theta_hi = 1.0

    lower = max(-1.0, min(r_hat, 2.0 * theta_lo - 1.0))
    upper = min(1.0, max(r_hat, 2.0 * theta_hi - 1.0))
    return ConfidenceInterval95(
        lower=to_finite_float(lower),
        upper=to_finite_float(upper),
    )


def _solve_ncf_lambda_bound(
    f_stat: float,
    df1: float,
    df2: float,
    target_cdf: float,
) -> float:
    """Solve P(F(df1, df2, lambda) <= f_stat) = target_cdf monotonically for lambda >= 0."""
    if f_stat <= 0.0:
        return 0.0
    c0 = float(stats.ncf.cdf(f_stat, df1, df2, 0.0))
    if not math.isfinite(c0) or c0 <= target_cdf:
        return 0.0

    def _fn(lam: float) -> float:
        val = float(stats.ncf.cdf(f_stat, df1, df2, lam))
        if not math.isfinite(val):
            return -target_cdf
        return val - target_cdf

    hi = max(1.0, df1 * f_stat * 2.0 + 10.0 * df1)
    for _ in range(40):
        v_hi = _fn(hi)
        if v_hi <= 0.0:
            return float(optimize.brentq(_fn, 0.0, hi, xtol=1e-10, maxiter=200))
        hi *= 2.0
        if hi > 1e12:
            break
    # Asymptotic normal fallback for extreme F statistics (>1e12 non-centrality)
    z_q = float(stats.norm.ppf(1.0 - target_cdf))
    approx = max(0.0, df1 * f_stat + z_q * math.sqrt(max(1.0, 2.0 * df1 * f_stat)))
    return approx


def ncf_eta_squared_ci_95(
    f_stat: float,
    df1: int,
    df2: int,
    point_est: float,
) -> ConfidenceInterval95:
    """Closed-form 95% CI for one-way ANOVA eta^2 via non-central F inversion.

    Maps non-centrality bounds using eta^2(lambda) = lambda / (lambda + df1 + df2 + 1)
    (Steiger 2004 / Smithson 2001) and enforces mathematical consistency
    0.0 <= lower <= point_est <= upper <= 1.0 across all (N, k, df).
    """
    est = min(1.0, max(0.0, to_finite_float(point_est)))
    if df1 <= 0 or df2 <= 0 or f_stat < 0.0 or not math.isfinite(f_stat):
        return ConfidenceInterval95(lower=0.0, upper=est)

    n_total = float(df1 + df2 + 1)
    lam_lo = _solve_ncf_lambda_bound(float(f_stat), float(df1), float(df2), target_cdf=0.975)
    lam_hi = _solve_ncf_lambda_bound(float(f_stat), float(df1), float(df2), target_cdf=0.025)

    # Consistent non-centrality mapping: lambda / (lambda + N), with upper aligned to df2 when
    # small-F / large-df1 boundary pushes lam_hi / (lam_hi + N) below sample point_est.
    raw_lo = lam_lo / (lam_lo + n_total) if lam_lo > 0.0 else 0.0
    raw_hi = lam_hi / (lam_hi + n_total) if lam_hi > 0.0 else 0.0
    if raw_hi < est:
        # Also check consistent sample-scale transform lam_hi / (lam_hi + df2)
        alt_hi = lam_hi / (lam_hi + float(df2)) if lam_hi > 0.0 else 0.0
        raw_hi = max(raw_hi, alt_hi, est)

    lower = max(0.0, min(est, raw_lo))
    upper = min(1.0, max(est, raw_hi))
    return ConfidenceInterval95(
        lower=to_finite_float(lower),
        upper=to_finite_float(upper),
    )


def _solve_ncx2_lambda_bound(
    chi2_stat: float,
    df: float,
    target_cdf: float,
) -> float:
    """Solve P(chi2(df, lambda) <= chi2_stat) = target_cdf monotonically for lambda >= 0."""
    if chi2_stat <= 0.0:
        return 0.0
    c0 = float(stats.ncx2.cdf(chi2_stat, df, 0.0))
    if not math.isfinite(c0) or c0 <= target_cdf:
        return 0.0

    def _fn(lam: float) -> float:
        val = float(stats.ncx2.cdf(chi2_stat, df, lam))
        if not math.isfinite(val):
            return -target_cdf
        return val - target_cdf

    hi = max(1.0, chi2_stat * 2.0 + 10.0 * df + 20.0)
    for _ in range(40):
        v_hi = _fn(hi)
        if v_hi <= 0.0:
            return float(optimize.brentq(_fn, 0.0, hi, xtol=1e-10, maxiter=200))
        hi *= 2.0
        if hi > 1e12:
            break
    # Asymptotic normal-sqrt fallback for extreme chi2 statistics
    z_q = float(stats.norm.ppf(1.0 - target_cdf))
    root = max(0.0, math.sqrt(chi2_stat) + z_q)
    return max(0.0, root * root - df)


def ncx2_bounded_effect_ci_95(
    chi2_stat: float,
    df: int,
    scale_denom: float,
    point_est: float,
    *,
    sqrt_transform: bool,
    add_df_offset_to_upper: bool = False,
) -> ConfidenceInterval95:
    """Closed-form 95% CI for [0, 1]-bounded chi-square effect sizes via non-central chi2.

    Supports:
    - Kruskal-Wallis epsilon^2 = H / (N - 1): sqrt_transform=False, add_df_offset_to_upper=True
    - Cramer's V = sqrt(chi2 / (N * m)): sqrt_transform=True, add_df_offset_to_upper=True
    - Omnibus Log-Rank Cramer's V = sqrt(chi2 / (N * (k - 1))): sqrt_transform=True,
      add_df_offset_to_upper=True

    Guarantees 0.0 <= lower <= point_est <= upper <= 1.0 without silent inversion.
    """
    est = min(1.0, max(0.0, to_finite_float(point_est)))
    if df <= 0 or scale_denom <= 0.0 or chi2_stat < 0.0 or not math.isfinite(chi2_stat):
        return ConfidenceInterval95(lower=0.0, upper=est)

    lam_lo = _solve_ncx2_lambda_bound(float(chi2_stat), float(df), target_cdf=0.975)
    lam_hi = _solve_ncx2_lambda_bound(float(chi2_stat), float(df), target_cdf=0.025)

    def _map(val: float) -> float:
        ratio = max(0.0, val / float(scale_denom))
        return math.sqrt(ratio) if sqrt_transform else ratio

    raw_lo = _map(lam_lo)
    hi_num = (lam_hi + float(df)) if (add_df_offset_to_upper and lam_hi > 0.0) else lam_hi
    raw_hi = _map(hi_num)

    lower = max(0.0, min(est, raw_lo))
    upper = min(1.0, max(est, raw_hi))
    return ConfidenceInterval95(
        lower=to_finite_float(lower),
        upper=to_finite_float(upper),
    )


__all__ = [
    "Z_975",
    "apply_bh_fdr",
    "evaluate_guardrails",
    "extract_row_label",
    "is_reference_arm_label",
    "make_compute_id",
    "ncf_eta_squared_ci_95",
    "ncx2_bounded_effect_ci_95",
    "newcombe_rank_biserial_ci_95",
    "order_group_labels",
    "resolve_column_index",
    "to_finite_float",
    "to_optional_finite_float",
    "wilson_score_ci_95",
]
