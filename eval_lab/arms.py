"""Single-factor 5-Ablation Switchboard (A1 -> A2 -> A3 -> A5 -> A4) and isolated control arms."""

from __future__ import annotations

import ast
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.analytics import AnalyticsFamily, StatisticalComputeRequest, compute_statistical_results
from engine.contracts import (
    AblationId,
    BasePopulationSpec,
    CacheMode,
    ChartSpec,
    ChartType,
    DateWindow,
    DemographicBounds,
    OMOPDomain,
    ResponseStatus,
    SessionCohortState,
    StageTelemetryEntry,
    StatisticalComputeResult,
    TriModalResponseEnvelope,
    VisualBlock,
    VisualRenderMode,
)
from engine.orchestrator import (
    DEFAULT_DQ_AUDIT_PATH,
    DEFAULT_OBSERVATION_PERIOD_RULE,
    AnalyticalQueryPlan,
    AnalyticalTier,
    ClinicalPrismOrchestrator,
    FourLayerSafetyGate,
    IntentTierRouter,
    OrchestratorAblationConfig,
    OrchestratorConfig,
    OrchestratorLLMClient,
    OrchestratorTurnRequest,
    OrchestratorTurnResult,
    PlanMode,
    PostgresExecutionBackend,
    SafetyGateArm,
    SchemaTargetArm,
    SQLGenerationMode,
    StatisticalComputeArm,
    TabularResultSet,
    load_dq_audit_summary,
)
from engine.orchestrator.safety_gate import ExecutionBackend
from engine.presentation import (
    FidelityContext,
    HygieneAuditReport,
    NarrativeSynthesisMode,
    PresentationConfig,
    PresentationLLMClient,
    PresentationRequest,
    ProfileAnalysis,
    assemble_trimodal_response,
    build_plotly_visual,
    profile_tabular_result,
    route_visual,
    validate_plotly_hygiene,
)
from engine.terminology import (
    ConceptResolver,
    ResolutionMode,
    ResolutionResult,
    TerminologyConfig,
    TerminologyLLMClient,
    extract_clinical_entities,
    load_environment_manifest,
)
from eval_lab.llm_adapter import PlotlyCodegenLLMClient
from eval_lab.plotly_shim import materialize_shim_package, validate_plotly_json_shape

_ALLOWED_SANDBOX_IMPORTS: frozenset[str] = frozenset(
    {"plotly", "plotly.graph_objects", "plotly.express", "json", "math"}
)
_FORBIDDEN_SANDBOX_ATTRS: frozenset[str] = frozenset(
    {
        "sys",
        "os",
        "posix",
        "nt",
        "io",
        "builtins",
        "importlib",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "http",
        "ctypes",
        "gc",
        "inspect",
        "types",
        "code",
        "random",
        "frame",
        "f_globals",
        "f_builtins",
        "tb_frame",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "codecs",
        "decoder",
        "encoder",
        "scanner",
        "re",
        "enum",
        "bltns",
        "functools",
        "copyreg",
        "mro",
    }
)
_FORBIDDEN_SANDBOX_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "memoryview",
        "type",
    }
)
_ILIKE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "how",
        "many",
        "patients",
        "patient",
        "people",
        "persons",
        "with",
        "have",
        "had",
        "has",
        "who",
        "are",
        "is",
        "was",
        "were",
        "of",
        "for",
        "in",
        "on",
        "by",
        "and",
        "or",
        "show",
        "me",
        "count",
        "number",
        "what",
        "list",
        "compare",
        "between",
        "among",
        "trend",
        "monthly",
        "over",
        "time",
        "rate",
        "average",
        "mean",
        "median",
        "breakdown",
        "demographics",
        "gender",
        "age",
        "race",
        "diagnosis",
        "diagnosed",
        "taking",
        "prescribed",
        "received",
        "having",
        "without",
        "excluding",
        "vs",
        "versus",
    }
)
_WORD_EXTRACT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]{1,}")

_SANDBOX_META_PREFIX = "__CP_SANDBOX_META__:"

_SANDBOX_BOOTSTRAP_CODE = '''"""Isolated python -I -S bootstrap for A4 Arm A Plotly codegen."""
import json
import math
import resource
import sys
import types

def _apply_limits(shim_dir: str) -> None:
    try:
        _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
        cpu_target = 5 if hard_cpu == resource.RLIM_INFINITY else min(5, hard_cpu)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_target, cpu_target))
    except (ValueError, OSError):
        pass
    mem_enforced = True
    mem_warn = None
    try:
        soft_as, hard_as = resource.getrlimit(resource.RLIMIT_AS)
        as_cap = 1024 * 1024 * 1024
        if hard_as != resource.RLIM_INFINITY:
            as_cap = min(as_cap, hard_as)
        resource.setrlimit(resource.RLIMIT_AS, (as_cap, as_cap))
    except (ValueError, OSError) as exc:
        mem_enforced = False
        mem_warn = f"RLIMIT_AS unsupported on platform: {exc}"
    if not mem_enforced:
        sys.stderr.write(
            "__CP_SANDBOX_META__:"
            + json.dumps({"memory_limit_enforced": False, "warning": mem_warn})
            + "\\n"
        )
        sys.stderr.flush()
    if shim_dir not in sys.path:
        sys.path.insert(0, shim_dir)

def _make_module_proxy(mod_name: str, exports: dict[str, object]) -> object:
    safe_exports = dict(exports)
    export_names = sorted(safe_exports)

    class _SafeModuleProxy:
        __slots__ = ()

        def __getattr__(self, attr: str) -> object:
            if attr.startswith("_") or attr not in safe_exports:
                raise AttributeError(f"Sandbox module {mod_name!r} has no attribute {attr!r}")
            return safe_exports[attr]

        def __setattr__(self, attr: str, value: object) -> None:
            raise AttributeError(f"Sandbox module {mod_name!r} is read-only")

        def __delattr__(self, attr: str) -> None:
            raise AttributeError(f"Sandbox module {mod_name!r} is read-only")

        def __dir__(self) -> list[str]:
            return list(export_names)

        def __repr__(self) -> str:
            return f"<sandbox-module {mod_name!r}>"

    return _SafeModuleProxy()

def _build_safe_import():
    import plotly.express as _px_mod
    import plotly.graph_objects as _go_mod

    json_proxy = _make_module_proxy("json", {"dumps": json.dumps, "loads": json.loads})
    math_proxy = _make_module_proxy(
        "math",
        {
            k: v
            for k, v in vars(math).items()
            if not k.startswith("_") and not isinstance(v, types.ModuleType)
        },
    )
    go_proxy = _make_module_proxy(
        "plotly.graph_objects",
        {
            k: v
            for k, v in vars(_go_mod).items()
            if not k.startswith("_") and not isinstance(v, types.ModuleType)
        },
    )
    px_proxy = _make_module_proxy(
        "plotly.express",
        {
            k: v
            for k, v in vars(_px_mod).items()
            if not k.startswith("_") and not isinstance(v, types.ModuleType)
        },
    )
    plotly_proxy = _make_module_proxy(
        "plotly",
        {"graph_objects": go_proxy, "express": px_proxy},
    )

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError(f"Sandbox blocked relative import: {name!r}")
        if name == "json":
            return json_proxy
        if name == "math":
            return math_proxy
        if name == "plotly":
            return plotly_proxy
        if name == "plotly.graph_objects":
            return go_proxy if fromlist else plotly_proxy
        if name == "plotly.express":
            return px_proxy if fromlist else plotly_proxy
        raise ImportError(f"Sandbox blocked import: {name!r}")

    return _safe_import

def main() -> int:
    shim_dir = sys.argv[1]
    code_path = sys.argv[2]
    _apply_limits(shim_dir)
    raw_in = sys.stdin.read()
    payload = json.loads(raw_in) if raw_in.strip() else {}
    with open(code_path, "r", encoding="utf-8") as handle:
        src = handle.read()
    safe_import = _build_safe_import()
    safe_builtins = {
        "__import__": safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "None": None,
        "True": True,
        "False": False,
    }
    env = {"__builtins__": safe_builtins, "PAYLOAD": payload}
    code_obj = compile(src, "<a4_arm_a_codegen>", "exec")
    # Scrub bootstrap module references before executing untrusted code
    for _mod_key in ("resource", "sys", "json", "math", "types"):
        globals().pop(_mod_key, None)
    exec(code_obj, env, env)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


@dataclass(frozen=True, slots=True)
class ArmSpec:
    """Single-factor ablation arm definition pinned to frozen C10 AblationId."""

    ablation_id: AblationId
    arm_id: str
    is_champion_arm: bool
    description: str
    schema_arm: SchemaTargetArm = SchemaTargetArm.ARM_B_ANALYTICS_MART
    safety_arm: SafetyGateArm = SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE
    statistical_arm: StatisticalComputeArm = StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS
    resolution_mode: ResolutionMode = ResolutionMode.CHAMPION
    use_naive_ilike: bool = False
    use_python_plotly_codegen: bool = False


ABLATION_SWITCHBOARD: dict[AblationId, tuple[ArmSpec, ...]] = {
    AblationId.A1: (
        ArmSpec(
            ablation_id=AblationId.A1,
            arm_id="A1_ARM_A_RAW_OMOP_CDM",
            is_champion_arm=False,
            description="Raw OMOP CDM tables under clinicalprism_ablation1_ro.",
            schema_arm=SchemaTargetArm.ARM_A_RAW_OMOP_CDM,
        ),
        ArmSpec(
            ablation_id=AblationId.A1,
            arm_id="A1_ARM_B_CHAMPION_MART",
            is_champion_arm=True,
            description="Governed dual-key analytics_mart under clinicalprism_ro (Champion).",
            schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
        ),
    ),
    AblationId.A2: (
        ArmSpec(
            ablation_id=AblationId.A2,
            arm_id="A2_ARM_A_NAIVE_ILIKE",
            is_champion_arm=False,
            description="Naive analytics_mart *_name ILIKE SQL baseline (zero ConceptResolver).",
            use_naive_ilike=True,
        ),
        ArmSpec(
            ablation_id=AblationId.A2,
            arm_id="A2_ARM_B_HYBRID_NO_ROLLUP",
            is_champion_arm=False,
            description="Hybrid Top-1 terminology resolution without ancestor rollup.",
            resolution_mode=ResolutionMode.HYBRID_TOP1_NO_ROLLUP,
        ),
        ArmSpec(
            ablation_id=AblationId.A2,
            arm_id="A2_ARM_C_CHAMPION",
            is_champion_arm=True,
            description="Full Hybrid RRF + Disambiguator + Ancestor Rollup (Champion).",
            resolution_mode=ResolutionMode.CHAMPION,
        ),
    ),
    AblationId.A3: (
        ArmSpec(
            ablation_id=AblationId.A3,
            arm_id="A3_ARM_A_SINGLE_SHOT",
            is_champion_arm=False,
            description="Single-shot SQL execution without EXPLAIN/Sanity/clinical AST gate.",
            safety_arm=SafetyGateArm.ARM_A_SINGLE_SHOT,
        ),
        ArmSpec(
            ablation_id=AblationId.A3,
            arm_id="A3_ARM_B_SYNTAX_RETRY",
            is_champion_arm=False,
            description="Syntax/runtime retry only (no EXPLAIN or Layer 4 sanity gate).",
            safety_arm=SafetyGateArm.ARM_B_SYNTAX_RUNTIME_RETRY_ONLY,
        ),
        ArmSpec(
            ablation_id=AblationId.A3,
            arm_id="A3_ARM_C_CHAMPION_4LAYER",
            is_champion_arm=True,
            description="Full 4-layer safety gate with bounded reflective retry (Champion).",
            safety_arm=SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
        ),
    ),
    AblationId.A5: (
        ArmSpec(
            ablation_id=AblationId.A5,
            arm_id="A5_ARM_A_PURE_SQL_ONLY",
            is_champion_arm=False,
            description="Pure SQL aggregation without Stage 5B Python statistical compute.",
            statistical_arm=StatisticalComputeArm.ARM_A_PURE_SQL_ONLY,
        ),
        ArmSpec(
            ablation_id=AblationId.A5,
            arm_id="A5_ARM_B_CHAMPION_PYTHON_STATS",
            is_champion_arm=True,
            description="SQL extract + deterministic Python statistical tier (Champion).",
            statistical_arm=StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS,
        ),
    ),
    AblationId.A4: (
        ArmSpec(
            ablation_id=AblationId.A4,
            arm_id="A4_ARM_A_PYTHON_CODEGEN",
            is_champion_arm=False,
            description="Isolated Python Plotly codegen sandbox replacing Block 3 (no rescue).",
            use_python_plotly_codegen=True,
        ),
        ArmSpec(
            ablation_id=AblationId.A4,
            arm_id="A4_ARM_B_CHAMPION_DECLARATIVE",
            is_champion_arm=True,
            description="Declarative Plotly JSON builder + 9-rule hygiene gate (Champion).",
            use_python_plotly_codegen=False,
        ),
    ),
}


def get_arm_spec(ablation_id: AblationId, arm_id: str | None = None) -> ArmSpec:
    """Resolve an ArmSpec from the switchboard, defaulting to the baseline or Champion."""
    candidates = ABLATION_SWITCHBOARD[ablation_id]
    if arm_id is None:
        return candidates[0]
    for spec in candidates:
        if spec.arm_id == arm_id:
            return spec
    raise ValueError(f"Unknown arm_id '{arm_id}' for ablation '{ablation_id.value}'.")


def get_champion_arm_spec(ablation_id: AblationId = AblationId.A1) -> ArmSpec:
    """Return the Champion ArmSpec tagged with the requested AblationId."""
    for spec in ABLATION_SWITCHBOARD[ablation_id]:
        if spec.is_champion_arm:
            return spec
    raise RuntimeError(f"No Champion ArmSpec configured for {ablation_id.value}.")


class FixedResolutionModeResolverAdapter:
    """Wraps ConceptResolver to pin ResolutionMode and count phrase cache hits/misses."""

    def __init__(
        self,
        resolver: Any,
        *,
        resolution_mode: ResolutionMode | None = None,
    ) -> None:
        self._resolver = resolver
        self._resolution_mode = resolution_mode
        self.hit_count = 0
        self.miss_count = 0

    @property
    def manifest(self):
        return self._resolver.manifest

    @property
    def cache(self):
        return self._resolver.cache

    def _record_result(self, res: Any) -> Any:
        if getattr(res, "cache_hit", False):
            self.hit_count += 1
        else:
            self.miss_count += 1
        return res

    def resolve_phrase(
        self,
        phrase: str,
        *,
        context_text: str | None = None,
        domain_hint: OMOPDomain | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
        resolution_mode: ResolutionMode | None = None,
    ) -> ResolutionResult:
        eff_mode = self._resolution_mode if self._resolution_mode is not None else resolution_mode
        kwargs: dict[str, Any] = {"context_text": context_text, "cache_mode": cache_mode}
        if domain_hint is not None:
            kwargs["domain_hint"] = domain_hint
        if eff_mode is not None:
            kwargs["resolution_mode"] = eff_mode
        return self._record_result(self._resolver.resolve_phrase(phrase, **kwargs))

    def resolve_query(
        self,
        query_text: str,
        *,
        domain_hint: OMOPDomain | None = None,
        cache_mode: CacheMode = CacheMode.WARM,
        resolution_mode: ResolutionMode | None = None,
    ) -> tuple[ResolutionResult, ...]:
        eff_mode = self._resolution_mode if self._resolution_mode is not None else resolution_mode
        kwargs: dict[str, Any] = {"cache_mode": cache_mode}
        if domain_hint is not None:
            kwargs["domain_hint"] = domain_hint
        if eff_mode is not None:
            kwargs["resolution_mode"] = eff_mode
        results = self._resolver.resolve_query(query_text, **kwargs)
        for res in results:
            self._record_result(res)
        return results

    def close(self) -> None:
        if hasattr(self._resolver, "close"):
            self._resolver.close()


@dataclass(frozen=True, slots=True)
class ArmExecutionOutput:
    """Unified output emitted by any ablation arm runner for downstream C10 grading."""

    arm_spec: ArmSpec
    turn_result: OrchestratorTurnResult
    hygiene_report: HygieneAuditReport | None = None
    sandbox_error: str | None = None
    cache_hit_count: int = 0
    cache_miss_count: int = 0


def _escape_sql_like(term: str) -> str:
    return term.replace("'", "''").replace("%", "\\%").replace("_", "\\_")


def _extract_naive_entities(user_query: str) -> list[tuple[str, OMOPDomain]]:
    extracted = extract_clinical_entities(user_query)
    if extracted:
        pairs = [
            (e.raw_span.strip(), e.inferred_domain or OMOPDomain.CONDITION)
            for e in extracted
            if e.raw_span.strip() and not e.is_out_of_scope
        ]
        if pairs:
            return pairs

    tokens = [
        tok
        for tok in _WORD_EXTRACT_RE.findall(user_query)
        if tok.casefold() not in _ILIKE_STOPWORDS
    ]
    q_low = user_query.casefold()
    if any(w in q_low for w in ("drug", "medication", "prescri", "statin", "metformin", "opioid")):
        domain = OMOPDomain.DRUG
    elif any(
        w in q_low
        for w in ("hba1c", "ldl", "hdl", "cholesterol", "bmi", "egfr", "blood pressure", "lab")
    ):
        domain = OMOPDomain.MEASUREMENT
    elif any(w in q_low for w in ("procedure", "surgery", "colonoscopy", "biopsy")):
        domain = OMOPDomain.PROCEDURE
    else:
        domain = OMOPDomain.CONDITION
    phrase = " ".join(tokens[:4]) if tokens else user_query.strip()[:40]
    return [(phrase, domain)]


def _compile_naive_ilike_sql(user_query: str, *, row_limit: int) -> tuple[str, tuple[str, ...]]:
    """Build genuine syntactically valid analytics_mart *_name ILIKE SQL (A2 Arm A)."""
    entities = _extract_naive_entities(user_query)
    term_escaped = _escape_sql_like(entities[0][0])
    domain = entities[0][1]
    q_low = user_query.casefold()

    table_map: dict[OMOPDomain, tuple[str, str]] = {
        OMOPDomain.CONDITION: ("analytics_mart.mart_conditions", "condition_name"),
        OMOPDomain.DRUG: ("analytics_mart.mart_drug_exposures", "drug_name"),
        OMOPDomain.MEASUREMENT: ("analytics_mart.mart_measurements", "measurement_name"),
        OMOPDomain.PROCEDURE: ("analytics_mart.mart_procedures", "procedure_name"),
        OMOPDomain.OBSERVATION: ("analytics_mart.mart_observations", "observation_name"),
        OMOPDomain.VISIT: ("analytics_mart.mart_encounters", "visit_type_name"),
    }
    table_name, name_col = table_map.get(
        domain, ("analytics_mart.mart_conditions", "condition_name")
    )
    used_tables: list[str] = [table_name]

    def _second_entity_exists(alias: str) -> str:
        if len(entities) < 2:
            return ""
        term2_esc = _escape_sql_like(entities[1][0])
        dom2 = entities[1][1]
        tbl2, col2 = table_map.get(dom2, ("analytics_mart.mart_conditions", "condition_name"))
        if tbl2 not in used_tables:
            used_tables.append(tbl2)
        return (
            f" AND EXISTS (SELECT 1 FROM {tbl2} AS t2 "
            f"WHERE t2.person_id = {alias}.person_id "
            f"AND t2.{col2} ILIKE '%{term2_esc}%' ESCAPE '\\')"
        )

    if domain == OMOPDomain.MEASUREMENT and not any(
        w in q_low for w in ("count", "how many", "patients", "persons")
    ):
        extra = _second_entity_exists("m")
        sql = (
            f"SELECT m.measurement_name AS category_label, "
            f"COUNT(DISTINCT m.person_id) AS patient_count, "
            f"ROUND(AVG(m.value_as_number)::numeric, 2) AS mean_value "
            f"FROM {table_name} AS m "
            f"WHERE m.{name_col} ILIKE '%{term_escaped}%' ESCAPE '\\' "
            f"AND m.value_as_number IS NOT NULL{extra} "
            f"GROUP BY m.measurement_name "
            f"ORDER BY patient_count DESC "
            f"LIMIT {min(row_limit, 100)}"
        )
        return sql, tuple(used_tables)

    if any(w in q_low for w in ("gender", "sex", "male", "female")):
        extra = _second_entity_exists("t")
        if "analytics_mart.mart_patient_summary" not in used_tables:
            used_tables.append("analytics_mart.mart_patient_summary")
        sql = (
            f"SELECT p.gender_concept_id, p.gender_name, "
            f"COUNT(DISTINCT t.person_id) AS patient_count "
            f"FROM {table_name} AS t "
            f"JOIN analytics_mart.mart_patient_summary AS p ON p.person_id = t.person_id "
            f"WHERE t.{name_col} ILIKE '%{term_escaped}%' ESCAPE '\\'{extra} "
            f"GROUP BY p.gender_concept_id, p.gender_name "
            f"ORDER BY patient_count DESC "
            f"LIMIT {min(row_limit, 100)}"
        )
        return sql, tuple(used_tables)

    if any(w in q_low for w in ("month", "monthly", "trend", "over time")):
        date_col = {
            OMOPDomain.CONDITION: "condition_start_date",
            OMOPDomain.DRUG: "drug_exposure_start_date",
            OMOPDomain.MEASUREMENT: "measurement_date",
            OMOPDomain.PROCEDURE: "procedure_date",
            OMOPDomain.OBSERVATION: "observation_date",
            OMOPDomain.VISIT: "visit_start_date",
        }.get(domain, "condition_start_date")
        extra = _second_entity_exists("t")
        sql = (
            f"SELECT TO_CHAR(DATE_TRUNC('month', t.{date_col}), 'YYYY-MM') AS year_month, "
            f"COUNT(DISTINCT t.person_id) AS patient_count "
            f"FROM {table_name} AS t "
            f"WHERE t.{name_col} ILIKE '%{term_escaped}%' ESCAPE '\\'{extra} "
            f"GROUP BY TO_CHAR(DATE_TRUNC('month', t.{date_col}), 'YYYY-MM') "
            f"ORDER BY year_month ASC "
            f"LIMIT {min(row_limit, 240)}"
        )
        return sql, tuple(used_tables)

    extra = _second_entity_exists("t")
    if "analytics_mart.mart_patient_summary" not in used_tables:
        used_tables.append("analytics_mart.mart_patient_summary")
    sql = (
        f"SELECT COUNT(DISTINCT t.person_id) AS patient_count, "
        f"ROUND((COUNT(DISTINCT t.person_id)::numeric * 100.0) / "
        f"NULLIF((SELECT COUNT(*) FROM analytics_mart.mart_patient_summary), 0), 2) "
        f"AS cohort_pct "
        f"FROM {table_name} AS t "
        f"WHERE t.{name_col} ILIKE '%{term_escaped}%' ESCAPE '\\'{extra}"
    )
    return sql, tuple(used_tables)


class NaiveILIKEArmRunner:
    """Ablation #2 Arm A: naive analytics_mart *_name ILIKE SQL routed via Champion Stage 5/5B/6."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig | None = None,
        backend: ExecutionBackend | None = None,
        llm_client: OrchestratorLLMClient | None = None,
        presentation_llm_client: PresentationLLMClient | None = None,
        presentation_config: PresentationConfig | None = None,
        dq_audit_path: Path | None = None,
    ) -> None:
        base_cfg = config or OrchestratorConfig()
        self._config = OrchestratorConfig(
            db=base_cfg.db,
            explain=base_cfg.explain,
            ablation=OrchestratorAblationConfig(
                schema_arm=SchemaTargetArm.ARM_B_ANALYTICS_MART,
                safety_arm=SafetyGateArm.ARM_C_FULL_4_LAYER_REFLECTIVE,
                statistical_arm=StatisticalComputeArm.ARM_B_SQL_PLUS_PYTHON_STATS,
                sql_generation_mode=SQLGenerationMode.DETERMINISTIC_FIRST,
            ),
            tier1_row_limit=base_cfg.tier1_row_limit,
            tier2_row_limit=base_cfg.tier2_row_limit,
            tier2_max_row_limit=base_cfg.tier2_max_row_limit,
            procedure_min_levels_limit=base_cfg.procedure_min_levels_limit,
            synthea_max_observation_date=base_cfg.synthea_max_observation_date,
        )
        self._owns_backend = backend is None
        self._backend: ExecutionBackend = backend or PostgresExecutionBackend(self._config)
        self._safety_gate = FourLayerSafetyGate(self._config, self._backend)
        self._router = IntentTierRouter(llm_client=llm_client)
        self._dq_summary = load_dq_audit_summary(dq_audit_path or DEFAULT_DQ_AUDIT_PATH)
        self._pres_llm = presentation_llm_client
        self._pres_cfg = presentation_config or (
            PresentationConfig(narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK)
            if presentation_llm_client is not None
            else PresentationConfig()
        )

    def close(self) -> None:
        if self._owns_backend and hasattr(self._backend, "close"):
            self._backend.close()

    def run_turn(self, request: OrchestratorTurnRequest) -> ArmExecutionOutput:
        start_ts = time.perf_counter()
        trace_id = f"trace-a2a-{uuid.uuid4().hex[:10]}"
        directive = self._router.route(request.user_query)
        tier = directive.routing.analytical_tier
        row_limit = (
            self._config.tier2_row_limit
            if tier == AnalyticalTier.TIER_2_INFERENTIAL
            else self._config.tier1_row_limit
        )
        sql_text, target_tables = _compile_naive_ilike_sql(request.user_query, row_limit=row_limit)

        cohort_state = SessionCohortState(
            session_id=request.session_id,
            state_version=max(1, request.turn_index + 1),
            parent_version=request.turn_index if request.turn_index > 0 else None,
            base_population=BasePopulationSpec(
                observation_period_rule=DEFAULT_OBSERVATION_PERIOD_RULE,
                date_bounds=DateWindow(),
                demographics=DemographicBounds(),
            ),
            turn_diff_summary="A2 Arm A naive ILIKE SQL without ConceptResolver grounding.",
        )
        query_plan = AnalyticalQueryPlan(
            plan_mode=PlanMode.COHORT_PREVALENCE,
            analytical_tier=tier,
            target_tables=target_tables,
            enforced_row_limit=row_limit,
        )

        gate_outcome = self._safety_gate.execute_with_retries(
            sql_text,
            enforced_row_limit=row_limit,
            concept_sets=(),
            query_plan=query_plan,
        )

        stat_results: tuple[StatisticalComputeResult, ...] = ()
        if (
            gate_outcome.succeeded
            and gate_outcome.tabular_result is not None
            and tier == AnalyticalTier.TIER_2_INFERENTIAL
        ):
            tab = gate_outcome.tabular_result
            if len(tab.column_names) >= 2 and tab.row_count >= 2:
                cols_low = [c.casefold() for c in tab.column_names]
                if "year_month" in cols_low:
                    stat_results = compute_statistical_results(
                        StatisticalComputeRequest(
                            family=AnalyticsFamily.TIME_SERIES_TREND_ANOMALY,
                            query_hash=gate_outcome.receipts[-1].query_hash,
                            column_names=tab.column_names,
                            rows=tab.rows,
                        )
                    )

        tab_res = gate_outcome.tabular_result
        base_status = (
            ResponseStatus.SUCCESS if gate_outcome.succeeded else ResponseStatus.EXECUTION_FAILED
        )
        total_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
        pres_res = assemble_trimodal_response(
            PresentationRequest(
                response_id=f"resp-{trace_id}",
                trace_id=trace_id,
                session_id=request.session_id,
                turn_index=request.turn_index,
                user_query=request.user_query,
                status=base_status,
                column_names=tab_res.column_names if tab_res is not None else (),
                rows=tab_res.rows if tab_res is not None else (),
                truncated=tab_res.truncated if tab_res is not None else False,
                enforced_row_limit=row_limit,
                concept_sets=(),
                cohort_state=cohort_state,
                sql_receipts=gate_outcome.receipts,
                statistical_results=stat_results,
                total_latency_ms=total_ms,
                prompt_tokens=directive.prompt_tokens,
                completion_tokens=directive.completion_tokens,
                short_circuit_reason=(
                    None if gate_outcome.succeeded else "A2 Arm A ILIKE SQL execution failed."
                ),
                config=self._pres_cfg,
            ),
            llm_client=self._pres_llm,
        )

        turn_res = OrchestratorTurnResult(
            trace_id=trace_id,
            session_id=request.session_id,
            turn_index=request.turn_index,
            status=pres_res.envelope.status,
            routing=directive.routing,
            query_plan=query_plan,
            cohort_state=cohort_state,
            concept_sets=(),
            sql_receipts=gate_outcome.receipts,
            tabular_result=tab_res,
            statistical_results=stat_results,
            stage_waterfall=(
                StageTelemetryEntry(
                    stage_name="a2_arm_a_naive_ilike",
                    latency_ms=total_ms,
                    prompt_tokens=directive.prompt_tokens + pres_res.llm_prompt_tokens,
                    completion_tokens=directive.completion_tokens + pres_res.llm_completion_tokens,
                ),
            ),
            dq_caveat_refs=pres_res.envelope.telemetry.dq_caveat_refs,
            total_latency_ms=total_ms,
            prompt_tokens=directive.prompt_tokens + pres_res.llm_prompt_tokens,
            completion_tokens=directive.completion_tokens + pres_res.llm_completion_tokens,
            terminal_root_cause_bucket=gate_outcome.terminal_root_cause_bucket,
            response_envelope=pres_res.envelope,
        )
        return ArmExecutionOutput(
            arm_spec=get_arm_spec(AblationId.A2, "A2_ARM_A_NAIVE_ILIKE"),
            turn_result=turn_res,
            hygiene_report=pres_res.hygiene_report,
        )


def screen_plotly_python_ast(source_code: str) -> tuple[str, ...]:
    """Static AST security check blocking unsafe imports, builtins, and underscore/module attrs."""
    violations: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return (f"syntax_error: {exc.msg} (line {exc.lineno})",)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_SANDBOX_IMPORTS:
                    violations.append(f"blocked_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            full_candidates = {f"{mod}.{alias.name}" if mod else alias.name for alias in node.names}
            if mod not in _ALLOWED_SANDBOX_IMPORTS and not full_candidates.issubset(
                _ALLOWED_SANDBOX_IMPORTS
            ):
                violations.append(f"blocked_from_import: {mod}")
            for alias in node.names:
                name = alias.name
                if (
                    name == "*"
                    or name.startswith("_")
                    or name in _FORBIDDEN_SANDBOX_ATTRS
                    or name in _FORBIDDEN_SANDBOX_CALLS
                ):
                    violations.append(f"blocked_from_import_name: {mod}.{name}")
                elif mod == "json" and name not in {"dumps", "loads"}:
                    violations.append(f"blocked_from_import_name: json.{name}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_SANDBOX_CALLS:
                violations.append(f"blocked_builtin_call: {node.func.id}")
            elif (
                isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_SANDBOX_CALLS
            ):
                violations.append(f"blocked_builtin_call: {node.func.attr}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_SANDBOX_CALLS:
            violations.append(f"blocked_builtin_ref: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                violations.append(f"blocked_private_attr: {node.attr}")
            elif node.attr in _FORBIDDEN_SANDBOX_ATTRS:
                violations.append(f"blocked_dangerous_attr: {node.attr}")
            elif node.attr in _FORBIDDEN_SANDBOX_CALLS:
                violations.append(f"blocked_dangerous_attr_call: {node.attr}")
    return tuple(dict.fromkeys(violations))


@dataclass(frozen=True, slots=True)
class SandboxExecutionResult:
    """Result from executing A4 Arm A generated Python Plotly code in python -I -S."""

    succeeded: bool
    rendered_spec: dict[str, Any] | None = None
    ast_violations: tuple[str, ...] = ()
    error_message: str | None = None
    timed_out: bool = False
    latency_ms: float = 0.0
    memory_limit_enforced: bool = True
    memory_limit_warning: str | None = None


def _parse_sandbox_stderr(raw_stderr: str) -> tuple[str, bool, str | None]:
    mem_enforced = True
    mem_warn: str | None = None
    clean_lines: list[str] = []
    for line in raw_stderr.splitlines():
        if line.startswith(_SANDBOX_META_PREFIX):
            meta_raw = line[len(_SANDBOX_META_PREFIX) :].strip()
            try:
                meta = json.loads(meta_raw)
                mem_enforced = bool(meta.get("memory_limit_enforced", True))
                warn_val = meta.get("warning")
                mem_warn = str(warn_val) if warn_val else None
            except Exception:
                clean_lines.append(line)
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines).strip(), mem_enforced, mem_warn


def execute_plotly_code_in_sandbox(
    source_code: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 5.0,
    max_stdout_bytes: int = 2 * 1024 * 1024,
) -> SandboxExecutionResult:
    """Execute AST-screened Plotly Python code inside an isolated python -I -S subprocess."""
    start_ts = time.perf_counter()
    ast_violations = screen_plotly_python_ast(source_code)
    if ast_violations:
        return SandboxExecutionResult(
            succeeded=False,
            ast_violations=ast_violations,
            error_message="; ".join(ast_violations),
            latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 3),
        )

    payload_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    stderr_cap = 65_536
    with tempfile.TemporaryDirectory(prefix="cp_a4_sandbox_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        shim_dir = tmp_dir / "shim"
        materialize_shim_package(shim_dir)
        bootstrap_path = tmp_dir / "bootstrap.py"
        chart_path = tmp_dir / "chart_code.py"
        bootstrap_path.write_text(_SANDBOX_BOOTSTRAP_CODE, encoding="utf-8")
        chart_path.write_text(source_code, encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", str(bootstrap_path), str(shim_dir), str(chart_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(tmp_dir),
            env={"LANG": "C.UTF-8"},
        )

        def _feed_stdin() -> None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(payload_bytes)
                    proc.stdin.close()
            except OSError:
                pass

        writer = threading.Thread(target=_feed_stdin, daemon=True)
        writer.start()

        sel = selectors.DefaultSelector()
        if proc.stdout is not None:
            sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        if proc.stderr is not None:
            sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        deadline = time.monotonic() + timeout_s

        try:
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    proc.kill()
                    proc.wait(timeout=2.0)
                    _, mem_ok, mem_warn = _parse_sandbox_stderr(
                        stderr_buf.decode("utf-8", errors="replace")
                    )
                    return SandboxExecutionResult(
                        succeeded=False,
                        timed_out=True,
                        error_message=f"sandbox_timeout: execution exceeded {timeout_s:.1f}s.",
                        latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 3),
                        memory_limit_enforced=mem_ok,
                        memory_limit_warning=mem_warn,
                    )
                for key, _ in sel.select(timeout=min(remaining, 0.25)):
                    chunk = os.read(key.fileobj.fileno(), 8192)
                    if not chunk:
                        sel.unregister(key.fileobj)
                        continue
                    if key.data == "stdout":
                        if len(stdout_buf) + len(chunk) > max_stdout_bytes:
                            proc.kill()
                            proc.wait(timeout=2.0)
                            _, mem_ok, mem_warn = _parse_sandbox_stderr(
                                stderr_buf.decode("utf-8", errors="replace")
                            )
                            return SandboxExecutionResult(
                                succeeded=False,
                                error_message=(
                                    f"sandbox_stdout_limit_exceeded: "
                                    f"{len(stdout_buf) + len(chunk)} > {max_stdout_bytes}"
                                ),
                                latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 3),
                                memory_limit_enforced=mem_ok,
                                memory_limit_warning=mem_warn,
                            )
                        stdout_buf.extend(chunk)
                    else:
                        room = stderr_cap - len(stderr_buf)
                        if room > 0:
                            stderr_buf.extend(chunk[:room])

            rem_wait = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem_wait)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
                _, mem_ok, mem_warn = _parse_sandbox_stderr(
                    stderr_buf.decode("utf-8", errors="replace")
                )
                return SandboxExecutionResult(
                    succeeded=False,
                    timed_out=True,
                    error_message=f"sandbox_timeout: execution exceeded {timeout_s:.1f}s.",
                    latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 3),
                    memory_limit_enforced=mem_ok,
                    memory_limit_warning=mem_warn,
                )
        finally:
            sel.close()
            writer.join(timeout=0.5)

    elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
    stdout_text = stdout_buf.decode("utf-8", errors="replace")
    stderr_text, mem_ok, mem_warn = _parse_sandbox_stderr(
        stderr_buf.decode("utf-8", errors="replace")
    )

    if proc.returncode != 0:
        err = (stderr_text or stdout_text or f"exit_code={proc.returncode}").strip()
        return SandboxExecutionResult(
            succeeded=False,
            error_message=f"sandbox_runtime_error: {err[:300]}",
            latency_ms=elapsed_ms,
            memory_limit_enforced=mem_ok,
            memory_limit_warning=mem_warn,
        )

    try:
        spec = validate_plotly_json_shape(stdout_text)
    except Exception as exc:
        return SandboxExecutionResult(
            succeeded=False,
            error_message=f"invalid_plotly_json: {exc}",
            latency_ms=elapsed_ms,
            memory_limit_enforced=mem_ok,
            memory_limit_warning=mem_warn,
        )

    return SandboxExecutionResult(
        succeeded=True,
        rendered_spec=spec,
        latency_ms=elapsed_ms,
        memory_limit_enforced=mem_ok,
        memory_limit_warning=mem_warn,
    )


_NUMERIC_COL_PRIORITY: tuple[str, ...] = (
    "mean_value",
    "median_value",
    "readmission_rate_pct",
    "rate_per_1000",
    "prevalence_per_1000",
    "patient_count",
    "person_count",
    "affected_persons",
    "procedure_count",
    "encounter_count",
    "total_count",
    "count",
    "value_as_number",
    "duration_days",
)
_EXCLUDED_DIM_COLS: frozenset[str] = frozenset(
    {"person_id", "unit_concept_id", "unit_name", "group_id"}
)


def _select_baseline_xy_columns(
    cols: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> tuple[str, str]:
    temporal = next(
        (
            c
            for c in cols
            if any(tok in c.casefold() for tok in ("year_month", "month", "date", "year"))
        ),
        None,
    )
    is_num_col: dict[str, bool] = {}
    for c in cols:
        low = c.casefold()
        if low.endswith("_concept_id") or low in {"person_id", "unit_concept_id"}:
            is_num_col[c] = False
            continue
        vals = [r.get(c) for r in rows if r.get(c) is not None]
        is_num_col[c] = bool(vals) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals
        )

    y_col: str | None = None
    cols_lower_map = {c.casefold(): c for c in cols}
    for pref in _NUMERIC_COL_PRIORITY:
        if pref in cols_lower_map and is_num_col.get(cols_lower_map[pref], False):
            y_col = cols_lower_map[pref]
            break
    if y_col is None:
        y_col = next((c for c in cols if is_num_col.get(c, False)), None)

    if temporal is not None:
        x_col = temporal
    else:
        x_col = next(
            (
                c
                for c in cols
                if c != y_col
                and not c.casefold().endswith("_concept_id")
                and c.casefold() not in _EXCLUDED_DIM_COLS
                and not is_num_col.get(c, False)
            ),
            cols[0] if cols else "label",
        )
    if y_col is None:
        y_col = next((c for c in cols if c != x_col), x_col)
    return x_col, y_col


def generate_baseline_plotly_code(
    *,
    tabular_result: TabularResultSet | None,
    statistical_results: Sequence[StatisticalComputeResult],
    user_query: str,
    llm_client: PlotlyCodegenLLMClient | None = None,
    chart_type: ChartType | None = None,
) -> tuple[str, int, int]:
    """Generate straightforward, non-sabotaged Python Plotly code (A4 Arm A)."""
    cols = tabular_result.column_names if tabular_result is not None else ()
    rows = tabular_result.to_records(limit=25) if tabular_result is not None else ()
    if llm_client is not None:
        resp = llm_client.generate_plotly_python(
            user_query=user_query,
            columns=cols,
            row_count=tabular_result.row_count if tabular_result is not None else 0,
            sample_rows=rows,
            stat_summary=json.dumps(
                [s.model_dump(mode="json") for s in statistical_results], ensure_ascii=True
            ),
        )
        return resp.python_code, resp.prompt_tokens, resp.completion_tokens

    # Deterministic honest codegen baseline using standard plotly.express defaults
    safe_title = json.dumps(user_query[:80] or "Clinical Query Result")
    if statistical_results and statistical_results[0].plotting_arrays:
        if chart_type == ChartType.FOREST:
            code = (
                "import plotly.graph_objects as go\n"
                "series = PAYLOAD['stats'][0]['plotting_arrays'][0]\n"
                "fig = go.Figure(data=[go.Scatter(\n"
                "    x=series['y_values'], y=series['x_values'], mode='markers'\n"
                ")])\n"
                f"fig.update_layout(title={safe_title})\n"
                "print(fig.to_json())\n"
            )
            return code, 0, 0
        if chart_type in (ChartType.KAPLAN_MEIER, ChartType.LINE):
            code = (
                "import plotly.graph_objects as go\n"
                "series = PAYLOAD['stats'][0]['plotting_arrays'][0]\n"
                "fig = go.Figure(data=[go.Scatter(\n"
                "    x=series['x_values'], y=series['y_values'], mode='lines'\n"
                ")])\n"
                f"fig.update_layout(title={safe_title})\n"
                "print(fig.to_json())\n"
            )
            return code, 0, 0
        code = (
            "import plotly.graph_objects as go\n"
            "series = PAYLOAD['stats'][0]['plotting_arrays'][0]\n"
            "fig = go.Figure(data=[go.Bar(x=series['x_values'], y=series['y_values'])])\n"
            f"fig.update_layout(title={safe_title})\n"
            "print(fig.to_json())\n"
        )
        return code, 0, 0

    x_col, y_col = _select_baseline_xy_columns(cols, rows)
    if any(tok in x_col.casefold() for tok in ("year_month", "month", "date", "year")):
        code = (
            "import plotly.express as px\n"
            f"fig = px.line(PAYLOAD['rows'], x={x_col!r}, y={y_col!r}, title={safe_title})\n"
            "print(fig.to_json())\n"
        )
        return code, 0, 0

    code = (
        "import plotly.express as px\n"
        f"fig = px.bar(PAYLOAD['rows'], x={x_col!r}, y={y_col!r}, title={safe_title})\n"
        "print(fig.to_json())\n"
    )
    return code, 0, 0


def run_a4_arm_a_on_champion_result(
    champion_result: OrchestratorTurnResult,
    *,
    user_query: str,
    llm_client: PlotlyCodegenLLMClient | None = None,
    presentation_config: PresentationConfig | None = None,
) -> ArmExecutionOutput:
    """Swap Block 3 only on a frozen Champion TurnResult using A4 Arm A sandbox (zero rescue)."""
    arm_spec = get_arm_spec(AblationId.A4, "A4_ARM_A_PYTHON_CODEGEN")
    env = champion_result.response_envelope
    if env is None or champion_result.status in (
        ResponseStatus.ABSTAIN_OUT_OF_SCOPE,
        ResponseStatus.AMBIGUOUS_CLARIFICATION,
        ResponseStatus.ZERO_COHORT,
        ResponseStatus.EXECUTION_FAILED,
    ):
        return ArmExecutionOutput(arm_spec=arm_spec, turn_result=champion_result)

    cfg = presentation_config or PresentationConfig()
    tab_res = champion_result.tabular_result
    q_hash = (
        champion_result.sql_receipts[-1].query_hash if champion_result.sql_receipts else ("0" * 64)
    )
    analysis: ProfileAnalysis | None = None
    if tab_res is not None and tab_res.column_names:
        analysis = profile_tabular_result(
            query_hash=q_hash,
            column_names=tab_res.column_names,
            rows=tab_res.rows,
            truncated=tab_res.truncated,
            concept_sets=champion_result.concept_sets,
            cohort_state=champion_result.cohort_state,
            config=cfg,
        )

    pres_req = PresentationRequest(
        response_id=env.response_id,
        trace_id=champion_result.trace_id,
        session_id=champion_result.session_id,
        turn_index=champion_result.turn_index,
        user_query=user_query,
        status=env.status,
        column_names=tab_res.column_names if tab_res is not None else (),
        rows=tab_res.rows if tab_res is not None else (),
        truncated=tab_res.truncated if tab_res is not None else False,
        enforced_row_limit=1000,
        concept_sets=champion_result.concept_sets,
        cohort_state=champion_result.cohort_state,
        sql_receipts=champion_result.sql_receipts,
        statistical_results=champion_result.statistical_results,
        config=cfg,
    )
    decision = route_visual(analysis, pres_req)
    _, fidelity_ctx = build_plotly_visual(analysis, decision, pres_req)

    # Only replace Block 3 when the query calls for a visual or has tabular data
    if decision.render_mode in (VisualRenderMode.EMPTY_STATE, VisualRenderMode.KPI_CARD) and (
        llm_client is None
    ):
        return ArmExecutionOutput(arm_spec=arm_spec, turn_result=champion_result)

    code, pt, ct = generate_baseline_plotly_code(
        tabular_result=tab_res,
        statistical_results=champion_result.statistical_results,
        user_query=user_query,
        llm_client=llm_client,
        chart_type=decision.chart_type,
    )
    records = [dict(r) for r in tab_res.to_records(limit=200)] if tab_res is not None else []
    payload = {
        "columns": list(tab_res.column_names) if tab_res is not None else [],
        "rows": records,
        "records": records,
        "stats": [s.model_dump(mode="json") for s in champion_result.statistical_results],
    }
    sbx = execute_plotly_code_in_sandbox(code, payload)
    new_total_ms = round(float(env.telemetry.total_latency_ms) + sbx.latency_ms, 3)
    new_turn_ms = round(float(champion_result.total_latency_ms) + sbx.latency_ms, 3)
    new_waterfall = (
        *champion_result.stage_waterfall,
        StageTelemetryEntry(
            stage_name="a4_sandbox_codegen",
            latency_ms=sbx.latency_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
        ),
    )

    if not sbx.succeeded or sbx.rendered_spec is None:
        # Honest failure: do NOT auto-rescue to TABLE_ONLY
        bad_visual = VisualBlock(
            render_mode=VisualRenderMode.EMPTY_STATE,
            alt_text=f"A4 Arm A sandbox failure: {sbx.error_message}",
            chart_spec=None,
            rendered_spec=None,
        )
        new_env: TriModalResponseEnvelope = env.model_copy(
            update={
                "visual": bad_visual,
                "telemetry": env.telemetry.model_copy(
                    update={
                        "total_latency_ms": new_total_ms,
                        "prompt_tokens": env.telemetry.prompt_tokens + pt,
                        "completion_tokens": env.telemetry.completion_tokens + ct,
                    }
                ),
            }
        )
        updated_turn = champion_result.model_copy(
            update={
                "total_latency_ms": new_turn_ms,
                "stage_waterfall": new_waterfall,
                "prompt_tokens": champion_result.prompt_tokens + pt,
                "completion_tokens": champion_result.completion_tokens + ct,
                "response_envelope": new_env,
            }
        )
        return ArmExecutionOutput(
            arm_spec=arm_spec,
            turn_result=updated_turn,
            hygiene_report=HygieneAuditReport(
                passed=False,
                violations=(sbx.error_message or "sandbox_execution_failed",),
                checked_rules=("sandbox_execution",),
            ),
            sandbox_error=sbx.error_message,
        )

    chart_type = decision.chart_type or ChartType.BAR
    x_field = decision.x_field or (
        tab_res.column_names[0] if tab_res and tab_res.column_names else "x"
    )
    y_field = decision.y_field or (
        tab_res.column_names[1] if tab_res and len(tab_res.column_names) > 1 else x_field
    )
    chart_spec = ChartSpec(
        chart_type=chart_type,
        title=str(
            ((sbx.rendered_spec.get("layout") or {}).get("title") or {}).get("text")
            or user_query[:60]
        ),
        x_field=x_field,
        y_field=y_field,
        x_label=x_field,
        y_label=y_field,
        source_query_hash=q_hash,
    )
    visual = VisualBlock(
        render_mode=VisualRenderMode.PLOTLY_CHART,
        alt_text=f"A4 Arm A Python codegen chart for: {user_query[:80]}",
        chart_spec=chart_spec,
        rendered_spec=sbx.rendered_spec,
    )
    if isinstance(fidelity_ctx, FidelityContext):
        hygiene = validate_plotly_hygiene(
            visual,
            authorized_values=fidelity_ctx.authorized_values,
            expected_unit=fidelity_ctx.expected_unit,
            has_small_cells=fidelity_ctx.has_small_cells,
            has_long_labels=fidelity_ctx.has_long_labels,
            time_series_gap_flag=fidelity_ctx.time_series_gap_flag,
            small_cell_blocked=fidelity_ctx.small_cell_blocked,
            max_label_len=fidelity_ctx.max_label_len,
        )
    else:
        auth_vals = tuple(
            float(v)
            for row in (tab_res.rows if tab_res is not None else ())
            for v in row
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        hygiene = validate_plotly_hygiene(visual, authorized_values=auth_vals)

    new_env = env.model_copy(
        update={
            "visual": visual,
            "telemetry": env.telemetry.model_copy(
                update={
                    "total_latency_ms": new_total_ms,
                    "prompt_tokens": env.telemetry.prompt_tokens + pt,
                    "completion_tokens": env.telemetry.completion_tokens + ct,
                }
            ),
        }
    )
    updated_turn = champion_result.model_copy(
        update={
            "total_latency_ms": new_turn_ms,
            "stage_waterfall": new_waterfall,
            "prompt_tokens": champion_result.prompt_tokens + pt,
            "completion_tokens": champion_result.completion_tokens + ct,
            "response_envelope": new_env,
        }
    )
    return ArmExecutionOutput(
        arm_spec=arm_spec,
        turn_result=updated_turn,
        hygiene_report=hygiene,
    )


def build_orchestrator_for_arm(
    arm_spec: ArmSpec,
    *,
    phrase_cache_path: Path | None = None,
    backend: ExecutionBackend | None = None,
    session_store: Any | None = None,
    concept_resolver: Any | None = None,
    llm_client: OrchestratorLLMClient | None = None,
    presentation_llm_client: PresentationLLMClient | None = None,
    terminology_llm_client: TerminologyLLMClient | None = None,
    presentation_config: PresentationConfig | None = None,
    fallback_on_llm_error: bool | None = None,
    sql_generation_mode: SQLGenerationMode = SQLGenerationMode.DETERMINISTIC_FIRST,
    local_files_only: bool = True,
) -> ClinicalPrismOrchestrator:
    """Instantiate a ClinicalPrismOrchestrator configured strictly for one single-factor arm."""
    cfg = OrchestratorConfig(
        ablation=OrchestratorAblationConfig(
            schema_arm=arm_spec.schema_arm,
            safety_arm=arm_spec.safety_arm,
            statistical_arm=arm_spec.statistical_arm,
            sql_generation_mode=sql_generation_mode,
        )
    )
    if concept_resolver is not None:
        raw_resolver = concept_resolver
    else:
        manifest = load_environment_manifest()
        term_cfg = TerminologyConfig(cache_path=phrase_cache_path)
        eff_fallback = (
            fallback_on_llm_error
            if fallback_on_llm_error is not None
            else (terminology_llm_client is not None)
        )
        raw_resolver = ConceptResolver(
            manifest=manifest,
            config=term_cfg,
            llm_client=terminology_llm_client,
            local_files_only=local_files_only,
            fallback_on_llm_error=eff_fallback,
        )
    pin_mode = (
        arm_spec.resolution_mode if arm_spec.resolution_mode != ResolutionMode.CHAMPION else None
    )
    resolver = FixedResolutionModeResolverAdapter(
        raw_resolver,
        resolution_mode=pin_mode,
    )
    eff_pres_cfg = presentation_config
    if eff_pres_cfg is None and presentation_llm_client is not None:
        eff_pres_cfg = PresentationConfig(
            narrative_mode=NarrativeSynthesisMode.LLM_WITH_AUDIT_FALLBACK
        )
    return ClinicalPrismOrchestrator(
        config=cfg,
        concept_resolver=resolver,
        backend=backend,
        session_store=session_store,
        llm_client=llm_client,
        local_files_only=local_files_only,
        presentation_llm_client=presentation_llm_client,
        presentation_config=eff_pres_cfg,
        terminology_llm_client=terminology_llm_client,
    )


__all__ = [
    "ABLATION_SWITCHBOARD",
    "ArmExecutionOutput",
    "ArmSpec",
    "FixedResolutionModeResolverAdapter",
    "NaiveILIKEArmRunner",
    "SandboxExecutionResult",
    "build_orchestrator_for_arm",
    "execute_plotly_code_in_sandbox",
    "generate_baseline_plotly_code",
    "get_arm_spec",
    "get_champion_arm_spec",
    "run_a4_arm_a_on_champion_result",
    "screen_plotly_python_ast",
]
