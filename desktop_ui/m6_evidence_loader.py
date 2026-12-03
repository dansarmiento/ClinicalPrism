"""Read-only M6 C10 & ablation evidence loader with path containment and Holdout quarantine."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from desktop_ui.m6_receipt_snapshot import (
    FROZEN_M6_ABLATION_ADJUDICATION,
    FROZEN_M6_CHAMPION_VARIANCE,
    FROZEN_M6_PROMOTION_SUMMARY,
    FROZEN_MANIFEST_ID,
    FROZEN_SNAPSHOT_RUN_ID,
)
from desktop_ui.models import M6C10CaseSummary, M6RunDescriptor, M6RunPayload
from engine.contracts import AblationEvidenceBundle, EvalSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M6_ARTIFACT_ROOT = REPO_ROOT / ".cache" / "eval_lab"
HOLDOUT_DIR = REPO_ROOT / "eval_lab" / "holdout"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_C10_FILE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}\.jsonl$")


class ForbiddenArtifactPathError(PermissionError):
    """Raised when an M6 artifact lookup escapes containment or targets quarantined Holdout."""


class ArtifactParseError(ValueError):
    """Sanitized parse/validation error that never exposes raw JSON or input line payloads."""


def resolve_local_plotly_asset(plotly_local_path: Path) -> Path:
    """Validate staged local plotly.min.js with parent-dir containment and Holdout quarantine."""
    allowed_parent = plotly_local_path.parent.resolve()
    resolved = plotly_local_path.resolve()
    resolved_holdout = HOLDOUT_DIR.resolve()

    if resolved == resolved_holdout or resolved.is_relative_to(resolved_holdout):
        raise ForbiddenArtifactPathError(
            "Access to quarantined eval_lab/holdout/ is strictly forbidden."
        )
    if resolved.name == "benchmark_holdout.json":
        raise ForbiddenArtifactPathError(
            "Access to quarantined benchmark_holdout.json is strictly forbidden."
        )
    if "holdout" in plotly_local_path.parts and "eval_lab" in plotly_local_path.parts:
        raise ForbiddenArtifactPathError("Quarantined Holdout path segment rejected.")
    if not resolved.is_relative_to(allowed_parent):
        raise ForbiddenArtifactPathError(
            "Local Plotly asset path escapes allowed cache directory containment."
        )
    if not resolved.exists():
        raise FileNotFoundError("Local plotly.min.js has not been staged.")
    if not resolved.is_file() or resolved.suffix.casefold() != ".js":
        raise ForbiddenArtifactPathError("Local Plotly asset must resolve to a regular .js file.")
    return resolved


def assert_safe_artifact_path(candidate: Path, allowed_root: Path) -> Path:
    """Validate candidate stays strictly inside allowed_root and never touches eval_lab/holdout."""
    resolved_root = allowed_root.resolve()
    resolved_candidate = candidate.resolve()
    resolved_holdout = HOLDOUT_DIR.resolve()

    if resolved_candidate == resolved_holdout or resolved_candidate.is_relative_to(
        resolved_holdout
    ):
        raise ForbiddenArtifactPathError(
            "Access to quarantined eval_lab/holdout/ is strictly forbidden."
        )
    if resolved_candidate.name == "benchmark_holdout.json":
        raise ForbiddenArtifactPathError(
            "Access to quarantined benchmark_holdout.json is strictly forbidden."
        )
    if "holdout" in candidate.parts and "eval_lab" in candidate.parts:
        raise ForbiddenArtifactPathError("Quarantined Holdout path segment rejected.")
    if not resolved_candidate.is_relative_to(resolved_root):
        raise ForbiddenArtifactPathError(
            f"Artifact path '{candidate.name}' escapes allowed root containment."
        )
    return resolved_candidate


def _read_json_if_safe(path: Path, allowed_root: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    safe_path = assert_safe_artifact_path(path, allowed_root)
    try:
        data = json.loads(safe_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise ArtifactParseError(f"Malformed JSON artifact in '{safe_path.name}'.") from exc
    if not isinstance(data, dict):
        raise ArtifactParseError(f"Artifact '{safe_path.name}' must contain a JSON object.")
    return data


def _summarize_c10_bundle(bundle: AblationEvidenceBundle) -> M6C10CaseSummary:
    role = (
        bundle.c9_response.telemetry.sql_receipts[-1].executed_role
        if bundle.c9_response.telemetry.sql_receipts
        else (bundle.c6_sql_receipts[-1].executed_role if bundle.c6_sql_receipts else None)
    )
    scores = bundle.seven_axis_scores
    return M6C10CaseSummary(
        bundle_id=bundle.bundle_id,
        case_id=bundle.case_id,
        ablation_id=bundle.ablation_id,
        arm_id=bundle.arm_id,
        split=bundle.split,
        cache_mode=bundle.cache_mode,
        ehr_sql_reliability_score=bundle.ehr_sql_reliability_score,
        primary_root_cause=bundle.primary_root_cause,
        any_hard_fail_veto=bundle.hard_fail_vetoes.any_triggered(),
        total_latency_ms=bundle.c9_response.telemetry.total_latency_ms,
        render_mode=bundle.c9_response.visual.render_mode,
        status=bundle.c9_response.status,
        concept_grounding=scores.concept_grounding,
        sql_safety=scores.sql_safety,
        cohort_fidelity=scores.cohort_fidelity,
        statistical_rigor=scores.statistical_rigor,
        visual_appropriateness=scores.visual_appropriateness,
        narrative_faithfulness=scores.narrative_faithfulness,
        glass_box_transparency=scores.glass_box_transparency,
        executed_role=role,
    )


class M6EvidenceLoader:
    """Read-only M6 artifact discovery & C10 JSONL validator (zero eval_lab import)."""

    def __init__(self, artifact_root: Path | None = None) -> None:
        raw_root = artifact_root if artifact_root is not None else DEFAULT_M6_ARTIFACT_ROOT
        # Validate root itself cannot point into eval_lab/holdout
        resolved_holdout = HOLDOUT_DIR.resolve()
        resolved_root = raw_root.resolve()
        if resolved_root == resolved_holdout or resolved_root.is_relative_to(resolved_holdout):
            raise ForbiddenArtifactPathError(
                "artifact_root cannot reside inside quarantined eval_lab/holdout/."
            )
        self._artifact_root = resolved_root

    @property
    def artifact_root(self) -> Path:
        return self._artifact_root

    def list_runs(self) -> tuple[M6RunDescriptor, ...]:
        """Discover valid M6 artifact runs under artifact_root plus frozen receipt fallback."""
        descriptors: list[M6RunDescriptor] = []
        if self._artifact_root.exists() and self._artifact_root.is_dir():
            candidates = sorted(
                (p for p in self._artifact_root.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for run_dir in candidates:
                if not _SAFE_ID_RE.match(run_dir.name):
                    continue
                try:
                    safe_dir = assert_safe_artifact_path(run_dir, self._artifact_root)
                except ForbiddenArtifactPathError:
                    continue
                c10_files = tuple(
                    sorted(
                        p.name
                        for p in safe_dir.iterdir()
                        if p.is_file()
                        and p.suffix == ".jsonl"
                        and _SAFE_C10_FILE_RE.match(p.name)
                        and "holdout" not in p.name.casefold()
                    )
                )
                has_adj = (safe_dir / "ablation_adjudication.json").exists()
                has_var = (safe_dir / "champion_variance_summary.json").exists()
                has_ho = (safe_dir / "holdout_promotion_report.json").exists()
                if has_adj or has_var or has_ho or c10_files:
                    descriptors.append(
                        M6RunDescriptor(
                            run_id=safe_dir.name,
                            source="disk",
                            has_adjudication=has_adj,
                            has_variance=has_var,
                            has_holdout_report=has_ho,
                            c10_files=c10_files,
                        )
                    )

        descriptors.append(
            M6RunDescriptor(
                run_id=FROZEN_SNAPSHOT_RUN_ID,
                source="frozen_receipt_snapshot",
                has_adjudication=True,
                has_variance=True,
                has_holdout_report=True,
                c10_files=(),
            )
        )
        return tuple(descriptors)

    def load_run(
        self,
        run_id: str,
        *,
        c10_file: str | None = None,
        limit: int = 50,
    ) -> M6RunPayload:
        """Load JSON summaries and stream/validate C10 JSONL rows via engine.contracts."""
        if not _SAFE_ID_RE.match(run_id):
            raise ValueError(f"Invalid M6 run_id: {run_id!r}")

        if run_id == FROZEN_SNAPSHOT_RUN_ID:
            return M6RunPayload(
                run_id=FROZEN_SNAPSHOT_RUN_ID,
                source="frozen_receipt_snapshot",
                badge="Frozen M6 Receipt Aggregate Snapshot (Read-Only)",
                manifest_id=FROZEN_MANIFEST_ID,
                champion_variance=FROZEN_M6_CHAMPION_VARIANCE,
                ablation_adjudication=FROZEN_M6_ABLATION_ADJUDICATION,
                holdout_promotion_report=FROZEN_M6_PROMOTION_SUMMARY,
                c10_bundles=(),
            )

        run_dir = assert_safe_artifact_path(self._artifact_root / run_id, self._artifact_root)
        if not run_dir.exists() or not run_dir.is_dir():
            raise FileNotFoundError(f"M6 run directory not found: {run_id}")

        variance = _read_json_if_safe(
            run_dir / "champion_variance_summary.json", self._artifact_root
        )
        adjudication = _read_json_if_safe(
            run_dir / "ablation_adjudication.json", self._artifact_root
        )
        holdout_report = _read_json_if_safe(
            run_dir / "holdout_promotion_report.json", self._artifact_root
        )

        # Determine C10 JSONL target cleanly (default to first Dev/Champion JSONL if available)
        c10_summaries: list[M6C10CaseSummary] = []
        target_file: Path | None = None
        if c10_file is not None:
            if not _SAFE_C10_FILE_RE.match(c10_file):
                raise ForbiddenArtifactPathError(f"Invalid or unsafe C10 filename: {c10_file!r}")
            if "holdout" in c10_file.casefold():
                raise ForbiddenArtifactPathError("Holdout C10 artifacts cannot be loaded in UI.")
            target_file = assert_safe_artifact_path(run_dir / c10_file, self._artifact_root)
            if not target_file.exists():
                raise FileNotFoundError(f"C10 file not found: {c10_file}")
        else:
            available = sorted(
                p
                for p in run_dir.iterdir()
                if p.is_file()
                and p.suffix == ".jsonl"
                and _SAFE_C10_FILE_RE.match(p.name)
                and "holdout" not in p.name.casefold()
            )
            if available:
                target_file = assert_safe_artifact_path(available[0], self._artifact_root)

        max_rows = max(1, min(limit, 200))
        if target_file is not None:
            try:
                with target_file.open("r", encoding="utf-8") as handle:
                    for line_no, raw_line in enumerate(handle, start=1):
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            bundle = AblationEvidenceBundle.model_validate_json(line)
                        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                            raise ArtifactParseError(
                                f"Invalid C10 artifact record in '{target_file.name}' "
                                f"at line {line_no}."
                            ) from exc
                        if bundle.split == EvalSplit.HOLDOUT:
                            continue
                        c10_summaries.append(_summarize_c10_bundle(bundle))
                        if len(c10_summaries) >= max_rows:
                            break
            except (UnicodeDecodeError, OSError) as exc:
                raise ArtifactParseError(
                    f"Unable to read C10 artifact file '{target_file.name}'."
                ) from exc

        manifest_id = (
            (adjudication or {}).get("manifest_id")
            or (variance or {}).get("manifest_id")
            or (holdout_report or {}).get("manifest_id")
            or FROZEN_MANIFEST_ID
        )

        return M6RunPayload(
            run_id=run_dir.name,
            source="disk",
            badge=f"Live Disk Run Artifact ({run_dir.name})",
            manifest_id=str(manifest_id),
            champion_variance=variance,
            ablation_adjudication=adjudication,
            holdout_promotion_report=holdout_report,
            c10_bundles=tuple(c10_summaries),
        )


__all__ = [
    "ArtifactParseError",
    "DEFAULT_M6_ARTIFACT_ROOT",
    "ForbiddenArtifactPathError",
    "M6EvidenceLoader",
    "assert_safe_artifact_path",
    "resolve_local_plotly_asset",
]
