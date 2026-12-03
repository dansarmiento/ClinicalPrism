"""Stage pinned Plotly.js bundle into gitignored .cache/desktop_ui/plotly.min.js."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

PLOTLY_VERSION = "2.35.2"
PLOTLY_CDN_URL = f"https://cdn.plot.ly/plotly-{PLOTLY_VERSION}.min.js"
PLOTLY_PINNED_SHA256 = "6d21266ce1bd7d9e5ab4e115989c70c20de0382fd973a8f26ab58619eba4d603"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = REPO_ROOT / ".cache" / "desktop_ui" / "plotly.min.js"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_plotly_bundle(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    source_file: Path | None = None,
    expected_sha256: str | None = PLOTLY_PINNED_SHA256,
    url: str = PLOTLY_CDN_URL,
) -> Path:
    """Copy or download pinned Plotly.js into output_path with integrity verification."""
    if source_file is not None:
        if not source_file.is_file():
            raise FileNotFoundError(f"Local Plotly source file not found: {source_file}")
        raw_bytes = source_file.read_bytes()
        origin = f"file:{source_file.resolve()}"
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "ClinicalPrism-Plotly-Stager/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
            raw_bytes = resp.read()
        origin = url

    if len(raw_bytes) < 16 or b"Plotly" not in raw_bytes:
        raise ValueError("Staged file does not appear to be a valid Plotly.js bundle.")

    actual_sha = _sha256_bytes(raw_bytes)
    if expected_sha256 is not None and actual_sha.casefold() != expected_sha256.casefold():
        raise ValueError(
            f"SHA-256 mismatch for Plotly.js: actual={actual_sha} != expected={expected_sha256}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_bytes(raw_bytes)
    shutil.move(str(tmp_path), str(output_path))

    meta = {
        "plotly_version": PLOTLY_VERSION,
        "origin": origin,
        "sha256": actual_sha,
        "size_bytes": len(raw_bytes),
        "staged_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path = output_path.parent / "plotly_stage_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/stage_plotly_js.py",
        description=f"Stage pinned Plotly.js v{PLOTLY_VERSION} into .cache/desktop_ui/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Destination bundle path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--source-file",
        type=Path,
        default=None,
        help="Optional local plotly.min.js file path for 100%% offline staging.",
    )
    parser.add_argument(
        "--expected-sha256",
        default=PLOTLY_PINNED_SHA256,
        help="SHA-256 hex digest to verify staged bundle (defaults to pinned v2.35.2 SHA-256).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        dest = stage_plotly_bundle(
            output_path=args.output,
            source_file=args.source_file,
            expected_sha256=args.expected_sha256,
        )
    except Exception as exc:
        print(f"ERROR staging Plotly.js: {exc}", file=sys.stderr)
        return 1
    print(f"Staged Plotly.js v{PLOTLY_VERSION} -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
