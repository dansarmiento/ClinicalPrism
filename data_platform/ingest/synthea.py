"""Deterministic Synthea v3.3.0 generation and native PostgreSQL COPY ingestion."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql

from data_platform.ingest.config import DatabaseConfig, SyntheaConfig, require_role_password

SYNTHEA_TABLES: tuple[str, ...] = (
    "patients",
    "organizations",
    "providers",
    "payers",
    "payer_transitions",
    "encounters",
    "conditions",
    "medications",
    "observations",
    "procedures",
    "immunizations",
    "allergies",
    "devices",
    "careplans",
    "imaging_studies",
    "supplies",
    "claims",
    "claims_transactions",
)


@dataclass(frozen=True, slots=True)
class SyntheaGenerationSummary:
    """Summary of a deterministic Synthea v3.3.0 CSV export."""

    tier: str
    population: int
    jar_path: Path
    jar_sha256: str
    csv_dir: Path
    row_counts: dict[str, int]
    total_bytes: int


def sha256_file(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a local binary or text file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_synthea_jar(config: SyntheaConfig) -> tuple[Path, str]:
    """Download the pinned Synthea v3.3.0 JAR if missing and verify its expected SHA-256."""
    config.jar_path.parent.mkdir(parents=True, exist_ok=True)
    if not config.jar_path.exists():
        tmp_path = config.jar_path.with_suffix(".jar.tmp")
        urllib.request.urlretrieve(config.jar_url, tmp_path)
        tmp_digest = sha256_file(tmp_path)
        if tmp_digest != config.expected_jar_sha256:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                "Downloaded Synthea JAR SHA-256 mismatch: "
                f"expected={config.expected_jar_sha256}, actual={tmp_digest}"
            )
        tmp_path.replace(config.jar_path)

    digest = sha256_file(config.jar_path)
    if digest != config.expected_jar_sha256:
        raise ValueError(
            "Existing Synthea JAR SHA-256 mismatch: "
            f"expected={config.expected_jar_sha256}, actual={digest}"
        )
    return config.jar_path, digest


def build_synthea_command(
    jar_path: Path,
    output_dir: Path,
    population: int,
    config: SyntheaConfig,
) -> list[str]:
    """Construct the deterministic Synthea v3.3.0 CLI command with FHIR/CCDA/JSON disabled."""
    if population <= 0:
        raise ValueError("population must be strictly positive.")
    return [
        str(config.java_bin),
        f"-Xmx{config.max_heap}",
        "-jar",
        str(jar_path),
        "-s",
        str(config.seed),
        "-cs",
        str(config.clinician_seed),
        "-r",
        config.reference_date,
        "-p",
        str(population),
        f"--exporter.baseDirectory={output_dir}",
        "--exporter.csv.export=true",
        "--exporter.fhir.export=false",
        "--exporter.hospital.fhir.export=false",
        "--exporter.practitioner.fhir.export=false",
        "--exporter.ccda.export=false",
        "--exporter.json.export=false",
        config.geography,
    ]


def count_csv_data_rows(csv_path: Path) -> int:
    """Count CSV data rows excluding the header row."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        line_count = sum(1 for _ in handle)
    return max(0, line_count - 1)


def compute_directory_size_bytes(directory: Path) -> int:
    """Compute total regular-file bytes inside a directory tree."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def generate_synthea_tier(
    tier: str,
    population: int,
    config: SyntheaConfig,
) -> SyntheaGenerationSummary:
    """Generate a reproducible flat-CSV Synthea tier under `data_platform/raw_data/synthea/`."""
    jar_path, jar_sha256 = download_synthea_jar(config)
    tier_dir = config.base_dir / tier
    tier_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_synthea_command(jar_path, tier_dir, population, config)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Synthea generation failed for tier '{tier}' (exit={result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )

    csv_dir = tier_dir / "csv"
    if not csv_dir.is_dir():
        raise RuntimeError(f"Expected CSV directory missing after Synthea run: {csv_dir}")

    metadata_dir = tier_dir / "metadata"
    stray_non_csv = [
        path
        for path in tier_dir.rglob("*")
        if path.is_file()
        and path.suffix in {".json", ".xml"}
        and not path.is_relative_to(metadata_dir)
    ]
    if stray_non_csv:
        raise RuntimeError(
            f"Non-CSV exports found despite disabled FHIR/CCDA/JSON flags: {stray_non_csv[:5]}"
        )

    row_counts = {
        csv_file.stem: count_csv_data_rows(csv_file) for csv_file in sorted(csv_dir.glob("*.csv"))
    }
    return SyntheaGenerationSummary(
        tier=tier,
        population=population,
        jar_path=jar_path,
        jar_sha256=jar_sha256,
        csv_dir=csv_dir,
        row_counts=row_counts,
        total_bytes=compute_directory_size_bytes(tier_dir),
    )


def read_csv_header(csv_path: Path) -> tuple[str, ...]:
    """Read the exact header column names from a Synthea CSV file."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise ValueError(f"Empty or headerless CSV file: {csv_path}")
    return tuple(header)


def build_synthea_copy_sql(table: str, columns: tuple[str, ...]) -> sql.Composed:
    """Build a parameterized native PostgreSQL COPY FROM STDIN SQL statement for `synthea_raw`."""
    if not columns:
        raise ValueError("columns must not be empty.")
    col_identifiers = sql.SQL(", ").join(sql.Identifier(col) for col in columns)
    return sql.SQL("COPY {}.{} ({}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')").format(
        sql.Identifier("synthea_raw"), sql.Identifier(table), col_identifiers
    )


def check_csv_headers_against_db(
    csv_dir: Path,
    db_config: DatabaseConfig,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Verify every Synthea CSV header matches the live `synthea_raw` table columns."""
    admin_password = require_role_password(db_config.admin_role)
    mismatches: dict[str, dict[str, tuple[str, ...]]] = {}

    with (
        psycopg.connect(
            db_config.conninfo(
                user=db_config.admin_role,
                password=admin_password,
                dbname=db_config.dbname,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        for table in SYNTHEA_TABLES:
            csv_path = csv_dir / f"{table}.csv"
            if not csv_path.exists():
                mismatches[table] = {"missing_csv": (str(csv_path),)}
                continue
            csv_cols = read_csv_header(csv_path)
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'synthea_raw' AND table_name = %s
                ORDER BY ordinal_position
                """,
                (table,),
            )
            db_cols = tuple(row[0] for row in cur.fetchall())
            if csv_cols != db_cols:
                mismatches[table] = {"csv": csv_cols, "db": db_cols}
    return mismatches


def load_synthea_csvs(
    csv_dir: Path,
    db_config: DatabaseConfig,
    *,
    truncate: bool = True,
) -> dict[str, int]:
    """Stream all Synthea CSVs into `synthea_raw.*` via native PostgreSQL COPY."""
    mismatches = check_csv_headers_against_db(csv_dir, db_config)
    if mismatches:
        raise ValueError(f"Synthea CSV header mismatch against synthea_raw DDL: {mismatches}")

    admin_password = require_role_password(db_config.admin_role)
    loaded_counts: dict[str, int] = {}

    with psycopg.connect(
        db_config.conninfo(
            user=db_config.admin_role,
            password=admin_password,
            dbname=db_config.dbname,
        ),
        autocommit=False,
    ) as conn:
        with conn.cursor() as cur:
            if truncate:
                truncate_targets = sql.SQL(", ").join(
                    sql.SQL("{}.{}").format(sql.Identifier("synthea_raw"), sql.Identifier(t))
                    for t in SYNTHEA_TABLES
                )
                cur.execute(sql.SQL("TRUNCATE TABLE {}").format(truncate_targets))

            for table in SYNTHEA_TABLES:
                csv_path = csv_dir / f"{table}.csv"
                pre_count = 0
                if not truncate:
                    cur.execute(
                        sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
                            sql.Identifier("synthea_raw"),
                            sql.Identifier(table),
                        )
                    )
                    pre_count = int(cur.fetchone()[0])

                expected_delta = count_csv_data_rows(csv_path)
                columns = read_csv_header(csv_path)
                copy_stmt = build_synthea_copy_sql(table, columns)
                with csv_path.open("rb") as handle, cur.copy(copy_stmt) as copy:
                    while chunk := handle.read(1024 * 1024):
                        copy.write(chunk)
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
                        sql.Identifier("synthea_raw"),
                        sql.Identifier(table),
                    )
                )
                post_count = int(cur.fetchone()[0])
                expected_total = expected_delta if truncate else (pre_count + expected_delta)
                if post_count != expected_total:
                    raise RuntimeError(
                        f"Post-COPY row-count mismatch on synthea_raw.{table}: "
                        f"expected={expected_total}, actual={post_count}"
                    )
                loaded_counts[table] = post_count
        conn.commit()
    return loaded_counts
