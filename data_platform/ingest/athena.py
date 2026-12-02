"""Scoped OHDSI Athena validation and hardened PostgreSQL COPY ingestion."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import sql

from data_platform.ingest.config import AthenaConfig, DatabaseConfig, require_role_password

# OHDSI Athena exports 9 tab-delimited files with `.csv` extensions.
# `source_to_concept_map` is intentionally created in `02_omop_vocab_ddl.sql` and left empty.
ATHENA_TABLE_FILES: tuple[tuple[str, str], ...] = (
    ("vocabulary", "VOCABULARY.csv"),
    ("domain", "DOMAIN.csv"),
    ("concept_class", "CONCEPT_CLASS.csv"),
    ("relationship", "RELATIONSHIP.csv"),
    ("concept", "CONCEPT.csv"),
    ("concept_relationship", "CONCEPT_RELATIONSHIP.csv"),
    ("concept_synonym", "CONCEPT_SYNONYM.csv"),
    ("concept_ancestor", "CONCEPT_ANCESTOR.csv"),
    ("drug_strength", "DRUG_STRENGTH.csv"),
)


@dataclass(frozen=True, slots=True)
class AthenaValidationResult:
    """Validated metadata extracted from a scoped OHDSI Athena bundle."""

    athena_dir: Path
    omop_vocab_release: str
    present_vocabularies: tuple[str, ...]
    missing_required_vocabularies: tuple[str, ...]
    forbidden_vocabularies_found: tuple[str, ...]
    missing_files: tuple[str, ...]
    file_sizes_bytes: dict[str, int]

    @property
    def is_valid(self) -> bool:
        return (
            not self.missing_files
            and not self.missing_required_vocabularies
            and not self.forbidden_vocabularies_found
        )


def _read_athena_header(file_path: Path) -> tuple[str, ...]:
    """Read tab-delimited header columns from an Athena `.csv` export."""
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        first_line = handle.readline().rstrip("\r\n")
    if not first_line:
        raise ValueError(f"Empty Athena file: {file_path}")
    return tuple(first_line.split("\t"))


def build_athena_copy_sql(table: str, columns: tuple[str, ...]) -> sql.Composed:
    """Build hardened Athena COPY SQL preventing crashes on unescaped double quotes."""
    if not columns:
        raise ValueError("columns must not be empty.")
    col_identifiers = sql.SQL(", ").join(sql.Identifier(col) for col in columns)
    return sql.SQL(
        "COPY {}.{} ({}) FROM STDIN "
        r"WITH (FORMAT csv, DELIMITER E'\t', HEADER true, QUOTE E'\b', NULL '')"
    ).format(sql.Identifier("vocab"), sql.Identifier(table), col_identifiers)


def validate_athena_directory(
    athena_dir: Path,
    config: AthenaConfig | None = None,
) -> AthenaValidationResult:
    """Preflight-validate all 9 Athena `.csv` files, required/excluded vocabs, and release tag."""
    cfg = config or AthenaConfig(raw_dir=athena_dir)
    missing_files: list[str] = []
    file_sizes: dict[str, int] = {}

    for _table, filename in ATHENA_TABLE_FILES:
        file_path = athena_dir / filename
        if not file_path.is_file() or file_path.stat().st_size == 0:
            missing_files.append(filename)
        else:
            file_sizes[filename] = file_path.stat().st_size

    present_vocabs: list[str] = []
    omop_vocab_release = "unknown"
    vocab_file = athena_dir / "VOCABULARY.csv"

    if vocab_file.is_file() and vocab_file.stat().st_size > 0:
        with vocab_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                vocab_id = (row.get("vocabulary_id") or "").strip()
                if not vocab_id:
                    continue
                present_vocabs.append(vocab_id)
                if vocab_id == "None" and row.get("vocabulary_version"):
                    omop_vocab_release = row["vocabulary_version"].strip()

    present_set = set(present_vocabs)
    missing_required = tuple(v for v in cfg.required_vocabularies if v not in present_set)
    forbidden_found = tuple(v for v in cfg.forbidden_vocabularies if v in present_set)

    return AthenaValidationResult(
        athena_dir=athena_dir,
        omop_vocab_release=omop_vocab_release,
        present_vocabularies=tuple(sorted(present_set)),
        missing_required_vocabularies=missing_required,
        forbidden_vocabularies_found=forbidden_found,
        missing_files=tuple(missing_files),
        file_sizes_bytes=file_sizes,
    )


def load_athena_vocabularies(
    athena_dir: Path,
    db_config: DatabaseConfig,
    *,
    athena_config: AthenaConfig | None = None,
    truncate: bool = True,
) -> tuple[AthenaValidationResult, dict[str, int]]:
    """Validate and stream all 9 Athena `.csv` files into `vocab.*` via native COPY."""
    validation = validate_athena_directory(athena_dir, config=athena_config)
    if not validation.is_valid:
        raise ValueError(
            "Athena bundle validation failed: "
            f"missing_files={validation.missing_files}, "
            f"missing_required={validation.missing_required_vocabularies}, "
            f"forbidden_found={validation.forbidden_vocabularies_found}"
        )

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
                targets = sql.SQL(", ").join(
                    sql.SQL("{}.{}").format(sql.Identifier("vocab"), sql.Identifier(table))
                    for table, _ in ATHENA_TABLE_FILES
                )
                cur.execute(sql.SQL("TRUNCATE TABLE {}").format(targets))

            for table, filename in ATHENA_TABLE_FILES:
                file_path = athena_dir / filename
                columns = _read_athena_header(file_path)
                copy_stmt = build_athena_copy_sql(table, columns)
                with file_path.open("rb") as handle, cur.copy(copy_stmt) as copy:
                    while chunk := handle.read(1024 * 1024):
                        copy.write(chunk)
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
                        sql.Identifier("vocab"),
                        sql.Identifier(table),
                    )
                )
                loaded_counts[table] = int(cur.fetchone()[0])
        conn.commit()

    return validation, loaded_counts
