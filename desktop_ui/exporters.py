"""Zero-dependency stdlib CSV and OOXML (.xlsx) exporters with formula-injection protection."""

from __future__ import annotations

import csv
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from typing import Any

from desktop_ui.caveat_presenter import build_presented_caveats
from desktop_ui.turn_ledger import StoredTurnRecord
from engine.contracts import DQCaveat

_C0_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@")
_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

_SS_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"


def strip_illegal_xml_chars(text: str) -> str:
    """Strip XML 1.0 illegal control chars, lone UTF-16 surrogates, and U+FFFE/U+FFFF."""
    return _ILLEGAL_XML_CHARS_RE.sub("", text)


def sanitize_spreadsheet_text(text: str) -> str:
    """Strip C0 control chars and neutralize formula-injection payloads on string cells only."""
    cleaned = _C0_CONTROL_CHARS_RE.sub("", text)
    if not cleaned:
        return cleaned
    if cleaned[0] in ("\t", "\r"):
        return "'" + cleaned
    stripped = cleaned.lstrip()
    if stripped and stripped[0] in _FORMULA_TRIGGER_PREFIXES:
        return "'" + cleaned
    return cleaned


def sanitize_download_filename(raw_name: str, *, default: str = "clinicalprism_export") -> str:
    """Sanitize Content-Disposition filename to a strict ASCII allowlist without empty stems."""
    cleaned = _FILENAME_SAFE_RE.sub("_", raw_name).strip("_")
    if not cleaned or not cleaned.strip("."):
        return default
    if cleaned.startswith("."):
        ext = cleaned.lstrip(".")
        if not ext or "." in ext:
            return default
        return f"{default}.{ext}"
    cleaned = cleaned.rstrip(".")
    return cleaned or default


def column_index_to_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel base-26 column label (1->A, 26->Z, 27->AA)."""
    if col_idx < 1:
        raise ValueError(f"Column index must be >= 1, got {col_idx}.")
    letters: list[str] = []
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def format_csv_cell(value: Any) -> str:
    """Format a scalar cell for RFC 4180 CSV with string-only formula sanitization.

    Checks ``bool`` before ``(int, float)`` and preserves true finite numeric values
    (including negative numbers such as ``-0.0687``) unquoted.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return str(value)
        return sanitize_spreadsheet_text(str(value))
    return sanitize_spreadsheet_text(str(value))


def extract_turn_rows(
    record: StoredTurnRecord,
    *,
    prefer_full: bool = True,
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...], str]:
    """Extract cached tabular columns & rows from StoredTurnRecord (zero DB queries).

    Returns ``(columns, rows, resolved_scope)``. Raises ``LookupError`` if no columns exist.
    """
    if prefer_full and record.tabular_result is not None and record.tabular_result.column_names:
        cols = tuple(record.tabular_result.column_names)
        rows = tuple(tuple(row) for row in record.tabular_result.rows)
        return cols, rows, "full"

    preview_rows = record.response_envelope.structured_evidence.preview_rows
    profile = record.response_envelope.structured_evidence.dataframe_profile
    if preview_rows:
        cols = tuple(preview_rows[0].keys())
        rows = tuple(tuple(r.get(c) for c in cols) for r in preview_rows)
        return cols, rows, "preview"
    if profile is not None and profile.columns:
        cols = tuple(c.name for c in profile.columns)
        return cols, (), "preview"
    raise LookupError(
        f"No tabular rows or schema available for {record.session_id} t{record.turn_seq}."
    )


def build_turn_csv(
    record: StoredTurnRecord,
    *,
    scope: str = "preview",
) -> tuple[str, bytes]:
    """Build hardened RFC 4180 UTF-8 CSV from cached preview_rows or full tabular_result."""
    if scope not in ("preview", "full"):
        raise ValueError("CSV scope must be 'preview' or 'full'.")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")

    if scope == "preview":
        cols, rows, _ = extract_turn_rows(record, prefer_full=False)
    else:
        tab = record.tabular_result
        if tab is None or not tab.column_names:
            raise LookupError(
                f"Full tabular result is unavailable for {record.session_id} t{record.turn_seq}."
            )
        cols = tuple(tab.column_names)
        rows = tuple(tuple(row) for row in tab.rows)

    writer.writerow([sanitize_spreadsheet_text(str(c)) for c in cols])
    for row in rows:
        writer.writerow([format_csv_cell(cell) for cell in row])

    filename = sanitize_download_filename(
        f"clinicalprism_{record.session_id}_t{record.turn_seq}_{scope}.csv"
    )
    return filename, buf.getvalue().encode("utf-8")


def _append_xlsx_cell(
    row_el: ET.Element,
    *,
    coord: str,
    value: Any,
    style_idx: int | None = None,
) -> None:
    if value is None:
        return

    attrib: dict[str, str] = {"r": coord}
    if style_idx is not None:
        attrib["s"] = str(style_idx)

    # Mandatory: check bool strictly BEFORE (int, float) so booleans never emit as t="n".
    if isinstance(value, bool):
        attrib["t"] = "b"
        cell = ET.SubElement(row_el, "c", attrib)
        v_el = ET.SubElement(cell, "v")
        v_el.text = "1" if value else "0"
        return

    if isinstance(value, int):
        attrib["t"] = "n"
        cell = ET.SubElement(row_el, "c", attrib)
        v_el = ET.SubElement(cell, "v")
        v_el.text = str(value)
        return

    if isinstance(value, float):
        if math.isfinite(value):
            attrib["t"] = "n"
            cell = ET.SubElement(row_el, "c", attrib)
            v_el = ET.SubElement(cell, "v")
            v_el.text = repr(value)
            return
        # Non-finite floats degrade safely to sanitized inlineStr
        text_val = sanitize_spreadsheet_text(strip_illegal_xml_chars(str(value)))
    else:
        text_val = sanitize_spreadsheet_text(strip_illegal_xml_chars(str(value)))

    attrib["t"] = "inlineStr"
    cell = ET.SubElement(row_el, "c", attrib)
    is_el = ET.SubElement(cell, "is")
    t_el = ET.SubElement(is_el, "t", {"xml:space": "preserve"})
    t_el.text = text_val


def _build_worksheet_xml(
    rows: Sequence[Sequence[Any]],
    *,
    bold_row_indices: frozenset[int] = frozenset({1}),
) -> bytes:
    ws = ET.Element("worksheet", {"xmlns": _SS_NS})
    sheet_data = ET.SubElement(ws, "sheetData")

    for r_idx, row in enumerate(rows, start=1):
        row_el = ET.SubElement(sheet_data, "row", {"r": str(r_idx)})
        style = 1 if r_idx in bold_row_indices else None
        for c_idx, val in enumerate(row, start=1):
            coord = f"{column_index_to_letter(c_idx)}{r_idx}"
            _append_xlsx_cell(row_el, coord=coord, value=val, style_idx=style)

    return ET.tostring(ws, encoding="utf-8", xml_declaration=True)


def _build_styles_xml() -> bytes:
    """Emit minimal Excel + Apple Numbers compliant xl/styles.xml with bold header s='1'."""
    ss = ET.Element("styleSheet", {"xmlns": _SS_NS})

    fonts = ET.SubElement(ss, "fonts", {"count": "2"})
    f0 = ET.SubElement(fonts, "font")
    ET.SubElement(f0, "sz", {"val": "11"})
    ET.SubElement(f0, "name", {"val": "Calibri"})
    f1 = ET.SubElement(fonts, "font")
    ET.SubElement(f1, "b")
    ET.SubElement(f1, "sz", {"val": "11"})
    ET.SubElement(f1, "name", {"val": "Calibri"})

    # Two default fills (none + gray125) are mandatory per ECMA-376 for Excel/Numbers.
    fills = ET.SubElement(ss, "fills", {"count": "2"})
    fill0 = ET.SubElement(fills, "fill")
    ET.SubElement(fill0, "patternFill", {"patternType": "none"})
    fill1 = ET.SubElement(fills, "fill")
    ET.SubElement(fill1, "patternFill", {"patternType": "gray125"})

    borders = ET.SubElement(ss, "borders", {"count": "1"})
    b0 = ET.SubElement(borders, "border")
    ET.SubElement(b0, "left")
    ET.SubElement(b0, "right")
    ET.SubElement(b0, "top")
    ET.SubElement(b0, "bottom")
    ET.SubElement(b0, "diagonal")

    csxfs = ET.SubElement(ss, "cellStyleXfs", {"count": "1"})
    ET.SubElement(
        csxfs,
        "xf",
        {"numFmtId": "0", "fontId": "0", "fillId": "0", "borderId": "0"},
    )

    cxfs = ET.SubElement(ss, "cellXfs", {"count": "2"})
    ET.SubElement(
        cxfs,
        "xf",
        {"numFmtId": "0", "fontId": "0", "fillId": "0", "borderId": "0", "xfId": "0"},
    )
    ET.SubElement(
        cxfs,
        "xf",
        {
            "numFmtId": "0",
            "fontId": "1",
            "fillId": "0",
            "borderId": "0",
            "xfId": "0",
            "applyFont": "1",
        },
    )

    cstyles = ET.SubElement(ss, "cellStyles", {"count": "1"})
    ET.SubElement(
        cstyles,
        "cellStyle",
        {"name": "Normal", "xfId": "0", "builtinId": "0"},
    )

    return ET.tostring(ss, encoding="utf-8", xml_declaration=True)


def _build_content_types_xml() -> bytes:
    types = ET.Element("Types", {"xmlns": _CT_NS})
    ET.SubElement(
        types,
        "Default",
        {
            "Extension": "rels",
            "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
        },
    )
    ET.SubElement(
        types,
        "Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        types,
        "Override",
        {
            "PartName": "/xl/workbook.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
            ),
        },
    )
    ET.SubElement(
        types,
        "Override",
        {
            "PartName": "/xl/worksheets/sheet1.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
            ),
        },
    )
    ET.SubElement(
        types,
        "Override",
        {
            "PartName": "/xl/worksheets/sheet2.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
            ),
        },
    )
    ET.SubElement(
        types,
        "Override",
        {
            "PartName": "/xl/styles.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml",
        },
    )
    return ET.tostring(types, encoding="utf-8", xml_declaration=True)


def _build_root_rels_xml() -> bytes:
    rels = ET.Element("Relationships", {"xmlns": _PKG_REL_NS})
    ET.SubElement(
        rels,
        "Relationship",
        {
            "Id": "rId1",
            "Type": (
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
            ),
            "Target": "xl/workbook.xml",
        },
    )
    return ET.tostring(rels, encoding="utf-8", xml_declaration=True)


def _build_workbook_xml() -> bytes:
    wb = ET.Element("workbook", {"xmlns": _SS_NS, "xmlns:r": _REL_NS})
    sheets = ET.SubElement(wb, "sheets")
    ET.SubElement(
        sheets,
        "sheet",
        {"name": "Results", "sheetId": "1", "r:id": "rId1"},
    )
    ET.SubElement(
        sheets,
        "sheet",
        {
            "name": "Cohort Scope & Verification",
            "sheetId": "2",
            "r:id": "rId2",
        },
    )
    return ET.tostring(wb, encoding="utf-8", xml_declaration=True)


def _build_workbook_rels_xml() -> bytes:
    rels = ET.Element("Relationships", {"xmlns": _PKG_REL_NS})
    ET.SubElement(
        rels,
        "Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "Target": "worksheets/sheet1.xml",
        },
    )
    ET.SubElement(
        rels,
        "Relationship",
        {
            "Id": "rId2",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "Target": "worksheets/sheet2.xml",
        },
    )
    ET.SubElement(
        rels,
        "Relationship",
        {
            "Id": "rId3",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
            "Target": "styles.xml",
        },
    )
    return ET.tostring(rels, encoding="utf-8", xml_declaration=True)


def _build_verification_rows(
    record: StoredTurnRecord,
    *,
    manifest_id: str,
    exported_row_count: int,
    resolved_scope: str,
    dq_details: Sequence[DQCaveat],
) -> tuple[list[list[Any]], frozenset[int]]:
    env = record.response_envelope
    c5 = env.telemetry.cohort_state
    receipts = env.telemetry.sql_receipts
    final_receipt = receipts[-1] if receipts else None
    truncated = (
        record.tabular_result.truncated
        if record.tabular_result is not None
        else (
            env.structured_evidence.dataframe_profile.truncated
            if env.structured_evidence.dataframe_profile is not None
            else False
        )
    )

    rows: list[list[Any]] = []
    bold_rows: set[int] = set()

    def add_section_header(title: str, cols: Sequence[str] = ()) -> None:
        if rows:
            rows.append([])
        bold_rows.add(len(rows) + 1)
        rows.append([title, *cols])

    add_section_header("Analysis Provenance", ("Value",))
    rows.extend(
        [
            ["User Query", record.user_query],
            ["Session ID", record.session_id],
            ["Turn Sequence", record.turn_seq],
            ["Cohort State Version", record.c5_state_version],
            ["Timestamp (UTC)", record.created_at],
            ["Response Status", env.status.value],
            ["Numerical Auditor Passed", bool(env.narrative.numerical_auditor_passed)],
            ["Manifest ID", manifest_id],
            ["SQL Query Hash", final_receipt.query_hash if final_receipt else "N/A"],
            ["Executed Role", final_receipt.executed_role.value if final_receipt else "N/A"],
            ["Exported Scope", resolved_scope],
            ["Exported Row Count", exported_row_count],
            ["Result Truncated", bool(truncated)],
        ]
    )

    add_section_header("Active Cohort Scope", ("Criterion / Value",))
    if c5 is None:
        rows.append(["Cohort State", "No active cohort state (short-circuit response)"])
    else:
        demo = c5.base_population.demographics
        age_bounds = (
            f"{demo.min_age if demo.min_age is not None else '*'} to "
            f"{demo.max_age if demo.max_age is not None else '*'}"
            if (demo.min_age is not None or demo.max_age is not None)
            else "All ages"
        )
        dw = c5.base_population.date_bounds
        date_window = (
            f"{dw.start_date or '*'} to {dw.end_date or '*'}"
            if (dw.start_date or dw.end_date)
            else "All dates"
        )
        inclusions = ", ".join(c.label for c in c5.inclusion_criteria) or "None"
        exclusions = ", ".join(c.label for c in c5.exclusion_criteria) or "None"
        arms = ", ".join(a.label for a in c5.comparison_arms) or "None"
        rows.extend(
            [
                ["Scope Summary", c5.turn_diff_summary],
                ["Observation Period Rule", c5.base_population.observation_period_rule],
                ["Age Bounds", age_bounds],
                ["Date Window", date_window],
                ["Temporal Granularity", c5.active_granularity.value],
                ["Inclusion Criteria", inclusions],
                ["Exclusion Criteria", exclusions],
                ["Comparison Arms", arms],
            ]
        )

    add_section_header("Resolved OMOP Concepts (C4)")
    bold_rows.add(len(rows) + 1)
    rows.append(
        [
            "Entity Span",
            "Concept ID",
            "Concept Name",
            "Vocabulary",
            "Domain",
            "Excluded",
            "Descendants",
            "Matched Persons",
            "Confidence",
        ]
    )
    if env.telemetry.concept_sets:
        for cs in env.telemetry.concept_sets:
            for item in cs.concepts:
                rows.append(
                    [
                        cs.entity_span,
                        item.concept_id,
                        item.concept_name,
                        item.vocabulary_id,
                        item.domain_id.value,
                        bool(item.is_excluded),
                        cs.resolved_descendant_count,
                        cs.matched_distinct_person_count,
                        cs.confidence_band.value,
                    ]
                )
    else:
        rows.append(["None", None, None, None, None, None, None, None, None])

    add_section_header("Active Guardrails & Data Quality Caveats")
    bold_rows.add(len(rows) + 1)
    rows.append(["Category", "Severity", "Title", "Plain-English Summary", "Raw Check ID / Detail"])
    presented = build_presented_caveats(env, dq_details)
    if presented:
        for cav in presented:
            raw_ref = f"[{cav.raw_id}] {cav.raw_message}" if cav.raw_id else cav.raw_message
            rows.append([cav.kind, cav.severity, cav.title, cav.plain_english, raw_ref])
    else:
        rows.append(["None", "info", "No active caveats", "No active caveats or guardrails.", ""])

    return rows, frozenset(bold_rows)


def build_turn_xlsx(
    record: StoredTurnRecord,
    *,
    manifest_id: str,
    dq_details: Sequence[DQCaveat] = (),
) -> tuple[str, bytes]:
    """Build a valid zero-dependency OOXML .xlsx workbook with Results + Verification tabs."""
    cols, data_rows, resolved_scope = extract_turn_rows(record, prefer_full=True)
    sheet1_rows: list[Sequence[Any]] = [cols, *data_rows]
    sheet2_rows, sheet2_bold = _build_verification_rows(
        record,
        manifest_id=manifest_id,
        exported_row_count=len(data_rows),
        resolved_scope=resolved_scope,
        dq_details=dq_details,
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _build_content_types_xml())
        zf.writestr("_rels/.rels", _build_root_rels_xml())
        zf.writestr("xl/workbook.xml", _build_workbook_xml())
        zf.writestr("xl/_rels/workbook.xml.rels", _build_workbook_rels_xml())
        zf.writestr("xl/styles.xml", _build_styles_xml())
        zf.writestr("xl/worksheets/sheet1.xml", _build_worksheet_xml(sheet1_rows))
        zf.writestr(
            "xl/worksheets/sheet2.xml",
            _build_worksheet_xml(sheet2_rows, bold_row_indices=sheet2_bold),
        )

    filename = sanitize_download_filename(
        f"clinicalprism_{record.session_id}_t{record.turn_seq}.xlsx"
    )
    return filename, out.getvalue()


__all__ = [
    "build_turn_csv",
    "build_turn_xlsx",
    "column_index_to_letter",
    "extract_turn_rows",
    "format_csv_cell",
    "sanitize_download_filename",
    "sanitize_spreadsheet_text",
    "strip_illegal_xml_chars",
]
