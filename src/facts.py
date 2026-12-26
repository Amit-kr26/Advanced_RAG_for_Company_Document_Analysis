import json
import logging
import os
import re
import sqlite3
from decimal import Decimal
from pathlib import Path

from src.verification import (
    CURRENCY_PATTERN,
    SHARE_COUNT_LABEL,
    UNSCALED_LABEL,
    parse_decimal,
    scale_factor,
)

logger = logging.getLogger(__name__)

# Only unit captions ("in millions", "($ thousands)"), not prose such as "thousands of staff".
SCALE_PATTERN = re.compile(
    r"(?:\bin\s+(?:(?:u\.?s\.?\s*)?dollars?\s+in\s+|[$€£₹¥]\s*)?|\(\s*[$€£₹¥]?\s*|[$€£₹¥]\s*)(thousands|millions|billions|trillions)\b",
    re.IGNORECASE,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    company TEXT,
    doc_year INTEGER,
    page INTEGER,
    table_id TEXT,
    row_label TEXT NOT NULL,
    col_label TEXT,
    value_raw TEXT NOT NULL,
    value_num TEXT,
    currency TEXT,
    unit TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_document ON facts(document_id);
CREATE INDEX IF NOT EXISTS idx_facts_row_label ON facts(row_label);
"""


def _cells(row):
    result = []
    for cell in row or []:
        if isinstance(cell, dict):
            result.append(str(cell.get("text") or "").strip())
        else:
            result.append(str(cell or "").strip())
    return result


def table_unit(context):
    match = SCALE_PATTERN.search(context or "")
    if not match:
        return Decimal(1), None
    word = match.group(1).lower()
    return scale_factor(word), word


def table_currency(context):
    match = CURRENCY_PATTERN.search(context or "")
    if match:
        return match.group(1).upper()
    for symbol, code in (("$", "USD"), ("€", "EUR"), ("£", "GBP"), ("₹", "INR"), ("¥", "JPY")):
        if symbol in (context or ""):
            return code
    return None


def _header_depth(grid):
    """Leading rows Docling marked as column headers (filings often stack two or three)."""
    depth = 0
    for row in grid:
        filled = [cell for cell in row if isinstance(cell, dict) and str(cell.get("text") or "").strip()]
        if not filled or not all(cell.get("column_header") for cell in filled):
            break
        depth += 1
    return depth


def table_rows(table):
    grid = (((table.get("json") or {}).get("data") or {}).get("grid")) or []
    depth = min(_header_depth(grid), max(len(grid) - 1, 0)) or 1
    rows = [_cells(row) for row in grid]
    header = [
        " ".join(dict.fromkeys(row[column] for row in rows[:depth] if column < len(row) and row[column]))
        for column in range(max((len(row) for row in rows), default=0))
    ]
    body = [row for row in rows[depth:] if any(cell for cell in row)]
    if not body:
        return []
    extracted = []
    for row in body:
        row_label = next((cell for cell in row if cell and parse_decimal(cell) is None), row[0] if row else "")
        if not row_label:
            continue
        for column, cell in enumerate(row):
            if column == 0 or not cell:
                continue
            value = parse_decimal(cell)
            if value is None or not value.is_finite():
                continue
            col_label = header[column].strip() if column < len(header) else ""
            extracted.append((row_label, col_label, cell, value))
    return extracted


def _page_texts(report, merged_path):
    """Page text (where captions live) is produced by the merge step, not by the parser."""
    if merged_path is None or not merged_path.exists():
        return {}
    with open(merged_path, encoding="utf-8") as handle:
        merged = json.load(handle)
    pages = (merged.get("content") or {}).get("pages") or []
    return {page["page"]: str(page.get("text") or "") for page in pages if page.get("page") is not None}


def build_facts(parsed_dir, documents, db_path, merged_dir=None):
    parsed_dir = Path(parsed_dir)
    db_path = Path(db_path)
    documents_by_id = {document["document_id"]: document for document in documents}
    report_paths = sorted(parsed_dir.glob("*.json"))
    if not report_paths:
        raise ValueError(f"No parsed reports found in {parsed_dir}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.parent / f".{db_path.name}.{os.getpid()}.tmp"
    if tmp_path.exists():
        tmp_path.unlink()
    connection = sqlite3.connect(str(tmp_path))
    count = 0
    try:
        connection.executescript(SCHEMA)
        for report_path in report_paths:
            document_id = report_path.stem
            document = documents_by_id.get(document_id)
            if document is None:
                logger.warning("No document metadata for %s; skipping facts", report_path.name)
                continue
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
            page_texts = _page_texts(report, Path(merged_dir) / report_path.name if merged_dir else None)
            for table in report.get("tables") or []:
                if not isinstance(table, dict):
                    continue
                context = str(table.get("markdown") or "") + "\n" + page_texts.get(table.get("page"), "")
                factor, unit = table_unit(context)
                currency = table_currency(context)
                for row_label, col_label, value_raw, value in table_rows(table):
                    label = f"{row_label} {col_label}"
                    row_unit = unit
                    # "Gross margin" is money; a margin written with decimals is a percentage.
                    ratio = "margin" in label.lower() and "." in value_raw
                    if ratio or UNSCALED_LABEL.search(label) or "%" in value_raw:
                        scaled, row_unit = value, None
                    elif SHARE_COUNT_LABEL.search(label) and unit:
                        # Share counts often use a different scale than the caption; let RAG read them.
                        continue
                    else:
                        scaled = value * factor
                    connection.execute(
                        "INSERT INTO facts (document_id, company, doc_year, page, table_id, row_label, col_label, value_raw, value_num, currency, unit) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            document_id,
                            document.get("company"),
                            document.get("year"),
                            table.get("page"),
                            str(table.get("table_id")),
                            row_label,
                            col_label,
                            value_raw,
                            str(scaled),
                            currency,
                            row_unit,
                        ),
                    )
                    count += 1
        connection.commit()
    finally:
        connection.close()
    os.replace(tmp_path, db_path)
    logger.info("Extracted %d facts into %s", count, db_path)
    return count
