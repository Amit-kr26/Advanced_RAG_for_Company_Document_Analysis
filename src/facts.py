import json
import logging
import sqlite3
from pathlib import Path

from src.verification import parse_decimal

logger = logging.getLogger(__name__)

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


def table_rows(table):
    grid = (((table.get("json") or {}).get("data") or {}).get("grid")) or []
    rows = [_cells(row) for row in grid]
    rows = [row for row in rows if any(cell for cell in row)]
    if len(rows) < 2:
        return []
    header = rows[0]
    extracted = []
    for row in rows[1:]:
        row_label = next((cell for cell in row if cell and parse_decimal(cell) is None), row[0] if row else "")
        if not row_label:
            continue
        for column, cell in enumerate(row):
            if column == 0 or not cell:
                continue
            value = parse_decimal(cell)
            if value is None:
                continue
            col_label = header[column] if column < len(header) else ""
            if not col_label or parse_decimal(col_label) is not None and len(col_label.strip()) == 0:
                col_label = ""
            extracted.append((row_label, col_label, cell, str(value)))
    return extracted


def build_facts(parsed_dir, documents, db_path):
    parsed_dir = Path(parsed_dir)
    db_path = Path(db_path)
    documents_by_id = {document["document_id"]: document for document in documents}
    report_paths = sorted(parsed_dir.glob("*.json"))
    if not report_paths:
        raise ValueError(f"No parsed reports found in {parsed_dir}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    connection = sqlite3.connect(str(db_path))
    count = 0
    try:
        connection.executescript(SCHEMA)
        for report_path in report_paths:
            document_id = report_path.stem
            document = documents_by_id.get(document_id)
            if document is None:
                logger.warning("No document metadata for %s; skipping facts", report_path.name)
                continue
            with open(report_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            for table in report.get("tables") or []:
                if not isinstance(table, dict):
                    continue
                for row_label, col_label, value_raw, value_num in table_rows(table):
                    connection.execute(
                        "INSERT INTO facts (document_id, company, doc_year, page, table_id, row_label, col_label, value_raw, value_num) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            document_id,
                            document.get("company"),
                            document.get("year"),
                            table.get("page"),
                            str(table.get("table_id")),
                            row_label,
                            col_label,
                            value_raw,
                            value_num,
                        ),
                    )
                    count += 1
        connection.commit()
    finally:
        connection.close()
    logger.info("Extracted %d facts into %s", count, db_path)
    return count
