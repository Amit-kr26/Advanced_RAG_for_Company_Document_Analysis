"""Answer straight from an extracted table cell when the question is unambiguous."""

import logging
import re
import sqlite3
from pathlib import Path

from src.question_rules import FILLER_WORDS, _normalize_label, quoted_strings
from src.verification import normalize_currency, parse_decimal, question_slots

logger = logging.getLogger(__name__)


class FactsLookup:
    def _facts_lookup(self, question):
        if not self.facts_db or not Path(self.facts_db).exists():
            return None
        from urllib.parse import quote

        lowered = _normalize_label(question)
        question_tokens = set(lowered.split())
        slots = question_slots(question)
        years = slots["years"]
        documents = self.retriever.documents
        named_ids = set()
        for document in documents:
            label = _normalize_label(document.get("company"))
            if label and label in lowered:
                named_ids.add(document["document_id"])
        for target in quoted_strings(question):
            normalized = _normalize_label(target)
            if not normalized:
                continue
            matching = {
                document["document_id"]
                for document in documents
                if _normalize_label(document.get("company"))
                and (
                    normalized in _normalize_label(document["company"])
                    or _normalize_label(document["company"]) in normalized
                )
            }
            if matching:
                named_ids |= matching
            else:
                return None
        try:
            connection = sqlite3.connect(f"file:{quote(str(Path(self.facts_db).resolve()))}?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute(
                    "SELECT document_id, company, doc_year, page, table_id, row_label, col_label, value_raw, value_num, currency FROM facts"
                ).fetchall()
            finally:
                connection.close()
        except sqlite3.Error:
            logger.warning("Facts database unreadable; falling back to RAG", exc_info=True)
            return None
        candidates = []
        for row in rows:
            if named_ids and row["document_id"] not in named_ids:
                continue
            row_tokens = set(_normalize_label(row["row_label"]).split())
            if not any(not token.isdigit() for token in row_tokens):
                continue
            coverage = len(row_tokens & question_tokens) / len(row_tokens)
            if coverage < 0.8:
                continue
            col_tokens = set(_normalize_label(row["col_label"]).split())
            col_coverage = len(col_tokens & question_tokens) / len(col_tokens) if col_tokens else 0.0
            # Every meaningful question word must be explained by the cell's labels or its company,
            # so "deferred revenue" never matches a plain "Revenue" row.
            company_tokens = set(_normalize_label(row["company"]).split())
            unexplained = question_tokens - FILLER_WORDS - row_tokens - col_tokens - company_tokens - years
            if unexplained:
                continue
            if re.search(r"change|\bvs\b|%", row["col_label"] or "", re.IGNORECASE):
                continue  # a year-on-year change column, not the figure itself
            if years:
                col_years = set(re.findall(r"(?:19|20)\d{2}", row["col_label"] or ""))
                if col_years:
                    if not (col_years & years):
                        continue
                elif row["doc_year"] is not None and str(row["doc_year"]) not in years:
                    continue
            if slots["currencies"]:
                row_currency = normalize_currency(row["currency"])
                if row_currency is None or row_currency not in slots["currencies"]:
                    continue
            candidates.append((coverage, col_coverage, len(row_tokens), row))
        # A column headed with the asked year beats one where the year is only implied by the filing.
        dated = [entry for entry in candidates if years & set(re.findall(r"(?:19|20)\d{2}", entry[3]["col_label"] or ""))]
        candidates = dated or candidates
        if not candidates:
            return None
        # A tidier column header must not outrank another table that disagrees: among the
        # best-matching row labels, every candidate has to hold the same value.
        best_key = max((coverage, length) for coverage, _col, length, _row in candidates)
        best = [row for coverage, _col, length, row in candidates if (coverage, length) == best_key]
        distinct_values = {row["value_num"] for row in best}
        if len(distinct_values) != 1:
            return None
        row = best[0]
        value = parse_decimal(row["value_num"])
        if value is None or not value.is_finite():
            return None
        if value < 0 and not re.search(r"\bloss", f"{row['row_label']} {question}", re.IGNORECASE):
            # Usually a cash-flow adjustment or a reconciliation line, where the sign is presentation: leave it to retrieval.
            return None
        final = int(value) if value == value.to_integral_value() else float(value)
        document = next((doc for doc in documents if doc["document_id"] == row["document_id"]), {})
        return {
            "status": "answered",
            "schema": "number",
            "final_answer": final,
            "reasoning_summary": f"Read from the table row “{row['row_label']}”, without calling the model. As printed: {row['value_raw']}.",
            "citations": [
                {
                    "document_id": row["document_id"],
                    "filename": document.get("filename"),
                    "company": row["company"],
                    "page": row["page"],
                    "chunk_id": f"facts-{row['table_id']}",
                    "quote": f"{row['row_label']} {row['col_label'] or ''}: {row['value_raw']}",
                    "score": None,
                }
            ],
            "verification": {"passed": True, "issues": [], "method": "facts_sql"},
            "usage": {},
            "comparative": None,
            "retrieval": [],
            "path": "facts_sql",
        }
