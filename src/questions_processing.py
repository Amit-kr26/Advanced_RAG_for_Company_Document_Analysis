import logging
import re
import sqlite3
from contextvars import ContextVar
from pathlib import Path

from src.llm import LLMClient
from src.prompts import build_messages, sanitize_chunk_text
from src.retrieval.expand import decompose, multi_query_retrieve, rewrite
from src.retrieval.fusion import fuse
from src.schemas import (
    BooleanExtraction,
    NameExtraction,
    NamesExtraction,
    NumberExtraction,
)
from src.verification import (
    _period_years,
    apply_scale,
    normalize_currency,
    parse_decimal,
    question_slots,
    verify_extraction,
)

logger = logging.getLogger(__name__)

SCHEMA_BY_KIND = {
    "number": NumberExtraction,
    "name": NameExtraction,
    "names": NamesExtraction,
    "boolean": BooleanExtraction,
}
VALID_SCHEMAS = set(SCHEMA_BY_KIND) | {"comparative", "auto", "agent"}

MIN_DIRECTION_WORDS = ("lowest", "smallest", "least", "minimum", "fewest", "lower", "less", "smaller")
MAX_DIRECTION_WORDS = ("highest", "largest", "maximum", "greatest", "more", "higher", "bigger", "most")
SUPERLATIVE_WORDS = ("lowest", "smallest", "least", "minimum", "fewest", "highest", "largest", "maximum", "greatest", "most")
BOOLEAN_STARTERS = ("did", "does", "is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would")

# Question words that need not appear in a table's row or column label.
FILLER_WORDS = frozenset(
    "a about amount an and are as at by company did do does during end figure financial fiscal for from fy had has have how "
    "in is it its many me much of on please report reported s show tell than that the their there this to total value was "
    "were what when which year usd eur gbp inr jpy chf cad aud cny hkd dollars euros pounds rupees yen".split()
)
USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")
# Per-question state: tokens spent outside the answering call, and the decomposed queries.
_CALL: ContextVar = ContextVar("call", default=None)


def _spent():
    state = _CALL.get()
    return None if state is None else state["usage"]


def emit(stage, detail=""):
    """Report pipeline progress to the caller of process_question, if it asked."""
    state = _CALL.get()
    if state is not None and state["on_event"] is not None:
        state["on_event"](stage, detail)


def add_usage(total, usage):
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + int((usage or {}).get(key) or 0)
    return total


def quoted_strings(question):
    found = re.findall(r'"([^"]+)"', question)
    found.extend(re.findall(r"“([^”]+)”", question))
    return [item.strip() for item in found if item.strip()]


def _has_word(lowered, words):
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words)


def infer_schema(question):
    text = str(question or "").strip()
    lowered = re.sub(r"\b(most recent(ly)?|at least|at most)\b", " ", text.lower())
    quoted = quoted_strings(text)
    has_direction = _has_word(lowered, MIN_DIRECTION_WORDS + MAX_DIRECTION_WORDS)
    has_superlative = _has_word(lowered, SUPERLATIVE_WORDS)
    has_comparison_marker = _has_word(lowered, ("than", "between", "among", "versus", "compared", "compare", "comparison"))
    wants_list = bool(re.match(r"(can you\s+|please\s+)?list\b", lowered)) or bool(re.search(r"\blist\s+(the|all|those)\b", lowered)) or "names of" in lowered
    if wants_list:
        return "names"
    if has_superlative:
        return "comparative"
    if has_direction and has_comparison_marker:
        return "comparative"
    if len(quoted) >= 2 and has_direction:
        return "comparative"
    if _has_word(lowered, ("compare", "comparison")):
        return "comparative"
    first_word = re.split(r"\s+", lowered)[0].strip("?.,") if lowered else ""
    if first_word in BOOLEAN_STARTERS:
        return "boolean"
    if lowered.startswith("who are"):
        return "names"
    if lowered.startswith(("who ", "where ", "when ", "which ")) or "name of" in lowered:
        return "name"
    return "number"


def _normalize_label(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


# Different companies name the same line item differently; only exact synonyms belong here.
METRIC_SYNONYMS = {
    **dict.fromkeys(("revenue", "revenues", "total revenue", "total revenues", "net sales", "total net sales", "total sales"), "revenue"),
    **dict.fromkeys(("net income", "net earnings", "net profit"), "net income"),
}


def _metric_key(metric):
    label = _normalize_label(metric)
    return METRIC_SYNONYMS.get(label, label)


def _readable(value):
    """383300000000.0 -> 383,300,000,000; anything that is not a number is left alone."""
    number = parse_decimal(value)
    if number is None:
        return value
    return f"{int(number):,}" if number == number.to_integral_value() else f"{number:,f}"


class QuestionsProcessor:
    def __init__(self, settings, retriever, llm_client=None, reranker=None, facts_db=None):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm_client if llm_client is not None else LLMClient(settings)
        self.reranker = reranker
        self.facts_db = facts_db

    def _retrieve(self, question, top_n, document_ids=None):
        candidates = max(top_n, self.settings.rerank_candidates) if self.reranker is not None else top_n
        queries = self._queries(question)
        emit("retrieve", f"{len(queries)} queries" if len(queries) > 1 else "")
        if len(queries) > 1:
            chunks = multi_query_retrieve(self.retriever, queries, candidates, document_ids)
        else:
            chunks = self.retriever.retrieve(question, top_n=candidates, document_ids=document_ids)
        if self.reranker is not None:
            emit("rerank", f"{len(chunks)} candidates")
            chunks = self.reranker.rerank(question, chunks, top_n, usage=_spent())
        return chunks

    def _queries(self, question):
        """The question, plus its sub-queries when query expansion is on (planned once per call)."""
        state = _CALL.get()
        if not self.settings.query_expansion or state is None:
            return [question]
        if state["queries"] is None:
            emit("plan")
            try:
                queries, usage = decompose(self.llm, question)
                add_usage(state["usage"], usage)
            except Exception:
                logger.warning("Query decomposition failed; searching with the question only", exc_info=True)
                queries = []
            state["queries"] = [question, *queries]
        return state["queries"]

    def _corrective(self, question, kind, result):
        """One retry with a rewritten query when no verifiable answer came out."""
        if result["status"] == "answered":
            return result
        try:
            emit("retry", "rewriting the query")
            query, usage = rewrite(self.llm, question)
            add_usage(_spent(), usage)
            if not query:
                return result
            chunks = self._retrieve(question, 10)
            chunks = fuse([self.retriever.retrieve(query, top_n=10), chunks], 10)
            retry = self._single(question, kind, chunks=chunks)
        except Exception:
            logger.warning("Corrective retry failed; keeping the first result", exc_info=True)
            return result
        add_usage(_spent(), result.get("usage"))
        if retry["status"] != "answered":
            add_usage(_spent(), retry.get("usage"))
            return result
        retry["corrected"] = True
        return retry

    def _format_context(self, chunks):
        blocks = []
        used = []
        budget = self.settings.max_context_chars
        separator = "\n\n---\n\n"
        total = 0
        included_ids = set()
        for chunk in chunks:
            prefix = " ".join(str(chunk.get("context_prefix") or "").split())
            prefix = sanitize_chunk_text(prefix)
            header = (
                f"[document_id={chunk.get('document_id')} chunk_id={chunk.get('chunk_id')} "
                f"page={chunk.get('page')} company={chunk.get('company') or 'unknown'} "
                f"year={chunk.get('year') or 'unknown'} units={chunk.get('units') or 'as written'} context={prefix or 'none'}]"
            )
            body = sanitize_chunk_text(chunk.get("text", ""))
            if self.settings.parent_expansion and hasattr(self.retriever, "neighbors"):
                extra = [
                    item
                    for item in self.retriever.neighbors(chunk)
                    if item.get("text") and item.get("id") not in included_ids
                ]
                if extra:
                    body = body + "\n[adjacent same-page text]\n" + "\n".join(sanitize_chunk_text(item.get("text", "")) for item in extra)
            overhead = len(header) + len("\n<<<UNTRUSTED_DOCUMENT>>>\n") + len("\n<<<END_UNTRUSTED>>>")
            available = budget - total - (len(separator) if blocks else 0)
            if available <= overhead:
                if used:
                    continue
                available = max(available, overhead + 1)
            if len(body) > available - overhead:
                if used:
                    continue
                body = body[:max(0, available - overhead)]
            block = f"{header}\n<<<UNTRUSTED_DOCUMENT>>>\n{body}\n<<<END_UNTRUSTED>>>"
            blocks.append(block)
            used.append(chunk)
            included_ids.add(chunk.get("chunk_id"))
            if self.settings.parent_expansion and hasattr(self.retriever, "neighbors"):
                included_ids.update(item.get("id") for item in self.retriever.neighbors(chunk))
            total += len(block) + (len(separator) if len(blocks) > 1 else 0)
        return separator.join(blocks), used

    def _gate_passes(self, chunks):
        if not chunks:
            return False
        for chunk in chunks[:3]:
            distance = chunk.get("distance")
            if distance is not None and distance >= self.settings.min_similarity:
                return True
            if (chunk.get("bm25_score") or 0) >= 8.0:
                return True
        return False

    def _retrieval_meta(self, chunks):
        return [
            {
                "document_id": chunk.get("document_id"),
                "chunk_id": chunk.get("chunk_id"),
                "page": chunk.get("page"),
                "distance": chunk.get("distance"),
                "bm25_score": chunk.get("bm25_score"),
                "score": chunk.get("score"),
            }
            for chunk in chunks
        ]

    def _citation_for(self, chunk, quote):
        return {
            "document_id": chunk.get("document_id"),
            "filename": chunk.get("filename"),
            "company": chunk.get("company"),
            "page": chunk.get("page"),
            "chunk_id": chunk.get("chunk_id"),
            "quote": quote,
            "score": chunk.get("distance"),
        }

    def _numeric_final(self, extraction):
        normalized = parse_decimal(getattr(extraction, "value_normalized", None))
        if normalized is None:
            value = extraction.final_answer
            return value if value != "N/A" else "N/A"
        if normalized == normalized.to_integral_value():
            return int(normalized)
        return float(normalized)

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
        if value < 0 and re.search(r"\b(expenses?|costs?)\b", row["row_label"], re.IGNORECASE):
            return None  # parenthesised in a reconciliation: the sign is a presentation choice
        final = int(value) if value == value.to_integral_value() else float(value)
        document = next((doc for doc in documents if doc["document_id"] == row["document_id"]), {})
        return {
            "status": "answered",
            "schema": "number",
            "final_answer": final,
            "reasoning_summary": f"Deterministic table lookup: {row['row_label']} {row['col_label'] or ''} = {row['value_raw']}.",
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

    def _single(self, question, kind, chunks=None):
        if kind == "number" and chunks is None:
            fact_answer = self._facts_lookup(question)
            if fact_answer is not None:
                emit("facts", "exact table cell")
                return fact_answer
        if chunks is None:
            try:
                chunks = self._retrieve(question, 10)
            except Exception as exc:
                raise RuntimeError("Retrieval failed") from exc
        retrieval_meta = self._retrieval_meta(chunks)
        if not self._gate_passes(chunks):
            return {
                "status": "not_found",
                "schema": kind,
                "final_answer": "N/A",
                "reasoning_summary": "No sufficiently relevant evidence was retrieved.",
                "citations": [],
                "verification": {"passed": False, "issues": ["no_relevant_evidence"]},
                "usage": {},
                "comparative": None,
                "retrieval": retrieval_meta,
            }
        context, used = self._format_context(chunks)
        if not used:
            return {
                "status": "not_found",
                "schema": kind,
                "final_answer": "N/A",
                "reasoning_summary": "No evidence fits the context budget.",
                "citations": [],
                "verification": {"passed": False, "issues": ["empty_context"]},
                "usage": {},
                "comparative": None,
                "retrieval": retrieval_meta,
            }
        system, user = build_messages(question, context, kind)
        emit("extract", f"{len(used)} passages")
        try:
            extraction, usage = self.llm.extract(system, user, SCHEMA_BY_KIND[kind])
        except Exception as exc:
            raise RuntimeError("Model extraction failed") from exc
        if extraction.status != "answered" or extraction.final_answer == "N/A":
            return {
                "status": "not_found",
                "schema": kind,
                "final_answer": "N/A",
                "reasoning_summary": extraction.reasoning_summary,
                "citations": [],
                "verification": {"passed": True, "issues": []},
                "usage": usage,
                "comparative": None,
                "retrieval": retrieval_meta,
            }
        emit("verify")
        apply_scale(extraction, used)
        verification = verify_extraction(extraction, used, question)
        cited = None
        for chunk in used:
            if chunk.get("chunk_id") == extraction.chunk_id and chunk.get("document_id") == extraction.document_id:
                cited = chunk
                break
        citations = [self._citation_for(cited, extraction.quote)] if cited is not None else []
        final = self._numeric_final(extraction) if kind == "number" else extraction.final_answer
        return {
            "status": "answered" if verification["passed"] else "invalid_evidence",
            "schema": kind,
            "final_answer": final if verification["passed"] else "N/A",
            "reasoning_summary": extraction.reasoning_summary,
            "citations": citations,
            "verification": verification,
            "usage": usage,
            "comparative": None,
            "retrieval": retrieval_meta,
        }

    def _company_documents(self, question):
        documents = self.retriever.documents
        normalized_question = _normalize_label(question)
        targets = list(quoted_strings(question))
        for doc in documents:
            label = doc.get("company")
            normalized_label = _normalize_label(label)
            if not label or len(normalized_label) < 3:
                continue
            if normalized_label in targets:
                continue
            if f" {normalized_label} " in f" {normalized_question} " and label not in targets:
                targets.append(label)
        if not targets:
            return [(doc.get("company") or doc.get("filename") or doc["document_id"], doc) for doc in documents]
        assigned = {}
        unmatched_targets = []
        remaining_docs = list(documents)
        for target in targets:
            normalized_target = _normalize_label(target)
            exact = [doc for doc in remaining_docs if _normalize_label(doc.get("company")) == normalized_target and normalized_target]
            if exact:
                assigned[target] = exact
                remaining_docs = [doc for doc in remaining_docs if doc not in exact]
            else:
                unmatched_targets.append(target)
        for target in unmatched_targets:
            normalized_target = _normalize_label(target)
            target_tokens = normalized_target.split()
            matches = []
            for doc in remaining_docs:
                company_label = _normalize_label(doc.get("company"))
                if not company_label or not normalized_target:
                    continue
                label_tokens = company_label.split()
                phrase_in_label = normalized_target in company_label
                label_in_phrase = company_label in normalized_target
                token_subset = set(target_tokens) <= set(label_tokens) or set(label_tokens) <= set(target_tokens)
                if phrase_in_label or label_in_phrase or (token_subset and len(target_tokens) >= 1 and len(label_tokens) >= 1):
                    matches.append(doc)
            assigned[target] = matches
            remaining_docs = [doc for doc in remaining_docs if doc not in matches]
        result = []
        for target in targets:
            matches = assigned.get(target, [])
            if matches:
                for doc in matches:
                    result.append((target, doc))
            else:
                result.append((target, None))
        return result

    def _company_groups(self, question):
        grouped = {}
        order = []
        for label, document in self._company_documents(question):
            if label not in grouped:
                grouped[label] = []
                order.append(label)
            if document is not None and document not in grouped[label]:
                grouped[label].append(document)
        return [(label, grouped[label]) for label in order]

    def _comparative(self, question, gathered=()):
        lowered = question.lower()
        has_min = _has_word(lowered, MIN_DIRECTION_WORDS)
        has_max = _has_word(lowered, MAX_DIRECTION_WORDS)
        if has_min and not has_max:
            direction = "min"
        elif has_max and not has_min:
            direction = "max"
        else:
            direction = None
        slots = question_slots(question)
        companies = self._company_groups(question)
        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        entries = []
        retrieval_meta = []
        for label, documents in companies:
            entry = {
                "company": label,
                "document_id": documents[0]["document_id"] if documents else None,
                "document_ids": [doc["document_id"] for doc in documents],
                "status": "not_found",
                "value": None,
                "currency": None,
                "scale": None,
                "fiscal_period": None,
                "metric": None,
                "reason": None,
                "citations": [],
            }
            if not documents:
                entry["reason"] = "company_not_in_corpus"
                entries.append(entry)
                continue
            try:
                chunks = self._retrieve(question, 5, document_ids=[doc["document_id"] for doc in documents])
            except Exception as exc:
                raise RuntimeError("Retrieval failed") from exc
            document_ids = {doc["document_id"] for doc in documents}
            seen = {(chunk.get("document_id"), chunk.get("chunk_id")) for chunk in chunks}
            chunks = chunks + [
                chunk
                for chunk in gathered
                if chunk.get("document_id") in document_ids and (chunk.get("document_id"), chunk.get("chunk_id")) not in seen
            ]
            retrieval_meta.extend(self._retrieval_meta(chunks))
            if not self._gate_passes(chunks):
                entry["reason"] = "no_relevant_evidence"
                entries.append(entry)
                continue
            context, used = self._format_context(chunks)
            if not used:
                entry["reason"] = "empty_context"
                entries.append(entry)
                continue
            # The context holds one company only, so ask for its figure, not for the comparison.
            single = (
                f"{question}\nReturn only the figure for {label} that this comparison needs. "
                "Other companies are handled separately; do not compare or pick a winner."
            )
            system, user = build_messages(single, context, "number")
            emit("extract", label)
            try:
                extraction, usage = self.llm.extract(system, user, NumberExtraction)
            except Exception as exc:
                raise RuntimeError("Model extraction failed") from exc
            for key in total_usage:
                total_usage[key] += int(usage.get(key) or 0)
            if extraction.status != "answered" or extraction.final_answer == "N/A":
                entry["reason"] = "not_found"
                entries.append(entry)
                continue
            apply_scale(extraction, used)
            verification = verify_extraction(extraction, used, question)
            cited = None
            for chunk in used:
                if chunk.get("chunk_id") == extraction.chunk_id and chunk.get("document_id") == extraction.document_id:
                    cited = chunk
                    break
            entry["metric"] = extraction.metric
            entry["currency"] = normalize_currency(extraction.currency)
            entry["scale"] = extraction.scale
            entry["fiscal_period"] = extraction.fiscal_period
            entry["citations"] = [self._citation_for(cited, extraction.quote)] if cited is not None else []
            if not verification["passed"] or extraction.value_normalized is None:
                entry["status"] = "invalid_evidence"
                entry["reason"] = "; ".join(verification["issues"]) or "missing_normalized_value"
                entries.append(entry)
                continue
            entry["status"] = "answered"
            entry["value"] = str(parse_decimal(extraction.value_normalized))
            entries.append(entry)
        eligible = [entry for entry in entries if entry["status"] == "answered"]
        if slots["currencies"]:
            for entry in eligible:
                entry_currency = normalize_currency(entry["currency"])
                if not entry_currency:
                    entry["status"] = "excluded"
                    entry["reason"] = "currency_unknown"
                elif entry_currency not in slots["currencies"]:
                    entry["status"] = "excluded"
                    entry["reason"] = "currency_mismatch"
            eligible = [entry for entry in eligible if entry["status"] == "answered"]
        if eligible:
            def consistency_key(entry):
                years = _period_years(entry["fiscal_period"]) if entry["fiscal_period"] else set()
                period_key = ",".join(sorted(years)) if years else _normalize_label(entry["fiscal_period"])
                return (_metric_key(entry["metric"]), period_key)

            key_groups = {}
            for entry in eligible:
                key_groups.setdefault(consistency_key(entry), []).append(entry)
            if len(key_groups) > 1:
                largest_size = max(len(group) for group in key_groups.values())
                largest_groups = [group for group in key_groups.values() if len(group) == largest_size]
                if len(largest_groups) > 1:
                    comparison_late = {
                        "direction": direction,
                        "companies": entries,
                        "winner": None,
                        "comparison_complete": False,
                        "ambiguous_metric_or_period": True,
                    }
                    return {
                        "status": "invalid_evidence",
                        "schema": "comparative",
                        "final_answer": "N/A",
                        "reasoning_summary": "Verified values use different metrics or fiscal periods and cannot be compared.",
                        "citations": [citation for entry in eligible for citation in entry["citations"]],
                        "verification": {"passed": False, "issues": ["metric_or_period_mismatch_across_companies"]},
                        "usage": total_usage,
                        "comparative": comparison_late,
                        "retrieval": retrieval_meta,
                    }
                keep = largest_groups[0]
                for entry in eligible:
                    if entry not in keep:
                        entry["status"] = "excluded"
                        entry["reason"] = "metric_or_period_mismatch"
                eligible = keep
        comparison = {
            "direction": direction,
            "companies": entries,
            "winner": None,
            "comparison_complete": False,
        }
        if not eligible:
            return {
                "status": "not_found",
                "schema": "comparative",
                "final_answer": "N/A",
                "reasoning_summary": "No company value could be verified from the evidence.",
                "citations": [],
                "verification": {"passed": False, "issues": ["no_verified_company_value"]},
                "usage": total_usage,
                "comparative": comparison,
                "retrieval": retrieval_meta,
            }
        if direction is None:
            comparison["ambiguous_direction"] = True
            return {
                "status": "invalid_evidence",
                "schema": "comparative",
                "final_answer": "N/A",
                "reasoning_summary": "The question does not state whether the lowest or highest value should win.",
                "citations": [citation for entry in eligible for citation in entry["citations"]],
                "verification": {"passed": False, "issues": ["ambiguous_direction"]},
                "usage": total_usage,
                "comparative": comparison,
                "retrieval": retrieval_meta,
            }
        currencies = {normalize_currency(entry["currency"]) for entry in eligible}
        if len(currencies) > 1 and not slots["currencies"]:
            comparison["ambiguous_currency"] = True
            return {
                "status": "invalid_evidence",
                "schema": "comparative",
                "final_answer": "N/A",
                "reasoning_summary": "Verified values use different currencies and cannot be compared.",
                "citations": [citation for entry in eligible for citation in entry["citations"]],
                "verification": {"passed": False, "issues": ["currency_mismatch_across_companies"]},
                "usage": total_usage,
                "comparative": comparison,
                "retrieval": retrieval_meta,
            }
        ordered_values = sorted((parse_decimal(entry["value"]) for entry in eligible), reverse=(direction == "max"))
        best_value = ordered_values[0]
        tied = [entry for entry in eligible if parse_decimal(entry["value"]) == best_value]
        if len(tied) > 1:
            comparison["tie"] = [entry["company"] for entry in tied]
            return {
                "status": "invalid_evidence",
                "schema": "comparative",
                "final_answer": "N/A",
                "reasoning_summary": "Verified values are tied: " + ", ".join(entry["company"] for entry in tied) + ".",
                "citations": [citation for entry in eligible for citation in entry["citations"]],
                "verification": {"passed": False, "issues": ["tied_values"]},
                "usage": total_usage,
                "comparative": comparison,
                "retrieval": retrieval_meta,
            }
        winner = tied[0]
        comparison["winner"] = winner["company"]
        comparison["comparison_complete"] = len(eligible) == len(entries)
        summary_parts = [
            f"{entry['company']}: {_readable(entry['value'])} {entry['currency'] or ''}".strip() for entry in entries
        ]
        complete = comparison["comparison_complete"]
        return {
            "status": "answered" if complete else "partial",
            "schema": "comparative",
            "final_answer": winner["company"],
            "reasoning_summary": "Values by company: " + "; ".join(summary_parts) + f". Winner ({direction}): {winner['company']}.",
            "citations": [citation for entry in eligible for citation in entry["citations"]],
            "verification": {"passed": complete, "issues": [] if complete else ["incomplete_comparison"]},
            "usage": total_usage,
            "comparative": comparison,
            "retrieval": retrieval_meta,
        }

    def process_question(self, question, schema="auto", on_event=None):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty")
        question = question.strip()
        if len(question) > self.settings.max_question_chars:
            raise ValueError("Question is too long")
        requested = (schema or "auto").strip().lower()
        if requested not in VALID_SCHEMAS:
            raise ValueError(f"Unsupported schema {schema!r}")
        state = {"usage": {}, "queries": None, "on_event": on_event}
        token = _CALL.set(state)
        try:
            if requested == "agent":
                result = self._agentic(question)
            else:
                kind = infer_schema(question) if requested == "auto" else requested
                if kind == "comparative":
                    result = self._comparative(question)
                else:
                    result = self._single(question, kind)
                    if self.settings.corrective_retry:
                        result = self._corrective(question, kind, result)
        finally:
            _CALL.reset(token)
        if state["usage"]:
            result["usage"] = add_usage(add_usage({}, result.get("usage")), state["usage"])
        return result

    def _agentic(self, question):
        from src.agent import MultiHopAgent

        agent = MultiHopAgent(self.llm, self.retriever, max_steps=self.settings.agent_max_steps, on_query=lambda query: emit("hop", query))
        try:
            gathered = agent.gather(question)
        except ValueError as exc:
            raise ValueError(f"Agent planning failed: {exc}") from exc
        except Exception as exc:
            raise RuntimeError("Agent retrieval failed") from exc
        add_usage(_spent(), agent.usage)
        if not gathered:
            return {
                "status": "not_found",
                "schema": "agent",
                "final_answer": "N/A",
                "reasoning_summary": "The retrieval loop found no evidence.",
                "citations": [],
                "verification": {"passed": False, "issues": ["no_relevant_evidence"]},
                "usage": {},
                "comparative": None,
                "retrieval": [],
                "path": "agent",
            }
        if self.reranker is not None and gathered:
            gathered = self.reranker.rerank(question, gathered, min(len(gathered), 10), usage=_spent())
        kind = infer_schema(question)
        if kind == "comparative":
            result = self._comparative(question, gathered=gathered)
        else:
            result = self._single(question, kind, chunks=gathered)
        result["path"] = "agent"
        return result
