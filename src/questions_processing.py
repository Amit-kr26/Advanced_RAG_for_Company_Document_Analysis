import re

from src.llm import LLMClient
from src.prompts import build_messages
from src.schemas import BooleanExtraction, NameExtraction, NamesExtraction, NumberExtraction
from src.verification import parse_decimal, question_slots, verify_extraction

SCHEMA_BY_KIND = {
    "number": NumberExtraction,
    "name": NameExtraction,
    "names": NamesExtraction,
    "boolean": BooleanExtraction,
}
VALID_SCHEMAS = set(SCHEMA_BY_KIND) | {"comparative", "auto"}

MIN_DIRECTION_WORDS = ("lowest", "smallest", "least", "minimum", "fewest", "lower", "less", "smaller")
MAX_DIRECTION_WORDS = ("highest", "largest", "maximum", "greatest", "more", "higher", "bigger", "most")
BOOLEAN_STARTERS = ("did", "does", "is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would")


def quoted_strings(question):
    found = re.findall(r'"([^"]+)"', question)
    found.extend(re.findall(r"“([^”]+)”", question))
    return [item.strip() for item in found if item.strip()]


def _has_word(lowered, words):
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words)


def infer_schema(question):
    text = str(question or "").strip()
    lowered = text.lower()
    quoted = quoted_strings(text)
    has_direction = _has_word(lowered, MIN_DIRECTION_WORDS + MAX_DIRECTION_WORDS)
    has_comparison_marker = _has_word(lowered, ("than", "between", "among", "versus", "compared"))
    if len(quoted) >= 2 and has_direction:
        return "comparative"
    first_word = re.split(r"\s+", lowered)[0].strip("?.,") if lowered else ""
    if first_word in BOOLEAN_STARTERS:
        return "boolean"
    if len(quoted) >= 2 or (has_direction and has_comparison_marker) or " compared " in f" {lowered} ":
        return "comparative"
    if _has_word(lowered, ("list",)) or "names of" in lowered or lowered.startswith("who are"):
        return "names"
    if lowered.startswith("who ") or "name of" in lowered:
        return "name"
    return "number"


def _normalize_label(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def sanitize_chunk_text(text):
    cleaned = str(text or "")
    cleaned = cleaned.replace("<<<END_UNTRUSTED>>>", "").replace("<<<UNTRUSTED_DOCUMENT>>>", "")
    cleaned = cleaned.replace('"""', '" "')
    return cleaned


class QuestionsProcessor:
    def __init__(self, settings, retriever, llm_client=None):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm_client if llm_client is not None else LLMClient(settings)

    def _format_context(self, chunks):
        blocks = []
        used = []
        budget = self.settings.max_context_chars
        for chunk in chunks:
            header = (
                f"[document_id={chunk.get('document_id')} chunk_id={chunk.get('chunk_id')} "
                f"page={chunk.get('page')} company={chunk.get('company') or 'unknown'}]"
            )
            body = sanitize_chunk_text(chunk.get("text", ""))
            block = f"{header}\n<<<UNTRUSTED_DOCUMENT>>>\n{body}\n<<<END_UNTRUSTED>>>"
            if len(block) > budget:
                if used:
                    continue
                block = block[:budget]
            if sum(len(item) for item in blocks) + len(block) > budget and blocks:
                continue
            blocks.append(block)
            used.append(chunk)
        separator = "\n\n---\n\n"
        return separator.join(blocks), used

    def _gate_passes(self, chunks):
        if not chunks:
            return False
        for chunk in chunks:
            distance = chunk.get("distance")
            if distance is not None and distance >= self.settings.min_similarity:
                return True
        return any((chunk.get("bm25_score") or 0) >= 8.0 for chunk in chunks)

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

    def _single(self, question, kind):
        try:
            chunks = self.retriever.retrieve(question, top_n=10)
        except Exception as exc:
            raise RuntimeError("Retrieval failed") from exc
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
            }
        system, user = build_messages(question, context, kind)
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
            }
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
        }

    def _company_documents(self, question):
        documents = self.retriever.documents
        quoted = quoted_strings(question)
        matched_companies = []
        seen = set()
        targets = quoted
        if not targets:
            lowered = _normalize_label(question)
            targets = [doc.get("company") for doc in documents if doc.get("company") and _normalize_label(doc["company"]) in lowered]
        for target in targets:
            normalized_target = _normalize_label(target)
            matches = []
            for doc in documents:
                company_label = _normalize_label(doc.get("company"))
                if not company_label or not normalized_target:
                    continue
                if company_label == normalized_target or company_label in normalized_target or normalized_target in company_label:
                    matches.append(doc)
            for doc in matches:
                if doc["document_id"] not in seen:
                    seen.add(doc["document_id"])
                    matched_companies.append((target, doc))
            if not matches:
                matched_companies.append((target, None))
        if len(matched_companies) < 2:
            return [(doc.get("company") or doc.get("filename") or doc["document_id"], doc) for doc in documents]
        return matched_companies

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

    def _comparative(self, question):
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
        if direction is None:
            comparison = {"direction": None, "companies": entries, "winner": None, "comparison_complete": False, "ambiguous_direction": True}
            return {
                "status": "invalid_evidence",
                "schema": "comparative",
                "final_answer": "N/A",
                "reasoning_summary": "The question does not state whether the lowest or highest value should win.",
                "citations": [],
                "verification": {"passed": False, "issues": ["ambiguous_direction"]},
                "usage": total_usage,
                "comparative": comparison,
            }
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
                chunks = self.retriever.retrieve(question, top_n=5, document_ids=[doc["document_id"] for doc in documents])
            except Exception as exc:
                raise RuntimeError("Retrieval failed") from exc
            if not self._gate_passes(chunks):
                entry["reason"] = "no_relevant_evidence"
                entries.append(entry)
                continue
            context, used = self._format_context(chunks)
            if not used:
                entry["reason"] = "empty_context"
                entries.append(entry)
                continue
            system, user = build_messages(question, context, "number")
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
            verification = verify_extraction(extraction, used, question)
            cited = None
            for chunk in used:
                if chunk.get("chunk_id") == extraction.chunk_id and chunk.get("document_id") == extraction.document_id:
                    cited = chunk
                    break
            entry["metric"] = extraction.metric
            entry["currency"] = extraction.currency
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
                if not entry["currency"]:
                    entry["status"] = "excluded"
                    entry["reason"] = "currency_unknown"
                elif entry["currency"].upper() not in slots["currencies"]:
                    entry["status"] = "excluded"
                    entry["reason"] = "currency_mismatch"
            eligible = [entry for entry in eligible if entry["status"] == "answered"]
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
            }
        currencies = {(entry["currency"] or "").upper() for entry in eligible}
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
            }
        winner = tied[0]
        comparison["winner"] = winner["company"]
        comparison["comparison_complete"] = len(eligible) == len(entries)
        summary_parts = [f"{entry['company']}: {entry['value']} {entry['currency'] or ''}".strip() for entry in entries]
        return {
            "status": "answered",
            "schema": "comparative",
            "final_answer": winner["company"],
            "reasoning_summary": "Values by company: " + "; ".join(summary_parts) + f". Winner ({direction}): {winner['company']}.",
            "citations": [citation for entry in eligible for citation in entry["citations"]],
            "verification": {"passed": True, "issues": []},
            "usage": total_usage,
            "comparative": comparison,
        }

    def process_question(self, question, schema="auto"):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty")
        question = question.strip()
        if len(question) > self.settings.max_question_chars:
            raise ValueError("Question is too long")
        requested = (schema or "auto").strip().lower()
        if requested not in VALID_SCHEMAS:
            raise ValueError(f"Unsupported schema {schema!r}")
        kind = infer_schema(question) if requested == "auto" else requested
        if kind == "comparative":
            return self._comparative(question)
        return self._single(question, kind)
