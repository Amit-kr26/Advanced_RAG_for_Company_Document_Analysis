"""Compare one figure across companies, refusing when the figures are not comparable."""



from src.prompts import build_messages
from src.question_rules import (
    MAX_DIRECTION_WORDS,
    MIN_DIRECTION_WORDS,
    _has_word,
    _metric_key,
    _normalize_label,
    _readable,
    emit,
    quoted_strings,
)
from src.schemas import NumberExtraction
from src.verification import (
    _period_years,
    apply_scale,
    normalize_currency,
    parse_decimal,
    question_slots,
    verify_extraction,
)


class Comparison:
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
            apply_scale(extraction, used, question)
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
            "reasoning_summary": "Values by company: " + "; ".join(summary_parts) + f". {'Lowest' if direction == 'min' else 'Highest'}: {winner['company']}.",
            "citations": [citation for entry in eligible for citation in entry["citations"]],
            "verification": {"passed": complete, "issues": [] if complete else ["incomplete_comparison"]},
            "usage": total_usage,
            "comparative": comparison,
            "retrieval": retrieval_meta,
        }
