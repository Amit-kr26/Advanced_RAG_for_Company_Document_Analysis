import logging

from src.calculation import Calculation
from src.comparison import Comparison
from src.facts_lookup import FactsLookup
from src.followup import standalone_question
from src.llm import LLMClient
from src.prompts import build_messages, sanitize_chunk_text
from src.question_rules import (
    _CALL,
    SCHEMA_BY_KIND,
    VALID_SCHEMAS,
    _spent,
    add_usage,
    emit,
    infer_schema,
    named_documents,
)
from src.retrieval.expand import decompose, multi_query_retrieve, rewrite
from src.retrieval.fusion import fuse
from src.verification import apply_scale, parse_decimal, verify_extraction

logger = logging.getLogger(__name__)


class QuestionsProcessor(FactsLookup, Comparison, Calculation):
    def __init__(self, settings, retriever, llm_client=None, reranker=None, facts_db=None):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm_client if llm_client is not None else LLMClient(settings)
        self.reranker = reranker
        self.facts_db = facts_db

    def _retrieve(self, question, top_n, document_ids=None):
        document_ids = document_ids or self._scope(question)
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

    def _scope(self, question):
        return named_documents(question, getattr(self.retriever, "documents", []))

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
            chunks = fuse([self.retriever.retrieve(query, top_n=10, document_ids=self._scope(question)), chunks], 10)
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
        apply_scale(extraction, used, question)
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

    def process_question(self, question, schema="auto", on_event=None, history=()):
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
            asked = question
            question, usage = standalone_question(self.llm, question, list(history))
            add_usage(state["usage"], usage)
            if requested == "agent":
                result = self._agentic(question)
            else:
                kind = infer_schema(question) if requested == "auto" else requested
                if kind == "comparative":
                    result = self._comparative(question)
                elif kind == "calculation":
                    result = self._calculation(question)
                else:
                    result = self._single(question, kind)
                    if self.settings.corrective_retry:
                        result = self._corrective(question, kind, result)
        finally:
            _CALL.reset(token)
        if question != asked:
            result["interpreted_as"] = question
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
        if kind == "calculation":
            result = self._calculation(question)
        elif kind == "comparative":
            result = self._comparative(question, gathered=gathered)
        else:
            result = self._single(question, kind, chunks=gathered)
        result["path"] = "agent"
        return result
