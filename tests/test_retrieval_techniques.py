from dataclasses import replace

from fakes import FakeRetriever, RecordingLLM

from src.contextual import ChunkContext, ChunkContexts, add_context
from src.llm import extract_json
from src.questions_processing import QuestionsProcessor
from src.retrieval.expand import QueryPlan, RewrittenQuery
from src.retrieval.fusion import fuse
from src.retrieval.rerank import CrossEncoderReranker
from src.schemas import NumberExtraction


def test_extract_json_strips_reasoning_and_fences():
    assert extract_json('<think>{no}</think>```json\n{"a": 1}\n```') == '{"a": 1}'


def test_fuse_prefers_chunks_found_by_both_runs():
    a = {"document_id": "d", "chunk_id": "a", "distance": 0.2, "bm25_score": 0}
    b = {"document_id": "d", "chunk_id": "b", "distance": 0.9, "bm25_score": 0}
    assert [chunk["chunk_id"] for chunk in fuse([[b, a], [a]], 2)] == ["a", "b"]


def test_cross_encoder_orders_by_score(settings):
    class Encoder:
        def rerank(self, query, texts):
            return [float("best" in text) for text in texts]

    chunks = [{"text": "other"}, {"text": "best"}]
    assert CrossEncoderReranker(settings, encoder=Encoder()).rerank("q", chunks, 1) == [{"text": "best"}]


def test_context_is_attached_and_failures_are_tolerated():
    llm = RecordingLLM(lambda *_: ChunkContexts(items=[ChunkContext(index=0, context="Acme FY2022 income statement.")]))
    chunks = [{"text": "Revenue 5", "page": 1}]
    add_context(llm, chunks, "Acme")
    assert chunks[0]["context"].startswith("Acme")

    def broken(*_):
        raise RuntimeError("down")

    add_context(RecordingLLM(broken), chunks, "Acme")


def test_expansion_and_corrective_retry(settings):
    documents = [{"document_id": "d1", "company": "Acme", "year": 2022, "filename": "a.pdf"}]
    retriever = FakeRetriever(documents, {"d1": "Net sales were 100 in 2022."})
    answers = []

    def respond(system, user, model):
        if model is QueryPlan:
            return QueryPlan(queries=["net sales 2022"])
        if model is RewrittenQuery:
            return RewrittenQuery(query="Acme net sales 2022")
        answers.append(1)
        first = len(answers) == 1
        return NumberExtraction(
            status="not_found" if first else "answered",
            document_id="d1",
            chunk_id="d1-c1",
            page=5,
            quote="Net sales were 100 in 2022.",
            reasoning_summary="r",
            metric="net sales",
            value_raw="100",
            value_normalized="100",
            fiscal_period="FY2022",
            final_answer="N/A" if first else 100,
        )

    enabled = replace(settings, query_expansion=True, corrective_retry=True)
    result = QuestionsProcessor(enabled, retriever, RecordingLLM(respond)).process_question("What was revenue in 2022?", "number")
    assert result["final_answer"] == 100
    assert result["corrected"] is True
    assert "net sales 2022" in [call["query"] for call in retriever.calls]
    assert result["usage"]["total_tokens"] == 8
