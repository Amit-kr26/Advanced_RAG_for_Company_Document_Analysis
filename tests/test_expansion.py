import json
from dataclasses import replace

from src.retrieval import VectorRetriever
from src.retrieval.index_store import FaissIndexWriter


class FakeQueryLLM:
    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def build_retriever(settings, tmp_path):
    document_id = "d1"
    chunks = [
        {"id": "d1-c0", "text": "Page one first sentence.", "page": 1},
        {"id": "d1-c1", "text": "Page one middle sentence.", "page": 1},
        {"id": "d1-c2", "text": "Page one last sentence.", "page": 1},
        {"id": "d1-c3", "text": "Page two starts here.", "page": 2},
    ]
    vector_dir = tmp_path / "vector"
    chunked_dir = tmp_path / "chunked"
    chunked_dir.mkdir()
    (chunked_dir / f"{document_id}.json").write_text(json.dumps({"content": {"chunks": chunks}}))
    (vector_dir / f"{document_id}.ids.json").parent.mkdir(parents=True, exist_ok=True)
    (vector_dir / f"{document_id}.ids.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "chunk_ids": [chunk["id"] for chunk in chunks],
                "embedding_model": settings.embedding_model,
                "embedding_dimensions": 3,
                "chunk_count": len(chunks),
            }
        )
    )
    FaissIndexWriter(vector_dir).write(document_id, [[1.0, 0.0, 0.0]] * len(chunks), [chunk["id"] for chunk in chunks])
    documents = [{"document_id": document_id, "filename": "a.pdf", "company": "Acme", "year": 2023}]
    return VectorRetriever(settings, vector_dir, chunked_dir, documents, FakeQueryLLM())


def test_neighbors_stay_on_same_page(settings, tmp_path):
    retriever = build_retriever(settings, tmp_path)
    middle = {"document_id": "d1", "chunk_id": "d1-c1", "page": 1}
    neighbors = retriever.neighbors(middle)
    assert [chunk["id"] for chunk in neighbors] == ["d1-c0", "d1-c2"]
    edge = {"document_id": "d1", "chunk_id": "d1-c0", "page": 1}
    assert [chunk["id"] for chunk in retriever.neighbors(edge)] == ["d1-c1"]


def test_neighbors_unknown_chunk(settings, tmp_path):
    retriever = build_retriever(settings, tmp_path)
    assert retriever.neighbors({"document_id": "d1", "chunk_id": "missing", "page": 1}) == []
    assert retriever.neighbors({"document_id": "other", "chunk_id": "x", "page": 1}) == []


def test_context_includes_adjacent_text_when_enabled(settings, tmp_path):
    from src.questions_processing import QuestionsProcessor

    retriever = build_retriever(settings, tmp_path)
    hit = {
        "text": "Page one middle sentence.",
        "page": 1,
        "chunk_id": "d1-c1",
        "document_id": "d1",
        "filename": "a.pdf",
        "company": "Acme",
        "year": 2023,
        "distance": 0.9,
        "bm25_score": 0.0,
    }
    enabled = QuestionsProcessor(replace(settings, parent_expansion=True), retriever, FakeLLM())
    disabled = QuestionsProcessor(replace(settings, parent_expansion=False), retriever, FakeLLM())
    context_enabled, _used = enabled._format_context([hit])
    context_disabled, _used = disabled._format_context([hit])
    assert "Page one first sentence." in context_enabled
    assert "Page one last sentence." in context_enabled
    assert "Page two starts here." not in context_enabled
    assert "Page one first sentence." not in context_disabled


class FakeLLM:
    def extract(self, system, user, response_model):
        raise AssertionError("LLM must not be called")
