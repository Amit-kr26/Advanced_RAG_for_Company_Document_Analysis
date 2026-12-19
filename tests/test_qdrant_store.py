import json

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient

from src.retrieval import VectorRetriever
from src.retrieval.index_store import VectorIndexStore, VectorIndexWriter
from src.retrieval.qdrant_store import QdrantIndexStore, QdrantIndexWriter


class FakeQueryLLM:
    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def write_ids(directory, document_id, chunk_ids, model="test-embed", dimensions=3):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{document_id}.ids.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "chunk_ids": chunk_ids,
                "embedding_model": model,
                "embedding_dimensions": dimensions,
                "chunk_count": len(chunk_ids),
            }
        )
    )


def test_writer_and_store_roundtrip(tmp_path):
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    assert isinstance(writer, VectorIndexWriter)
    writer.write("doc1", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ["c0", "c1"])
    write_ids(tmp_path, "doc1", ["c0", "c1"])
    store = QdrantIndexStore(tmp_path, client=client)
    assert isinstance(store, VectorIndexStore)
    stored = store.open("doc1")
    assert stored.chunk_ids == ["c0", "c1"]
    assert stored.count == 2
    assert stored.dimensions == 3
    hits = stored.search([0.9, 0.1, 0.0], 2)
    assert hits[0][1] == 0
    assert hits[0][0] > hits[1][0]


def test_rewrite_replaces_document_points(tmp_path):
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    writer.write("doc1", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ["c0", "c1"])
    writer.write("doc1", [[1.0, 0.0, 0.0]], ["c0"])
    write_ids(tmp_path, "doc1", ["c0"])
    stored = QdrantIndexStore(tmp_path, client=client).open("doc1")
    assert stored.count == 1


def test_dimension_mismatch_rejected():
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    writer.write("doc1", [[1.0, 0.0, 0.0]], ["c0"])
    with pytest.raises(RuntimeError):
        writer.write("doc2", [[1.0, 0.0]], ["c0"])


def test_zero_vectors_rejected():
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    with pytest.raises(ValueError):
        writer.write("doc1", [[0.0, 0.0, 0.0]], ["c0"])


def test_delete_documents(tmp_path):
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    writer.write("doc1", [[1.0, 0.0, 0.0]], ["c0"])
    writer.write("doc2", [[0.0, 1.0, 0.0]], ["c0"])
    store = QdrantIndexStore(None, client=client)
    store.delete_documents(["doc1"])
    write_ids(tmp_path, "doc2", ["c0"])
    assert QdrantIndexStore(tmp_path, client=client).open("doc2").count == 1
    assert client.count("chunks").count == 1


def test_store_requires_ids_dir():
    client = QdrantClient(":memory:")
    with pytest.raises(ValueError):
        QdrantIndexStore(None, client=client).open("doc1")


def test_retriever_uses_qdrant_store(settings, tmp_path):
    client = QdrantClient(":memory:")
    writer = QdrantIndexWriter(client=client)
    vector_dir = tmp_path / "vector"
    chunked_dir = tmp_path / "chunked"
    chunked_dir.mkdir()
    documents = [
        {"document_id": "d1", "filename": "a.pdf", "company": "Apple", "year": 2022},
        {"document_id": "d2", "filename": "b.pdf", "company": "Microsoft", "year": 2022},
    ]
    for document, text, vector in (
        (documents[0], "Apple revenue was 100.", [1.0, 0.0, 0.0]),
        (documents[1], "Microsoft revenue was 200.", [0.0, 1.0, 0.0]),
    ):
        document_id = document["document_id"]
        chunks = [{"id": f"{document_id}-c0", "text": text, "page": 1}]
        (chunked_dir / f"{document_id}.json").write_text(json.dumps({"content": {"chunks": chunks}}))
        write_ids(vector_dir, document_id, [f"{document_id}-c0"], model=settings.embedding_model)
        writer.write(document_id, [vector], [f"{document_id}-c0"])
    index_store = QdrantIndexStore(vector_dir, client=client)
    retriever = VectorRetriever(settings, vector_dir, chunked_dir, documents, FakeQueryLLM(), index_store=index_store)
    results = retriever.retrieve("revenue", top_n=2)
    assert results[0]["document_id"] == "d1"
    filtered = retriever.retrieve("revenue", top_n=2, document_ids=["d2"])
    assert [item["document_id"] for item in filtered] == ["d2"]


def test_namespace_isolation(tmp_path):
    client = QdrantClient(":memory:")
    QdrantIndexWriter(client=client, namespace="corpusA/v1", corpus_id="corpusA").write("doc1", [[1.0, 0.0, 0.0]], ["c0"])
    QdrantIndexWriter(client=client, namespace="corpusB/v1", corpus_id="corpusB").write("doc1", [[0.0, 1.0, 0.0]], ["c0"])
    ids_dir_a = tmp_path / "corpora" / "corpusA" / "v1" / "vector_dbs"
    write_ids(ids_dir_a, "doc1", ["c0"])
    store_a = QdrantIndexStore(ids_dir_a, client=client)
    assert store_a.namespace == "corpusA/v1"
    stored_a = store_a.open("doc1")
    assert stored_a.count == 1
    assert stored_a.search([1.0, 0.0, 0.0], 1)[0][1] == 0
    store_a.delete_documents(["doc1"])
    assert store_a.open("doc1").count == 0
    ids_dir_b = tmp_path / "corpora" / "corpusB" / "v1" / "vector_dbs"
    write_ids(ids_dir_b, "doc1", ["c0"])
    assert QdrantIndexStore(ids_dir_b, client=client).open("doc1").count == 1


def test_delete_corpus_removes_every_version():
    client = QdrantClient(":memory:")
    QdrantIndexWriter(client=client, namespace="c1/v1", corpus_id="c1").write("d1", [[1.0, 0.0, 0.0]], ["c0"])
    QdrantIndexWriter(client=client, namespace="c1/v2", corpus_id="c1").write("d1", [[1.0, 0.0, 0.0]], ["c0"])
    QdrantIndexWriter(client=client, namespace="c2/v1", corpus_id="c2").write("d1", [[1.0, 0.0, 0.0]], ["c0"])
    QdrantIndexStore(None, client=client).delete_corpus("c1")
    assert client.count("chunks").count == 1


def test_search_detects_payload_mismatch(tmp_path):
    client = QdrantClient(":memory:")
    QdrantIndexWriter(client=client).write("doc1", [[1.0, 0.0, 0.0]], ["c0"])
    write_ids(tmp_path, "doc1", ["different-id"])
    stored = QdrantIndexStore(tmp_path, client=client).open("doc1")
    stored.chunk_ids = ["different-id"]
    with pytest.raises(RuntimeError):
        stored.search([1.0, 0.0, 0.0], 1)


def test_open_rejects_missing_collection(tmp_path):
    client = QdrantClient(":memory:")
    write_ids(tmp_path, "doc1", ["c0"])
    with pytest.raises(ValueError):
        QdrantIndexStore(tmp_path, client=client).open("doc1")
