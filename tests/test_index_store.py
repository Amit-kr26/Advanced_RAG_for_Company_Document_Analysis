import json

import faiss
import numpy as np
import pytest

from src.retrieval.index_store import FaissIndexStore, VectorIndexStore


def write_artifacts(vector_dir, document_id, vectors, chunk_ids, model="test-embed", dimensions=None):
    vector_dir.mkdir(parents=True, exist_ok=True)
    array = np.array(vectors, dtype=np.float32)
    faiss.normalize_L2(array)
    index = faiss.IndexFlatIP(array.shape[1])
    index.add(array)
    faiss.write_index(index, str(vector_dir / f"{document_id}.faiss"))
    (vector_dir / f"{document_id}.ids.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "chunk_ids": chunk_ids,
                "embedding_model": model,
                "embedding_dimensions": dimensions or array.shape[1],
                "chunk_count": len(chunk_ids),
            }
        )
    )


def test_faiss_store_roundtrip(tmp_path):
    write_artifacts(tmp_path, "doc1", [[1.0, 0.0], [0.0, 1.0]], ["c0", "c1"])
    store = FaissIndexStore(tmp_path)
    assert isinstance(store, VectorIndexStore)
    stored = store.open("doc1")
    assert stored.chunk_ids == ["c0", "c1"]
    assert stored.count == 2
    assert stored.dimensions == 2
    hits = stored.search([0.9, 0.1], 2)
    assert hits[0][1] == 0
    assert hits[0][0] > hits[1][0]


def test_faiss_store_missing_artifact(tmp_path):
    with pytest.raises(ValueError):
        FaissIndexStore(tmp_path).open("nope")
