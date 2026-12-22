import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import faiss
import numpy as np


@runtime_checkable
class StoredIndex(Protocol):
    chunk_ids: list
    embedding_model: str
    embedding_dimensions: int
    chunk_count: int

    @property
    def dimensions(self) -> int: ...

    @property
    def count(self) -> int: ...

    def search(self, query_vector, k) -> list: ...


@runtime_checkable
class VectorIndexStore(Protocol):
    def open(self, document_id: str) -> StoredIndex: ...


@runtime_checkable
class VectorIndexWriter(Protocol):
    def write(self, document_id: str, vectors, chunk_ids: list) -> None: ...


@dataclass
class FaissStoredIndex:
    index: object
    chunk_ids: list
    embedding_model: str
    embedding_dimensions: int
    chunk_count: int

    @property
    def dimensions(self):
        return int(self.index.d)

    @property
    def count(self):
        return int(self.index.ntotal)

    def search(self, query_vector, k):
        vector = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(vector)
        scores, positions = self.index.search(vector, k)
        return [
            (float(score), int(position))
            for score, position in zip(scores[0].tolist(), positions[0].tolist())
            if position >= 0
        ]


class FaissIndexStore:
    name = "faiss"

    def __init__(self, vector_dir):
        self.vector_dir = Path(vector_dir)

    def open(self, document_id):
        ids_path = self.vector_dir / f"{document_id}.ids.json"
        faiss_path = self.vector_dir / f"{document_id}.faiss"
        for required in (ids_path, faiss_path):
            if not required.exists():
                raise ValueError(f"Missing index artifact for document {document_id}: {required.name}")
        with open(ids_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        index = faiss.read_index(str(faiss_path))
        return FaissStoredIndex(
            index=index,
            chunk_ids=list(manifest.get("chunk_ids") or []),
            embedding_model=str(manifest.get("embedding_model") or ""),
            embedding_dimensions=int(manifest.get("embedding_dimensions") or -1),
            chunk_count=int(manifest.get("chunk_count") or -1),
        )


class FaissIndexWriter:
    name = "faiss"

    def __init__(self, vector_dir):
        self.vector_dir = Path(vector_dir)
        self.vector_dir.mkdir(parents=True, exist_ok=True)

    def write(self, document_id, vectors, chunk_ids):
        array = np.array(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(chunk_ids):
            raise ValueError("Vectors must be a 2D array aligned with chunk ids")
        if not np.isfinite(array).all():
            raise ValueError("Vectors contain non-finite values")
        if (np.linalg.norm(array, axis=1) <= 0).any():
            raise ValueError("Vectors contain zero vectors")
        faiss.normalize_L2(array)
        index = faiss.IndexFlatIP(array.shape[1])
        index.add(array)
        tmp_path = self.vector_dir / f".{document_id}.faiss.tmp"
        final_path = self.vector_dir / f"{document_id}.faiss"
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, final_path)


def _qdrant_location(settings):
    if settings.qdrant_url:
        return {"url": settings.qdrant_url, "path": None}
    return {"url": None, "path": settings.qdrant_path or str(settings.data_dir / "qdrant")}


def make_index_store(settings, vector_dir=None):
    if getattr(settings, "vector_store", "faiss") == "qdrant":
        from src.retrieval.qdrant_store import QdrantIndexStore

        location = _qdrant_location(settings)
        return QdrantIndexStore(
            Path(vector_dir) if vector_dir is not None else None,
            url=location["url"],
            path=location["path"],
        )
    if vector_dir is None:
        raise ValueError("vector_dir is required for the FAISS store")
    return FaissIndexStore(Path(vector_dir))


def make_index_writer(settings, vector_dir):
    if getattr(settings, "vector_store", "faiss") == "qdrant":
        from src.retrieval.qdrant_store import (
            QdrantIndexWriter,
            corpus_from_path,
            namespace_from_path,
        )

        location = _qdrant_location(settings)
        return QdrantIndexWriter(
            url=location["url"],
            path=location["path"],
            namespace=namespace_from_path(vector_dir),
            corpus_id=corpus_from_path(vector_dir),
        )
    return FaissIndexWriter(Path(vector_dir))
