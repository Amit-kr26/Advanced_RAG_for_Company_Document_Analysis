import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import faiss
import numpy as np


@dataclass
class StoredIndex:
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


@runtime_checkable
class VectorIndexStore(Protocol):
    def open(self, document_id: str) -> StoredIndex: ...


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
        with open(ids_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        index = faiss.read_index(str(faiss_path))
        return StoredIndex(
            index=index,
            chunk_ids=list(manifest.get("chunk_ids") or []),
            embedding_model=str(manifest.get("embedding_model") or ""),
            embedding_dimensions=int(manifest.get("embedding_dimensions") or -1),
            chunk_count=int(manifest.get("chunk_count") or -1),
        )
