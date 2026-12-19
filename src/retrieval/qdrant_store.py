import json
import logging
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "chunks"


def point_id(document_id, position):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}-{position}"))


def document_filter(document_id):
    return models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])


def _make_client(client, url, path):
    if client is not None:
        return client, False
    if url:
        return QdrantClient(url=url), True
    if path:
        return QdrantClient(path=str(path)), True
    return QdrantClient(":memory:"), True


class QdrantStoredIndex:
    def __init__(self, client, collection, document_id, manifest):
        self.client = client
        self.collection = collection
        self.document_id = document_id
        self.chunk_ids = list(manifest.get("chunk_ids") or [])
        self.embedding_model = str(manifest.get("embedding_model") or "")
        self.embedding_dimensions = int(manifest.get("embedding_dimensions") or -1)
        self.chunk_count = int(manifest.get("chunk_count") or -1)

    @property
    def dimensions(self):
        vectors = self.client.get_collection(self.collection).config.params.vectors
        size = getattr(vectors, "size", None)
        if size is None:
            raise ValueError("Unsupported Qdrant vector configuration")
        return int(size)

    @property
    def count(self):
        return int(self.client.count(self.collection, count_filter=document_filter(self.document_id)).count)

    def search(self, query_vector, k):
        response = self.client.query_points(
            self.collection,
            query=[float(value) for value in query_vector],
            query_filter=document_filter(self.document_id),
            limit=k,
            with_payload=True,
        )
        results = []
        for point in response.points:
            payload = point.payload or {}
            position = payload.get("position")
            if isinstance(position, int):
                results.append((float(point.score), position))
        return results


class QdrantIndexStore:
    name = "qdrant"

    def __init__(self, ids_dir=None, client=None, url=None, path=None, collection=DEFAULT_COLLECTION):
        self.ids_dir = Path(ids_dir) if ids_dir is not None else None
        self.client, self.owns_client = _make_client(client, url, path)
        self.collection = collection

    def open(self, document_id):
        if self.ids_dir is None:
            raise ValueError("QdrantIndexStore requires an ids directory")
        ids_path = self.ids_dir / f"{document_id}.ids.json"
        if not ids_path.exists():
            raise ValueError(f"Missing index artifact for document {document_id}: {ids_path.name}")
        with open(ids_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        return QdrantStoredIndex(self.client, self.collection, document_id, manifest)

    def delete_documents(self, document_ids):
        document_ids = [document_id for document_id in document_ids if document_id]
        if not document_ids:
            return
        if not self.client.collection_exists(self.collection):
            return
        conditions = [
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            for document_id in document_ids
        ]
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=models.Filter(should=conditions)))

    def close(self):
        if self.owns_client:
            self.client.close()


class QdrantIndexWriter:
    name = "qdrant"

    def __init__(self, client=None, url=None, path=None, collection=DEFAULT_COLLECTION):
        self.client, self.owns_client = _make_client(client, url, path)
        self.collection = collection

    def _ensure_collection(self, size):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=int(size), distance=models.Distance.COSINE),
            )
            return
        vectors = self.client.get_collection(self.collection).config.params.vectors
        existing = getattr(vectors, "size", None)
        if existing is None or int(existing) != int(size):
            raise RuntimeError(f"Qdrant collection dimension {existing} does not match {size}")

    def write(self, document_id, vectors, chunk_ids):
        import numpy as np

        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(chunk_ids):
            raise ValueError("Vectors must be a 2D array aligned with chunk ids")
        if not np.isfinite(array).all():
            raise ValueError("Vectors contain non-finite values")
        if (np.linalg.norm(array, axis=1) <= 0).any():
            raise ValueError("Vectors contain zero vectors")
        self._ensure_collection(array.shape[1])
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=document_filter(document_id)))
        points = [
            models.PointStruct(
                id=point_id(document_id, position),
                vector=array[position].tolist(),
                payload={"document_id": document_id, "position": position, "chunk_id": chunk_ids[position]},
            )
            for position in range(len(chunk_ids))
        ]
        self.client.upsert(self.collection, points=points)

    def close(self):
        if self.owns_client:
            self.client.close()
