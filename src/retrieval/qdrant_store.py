import json
import logging
import threading
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "chunks"
_CLIENTS = {}
_CLIENTS_LOCK = threading.Lock()


def point_id(namespace, document_id, position):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{namespace}:{document_id}-{position}"))


def document_filter(document_id, namespace=None):
    must = [models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
    if namespace:
        must.append(models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace)))
    return models.Filter(must=must)


def corpus_filter(corpus_id):
    return models.Filter(must=[models.FieldCondition(key="corpus_id", match=models.MatchValue(value=corpus_id))])


def path_parts(vector_dir):
    if vector_dir is None:
        return []
    return Path(vector_dir).resolve().parts


def namespace_from_path(vector_dir):
    parts = path_parts(vector_dir)
    for index, part in enumerate(parts):
        if part == "corpora" and index + 2 < len(parts):
            return f"{parts[index + 1]}/{parts[index + 2]}"
    return ""


def corpus_from_path(vector_dir):
    parts = path_parts(vector_dir)
    for index, part in enumerate(parts):
        if part == "corpora" and index + 1 < len(parts):
            return parts[index + 1]
    return ""


def _shared_client(url, path):
    if not url and not path:
        return QdrantClient(":memory:"), True
    key = url or str(path)
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = QdrantClient(url=url) if url else QdrantClient(path=str(path))
            _CLIENTS[key] = client
        return client, False


class QdrantStoredIndex:
    def __init__(self, client, collection, namespace, document_id, manifest):
        self.client = client
        self.collection = collection
        self.namespace = namespace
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
        return int(self.client.count(self.collection, count_filter=document_filter(self.document_id, self.namespace)).count)

    def search(self, query_vector, k):
        response = self.client.query_points(
            self.collection,
            query=[float(value) for value in query_vector],
            query_filter=document_filter(self.document_id, self.namespace),
            limit=k,
            with_payload=True,
        )
        results = []
        for point in response.points:
            payload = point.payload or {}
            position = payload.get("position")
            if not isinstance(position, int) or not 0 <= position < len(self.chunk_ids):
                raise RuntimeError(f"Qdrant point for {self.document_id} has invalid position {position!r}")
            if payload.get("chunk_id") != self.chunk_ids[position]:
                raise RuntimeError(f"Qdrant point chunk_id does not match manifest for {self.document_id}")
            results.append((float(point.score), position))
        return results


class QdrantIndexStore:
    name = "qdrant"

    def __init__(self, ids_dir=None, client=None, url=None, path=None, collection=DEFAULT_COLLECTION):
        self.ids_dir = Path(ids_dir) if ids_dir is not None else None
        self.namespace = namespace_from_path(ids_dir)
        if client is not None:
            self.client, self.owns_client = client, False
        else:
            self.client, self.owns_client = _shared_client(url, path)
        self.collection = collection

    def open(self, document_id):
        if self.ids_dir is None:
            raise ValueError("QdrantIndexStore requires an ids directory")
        ids_path = self.ids_dir / f"{document_id}.ids.json"
        if not ids_path.exists():
            raise ValueError(f"Missing index artifact for document {document_id}: {ids_path.name}")
        if not self.client.collection_exists(self.collection):
            raise ValueError(f"Qdrant collection {self.collection!r} does not exist")
        with open(ids_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        return QdrantStoredIndex(self.client, self.collection, self.namespace, document_id, manifest)

    def delete_documents(self, document_ids):
        document_ids = [document_id for document_id in document_ids if document_id]
        if not document_ids or not self.client.collection_exists(self.collection):
            return
        should = [
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            for document_id in document_ids
        ]
        must = []
        if self.namespace:
            must.append(models.FieldCondition(key="namespace", match=models.MatchValue(value=self.namespace)))
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=models.Filter(must=must, should=should)))

    def delete_corpus(self, corpus_id):
        if not corpus_id or not self.client.collection_exists(self.collection):
            return
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=corpus_filter(corpus_id)))

    def close(self):
        if self.owns_client:
            self.client.close()


class QdrantIndexWriter:
    name = "qdrant"

    def __init__(self, client=None, url=None, path=None, collection=DEFAULT_COLLECTION, namespace="", corpus_id=""):
        if client is not None:
            self.client, self.owns_client = client, False
        else:
            self.client, self.owns_client = _shared_client(url, path)
        self.collection = collection
        self.namespace = namespace
        self.corpus_id = corpus_id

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
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=document_filter(document_id, self.namespace)),
        )
        points = [
            models.PointStruct(
                id=point_id(self.namespace, document_id, position),
                vector=array[position].tolist(),
                payload={
                    "document_id": document_id,
                    "position": position,
                    "chunk_id": chunk_ids[position],
                    "namespace": self.namespace,
                    "corpus_id": self.corpus_id,
                },
            )
            for position in range(len(chunk_ids))
        ]
        self.client.upsert(self.collection, points=points)

    def close(self):
        if self.owns_client:
            self.client.close()
