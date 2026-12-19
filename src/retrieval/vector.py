import json
import logging
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.llm import LLMClient

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[0-9][0-9,]*\.?[0-9]*|[a-z0-9]+")
RRF_K = 60


def tokenize(text):
    tokens = []
    for match in TOKEN_PATTERN.finditer(str(text).lower()):
        token = match.group(0)
        tokens.append(token)
        if "," in token:
            tokens.append(token.replace(",", ""))
    return tokens


class VectorRetriever:
    def __init__(self, settings, vector_dir, chunked_dir, documents, llm_client=None):
        self.settings = settings
        self.llm = llm_client if llm_client is not None else LLMClient(settings)
        self.documents = list(documents)
        self.entries = []
        self.chunks = []
        vector_dir = Path(vector_dir)
        chunked_dir = Path(chunked_dir)
        if not self.documents:
            raise ValueError("No documents provided to retriever")
        for document in self.documents:
            document_id = document["document_id"]
            chunk_path = chunked_dir / f"{document_id}.json"
            ids_path = vector_dir / f"{document_id}.ids.json"
            faiss_path = vector_dir / f"{document_id}.faiss"
            for required in (chunk_path, ids_path, faiss_path):
                if not required.exists():
                    raise ValueError(f"Missing index artifact for document {document_id}: {required.name}")
            with open(chunk_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            chunks = (report.get("content") or {}).get("chunks") or []
            with open(ids_path, "r", encoding="utf-8") as handle:
                ids_manifest = json.load(handle)
            index = faiss.read_index(str(faiss_path))
            chunk_ids = [chunk.get("id") for chunk in chunks]
            if ids_manifest.get("chunk_ids") != chunk_ids:
                raise RuntimeError(f"Chunk id mismatch for document {document_id}")
            if int(ids_manifest.get("chunk_count") or -1) != len(chunks):
                raise RuntimeError(f"Chunk count mismatch for document {document_id}")
            if index.ntotal != len(chunks):
                raise RuntimeError(f"Vector count mismatch for document {document_id}")
            if ids_manifest.get("embedding_model") != settings.embedding_model:
                raise RuntimeError(
                    f"Embedding model mismatch for document {document_id}: index uses {ids_manifest.get('embedding_model')}, settings use {settings.embedding_model}"
                )
            if int(ids_manifest.get("embedding_dimensions") or -1) != int(index.d):
                raise RuntimeError(f"Embedding dimension mismatch for document {document_id}")
            if settings.embedding_dimensions is not None and int(index.d) != int(settings.embedding_dimensions):
                raise RuntimeError(
                    f"Embedding dimensions {index.d} do not match configured {settings.embedding_dimensions} for document {document_id}"
                )
            start = len(self.chunks)
            self.entries.append(
                {"document": document, "chunks": chunks, "index": index, "start": start}
            )
            self.chunks.extend(chunks)
        tokenized = []
        for position, chunk in enumerate(self.chunks):
            document = self._document_for(position)
            prefix = " ".join(
                part
                for part in (chunk.get("context_prefix") or "",)
                if part
            )
            company = str(document.get("company") or "")
            year = str(document.get("year") or "")
            tokenized.append(tokenize(f"{company} {year} {prefix} {chunk.get('text', '')}"))
        self.bm25 = BM25Okapi(tokenized) if tokenized else None
        logger.info("Loaded %d documents and %d chunks", len(self.documents), len(self.chunks))

    def _dense_candidates(self, query_vector, document_ids, candidate_n):
        vector = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(vector)
        results = []
        for entry in self.entries:
            document = entry["document"]
            if document_ids is not None and document["document_id"] not in document_ids:
                continue
            index = entry["index"]
            k = min(candidate_n, int(index.ntotal))
            if k <= 0:
                continue
            scores, positions = index.search(vector, k)
            for score, position in zip(scores[0].tolist(), positions[0].tolist()):
                if position < 0:
                    continue
                results.append((float(score), entry["start"] + int(position)))
        results.sort(key=lambda item: item[0], reverse=True)
        return results[:candidate_n]

    def _bm25_candidates(self, query, document_ids, candidate_n):
        if self.bm25 is None:
            return []
        allowed = None
        if document_ids is not None:
            allowed = set()
            for entry in self.entries:
                if entry["document"]["document_id"] in document_ids:
                    allowed.update(range(entry["start"], entry["start"] + len(entry["chunks"])))
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1]
        results = []
        for position in order:
            global_index = int(position)
            if float(scores[global_index]) <= 0:
                break
            if allowed is not None and global_index not in allowed:
                continue
            results.append((float(scores[global_index]), global_index))
            if len(results) >= candidate_n:
                break
        return results

    def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if len(query) > 8000:
            raise ValueError("Query is too long")
        top_n = int(top_n)
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        query_vector = self.llm.embed_query(query)
        dense = self._dense_candidates(query_vector, document_ids, candidate_n)
        sparse = self._bm25_candidates(query, document_ids, candidate_n)
        fused = {}
        dense_scores = {}
        sparse_scores = {}
        for rank, (score, global_index) in enumerate(dense):
            fused[global_index] = fused.get(global_index, 0.0) + 1.0 / (RRF_K + rank + 1)
            dense_scores[global_index] = score
        for rank, (score, global_index) in enumerate(sparse):
            fused[global_index] = fused.get(global_index, 0.0) + 1.0 / (RRF_K + rank + 1)
            sparse_scores[global_index] = score
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        selected_tokens = []
        results = []
        for global_index, fused_score in ordered:
            if len(results) >= top_n:
                break
            chunk = self.chunks[global_index]
            tokens = set(tokenize(chunk.get("text", "")))
            duplicate = False
            for seen in selected_tokens:
                if not tokens or not seen:
                    continue
                jaccard = len(tokens & seen) / len(tokens | seen)
                if jaccard > 0.95:
                    duplicate = True
                    break
            if duplicate:
                continue
            selected_tokens.append(tokens)
            document = self._document_for(global_index)
            results.append(
                {
                    "text": chunk.get("text", ""),
                    "page": chunk.get("page"),
                    "chunk_id": chunk.get("id"),
                    "document_id": document["document_id"],
                    "filename": document.get("filename"),
                    "company": document.get("company"),
                    "year": document.get("year"),
                    "type": chunk.get("type"),
                    "context_prefix": chunk.get("context_prefix") or "",
                    "distance": dense_scores.get(global_index),
                    "bm25_score": sparse_scores.get(global_index, 0.0),
                    "score": fused_score,
                }
            )
        return results

    def _document_for(self, global_index):
        for entry in self.entries:
            if entry["start"] <= global_index < entry["start"] + len(entry["chunks"]):
                return entry["document"]
        raise RuntimeError(f"Chunk index {global_index} has no document")
