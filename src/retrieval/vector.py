import json
import logging
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.facts import table_unit
from src.llm import LLMClient
from src.retrieval.fusion import RRF_K
from src.retrieval.index_store import make_index_store

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[0-9][0-9,]*\.?[0-9]*|[a-z0-9]+")


def tokenize(text):
    tokens = []
    for match in TOKEN_PATTERN.finditer(str(text).lower()):
        token = match.group(0)
        tokens.append(token)
        if "," in token:
            tokens.append(token.replace(",", ""))
    return tokens


class VectorRetriever:
    def __init__(self, settings, vector_dir, chunked_dir, documents, llm_client=None, index_store=None):
        self.settings = settings
        self.llm = llm_client if llm_client is not None else LLMClient(settings)
        self.documents = list(documents)
        self.entries = []
        self.chunks = []
        vector_dir = Path(vector_dir)
        chunked_dir = Path(chunked_dir)
        self.index_store = index_store if index_store is not None else make_index_store(settings, vector_dir)
        if not self.documents:
            raise ValueError("No documents provided to retriever")
        for document in self.documents:
            document_id = document["document_id"]
            chunk_path = chunked_dir / f"{document_id}.json"
            if not chunk_path.exists():
                raise ValueError(f"Missing index artifact for document {document_id}: {chunk_path.name}")
            with open(chunk_path, encoding="utf-8") as handle:
                report = json.load(handle)
            chunks = (report.get("content") or {}).get("chunks") or []
            stored = self.index_store.open(document_id)
            chunk_ids = [chunk.get("id") for chunk in chunks]
            if stored.chunk_ids != chunk_ids:
                raise RuntimeError(f"Chunk id mismatch for document {document_id}")
            if stored.chunk_count != len(chunks):
                raise RuntimeError(f"Chunk count mismatch for document {document_id}")
            if stored.count != len(chunks):
                raise RuntimeError(f"Vector count mismatch for document {document_id}")
            if stored.embedding_model != settings.embedding_model:
                raise RuntimeError(
                    f"Embedding model mismatch for document {document_id}: index uses {stored.embedding_model}, settings use {settings.embedding_model}"
                )
            if stored.embedding_dimensions != stored.dimensions:
                raise RuntimeError(f"Embedding dimension mismatch for document {document_id}")
            if settings.embedding_dimensions is not None and stored.dimensions != int(settings.embedding_dimensions):
                raise RuntimeError(
                    f"Embedding dimensions {stored.dimensions} do not match configured {settings.embedding_dimensions} for document {document_id}"
                )
            # Unit captions ("in millions") usually sit outside the table chunk itself.
            units = {
                page.get("page"): table_unit(page.get("text"))[1]
                for page in (report.get("content") or {}).get("pages") or []
            }
            for chunk in chunks:
                chunk["units"] = units.get(chunk.get("page"))
            start = len(self.chunks)
            self.entries.append(
                {"document": document, "chunks": chunks, "index": stored, "start": start}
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
            tokenized.append(tokenize(f"{company} {year} {prefix} {chunk.get('context', '')} {chunk.get('text', '')}"))
        self.bm25 = BM25Okapi(tokenized) if tokenized else None
        logger.info("Loaded %d documents and %d chunks", len(self.documents), len(self.chunks))

    def _dense_candidates(self, query_vector, document_ids, candidate_n):
        results = []
        for entry in self.entries:
            document = entry["document"]
            if document_ids is not None and document["document_id"] not in document_ids:
                continue
            index = entry["index"]
            k = min(candidate_n, index.count)
            if k <= 0:
                continue
            for score, position in index.search(query_vector, k):
                results.append((score, entry["start"] + position))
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
                    "units": chunk.get("units"),
                    "context_prefix": chunk.get("context_prefix") or "",
                    "distance": dense_scores.get(global_index),
                    "bm25_score": sparse_scores.get(global_index, 0.0),
                    "score": fused_score,
                }
            )
        return results

    def neighbors(self, chunk, window=1):
        document_id = chunk.get("document_id")
        page = chunk.get("page")
        for entry in self.entries:
            if entry["document"]["document_id"] != document_id:
                continue
            chunks = entry["chunks"]
            position = None
            for index, candidate in enumerate(chunks):
                if candidate.get("id") == chunk.get("chunk_id"):
                    position = index
                    break
            if position is None:
                return []
            collected = []
            for offset in range(-window, window + 1):
                index = position + offset
                if offset == 0 or not (0 <= index < len(chunks)):
                    continue
                candidate = chunks[index]
                if candidate.get("page") != page:
                    continue
                collected.append(candidate)
            return collected
        return []

    def _document_for(self, global_index):
        for entry in self.entries:
            if entry["start"] <= global_index < entry["start"] + len(entry["chunks"]):
                return entry["document"]
        raise RuntimeError(f"Chunk index {global_index} has no document")
