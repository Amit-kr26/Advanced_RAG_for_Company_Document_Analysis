from functools import lru_cache
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from src.prompts import sanitize_chunk_text


class RankedBlock(BaseModel):
    block_id: int = Field(description="block_id of the ranked passage, exactly as given")
    relevance_score: float = Field(ge=0.0, le=1.0, description="Relevance of the passage to the query, from 0 to 1")


class BlockRankings(BaseModel):
    rankings: list[RankedBlock] = Field(description="One entry per given block_id")


@runtime_checkable
class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: list, top_n: int, usage: dict | None = None) -> list: ...


class LLMReranker:
    name = "llm"

    def __init__(self, settings, llm_client, max_block_chars=2000):
        self.settings = settings
        self.llm = llm_client
        self.max_block_chars = max_block_chars

    def rerank(self, query, chunks, top_n, usage=None):
        if len(chunks) <= top_n:
            return chunks
        blocks = []
        for index, chunk in enumerate(chunks):
            text = sanitize_chunk_text(chunk.get("text", ""))[: self.max_block_chars]
            label = sanitize_chunk_text(chunk.get("company") or chunk.get("filename") or chunk.get("document_id"))[:100]
            blocks.append(f"[block_id={index}] source={label} page={chunk.get('page')}\n{text}")
        system = (
            "You rank retrieved passages by how well they answer the query. "
            "Score every block from 0 (irrelevant) to 1 (directly answers), "
            "using exactly the block_id values given. Return one entry per block."
        )
        user = f"Query: {query}\n\nPassages:\n\n" + "\n\n---\n\n".join(blocks)
        rankings, spent = self.llm.extract(system, user, BlockRankings)
        if usage is not None:
            for key, value in (spent or {}).items():
                usage[key] = usage.get(key, 0) + int(value or 0)
        scores = {}
        for ranked in rankings.rankings:
            if 0 <= ranked.block_id < len(chunks) and ranked.block_id not in scores:
                scores[ranked.block_id] = ranked.relevance_score
        ranked_indices = sorted(scores, key=lambda index: scores[index], reverse=True)
        remaining = [index for index in range(len(chunks)) if index not in scores]
        ordered = [chunks[index] for index in ranked_indices] + [chunks[index] for index in remaining]
        return ordered[:top_n]


@lru_cache(maxsize=2)
def _cross_encoder(model_name, cache_dir):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)


@lru_cache(maxsize=2)
def _late_interaction(model_name, cache_dir):
    from fastembed import LateInteractionTextEmbedding

    return LateInteractionTextEmbedding(model_name=model_name, cache_dir=cache_dir)


def _passage(chunk, limit):
    return f"{chunk.get('company') or ''} {chunk.get('context_prefix') or ''}\n{chunk.get('text', '')}"[:limit]


class ColbertReranker:
    """Late interaction (ColBERT): each query token is matched to its closest passage token."""

    name = "colbert"

    def __init__(self, settings, encoder=None, max_block_chars=2000):
        self.settings = settings
        self.encoder = encoder
        self.max_block_chars = max_block_chars
        # Passage vectors do not depend on the query, and one corpus is asked many times.
        self._vectors = {}

    def rerank(self, query, chunks, top_n, usage=None):
        if len(chunks) <= 1:
            return chunks[:top_n]
        encoder = self.encoder or _late_interaction(self.settings.reranker_model, str(self.settings.model_cache_dir))
        texts = [_passage(chunk, self.max_block_chars) for chunk in chunks]
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if len(self._vectors) + len(missing) > 5000:
            self._vectors, missing = {}, list(dict.fromkeys(texts))
        if missing:
            self._vectors.update(zip(missing, encoder.passage_embed(missing), strict=True))
        query_vectors = next(iter(encoder.query_embed(query)))
        scores = [float((query_vectors @ self._vectors[text].T).max(axis=1).sum()) for text in texts]
        order = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
        return [chunks[index] for index in order[:top_n]]


class CrossEncoderReranker:
    """Local cross-encoder: no LLM calls, deterministic."""

    name = "cross-encoder"

    def __init__(self, settings, encoder=None, max_block_chars=2000):
        self.settings = settings
        self.encoder = encoder
        self.max_block_chars = max_block_chars

    def rerank(self, query, chunks, top_n, usage=None):
        if len(chunks) <= 1:
            return chunks[:top_n]
        encoder = self.encoder or _cross_encoder(self.settings.reranker_model, str(self.settings.model_cache_dir))
        texts = [_passage(chunk, self.max_block_chars) for chunk in chunks]
        scores = list(encoder.rerank(query, texts))
        order = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
        return [chunks[index] for index in order[:top_n]]
