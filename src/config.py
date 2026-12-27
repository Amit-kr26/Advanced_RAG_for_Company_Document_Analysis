import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


def _first_present(names):
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip() != "":
            return raw.strip(), name
    return None, names[0]


def _env_int(names, default, minimum=None, maximum=None):
    if isinstance(names, str):
        names = (names,)
    raw, used_name = _first_present(names)
    if raw is None:
        value = default
    else:
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{used_name} must be an integer, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{used_name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{used_name} must be <= {maximum}, got {value}")
    return value


def _env_float(names, default, minimum=None, maximum=None):
    if isinstance(names, str):
        names = (names,)
    raw, used_name = _first_present(names)
    if raw is None:
        value = default
    else:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{used_name} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{used_name} must be a finite number, got {raw!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{used_name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{used_name} must be <= {maximum}, got {value}")
    return value


def _env_str(names, default):
    if isinstance(names, str):
        names = (names,)
    raw, _used = _first_present(names)
    if raw is None:
        return default
    return raw


def _env_bool(name):
    return _env_str(name, "false").lower() in ("1", "true", "yes")


def _env_url(name, default=""):
    url = _env_str(name, default)
    if url:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"{name} must be an http(s) URL, got {url!r}")
    return url


LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    llm_api_key: str
    llm_base_url: str
    chat_model: str
    llm_timeout_s: float
    embedding_backend: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    embedding_dimensions: int | None
    min_similarity: float
    max_context_chars: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    parse_workers: int
    parse_batch_size: int
    max_files: int
    max_file_size_mb: int
    max_total_mb: int
    max_question_chars: int
    api_key: str
    read_only: bool
    rate_limit_per_minute: int
    host: str
    port: int
    log_level: str
    tokenizer_encoding: str
    trust_proxy: bool
    reranker: str
    reranker_model: str
    rerank_candidates: int
    agent_max_steps: int
    parent_expansion: bool
    contextual_retrieval: bool
    query_expansion: bool
    corrective_retry: bool
    answer_cache_size: int
    vector_store: str
    qdrant_url: str
    qdrant_path: str
    redis_url: str

    def __post_init__(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.max_total_mb < self.max_file_size_mb:
            raise ValueError("MAX_TOTAL_MB must be >= MAX_FILE_SIZE_MB")
        if self.reranker not in ("none", "llm", "cross-encoder", "colbert"):
            raise ValueError(f"RERANKER must be 'none', 'llm', 'cross-encoder' or 'colbert', got {self.reranker!r}")
        if self.embedding_backend not in ("local", "api"):
            raise ValueError(f"EMBEDDING_BACKEND must be 'local' or 'api', got {self.embedding_backend!r}")
        if self.vector_store not in ("faiss", "qdrant"):
            raise ValueError(f"VECTOR_STORE must be 'faiss' or 'qdrant', got {self.vector_store!r}")

    @property
    def data_dir(self):
        return self.base_dir / "data"

    @property
    def max_file_size_bytes(self):
        return self.max_file_size_mb * 1024 * 1024

    @property
    def max_total_bytes(self):
        return self.max_total_mb * 1024 * 1024

    @property
    def model_cache_dir(self):
        return self.data_dir / "models"

    def public_snapshot(self):
        return {
            "llm_base_url": self.llm_base_url,
            "chat_model": self.chat_model,
            "embedding_backend": self.embedding_backend,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "min_similarity": self.min_similarity,
            "reranker": self.reranker,
            "rerank_candidates": self.rerank_candidates,
            "agent_max_steps": self.agent_max_steps,
            "parent_expansion": self.parent_expansion,
            "contextual_retrieval": self.contextual_retrieval,
            "query_expansion": self.query_expansion,
            "corrective_retry": self.corrective_retry,
            "vector_store": self.vector_store,
            "tokenizer_encoding": self.tokenizer_encoding,
        }

    @classmethod
    def from_env(cls, base_dir):
        load_dotenv(Path(base_dir) / ".env")
        required = {name: _env_str(name, "") for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_CHAT_MODEL")}
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError(f"Set {', '.join(missing)} (see .env.example)")
        base_url = _env_url("LLM_BASE_URL")
        backend = _env_str("EMBEDDING_BACKEND", "local").lower()
        embedding_model = _env_str("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL if backend == "local" else "")
        if not embedding_model:
            raise RuntimeError("Set EMBEDDING_MODEL when EMBEDDING_BACKEND=api")
        host = _env_str("HOST", "127.0.0.1")
        if not re.fullmatch(r"[A-Za-z0-9.\-:]+", host):
            raise ValueError(f"HOST must be a hostname or IP address, got {host!r}")
        log_level = _env_str("LOG_LEVEL", "INFO").upper()
        if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL, got {log_level!r}")
        return cls(
            base_dir=Path(base_dir),
            llm_api_key=required["LLM_API_KEY"],
            llm_base_url=base_url,
            chat_model=required["LLM_CHAT_MODEL"],
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 60.0, minimum=1.0, maximum=600.0),
            embedding_backend=backend,
            embedding_model=embedding_model,
            embedding_base_url=_env_url("EMBEDDING_BASE_URL", base_url),
            embedding_api_key=_env_str("EMBEDDING_API_KEY", required["LLM_API_KEY"]),
            embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", 0, minimum=0) or None,
            min_similarity=_env_float("MIN_SIMILARITY", 0.10, minimum=-1.0, maximum=1.0),
            max_context_chars=_env_int("MAX_CONTEXT_CHARS", 24000, minimum=1000),
            chunk_size_tokens=_env_int("CHUNK_SIZE_TOKENS", 300, minimum=32),
            chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 50, minimum=0),
            parse_workers=_env_int("PARSE_WORKERS", 1, minimum=1),
            parse_batch_size=_env_int("PARSE_BATCH_SIZE", 2, minimum=1),
            max_files=_env_int("MAX_FILES", 10, minimum=1),
            max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 20, minimum=1),
            max_total_mb=_env_int("MAX_TOTAL_MB", 100, minimum=1),
            max_question_chars=_env_int("MAX_QUESTION_CHARS", 4000, minimum=1),
            api_key=_env_str("API_KEY", ""),
            read_only=_env_str("READ_ONLY", "").lower() in ("1", "true", "yes"),
            rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 60, minimum=1),
            host=host,
            port=_env_int("PORT", 8000, minimum=1, maximum=65535),
            log_level=log_level,
            tokenizer_encoding=_env_str("TOKENIZER_ENCODING", "o200k_base"),
            trust_proxy=_env_str("TRUST_PROXY", "").lower() in ("1", "true", "yes"),
            reranker=_env_str("RERANKER", "colbert").lower(),
            reranker_model=_env_str(
                "RERANKER_MODEL", COLBERT_MODEL if _env_str("RERANKER", "colbert").lower() == "colbert" else DEFAULT_RERANKER_MODEL
            ),
            rerank_candidates=_env_int("RERANK_CANDIDATES", 50, minimum=1, maximum=200),
            agent_max_steps=_env_int("AGENT_MAX_STEPS", 3, minimum=1, maximum=8),
            parent_expansion=_env_bool("PARENT_EXPANSION"),
            contextual_retrieval=_env_bool("CONTEXTUAL_RETRIEVAL"),
            query_expansion=_env_bool("QUERY_EXPANSION"),
            corrective_retry=_env_bool("CORRECTIVE_RETRY"),
            answer_cache_size=_env_int("ANSWER_CACHE_SIZE", 128, minimum=0),
            vector_store=_env_str("VECTOR_STORE", "faiss").lower(),
            qdrant_url=_env_str("QDRANT_URL", ""),
            qdrant_path=_env_str("QDRANT_PATH", ""),
            redis_url=_env_str("REDIS_URL", ""),
        )
