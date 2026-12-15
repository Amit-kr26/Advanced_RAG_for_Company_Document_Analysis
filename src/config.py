import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _env_int(name, default, minimum=None, maximum=None):
    raw = os.getenv(name)
    if raw is None or raw == "":
        value = default
    else:
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _env_float(name, default, minimum=None, maximum=None):
    raw = os.getenv(name)
    if raw is None or raw == "":
        value = default
    else:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _env_str(name, default):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    openai_api_key: str
    llm_base_url: str
    extract_model: str
    mini_model: str
    embedding_model: str
    embedding_dimensions: int | None
    openai_timeout_s: float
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
    rate_limit_per_minute: int
    host: str
    port: int
    log_level: str

    def __post_init__(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")

    @property
    def data_dir(self):
        return self.base_dir / "data"

    @property
    def max_file_size_bytes(self):
        return self.max_file_size_mb * 1024 * 1024

    @property
    def max_total_bytes(self):
        return self.max_total_mb * 1024 * 1024

    def model_for_tier(self, tier):
        if tier == "extract":
            return self.extract_model
        if tier == "mini":
            return self.mini_model
        raise ValueError(f"Unknown model tier {tier!r}")

    def public_snapshot(self):
        return {
            "llm_base_url": self.llm_base_url,
            "extract_model": self.extract_model,
            "mini_model": self.mini_model,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "min_similarity": self.min_similarity,
        }

    @classmethod
    def from_env(cls, base_dir):
        load_dotenv(Path(base_dir) / ".env")
        api_key = (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("LLM_API_KEY (or OPENAI_API_KEY) is not set")
        dimensions_raw = (os.getenv("LLM_EMBEDDING_DIMENSIONS") or os.getenv("EMBEDDING_DIMENSIONS") or "").strip()
        dimensions = None
        if dimensions_raw:
            try:
                dimensions = int(dimensions_raw)
            except ValueError:
                raise ValueError(f"EMBEDDING_DIMENSIONS must be an integer, got {dimensions_raw!r}") from None
            if dimensions < 1:
                raise ValueError("EMBEDDING_DIMENSIONS must be >= 1")
        chat_model = _env_str("LLM_CHAT_MODEL", _env_str("EXTRACT_MODEL", _env_str("ANSWERING_MODEL", "gpt-4o-2024-08-06")))
        return cls(
            base_dir=Path(base_dir),
            openai_api_key=api_key,
            llm_base_url=_env_str("LLM_BASE_URL", _env_str("OPENAI_BASE_URL", "")),
            extract_model=chat_model,
            mini_model=_env_str("LLM_MINI_MODEL", _env_str("MINI_MODEL", chat_model)),
            embedding_model=_env_str("LLM_EMBEDDING_MODEL", _env_str("EMBEDDING_MODEL", "text-embedding-3-large")),
            embedding_dimensions=dimensions,
            openai_timeout_s=_env_float("LLM_TIMEOUT_S", _env_float("OPENAI_TIMEOUT_S", 60.0), minimum=1.0),
            min_similarity=_env_float("MIN_SIMILARITY", 0.10, minimum=-1.0, maximum=1.0),
            max_context_chars=_env_int("MAX_CONTEXT_CHARS", 24000, minimum=1000),
            chunk_size_tokens=_env_int("CHUNK_SIZE_TOKENS", 300, minimum=32),
            chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 50, minimum=0),
            parse_workers=_env_int("PARSE_WORKERS", 4, minimum=1),
            parse_batch_size=_env_int("PARSE_BATCH_SIZE", 2, minimum=1),
            max_files=_env_int("MAX_FILES", 10, minimum=1),
            max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 20, minimum=1),
            max_total_mb=_env_int("MAX_TOTAL_MB", 100, minimum=1),
            max_question_chars=_env_int("MAX_QUESTION_CHARS", 4000, minimum=1),
            api_key=os.getenv("API_KEY", "").strip(),
            rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 60, minimum=1),
            host=_env_str("HOST", "127.0.0.1"),
            port=_env_int("PORT", 8000, minimum=1, maximum=65535),
            log_level=_env_str("LOG_LEVEL", "INFO").upper(),
        )
