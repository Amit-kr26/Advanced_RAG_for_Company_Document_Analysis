import pytest

from src.config import Settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_CHAT_MODEL", "test-chat")
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("RERANKER", "none")  # tests never download a model
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    return Settings.from_env(tmp_path)


@pytest.fixture
def documents():
    return [
        {"document_id": "apple1", "filename": "Apple_2022.pdf", "company": "Apple", "year": 2022},
        {"document_id": "msft1", "filename": "Microsoft_2022.pdf", "company": "Microsoft", "year": 2022},
    ]
