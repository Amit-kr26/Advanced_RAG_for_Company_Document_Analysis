import shutil
from pathlib import Path

import pytest

from src.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    shutil.copytree(REPO_ROOT / "static", tmp_path / "static")
    (tmp_path / "templates").mkdir()
    shutil.copy2(REPO_ROOT / "templates" / "index.html", tmp_path / "templates" / "index.html")
    return Settings.from_env(tmp_path)


@pytest.fixture
def documents():
    return [
        {"document_id": "apple1", "filename": "Apple_2022.pdf", "company": "Apple", "year": 2022},
        {"document_id": "msft1", "filename": "Microsoft_2022.pdf", "company": "Microsoft", "year": 2022},
    ]
