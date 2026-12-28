import pytest

pytest.importorskip("mcp")


def test_ask_returns_the_answer_with_its_sources(monkeypatch):
    from src import mcp_server

    reply = {"status": "answered", "final_answer": 5, "citations": [{"filename": "a.pdf", "page": 2, "quote": "5", "score": 1}]}
    monkeypatch.setattr(mcp_server, "fetch", lambda method, path, **kwargs: reply)
    assert mcp_server.ask("q", "c")["sources"] == [{"file": "a.pdf", "page": 2, "quote": "5"}]
