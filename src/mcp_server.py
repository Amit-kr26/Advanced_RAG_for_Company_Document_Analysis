"""Expose the running app to MCP clients (assistants and IDEs) over stdio.

uv run --extra mcp python -m src.mcp_server
"""

import os

import httpx
from mcp.server import MCPServer

mcp = MCPServer("company-document-analysis")


def client():
    key = os.getenv("API_KEY")
    return httpx.Client(
        base_url=os.getenv("APP_URL", "http://127.0.0.1:8000"), headers={"X-API-Key": key} if key else {}, timeout=300
    )


def fetch(method, path, **kwargs):
    with client() as http:
        response = http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()


@mcp.tool()
def list_collections() -> list[dict]:
    """The document collections that can be asked about, with the companies and years in each."""
    return [
        {"id": c["corpus_id"], "documents": [{"company": d.get("company"), "year": d.get("year")} for d in c["documents"]]}
        for c in fetch("GET", "/api/v1/corpora")["corpora"]
    ]


@mcp.tool()
def ask(question: str, collection_id: str) -> dict:
    """Ask about company filings. Returns a verified answer with the quote and page it came from, or says it has none."""
    answer = fetch("POST", f"/api/v1/corpora/{collection_id}/questions", json={"question": question})
    return {
        "status": answer["status"],
        "answer": answer["final_answer"],
        "explanation": answer.get("reasoning_summary"),
        "sources": [{"file": c.get("filename"), "page": c.get("page"), "quote": c.get("quote")} for c in answer["citations"]],
    }


if __name__ == "__main__":
    mcp.run()
