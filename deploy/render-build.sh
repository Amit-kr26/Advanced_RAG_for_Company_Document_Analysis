#!/usr/bin/env sh
# Build step for a read-only demo on a small server: no parsing libraries, a prebuilt collection.
set -eu

pip install uv
uv sync --frozen --no-group parsing --no-group dev

(cd frontend && npm ci --no-audit --no-fund && npm run build)

mkdir -p data
curl -sSfL "https://github.com/Amit-kr26/Advanced_RAG_for_Company_Document_Analysis/releases/download/demo-data-v1/demo-collection.tar.gz" | tar -xzf - -C data

# Fetch the embedding model now so the first question does not wait for it.
uv run --no-sync python -c "from app import settings; from src.llm import LLMClient; LLMClient(settings).embed_query('warm up')"
