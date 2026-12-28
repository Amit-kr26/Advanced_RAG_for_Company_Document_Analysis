# Read-only demo on Render

The free plan has 512 MB of memory, so the demo serves a prebuilt copy of the four annual reports and skips reranking (`RERANKER=none`). Retrieval is weaker than with the default: Hit@5 of 0.59 instead of 0.77 on the held-out questions.

| Setting | Value |
|---|---|
| Build command | `sh deploy/render-build.sh` |
| Start command | `HOST=0.0.0.0 PORT=10000 READ_ONLY=true RERANKER=none uv run --no-sync python app.py` |
| Environment | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_CHAT_MODEL` |

The prebuilt index is `demo-collection.tar.gz` on the `demo-data` branch; the build downloads the four reports from their publishers. To replace it, build a collection locally, archive `data/corpora` without the `raw` and `parsed` folders and push it to that branch.
