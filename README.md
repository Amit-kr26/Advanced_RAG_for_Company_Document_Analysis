# Evidence Desk

Ask questions about annual reports and get answers you can check. Each answer is checked in code against the passage it came from and linked to that passage, highlighted on the original page.

PDF, CSV, DOCX and HTML in. FastAPI and React. Works with any chat model behind an OpenAI-compatible API; embeddings and reranking run locally.

![An answer with its highlighted source page](docs/screenshots/answer-with-source.png)

<details>
<summary>More screenshots: first screen, comparison, performance dashboard, mobile dark theme</summary>

![First screen with example questions](docs/screenshots/start.png)
![Company comparison with chart, table and citations](docs/screenshots/comparison.png)
![Performance dashboard](docs/screenshots/performance.png)
<img src="docs/screenshots/mobile-dark.png" alt="Mobile layout in the dark theme" width="300">

</details>

## Retrieval and answering techniques

| Technique | What it does | Switch |
|---|---|---|
| Table-aware, heading-aware chunking | Tables stay intact; oversized ones are row-split with headers repeated | always on |
| Hybrid retrieval | Dense vectors and BM25 fused with reciprocal rank fusion, near-duplicates removed | always on |
| Cross-encoder reranking | A local cross-encoder reorders 50 candidates | `RERANKER=cross-encoder` (or `llm`) |
| Contextual retrieval | A model writes one situating sentence per chunk, indexed with it | `CONTEXTUAL_RETRIEVAL` |
| Query decomposition | Compound questions become several searches, fused | `QUERY_EXPANSION` |
| Corrective retry | If no verifiable answer comes out, the query is rewritten and tried once more | `CORRECTIVE_RETRY` |
| Parent expansion | Adds neighbouring chunks from the same page | `PARENT_EXPANSION` |
| Multi-hop agent | Bounded plan, retrieve, answer loop | schema `agent` |
| Structured facts path | Unambiguous table cells are answered from SQLite without a model call | always on |
| Deterministic verification | Quote, page, scale arithmetic, currency and period are checked in code | always on |

## Evaluation

Measured on 37 questions about the Apple and Tesla FY2023 annual reports, asked against the four-filing demo collection; 6 of them are unanswerable.

**Answers** ([per question](evals/results.md)): 26 of 31 answerable questions correct (84%), no wrong value given, and all 6 unanswerable questions refused. The five misses are refusals: the model paraphrased or mis-cited its quote, or found nothing. Questions and expected answers were AI-drafted from the parsed filings and have not been independently checked, and the set was used to find and fix bugs, so read it as a development set, not a held-out benchmark.

**Retrieval** over the 29 questions that have a gold page ([`evals/ablate.py`](evals/ablate.py)):

| Variant | Hit@5 | MRR@5 | Seconds per query |
|---|---|---|---|
| Dense only | 0.72 | 0.51 | 0.03 |
| BM25 only | 0.76 | 0.42 | under 0.01 |
| Hybrid (RRF) | 0.90 | 0.63 | 0.01 |
| Hybrid + cross-encoder | 0.79 | 0.54 | 4.38 |
| Hybrid + query decomposition | 0.86 | 0.60 | 78.82 |

Hybrid retrieval clearly beat either half. Neither the small local cross-encoder nor query decomposition helped on this set (one question is about 3.4 points), so both are off by default. Decomposition needs a model call per query, and 2 of those 29 calls failed and fell back to the plain question. Contextual retrieval, corrective retry and the multi-hop agent are implemented but not measured here.

To reproduce: `uv run python -m evals.fetch_docs`, then `uv run python -m evals.build_corpus` (parses the PDFs and prints a corpus id), then `uv run python -m evals.ablate --corpus-id <id>` and, with the app running, `uv run python -m evals.run_eval --corpus-id <id> --golden evals/golden.jsonl`.

## Architecture

```mermaid
flowchart LR
    UI[React UI] -->|REST and SSE| API[FastAPI]
    API -->|build job| Q[(Redis)]
    Q --> W[Worker]
    W --> P[Docling parse] --> C[Chunk] --> E[Embed] --> V[(Qdrant or FAISS)]
    C --> F[(Facts SQLite)]
    API --> R[Hybrid search] --> V
    R --> X[Rerank] --> A[Extract] --> K[Verify] --> API
    F --> A
    A --> M[Chat model]
```

Corpora are versioned: each upload builds a new immutable version and publishes it with an atomic pointer swap, so a failed build never disturbs the published one.

## Run with Docker

```bash
cp .env.example .env    # set LLM_BASE_URL, LLM_API_KEY, LLM_CHAT_MODEL
docker compose up --build
```

Starts `api`, `worker`, `redis` and `qdrant`; open http://127.0.0.1:8000. Models are downloaded on first use and kept on the `app-data` volume, so the first build takes noticeably longer. The API is published on loopback only; set `API_KEY` or `READ_ONLY` before exposing it.

### Demo data

```bash
docker compose run --rm seed
```

Downloads four public annual reports (Apple, Microsoft, NVIDIA, Tesla; 482 pages) and builds one collection with one-click example questions. Parsing runs on CPU and takes about an hour. For a public demo set `READ_ONLY=true`, which turns off uploading and deleting. Without Docker: `uv run python -m evals.build_corpus`.

## Run locally

Needs Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Node 24. Redis is optional: without `REDIS_URL`, builds run inside the API process.

```bash
cp .env.example .env
uv sync
(cd frontend && npm ci && npm run build)
uv run python app.py
```

For UI development, `npm run dev` in `frontend/` proxies `/api` to port 8000.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_CHAT_MODEL` | required | Chat model endpoint |
| `LLM_TIMEOUT_S` | `60` | Per-call timeout |
| `EMBEDDING_BACKEND` | `local` | `local` (ONNX on CPU) or `api` (`/embeddings` endpoint) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Required for `api`; changing it requires rebuilding corpora |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY` | chat values | Used when the backend is `api` |
| `RERANKER`, `RERANKER_MODEL`, `RERANK_CANDIDATES` | `none`, MiniLM cross-encoder, `50` | Reranking |
| `VECTOR_STORE`, `QDRANT_URL`, `QDRANT_PATH` | `faiss` | `qdrant` needs `uv sync --extra qdrant` |
| `REDIS_URL` | empty | Enables the build worker and shared rate limits |
| `PARSE_WORKERS` | `1` | Parallel PDF parsers; each needs about 2 GB of RAM |
| `API_KEY` | empty | If set, callers send it as `X-API-Key` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per client; uploads get a sixth, job polling five times |

See `.env.example` for the rest (chunking, upload limits, host and port).

## HTTP API

The OpenAPI schema is served at `/openapi.json`.

| Endpoint | Description |
|---|---|
| `POST /api/v1/corpora` | Upload files; returns `202 {corpus_id, job_id, version}` |
| `POST /api/v1/corpora/{id}/versions` | Add files as a new version |
| `GET /api/v1/corpora`, `GET`/`DELETE /api/v1/corpora/{id}` | List, inspect, delete |
| `GET /api/v1/jobs/{job_id}` | Build status and stage |
| `POST /api/v1/corpora/{id}/questions` | `{question, schema?}`; `schema` is `auto`, `number`, `name`, `names`, `boolean`, `comparative` or `agent` |
| `POST /api/v1/corpora/{id}/questions/stream` | Same, as server-sent `stage`, `result` and `error` events |
| `POST /api/v1/corpora/{id}/batch-questions` | Up to 50 questions |
| `GET /api/v1/corpora/{id}/documents/{doc}/pages/{n}?quote=` | Highlighted page image |
| `GET /api/v1/metrics` | Latency by stage, tokens, outcomes |

## Code map

| Path | What is there |
|---|---|
| `src/pipeline.py` | Parse, merge, chunk, embed, extract facts |
| `src/questions_processing.py` | Retrieve, extract and verify one answer |
| `src/facts_lookup.py`, `src/comparison.py` | The table shortcut and cross-company comparison |
| `src/verification.py` | Unit arithmetic and evidence checks |
| `src/retrieval/` | Vector and BM25 search, fusion, reranking |
| `src/api/` | FastAPI routes, build jobs, rate limits |
| `frontend/src/` | React interface |
| `evals/` | Demo seeding, golden set, ablations |

## Development

```bash
uv run pytest && uv run ruff check .
cd frontend && npm test && npm run build
```

## Limitations

- English financial documents; OCR quality on scanned pages is not reported.
- One build at a time. More workers need per-corpus locking first.
- The retriever loads a corpus's chunks and BM25 index into API memory.
- The context budget is measured in characters, not model tokens.
- Verification shows that a value appears in the quoted evidence, not that it is the right line item for the question.

## License

MIT
