# Advanced RAG for Company Document Analysis

Question answering over annual reports. An answer comes with the quote it was taken from, the page number and a highlighted image of that page. If the quote or the figure cannot be checked against the retrieved text, the app says it has no verified answer.

It accepts PDF, DOCX, HTML and CSV. The backend is FastAPI, the interface is React, embeddings run locally, and the chat model can be any OpenAI-compatible endpoint.

![Headline figures from four annual reports](docs/screenshots/start.png)

![An answer next to the page it was read from](docs/screenshots/answer-with-source.png)

<details>
<summary>Company comparison, performance page and mobile view</summary>

![Comparison of two companies](docs/screenshots/comparison.png)
![Performance page](docs/screenshots/performance.png)
<img src="docs/screenshots/mobile-dark.png" alt="Phone layout in the dark theme" width="300">

</details>

## Quick start

With Docker:

```bash
cp .env.example .env              # set LLM_BASE_URL, LLM_API_KEY, LLM_CHAT_MODEL
docker compose up --build         # api, worker, redis, qdrant on http://127.0.0.1:8000
docker compose run --rm seed      # optional: build the demo collection
```

Without Docker (Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), Node 24):

```bash
cp .env.example .env
uv sync
(cd frontend && npm ci && npm run build)
uv run python -m evals.build_corpus   # optional demo collection
uv run python app.py
```

The demo collection is the annual reports of Apple, Microsoft, NVIDIA and Tesla (482 pages). The script downloads them and parses them on CPU, which takes about an hour.

The image build downloads the OCR and tokenizer files. The embedding and layout models are downloaded on first use and kept on the data volume.

To put a demo online, set `READ_ONLY=true` so visitors cannot upload or delete. Compose publishes the API on localhost only; set `API_KEY` or `READ_ONLY` before exposing it.

## How a question is answered

1. **Table lookup.** If the question matches one unambiguous table cell (company, line item, year), the value is read from SQLite and no model is called.
2. **Retrieval.** Otherwise, dense vectors and BM25 are searched and merged with reciprocal rank fusion. Tables are kept whole when chunking, or split by row with the header repeated.
3. **Extraction.** The model returns a figure or name with the exact quote it used.
4. **Checks.** Code confirms that the quote is in the cited chunk, the figure is in the quote, and the year and currency match the question. Units such as "in millions" are applied by code.

Comparisons run steps 2 to 4 once per company and refuse to rank figures that differ in metric, period or currency.

Optional, all off by default:

| Setting | Effect |
|---|---|
| `RERANKER=cross-encoder`, `llm` or `none` | Replace the ColBERT reranking with another method, or skip it |
| `CONTEXTUAL_RETRIEVAL` | Add a model-written line of context to each chunk before indexing |
| `QUERY_EXPANSION` | Split compound questions into several searches |
| `CORRECTIVE_RETRY` | Rewrite the query and try once more when nothing verifiable comes back |
| `PARENT_EXPANSION` | Include neighbouring chunks from the same page |

There is also a multi-step mode (`schema: agent`) for questions that need several lookups.

## Evaluation

37 questions on the Apple and Tesla FY2023 reports, asked against the four-company demo collection. Six of them have no answer in the documents.

| Answerable questions | Correct | Refused | Wrong |
|---|---|---|---|
| 31 | 28 (90%) | 2 | 1 |

All 6 unanswerable questions were refused. The wrong answer is Apple's cash: the model took the "Cash" line from the investment table instead of "cash and cash equivalents", and the checks passed it because that figure is printed on the page. Results move by a question or two between runs.

The questions and expected answers were drafted with an LLM from the parsed reports and have not been checked by hand. I also used this set to find bugs, so it measures the development set and not unseen questions. [Per-question results](evals/results.md).

Retrieval alone, on the 29 questions that have a known page:

| Variant | Hit@5 | MRR@5 | Seconds per query |
|---|---|---|---|
| Dense only | 0.72 | 0.51 | 0.04 |
| BM25 only | 0.59 | 0.43 | under 0.01 |
| Hybrid | 0.83 | 0.64 | 0.01 |
| Hybrid with cross-encoder | 0.83 | 0.54 | 2.44 |
| Hybrid with query expansion | 0.86 | 0.67 | 11.27 |

Hybrid search does clearly better than either half. The cross-encoder ranked the right page lower, so it is off. Query expansion gained one question for an extra model call on every query, so it is off too. The other optional settings have been run but not measured.

To reproduce: `uv run python -m evals.build_corpus` prints a collection id. Then run `uv run python -m evals.ablate --corpus-id <id>`, and with the app running, `uv run python -m evals.run_eval --corpus-id <id> --golden evals/golden.jsonl`.

## Architecture

```mermaid
flowchart LR
    UI[React] -->|REST and SSE| API[FastAPI]
    API -->|build job| Q[(Redis)]
    Q --> W[Worker]
    W --> P[Docling] --> C[Chunk] --> E[Embed] --> V[(Qdrant or FAISS)]
    C --> F[(Table facts, SQLite)]
    API --> F
    API --> R[Hybrid search] --> V
    R --> X[Chat model] --> K[Verify]
```

Every upload builds a new version of a collection and switches to it only when the build succeeds. Without `REDIS_URL`, builds run inside the API process.

| Path | Contents |
|---|---|
| `src/pipeline.py` | Parse, chunk, embed, extract table facts |
| `src/questions_processing.py` | Retrieve, extract and verify |
| `src/facts_lookup.py`, `src/comparison.py` | Table lookup and company comparison |
| `src/verification.py` | Units and evidence checks |
| `src/retrieval/` | Vector and BM25 search, fusion, reranking |
| `src/api/` | Routes, build jobs, rate limits |
| `frontend/src/` | React interface |
| `evals/` | Demo data, question set, ablations |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_CHAT_MODEL` | required | Chat model endpoint |
| `LLM_TIMEOUT_S` | `60` | Seconds per model call |
| `EMBEDDING_BACKEND` | `local` | `local` (ONNX on CPU) or `api` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it means rebuilding collections |
| `VECTOR_STORE`, `QDRANT_URL` | `faiss` | `qdrant` needs `uv sync --extra qdrant` |
| `REDIS_URL` | empty | Build worker and shared rate limits |
| `READ_ONLY` | `false` | Turn off uploading and deleting |
| `API_KEY` | empty | If set, send it as `X-API-Key` |
| `MAX_FILE_SIZE_MB` | `20` | Upload limit per file |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per client |

`.env.example` lists the rest.

## API

The schema is at `/openapi.json`.

| Endpoint | |
|---|---|
| `POST /api/v1/corpora` | Upload files, returns a job id |
| `POST /api/v1/corpora/{id}/versions` | Add files to a collection |
| `GET /api/v1/corpora`, `GET` and `DELETE /api/v1/corpora/{id}` | List, inspect, delete |
| `GET /api/v1/jobs/{job_id}` | Build progress |
| `POST /api/v1/corpora/{id}/questions` | Body: `{question, schema?}` |
| `POST /api/v1/corpora/{id}/questions/stream` | The same with progress as server-sent events |
| `POST /api/v1/corpora/{id}/batch-questions` | Up to 50 questions |
| `GET /api/v1/corpora/{id}/documents/{doc}/pages/{n}?quote=` | Highlighted page image |
| `GET /api/v1/stats` | Latency, tokens and outcomes |

## Development

```bash
uv run pytest && uv run ruff check .
cd frontend && npm test && npm run build
```

## Limitations

- English financial documents. OCR accuracy on scanned pages has not been measured.
- The checks show that a figure appears in the quoted text, not that it is the line item you meant.
- The table lookup only answers when a single value fits, so many questions go to the model.
- One build runs at a time.
- A collection's chunks and BM25 index are held in API memory.

## License

MIT
