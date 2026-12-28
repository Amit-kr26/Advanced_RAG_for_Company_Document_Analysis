# Advanced RAG for Company Document Analysis

Ask questions about annual reports and check every answer on the page it came from. An answer arrives with the quoted text, the page number and a highlighted image of that page. If the quote or the figure cannot be checked against the retrieved text, the app says it has no verified answer.

![Asking for Microsoft's revenue and opening the page with the figure highlighted](docs/screenshots/demo.gif)

On two companies held out from development, the right page is in the top five results for 77% of questions, and 35 of 45 sampled questions are answered correctly, with 3 wrong and 7 refused. [How that was measured](#evaluation).

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [How a question is answered](#how-a-question-is-answered)
- [Evaluation](#evaluation)
- [Architecture](#architecture)
- [Configuration](#configuration), [API](#api) and [assistant tools](#use-from-an-assistant)
- [Limitations](#limitations)

## What it does

- Reads PDF, DOCX, HTML and CSV filings, with OCR for scanned pages.
- Finds passages with hybrid search (dense vectors and BM25) and ColBERT reranking.
- Answers simple table lookups without calling a model.
- Works out growth, ratios and differences from two cited figures.
- Compares companies, and understands follow-ups such as "and in 2022?".
- Streams each step while it works, and records latency and token use.
- Serves the same answers to AI assistants over MCP.

Python and FastAPI, React and TypeScript, local embeddings and reranking on CPU, and any OpenAI-compatible chat endpoint.

![Start screen with example questions and headline figures](docs/screenshots/start.png)

| Comparing two companies | A figure computed from two cited values |
|---|---|
| ![Comparison of Apple and Tesla revenue](docs/screenshots/comparison.png) | ![Revenue growth with both source rows](docs/screenshots/calculation.png) |

<details>
<summary>Source page view, performance page and phone layout</summary>

![An answer next to the page it was read from](docs/screenshots/answer-with-source.png)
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

The image build downloads the OCR and tokenizer files. The embedding, reranking and layout models are downloaded on first use and kept on the data volume.

[`deploy/`](deploy/README.md) has the settings for a read-only demo on a 512 MB server.

To put a demo online, set `READ_ONLY=true` so visitors cannot upload or delete. Compose publishes the API on localhost only; set `API_KEY` or `READ_ONLY` before exposing it.

## How a question is answered

1. **Scope.** A follow-up is first rewritten as a standalone question. A question that names a company searches only that company's documents.
2. **Table lookup.** If the question matches one unambiguous table cell (company, line item, year), the value is read from SQLite and no model is called.
3. **Retrieval.** Dense vectors and BM25 are merged with reciprocal rank fusion, and the top 50 are reranked with ColBERT (late interaction, on CPU). Each table piece is indexed with its row labels and column headers.
4. **Extraction.** The model returns a figure or name with the exact quote it used.
5. **Checks.** Code confirms that the quote is in the cited chunk, the figure is in the quote, and the year and currency match the question. Units such as "in millions" are applied by code.

Comparisons run steps 3 to 5 once per company and refuse to rank figures that differ in metric, period or currency. For growth, ratios and differences the model only names the two figures to fetch; code does the arithmetic and shows the formula with both sources.

| Setting | Default | Effect |
|---|---|---|
| `RERANKER` | `colbert` | Or `cross-encoder`, `llm`, `none` |
| `CONTEXTUAL_RETRIEVAL` | off | Add a model-written line of context to each chunk before indexing |
| `QUERY_EXPANSION` | off | Split compound questions into several searches |
| `CORRECTIVE_RETRY` | off | Rewrite the query and try once more when nothing verifiable comes back |
| `PARENT_EXPANSION` | off | Include neighbouring chunks from the same page |

There is also a multi-step mode (`schema: agent`) for questions that need several lookups.

Text from documents is passed to the model as untrusted data, and an answer that is not backed by its quote is dropped, so instructions planted in a file cannot dictate a figure.

## Evaluation

**Question set.** [`evals/build_xbrl.py`](evals/build_xbrl.py) builds 204 lookup questions and 36 calculation questions from the structured data each company filed with the SEC, so the expected answers do not come from a model. Apple and Tesla were used for development; Microsoft and NVIDIA were held out.

**Retrieval** on the 92 held-out questions with a known page:

| Step | Hit@5 | MRR@5 |
|---|---|---|
| Hybrid search over all four reports | 0.48 | 0.31 |
| Search only the named company | 0.53 | 0.33 |
| Keep row labels in indexed tables | 0.60 | 0.41 |
| Strip table padding | 0.59 | 0.42 |
| Rerank with ColBERT | **0.77** | **0.59** |

For comparison on the final index: dense only 0.41, BM25 only 0.35, cross-encoder reranking 0.61. Full tables: [held-out](evals/results/retrieval-test.md), [development](evals/results/retrieval-dev.md).

**Answers**, on a fixed sample of 50 held-out questions, 45 of them answerable, with the same chat model before and after:

| | Correct | Wrong | Refused |
|---|---|---|---|
| Before the changes above | 21 | 6 | 18 |
| Now | **35 (78%)** | **3** | **7** |

All 5 unanswerable questions were refused both times. The 18 held-out calculation questions were all correct. Per question: [before](evals/results/answers-before.md), [now](evals/results/answers-test.md), [calculations](evals/results/answers-calculations.md).

**What did not help**

- Corrective retry, on 50 development questions: the same number correct, but wrong answers rose from 3 to 7 because refusals became guesses. It stays off.
- The cross-encoder trails ColBERT by a wide margin on both splits.
- Searching page images (ColModernVBERT) took 36 seconds a page on CPU and did not rank the right page first in a spot check.
- Contextual retrieval, query expansion and the multi-step mode are not measured on this set.

The questions are templated, the held-out sample is small, and a figure's page was located by matching its printed value and label. A second set of 37 hand-phrased questions, drafted with an LLM and used for debugging, is answered 31 of 31 with all 6 unanswerable ones refused ([results](evals/results/answers-original.md)).

To reproduce: `uv run python -m evals.build_corpus` prints a collection id. Then run `uv run python -m evals.ablate --corpus-id <id> --golden evals/xbrl.jsonl --split test`, and with the app running, `uv run python -m evals.run_eval --corpus-id <id> --golden evals/xbrl.jsonl --split test --sample 50`.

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
| `src/calculation.py`, `src/followup.py` | Arithmetic over cited figures, follow-up rewriting |
| `src/mcp_server.py` | Tools for MCP clients |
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

## Use from an assistant

With the app running, `uv run --extra mcp python -m src.mcp_server` is an MCP server (stdio) with two tools, `list_collections` and `ask`. Set `APP_URL` and `API_KEY` if needed.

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

[MIT](LICENSE)
