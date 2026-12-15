# Advanced RAG for Company Document Analysis

Upload annual-report PDFs, build a searchable corpus, and ask questions that are answered only from retrieved evidence — with citations, verification, and deterministic comparisons.

## How it works

1. **Parse** — Docling converts each PDF to structured JSON (text blocks, tables with grids, pictures metadata).
2. **Merge** — parsed blocks become clean page text with markdown tables grouped with their headers and footnotes.
3. **Chunk** — pages are split into token-bounded chunks. Markdown tables stay intact (oversized tables are row-split with headers repeated), and each chunk carries its section heading as context.
4. **Embed** — chunks are embedded with the configured embedding model and stored in per-document FAISS indexes, each with an ID manifest that is validated (model, dimensions, chunk count, chunk IDs) before use.
5. **Retrieve** — dense vector search and BM25 are fused with reciprocal rank fusion, de-duplicated, and gated by a minimum similarity.
6. **Answer** — the model extracts a typed, evidence-carrying answer (verbatim quote, chunk ID, page, raw and normalized value, currency, scale, fiscal period). Deterministic verification checks the quote, page, scale arithmetic, currency, and period before the answer is accepted. Comparative questions extract one verified value per company and pick the winner in code.

Corpora are versioned: each upload builds a new immutable version offline and publishes it atomically, so a failed build never disturbs the previously published corpus.

## Setup

Requires Python 3.11 or 3.12 (pinned dependencies do not yet support newer versions).

```bash
cp .env.example .env
pip install -r requirements.txt
```

The LLM layer is provider-generic and configured entirely through `.env`. Any OpenAI-compatible endpoint works (OpenAI, a Gemini OpenAI-compatible endpoint, a local server such as Ollama or vLLM) by setting `LLM_BASE_URL`. Models are never hardcoded in call paths: `LLM_CHAT_MODEL`, `LLM_MINI_MODEL`, and `LLM_EMBEDDING_MODEL` select them. Legacy names (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `ANSWERING_MODEL`, `EXTRACT_MODEL`, `MINI_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `OPENAI_TIMEOUT_S`) are accepted as fallbacks. Settings are loaded from `.env` in the project root automatically.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | required | API key for the configured endpoint |
| `LLM_BASE_URL` | OpenAI default | API base URL of any OpenAI-compatible provider |
| `LLM_CHAT_MODEL` | `gpt-4o-2024-08-06` | Model used for extraction |
| `LLM_MINI_MODEL` | chat model | Model reserved for lightweight tasks |
| `LLM_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model (must match when querying an existing corpus) |
| `LLM_EMBEDDING_DIMENSIONS` | provider native | Truncated embedding size, if supported |
| `LLM_TIMEOUT_S` | `60` | Per-call timeout |
| `MIN_SIMILARITY` | `0.10` | Minimum cosine similarity for evidence |
| `MAX_CONTEXT_CHARS` | `24000` | Context budget per question |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `300` / `50` | Chunking |
| `PARSE_WORKERS` / `PARSE_BATCH_SIZE` | `4` / `2` | PDF parsing parallelism |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `MAX_FILES` / `MAX_FILE_SIZE_MB` / `MAX_TOTAL_MB` | `10` / `20` / `100` | Upload limits, enforced while streaming |
| `MAX_QUESTION_CHARS` | `4000` | Question length limit |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client request budget |
| `API_KEY` | empty (disabled) | If set, callers must send it as the `X-API-Key` header |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address |

## Run

```bash
python app.py
```

Open `http://127.0.0.1:8000/`, upload PDFs, wait for processing to finish, then ask questions. For comparisons, quote company names: `Which company had higher revenue in 2022, "Apple" or "Microsoft"?`

## HTTP API

| Endpoint | Description |
|---|---|
| `GET /` | Web UI |
| `GET /healthz` | Liveness: process up and config loaded (corpus count included when no API key is set) |
| `GET /readyz` | Readiness: data directory can be created |
| `POST /api/v1/corpora` | Upload PDFs (`files`), returns `202 {corpus_id, job_id, version}` |
| `POST /api/v1/corpora/{corpus_id}/versions` | Add PDFs as a new corpus version |
| `GET /api/v1/corpora` | List corpora with document metadata |
| `GET /api/v1/corpora/{corpus_id}` | Corpus manifest for the published version |
| `DELETE /api/v1/corpora/{corpus_id}` | Delete a corpus and all its versions |
| `GET /api/v1/jobs/{job_id}` | Build job status and stage (`queued`, `parsing`, `merging`, `chunking`, `embedding`, `ready`, `failed`) |
| `POST /api/v1/corpora/{corpus_id}/questions` | JSON `{question, schema?}` → `{status, schema, final_answer, reasoning_summary, citations, verification, comparative, usage}` |
| `POST /api/v1/ask` | Same, against the most recent corpus |
| `POST /upload_pdfs/` / `POST /ask_question/` | HTML-fragment adapters for form clients |

`schema` is one of `auto` (inferred from the question), `number`, `name`, `names`, `boolean`, `comparative`. Answers carry `status` (`answered`, `not_found`, `invalid_evidence`) and `citations` with document, page, chunk ID, quote, and score. Comparative answers include per-company values, currencies, periods, and exclusion reasons, with the winner selected deterministically.

Errors use a single JSON shape: `{"error": {"code", "message", "request_id"}}`.

Programmatic use:

```bash
JOB=$(curl -s -F files=@report.pdf http://127.0.0.1:8000/api/v1/corpora)
curl -s -H 'Content-Type: application/json' \
  -d '{"question": "What was total revenue in 2022?", "schema": "number"}' \
  http://127.0.0.1:8000/api/v1/corpora/<corpus_id>/questions
```

## Layout

- `app.py` — FastAPI app, corpus/job/question endpoints, streaming uploads, auth and rate limiting
- `src/config.py` — single validated settings object built from `.env`
- `src/store.py` — versioned corpus storage with atomic publishing
- `src/pdf_parsing.py` — Docling PDF conversion to structured JSON
- `src/parsed_reports_merging.py` — page text preparation with table grouping
- `src/text_splitter.py` — table-aware, heading-aware chunking
- `src/ingestion.py` — embedding and FAISS index creation with alignment guarantees
- `src/retrieval.py` — hybrid dense + BM25 retrieval with rank fusion
- `src/llm.py` — provider-generic LLM client (chat extraction and embeddings)
- `src/prompts.py` — extraction instructions per answer kind
- `src/schemas.py` — evidence-carrying extraction schemas
- `src/verification.py` — deterministic quote/page/scale/currency/period checks
- `src/questions_processing.py` — question routing, schema inference, per-company comparison
- `src/pipeline.py` — parse → merge → chunk → embed orchestration
- `templates/`, `static/` — web UI (no third-party runtime assets)

## Data layout

Runtime state lives under `data/corpora/<corpus_id>/v<n>/` (`raw/`, `parsed/`, `merged/`, `chunked/`, `vector_dbs/`, `manifest.json`, `job.json`). The published version is selected by an atomically-swapped `current.json` pointer. The `data/` directory is git-ignored; delete it to reset the application to an empty state.
