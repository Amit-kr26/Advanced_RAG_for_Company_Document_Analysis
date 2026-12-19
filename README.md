# Advanced RAG for Company Document Analysis

Upload annual-report PDFs (or CSV/DOCX/HTML), build a searchable corpus, and ask questions that are answered only from retrieved evidence — with citations, verification, and deterministic comparisons.

## How it works

1. **Parse** — Docling converts each PDF to structured JSON (text blocks, tables with grids, pictures metadata).
2. **Merge** — parsed blocks become clean page text with markdown tables grouped with their headers and footnotes.
3. **Chunk** — pages are split into token-bounded chunks. Markdown tables stay intact (oversized tables are row-split with headers repeated), and each chunk carries its section heading as context.
4. **Embed** — chunks are embedded with the configured embedding model and stored in per-document FAISS indexes, each with an ID manifest that is validated (model, dimensions, chunk count, chunk IDs) before use.
5. **Retrieve** — dense vector search and BM25 are fused with reciprocal rank fusion, de-duplicated, and gated by minimum similarity or a strong lexical (BM25) match.
6. **Answer** — the model extracts a typed, evidence-carrying answer (verbatim quote, chunk ID, page, raw and normalized value, currency, scale, fiscal period). Deterministic verification checks that the quote supports the value in the cited chunk, plus page, scale arithmetic, currency, and period before the answer is accepted. Comparative questions extract one verified value per company (same metric and period) and pick the winner in code; incomplete comparisons are reported as `partial`.

Corpora are versioned: each upload builds a new immutable version offline and publishes it atomically, so a failed build never disturbs the previously published corpus.

## Architecture

```mermaid
flowchart LR
    U[Upload PDFs] --> V[Versioned corpus dir]
    V --> P[Docling parse]
    P --> M[Merge page text]
    M --> C[Table and heading aware chunks]
    C --> F[Facts SQLite]
    C --> E[Embeddings FAISS or Qdrant]
    E --> R[Hybrid dense plus BM25 RRF]
    R --> X[Optional reranker]
    X --> A[Answer path: facts SQL, one-shot extraction, agent loop]
    A --> K[Deterministic verification]
    K --> O[Answer with citations and usage]
```

## Design decisions

| Decision | Alternative | Why | Cost |
|---|---|---|---|
| Versioned corpus dirs with atomic pointer swap | Replace files in place | Failed builds never disturb the published corpus; rollback is a pointer move | Extra disk per version |
| Per-document FAISS files plus chunk manifests | One merged index | Simple, inspectable, per-document rebuilds; fine at demo scale | Linear scan across documents at query time |
| Hybrid dense + BM25 with RRF | Dense only | Financial questions hinge on exact numbers and names that dense embeddings blur | Slightly more memory per corpus |
| Evidence-carrying extraction + deterministic verification | Trust the LLM output | Quotes, pages, scale arithmetic, currency and period are checked in code before an answer is accepted | Stricter answers, occasional rejections |
| Per-company comparative extraction with a code-side winner | One LLM comparison call | Values cannot be swapped across companies; ties and currency mismatches become explicit | N model calls per comparison |
| Structured facts SQL path before the LLM | Always RAG | Exact table cells answer deterministically and auditably | Heuristic metric matching; falls back when ambiguous |
| Provider-generic LLM client via env | Provider-specific SDK branches | Any OpenAI-compatible endpoint works without code changes | Assumes OpenAI-compatible API shape |
| Single-process job runner | Queue and workers | Honest for a local deployment; no Redis dependency | No multi-worker support; documented |

## Limitations

- Single-process job registry and rate limiters; multi-worker or multi-replica deployments are not supported.
- English-only financial documents; OCR quality on scanned PDFs is not surfaced per page.
- Per-document FAISS files are scanned linearly across documents.
- The context budget is measured in characters, not model tokens.
- The Docling pin is old; upgrading requires re-validating parsing on real reports.

## Setup

Requires Python 3.11 or 3.12 (pinned dependencies do not yet support newer versions).

```bash
cp .env.example .env
uv sync --no-group dev   # uv.lock is the canonical dependency set
# or: pip install -r requirements.txt
```

Docker: `docker compose up --build` (mounts `./data` for corpus storage).

The LLM layer is provider-generic and configured entirely through `.env`. Any OpenAI-compatible endpoint works (OpenAI, a Gemini OpenAI-compatible endpoint, a local server such as Ollama or vLLM) by setting `LLM_BASE_URL`. Models are never hardcoded in call paths: `LLM_CHAT_MODEL` and `LLM_EMBEDDING_MODEL` select them. Legacy names (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `ANSWERING_MODEL`, `EXTRACT_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `OPENAI_TIMEOUT_S`) are accepted as fallbacks. Settings are loaded from `.env` in the project root automatically.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | required | API key for the configured endpoint |
| `LLM_BASE_URL` | OpenAI default | API base URL of any OpenAI-compatible provider |
| `LLM_CHAT_MODEL` | `gpt-4o-2024-08-06` | Model used for extraction |
| `LLM_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model (must match when querying an existing corpus) |
| `LLM_EMBEDDING_DIMENSIONS` | provider native | Truncated embedding size, if supported |
| `LLM_TIMEOUT_S` | `60` | Per-call timeout |
| `MIN_SIMILARITY` | `0.10` | Minimum cosine similarity for evidence |
| `RERANKER` | `none` | `llm` reorders over-retrieved candidates with a listwise LLM ranking before answering |
| `RERANK_CANDIDATES` | `50` | Candidate pool size fed to the reranker |
| `VECTOR_STORE` | `faiss` | `qdrant` switches vector storage to Qdrant (install the extra: `uv sync --extra qdrant` or `pip install qdrant-client`) |
| `QDRANT_URL` / `QDRANT_PATH` | empty / `data/qdrant` | Qdrant server URL, or a local persistence path |
| `MAX_CONTEXT_CHARS` | `24000` | Context budget per question |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `300` / `50` | Chunking |
| `PARSE_WORKERS` / `PARSE_BATCH_SIZE` | `4` / `2` | PDF parsing parallelism |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `MAX_FILES` / `MAX_FILE_SIZE_MB` / `MAX_TOTAL_MB` | `10` / `20` / `100` | Upload limits, enforced while streaming (PDF, CSV, DOCX, HTML) |
| `MAX_QUESTION_CHARS` | `4000` | Question length limit |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client budget: questions get this rate, uploads one sixth of it, job polling five times it |
| `TOKENIZER_ENCODING` | `o200k_base` | Tokenizer used to measure chunk sizes |
| `TRUST_PROXY` | `false` | Honor `X-Forwarded-For` for rate limiting (only behind a trusted proxy) |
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
| `GET /readyz` | Readiness: data directory can be created (corpus count included when no API key is set) |
| `POST /api/v1/corpora` | Upload PDFs (`files`), returns `202 {corpus_id, job_id, version}` |
| `POST /api/v1/corpora/{corpus_id}/versions` | Add PDFs as a new corpus version |
| `GET /api/v1/corpora` | List corpora with document metadata |
| `GET /api/v1/corpora/{corpus_id}` | Corpus manifest for the published version |
| `DELETE /api/v1/corpora/{corpus_id}` | Delete a corpus and all its versions |
| `GET /api/v1/jobs/{job_id}` | Build job status and stage (`queued`, `parsing`, `merging`, `chunking`, `embedding`, `ready`, `failed`) |
| `POST /api/v1/corpora/{corpus_id}/questions` | JSON `{question, schema?}` → `{status, schema, final_answer, reasoning_summary, citations, verification, comparative, usage}` |
| `POST /api/v1/corpora/{corpus_id}/batch-questions` | JSON `{questions: [..], schema?}` → per-question results (max 50) |
| `POST /api/v1/ask` | Same, against the most recent corpus |
| `POST /upload_pdfs/` / `POST /ask_question/` | HTML-fragment adapters for form clients |

`schema` is one of `auto` (inferred from the question), `number`, `name`, `names`, `boolean`, `comparative`, `agent` (bounded multi-hop retrieval loop; comparative questions inside it delegate to the comparative path). Numeric questions may be answered by the deterministic facts SQL path when a single unambiguous table cell matches; those responses carry `path: "facts_sql"`. Answers carry `status` (`answered`, `partial`, `not_found`, `invalid_evidence`), `citations` with document, page, chunk ID, quote, and score, plus `corpus_id`, `corpus_version`, and `request_id`. Comparative answers include per-company values, currencies, periods, and exclusion reasons, with the winner selected deterministically.

JSON endpoints use a single error shape: `{"error": {"code", "message", "request_id"}}`. The HTML-fragment adapters return HTML error fragments instead.

Programmatic use:

```bash
RESP=$(curl -s -F files=@report.pdf http://127.0.0.1:8000/api/v1/corpora)
CORPUS_ID=$(echo "$RESP" | python3 -c 'import json,sys; print(json.load(sys.stdin)["corpus_id"])')
JOB_ID=$(echo "$RESP" | python3 -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
while :; do
  STATUS=$(curl -s http://127.0.0.1:8000/api/v1/jobs/$JOB_ID | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])')
  [ "$STATUS" = "ready" ] && break
  [ "$STATUS" = "failed" ] && exit 1
  sleep 2
done
curl -s -H 'Content-Type: application/json' \
  -d '{"question": "What was total revenue in 2022?", "schema": "number"}' \
  http://127.0.0.1:8000/api/v1/corpora/$CORPUS_ID/questions
```

## Evaluation

`evals/run_eval.py` scores a running server against a golden set (JSONL, one item per line):
`{"question": ..., "schema": "number", "gold_answer": 1234, "gold_pages": [12], "gold_evidence": [{"document_id": "...", "page": 12}], "unanswerable": false, "tolerance": 0.01}`.

```bash
python evals/run_eval.py --corpus-id <id> --golden evals/golden.jsonl --out evals/results.md
```

It reports per schema: answered rate, accuracy (numeric tolerance or list equality), abstention accuracy on unanswerable items, citation accuracy against gold pages, p50 latency, and - when `gold_evidence` is provided - retrieval Recall@10 and MRR@10 against the retrieval diagnostics returned with each answer.

## Layout

- `app.py` - thin entrypoint that builds the app from settings
- `src/api/` - FastAPI factory (`app.py`), routes, middleware, job manager (versioned builds, streaming uploads, auth, rate limiting)
- `src/config.py` - single validated settings object built from `.env`
- `src/store.py` - versioned corpus storage with atomic publishing
- `src/parsing/` - parser interface, Docling adapter (PDF/DOCX/HTML) and CSV table adapter
- `src/pdf_parsing.py` - Docling conversion internals used by the parser adapter
- `src/parsed_reports_merging.py` - page text preparation with table grouping
- `src/text_splitter.py` - table-aware, heading-aware chunking
- `src/ingestion.py` - embedding and FAISS index creation with alignment guarantees
- `src/retrieval/` - retriever protocol, hybrid dense + BM25 retrieval with rank fusion
- `src/llm.py` - provider-generic LLM client (chat extraction and embeddings)
- `src/prompts.py` - extraction instructions per answer kind
- `src/schemas.py` - evidence-carrying extraction schemas
- `src/verification.py` - deterministic quote/page/scale/currency/period checks
- `src/questions_processing.py` - question routing, schema inference, per-company comparison
- `src/pipeline.py` - parse -> merge -> chunk -> embed orchestration
- `evals/` - golden-set evaluation runner and metrics
- `tests/` - pytest suite
- `Dockerfile`, `docker-compose.yml` - container build (uv-based) and compose stack
- `templates/`, `static/` - web UI (no third-party runtime assets)

## Data layout

Runtime state lives under `data/corpora/<corpus_id>/v<n>/` (`raw/`, `parsed/`, `merged/`, `chunked/`, `vector_dbs/`, `manifest.json`, `job.json`). The published version is selected by an atomically-swapped `current.json` pointer. The `data/` directory is git-ignored; delete it to reset the application to an empty state.
