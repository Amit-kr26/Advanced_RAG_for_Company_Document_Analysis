import asyncio
import copy
import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from src.api.middleware import AppError, check_limits, problem
from src.questions_processing import QuestionsProcessor
from src.retrieval import VectorRetriever
from src.retrieval.index_store import make_index_store
from src.source_view import render_page
from src.store import validate_corpus_id

logger = logging.getLogger(__name__)


class ProcessorCache:
    def __init__(self, settings, store, llm_client, processor_factory=None, reranker=None):
        self.settings = settings
        self.store = store
        self.llm_client = llm_client
        self.processor_factory = processor_factory
        self.reranker = reranker
        self.cache = {}
        self.lock = threading.Lock()
        self.load_lock = asyncio.Lock()

    def bind_loop_primitives(self):
        self.load_lock = asyncio.Lock()

    async def get(self, corpus_id):
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
        async with self.load_lock:
            version = self.store.current_version(corpus_id)
            if version is None:
                raise AppError(404, "corpus_not_found", "Corpus not found or not ready")
            key = (corpus_id, version)
            with self.lock:
                cached = self.cache.get(key)
            if cached is not None:
                return cached, version
            manifest = await run_in_threadpool(self.store.load_manifest, corpus_id, version)
            version_dir = self.store.version_dir(corpus_id, version)
            if self.processor_factory is not None:
                processor = await run_in_threadpool(
                    self.processor_factory,
                    self.settings,
                    version_dir,
                    manifest.get("documents", []),
                    self.llm_client,
                )
            else:
                retriever = await run_in_threadpool(
                    VectorRetriever,
                    self.settings,
                    version_dir / "vector_dbs",
                    version_dir / "chunked",
                    manifest.get("documents", []),
                    self.llm_client,
                )
                facts_db = version_dir / "facts.db"
                processor = QuestionsProcessor(
                    self.settings,
                    retriever,
                    self.llm_client,
                    self.reranker,
                    facts_db=facts_db if facts_db.exists() else None,
                )
            with self.lock:
                self.cache[key] = processor
                while len(self.cache) > 4:
                    oldest = next(iter(self.cache))
                    del self.cache[oldest]
            return processor, version

    def evict(self, corpus_id):
        with self.lock:
            for key in [key for key in self.cache if key[0] == corpus_id]:
                del self.cache[key]


class AnswerCache:
    def __init__(self, max_entries):
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        if self.max_entries <= 0:
            return None
        with self.lock:
            value = self.entries.get(key)
            if value is not None:
                self.entries.move_to_end(key)
            return value

    def put(self, key, value):
        if self.max_entries <= 0:
            return
        with self.lock:
            self.entries[key] = value
            self.entries.move_to_end(key)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)

    def clear(self, corpus_id=None):
        with self.lock:
            if corpus_id is None:
                self.entries.clear()
                return
            for key in [key for key in self.entries if key[0] == corpus_id]:
                del self.entries[key]


@dataclass
class RouterDeps:
    settings: object
    store: object
    jobs: object
    cache: ProcessorCache
    limiters: object
    require_api_key: object
    answer_cache: AnswerCache
    metrics: object


def build_router(deps: RouterDeps):
    settings = deps.settings
    store = deps.store
    jobs = deps.jobs
    limiters = deps.limiters
    require_api_key = deps.require_api_key

    router = APIRouter()

    def require_writable():
        if settings.read_only:
            raise AppError(403, "read_only", "This is a read-only demo: uploading and deleting are turned off")

    class QuestionRequest(BaseModel):
        model_config = {"populate_by_name": True}

        question: str = Field(min_length=1, max_length=settings.max_question_chars)
        schema_: str | None = Field(default=None, alias="schema")
        corpus_id: str | None = None
        # Earlier questions of the same conversation, oldest first, for follow-ups.
        history: list[Annotated[str, Field(max_length=settings.max_question_chars)]] = Field(default=[], max_length=5)

    class BatchRequest(BaseModel):
        model_config = {"populate_by_name": True}

        questions: list[str] = Field(min_length=1, max_length=50)
        schema_: str | None = Field(default=None, alias="schema")

    async def list_corpora_async():
        return await run_in_threadpool(store.list_corpora)

    def latest_from(corpora):
        if not corpora:
            return None
        return corpora[-1]["corpus_id"]

    @router.get("/healthz")
    async def healthz():
        if settings.api_key:
            return {"ok": True, "config_loaded": True}
        corpora = await list_corpora_async()
        return {"ok": True, "config_loaded": True, "corpora": len(corpora)}

    @router.get("/readyz")
    async def readyz(request: Request):
        try:
            await run_in_threadpool(settings.data_dir.mkdir, parents=True, exist_ok=True)
        except OSError:
            return problem(request, 503, "not_ready", "Data directory is not writable")
        if settings.api_key:
            return {"ready": True}
        corpora = await list_corpora_async()
        return {"ready": True, "corpora": len(corpora)}

    @router.get("/", response_class=HTMLResponse)
    async def home():
        index = Path(settings.base_dir) / "frontend" / "dist" / "index.html"
        if not index.is_file():
            return HTMLResponse("<p>UI not built. Run <code>npm ci && npm run build</code> in <code>frontend/</code>.</p>")
        return FileResponse(index)

    @router.post("/api/v1/corpora", status_code=202)
    async def api_create_corpus(request: Request, files: list[UploadFile] = File(...), _auth=Depends(require_api_key), _write=Depends(require_writable)):
        check_limits(request, limiters.upload, settings)
        corpus_id, job_id, version = await jobs.create_corpus(files)
        return {"corpus_id": corpus_id, "job_id": job_id, "version": version, "status": "queued"}

    @router.post("/api/v1/corpora/{corpus_id}/versions", status_code=202)
    async def api_add_version(corpus_id: str, request: Request, files: list[UploadFile] = File(...), _auth=Depends(require_api_key), _write=Depends(require_writable)):
        check_limits(request, limiters.upload, settings)
        corpus_id, job_id, version = await jobs.add_corpus_version(corpus_id, files)
        return {"corpus_id": corpus_id, "job_id": job_id, "version": version, "status": "queued"}

    @router.get("/api/v1/corpora")
    async def api_list_corpora(request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        return {"corpora": await list_corpora_async(), "read_only": settings.read_only}

    @router.get("/api/v1/corpora/{corpus_id}")
    async def api_get_corpus(corpus_id: str, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
        try:
            manifest = await run_in_threadpool(store.load_manifest, corpus_id)
        except ValueError:
            raise AppError(404, "corpus_not_found", "Corpus not found or not ready") from None
        return {key: value for key, value in manifest.items() if key not in ("settings", "job_id")}

    @router.delete("/api/v1/corpora/{corpus_id}")
    async def api_delete_corpus(
        corpus_id: str, request: Request, _auth=Depends(require_api_key), _write=Depends(require_writable)
    ):
        check_limits(request, limiters.upload, settings)
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
        if not store.corpus_dir(corpus_id).exists():
            raise AppError(404, "corpus_not_found", "Corpus not found")
        with jobs.jobs_lock:
            job_ids = [job_id for job_id, record in jobs.jobs.items() if record.get("corpus_id") == corpus_id]
        tasks = []
        for job_id in job_ids:
            task = jobs.job_tasks.get(job_id)
            if task is not None and not task.done():
                task.cancel()
                tasks.append(task)
            with jobs.jobs_lock:
                jobs.jobs.pop(job_id, None)
        if tasks:
            await asyncio.gather(*(asyncio.wait_for(asyncio.shield(task), timeout=30) for task in tasks), return_exceptions=True)
        async with deps.cache.load_lock:
            deps.cache.evict(corpus_id)
        deps.answer_cache.clear(corpus_id)
        await run_in_threadpool(store.delete, corpus_id)
        if settings.vector_store == "qdrant":
            def cleanup():
                index_store = make_index_store(settings)
                try:
                    index_store.delete_corpus(corpus_id)
                finally:
                    index_store.close()

            await run_in_threadpool(cleanup)
        return {"deleted": True, "corpus_id": corpus_id}

    @router.get("/api/v1/jobs/{job_id}")
    async def api_get_job(job_id: str, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.poll, settings)
        record = await run_in_threadpool(jobs.find, job_id)
        if record is None:
            raise AppError(404, "job_not_found", "Job not found")
        return record

    async def load_processor(corpus_id: str):
        try:
            return await deps.cache.get(corpus_id)
        except (ValueError, OSError):
            logger.exception("Corpus loading failed")
            raise AppError(502, "corpus_load_failed", "Corpus could not be loaded") from None
        except RuntimeError:
            logger.exception("Corpus loading failed")
            raise AppError(502, "provider_error", "Corpus loading failed") from None

    async def ask_corpus(corpus_id: str, payload: QuestionRequest, request: Request, on_event=None, loaded=None):
        processor, version = loaded or await load_processor(corpus_id)
        started = time.perf_counter()
        marks = []

        def record_event(stage, detail):
            marks.append((stage, time.perf_counter()))
            if on_event is not None:
                on_event(stage, detail)

        cache_key = (corpus_id, version, payload.question.strip(), (payload.schema_ or "auto").lower(), tuple(payload.history))
        cached = deps.answer_cache.get(cache_key)
        if cached is not None:
            result = copy.deepcopy(cached)
            result["request_id"] = request.state.request_id
            result["cached"] = True
            result["usage"] = {}
        else:
            try:
                extra = {"history": payload.history} if payload.history else {}
                result = await run_in_threadpool(
                    processor.process_question, payload.question, payload.schema_ or "auto", record_event, **extra
                )
            except ValueError as exc:
                raise AppError(400, "invalid_question", str(exc)) from None
            except RuntimeError:
                logger.exception("Question processing failed")
                raise AppError(502, "provider_error", "Model provider failed") from None
            result["corpus_id"] = corpus_id
            result["corpus_version"] = version
            result["request_id"] = request.state.request_id
            deps.answer_cache.put(cache_key, result)
        finished = time.perf_counter()
        stages = {}
        for (stage, start), (_next, end) in zip(marks, [*marks[1:], ("done", finished)]):
            stages[stage] = stages.get(stage, 0.0) + (end - start) * 1000
        try:
            await run_in_threadpool(deps.metrics.record, result, (finished - started) * 1000, stages)
        except Exception:
            logger.warning("Could not record metrics", exc_info=True)
        return result

    def sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    @router.post("/api/v1/corpora/{corpus_id}/questions/stream")
    async def api_ask_stream(corpus_id: str, payload: QuestionRequest, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        # Load before the response starts so an unknown corpus is still a plain 404.
        loaded = await load_processor(corpus_id)
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def on_event(stage, detail):
            loop.call_soon_threadsafe(queue.put_nowait, sse("stage", {"stage": stage, "detail": detail}))

        async def work():
            try:
                queue.put_nowait(sse("result", await ask_corpus(corpus_id, payload, request, on_event, loaded)))
            except AppError as exc:
                queue.put_nowait(sse("error", {"code": exc.code, "message": exc.message}))
            except Exception:
                logger.exception("Streaming question failed")
                queue.put_nowait(sse("error", {"code": "internal_error", "message": "Internal server error"}))
            finally:
                queue.put_nowait(None)

        async def events():
            task = asyncio.create_task(work())
            while (item := await queue.get()) is not None:
                yield item
            await task

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @router.get("/api/v1/stats")
    async def api_metrics(request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        return await run_in_threadpool(deps.metrics.summary)

    def find_source(corpus_id, document_id, version):
        version = version or store.current_version(corpus_id)
        if version is None:
            return None
        manifest = store.load_manifest(corpus_id, version)
        for document in manifest.get("documents", []):
            digest = str(document.get("sha256") or "")[:12]
            if document.get("document_id") != document_id or not digest:
                continue
            raw_dir = store.version_dir(corpus_id, version) / "raw"
            return next((path for path in raw_dir.iterdir() if digest in path.stem), None)
        return None

    @router.get("/api/v1/corpora/{corpus_id}/documents/{document_id}/pages/{page}")
    async def api_page_image(
        corpus_id: str,
        document_id: str,
        page: int,
        request: Request,
        quote: str = "",
        version: int | None = None,
        _auth=Depends(require_api_key),
    ):
        check_limits(request, limiters.poll, settings)
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
        try:
            path = await run_in_threadpool(find_source, corpus_id, document_id, version)
        except (ValueError, OSError):
            path = None
        if path is None:
            raise AppError(404, "document_not_found", "Document not found")
        if path.suffix.lower() != ".pdf":
            raise AppError(415, "no_preview", "Page preview is only available for PDF documents")
        try:
            image, highlighted = await run_in_threadpool(render_page, path, page, quote[:500])
        except IndexError:
            raise AppError(404, "page_not_found", "Page not found") from None
        return Response(image, media_type="image/png", headers={"X-Highlighted": str(int(highlighted)), "Cache-Control": "private, max-age=300"})

    @router.post("/api/v1/corpora/{corpus_id}/questions")
    async def api_ask(corpus_id: str, payload: QuestionRequest, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        return await ask_corpus(corpus_id, payload, request)

    @router.post("/api/v1/corpora/{corpus_id}/batch-questions")
    async def api_batch_questions(corpus_id: str, payload: BatchRequest, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings, cost=len(payload.questions))
        processor, version = await load_processor(corpus_id)
        results = []
        for question in payload.questions:
            entry = {"question": question}
            if not question.strip() or len(question) > settings.max_question_chars:
                entry.update({"status": "invalid_question", "error": "Question must be non-empty and within the length limit"})
                results.append(entry)
                continue
            try:
                answer = await run_in_threadpool(processor.process_question, question, payload.schema_ or "auto")
                entry.update(answer)
            except ValueError as exc:
                entry.update({"status": "invalid_question", "error": str(exc)})
            except RuntimeError:
                logger.exception("Batch question failed")
                entry.update({"status": "provider_error", "error": "Model provider failed"})
            except Exception:
                logger.exception("Batch question crashed")
                entry.update({"status": "internal_error", "error": "Internal error"})
            results.append(entry)
        return {"corpus_id": corpus_id, "corpus_version": version, "request_id": request.state.request_id, "results": results}

    @router.post("/api/v1/ask")
    async def api_ask_latest(payload: QuestionRequest, request: Request, _auth=Depends(require_api_key)):
        check_limits(request, limiters.ask, settings)
        corpus_id = payload.corpus_id or latest_from(await list_corpora_async())
        if corpus_id is None:
            raise AppError(404, "corpus_not_found", "No corpus available")
        return await ask_corpus(corpus_id, payload, request)

    return router
