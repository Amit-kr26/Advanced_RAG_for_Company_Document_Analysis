import asyncio
import hashlib
import hmac
import html
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import Settings
from src.ingestion import safe_document_stem
from src.llm import LLMClient
from src.pipeline import Pipeline
from src.questions_processing import QuestionsProcessor
from src.retrieval import VectorRetriever
from src.store import CorpusStore, validate_corpus_id

BASE_DIR = Path(__file__).resolve().parent
settings = Settings.from_env(BASE_DIR)
logging.basicConfig(level=settings.log_level, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

store = CorpusStore(settings.data_dir)
llm_client = LLMClient(settings)

@asynccontextmanager
async def lifespan(_app):
    await run_in_threadpool(_recover_interrupted_jobs)
    yield


app = FastAPI(title="PDF Question Answering API", description="Upload PDFs and ask questions about their content.", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

_jobs = {}
_jobs_lock = threading.Lock()
_job_tasks = {}
_processor_cache = {}
_processor_lock = threading.Lock()
_processor_load_lock = asyncio.Lock()
_version_lock = asyncio.Lock()
_build_semaphore = asyncio.Semaphore(1)
_publish_lock = threading.Lock()

if not settings.api_key and settings.host not in ("127.0.0.1", "localhost", "::1"):
    logger.warning("API_KEY is not set and HOST=%s is not loopback; endpoints are unauthenticated", settings.host)


class AppError(Exception):
    def __init__(self, status_code, code, message):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class RateLimiter:
    def __init__(self, per_minute):
        self.per_minute = per_minute
        self.hits = {}
        self.lock = threading.Lock()

    def check(self, key):
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10000:
                stale = [name for name, queue in self.hits.items() if not queue or now - queue[-1] > 60]
                for name in stale:
                    del self.hits[name]
            queue = self.hits.setdefault(key, deque())
            while queue and now - queue[0] > 60:
                queue.popleft()
            if len(queue) >= self.per_minute:
                raise AppError(429, "rate_limited", "Rate limit exceeded")
            queue.append(now)


ask_limiter = RateLimiter(settings.rate_limit_per_minute)
upload_limiter = RateLimiter(max(1, settings.rate_limit_per_minute // 6))
poll_limiter = RateLimiter(settings.rate_limit_per_minute * 5)
auth_limiter = RateLimiter(settings.rate_limit_per_minute)


def problem(request, status_code, code, message):
    request_id = getattr(request.state, "request_id", None) if request is not None else None
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


@app.exception_handler(AppError)
async def app_error_handler(request, exc):
    return problem(request, exc.status_code, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    first = exc.errors()[0] if exc.errors() else {}
    message = str(first.get("msg") or "Invalid request")
    return problem(request, 422, "validation_error", message)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request, exc):
    return problem(request, exc.status_code, "http_error", str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_error_handler(request, exc):
    logger.exception("Unhandled error")
    return problem(request, 500, "internal_error", "Internal server error")


def check_browser_origin(request):
    fetch_site = request.headers.get("sec-fetch-site", "")
    if fetch_site and fetch_site not in ("same-origin", "none"):
        raise AppError(403, "forbidden_origin", "Cross-site requests are not allowed")


def _security_headers(response, request_id):
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


@app.middleware("http")
async def request_middleware(request, call_next):
    request.state.request_id = uuid.uuid4().hex
    upload_paths = request.url.path.startswith("/api/v1/corpora") or request.url.path == "/upload_pdfs/"
    ask_paths = request.url.path in ("/api/v1/ask", "/ask_question/") or (request.url.path.startswith("/api/v1/corpora/") and request.url.path.endswith("/questions"))
    if request.method == "POST" and (upload_paths or ask_paths):
        if "chunked" in request.headers.get("transfer-encoding", "").lower():
            return _security_headers(problem(request, 411, "length_required", "Chunked request bodies are not accepted; send a Content-Length"), request.state.request_id)
        content_length = request.headers.get("content-length", "")
        limit = settings.max_total_bytes + 16 * 1024 * 1024 if upload_paths else settings.max_question_chars * 16 + 65536
        if content_length.isdigit():
            if len(content_length) > 18 or int(content_length) > limit:
                return _security_headers(problem(request, 413, "body_too_large", "Request body too large"), request.state.request_id)
    response = await call_next(request)
    return _security_headers(response, request.state.request_id)


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)):
    auth_limiter.check(client_key(request))
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise AppError(401, "unauthorized", "Missing or invalid API key")


def client_key(request):
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_limits(request, limiter):
    limiter.check(client_key(request))


def _job_record(job_id):
    with _jobs_lock:
        record = _jobs.get(job_id)
        return dict(record) if record is not None else None


def _update_job(job_id, **changes):
    with _jobs_lock:
        record = _jobs.get(job_id)
        if record is None:
            return None
        record.update(changes)
        record["updated_at"] = time.time()
        snapshot = dict(record)
    try:
        if not store.corpus_dir(record["corpus_id"]).exists():
            return snapshot
        version_dir = store.version_dir(record["corpus_id"], record["version"])
        version_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = version_dir / f".job-{uuid.uuid4().hex}.tmp"
        tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        os.replace(tmp_path, version_dir / "job.json")
    except (OSError, ValueError):
        pass
    return snapshot


def _read_json_file(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _find_job(job_id):
    record = _job_record(job_id)
    if record is not None:
        return record
    if not store.root.exists():
        return None
    for corpus_dir in store.root.iterdir():
        if not corpus_dir.is_dir():
            continue
        for version_dir in corpus_dir.iterdir():
            if not version_dir.is_dir():
                continue
            job_data = _read_json_file(version_dir / "job.json")
            manifest = _read_json_file(version_dir / "manifest.json")
            job_matches = job_data is not None and job_data.get("job_id") == job_id
            manifest_matches = manifest is not None and manifest.get("job_id") == job_id
            if not job_matches and not manifest_matches:
                continue
            merged = dict(job_data or {})
            if manifest_matches:
                if manifest.get("status") in ("ready", "failed"):
                    merged["status"] = manifest.get("status")
                    merged["stage"] = manifest.get("stage")
                    merged["error"] = manifest.get("error")
                merged.setdefault("corpus_id", manifest.get("corpus_id"))
                merged.setdefault("version", manifest.get("version"))
                merged.setdefault("job_id", job_id)
            return merged if merged.get("job_id") == job_id else None
    return None


async def _run_build_job(job_id, corpus_id, version):
    async with _build_semaphore:
        _update_job(job_id, status="running", stage="parsing")
        try:
            version_dir = store.version_dir(corpus_id, version)

            def progress(stage):
                if not store.corpus_dir(corpus_id).exists():
                    raise RuntimeError("Corpus was deleted during build")
                _update_job(job_id, stage=stage)

            documents = await run_in_threadpool(Pipeline(settings).build, version_dir, progress)
            manifest = store.load_manifest(corpus_id, version)
            manifest["documents"] = documents
            manifest["status"] = "ready"
            manifest["stage"] = "ready"
            store.write_manifest(corpus_id, version, manifest)
            with _publish_lock:
                current = store.current_version(corpus_id)
                if current is None or version > current:
                    store.publish(corpus_id, version)
                else:
                    logger.info("Corpus %s v%s built but not published; v%s is current", corpus_id, version, current)
            _update_job(job_id, status="ready", stage="ready", error=None)
            logger.info("Corpus %s v%s ready with %d documents", corpus_id, version, len(documents))
        except asyncio.CancelledError:
            _update_job(job_id, status="failed", stage="failed", error="Cancelled")
            raise
        except Exception as exc:
            logger.exception("Build job %s failed", job_id)
            message = _sanitize_error(f"{type(exc).__name__}: {exc}")
            if store.corpus_dir(corpus_id).exists():
                try:
                    manifest = store.load_manifest(corpus_id, version)
                except Exception:
                    manifest = CorpusStore.new_manifest(corpus_id, version, job_id, settings.public_snapshot())
                manifest["status"] = "failed"
                manifest["stage"] = "failed"
                manifest["error"] = message
                try:
                    store.write_manifest(corpus_id, version, manifest)
                except Exception:
                    logger.exception("Could not persist failed manifest for job %s", job_id)
            _update_job(job_id, status="failed", stage="failed", error=message)


async def stream_uploads(files, raw_dir, existing_hashes=None):
    if not files:
        raise AppError(400, "no_files", "No files provided")
    if len(files) > settings.max_files:
        raise AppError(413, "too_many_files", f"Too many files (max {settings.max_files})")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = set(existing_hashes or set())
    written = []
    skipped_duplicates = 0
    total = 0
    try:
        for upload in files:
            filename = upload.filename or ""
            if not filename.lower().endswith(".pdf"):
                raise AppError(400, "invalid_file_type", "Only PDF files are accepted")
            digest = hashlib.sha256()
            size = 0
            prefix = b""
            tmp_path = raw_dir / f".upload-{uuid.uuid4().hex}.tmp"
            try:
                with open(tmp_path, "wb") as handle:
                    while True:
                        chunk = await upload.read(1024 * 1024)
                        if not chunk:
                            break
                        if len(prefix) < 5:
                            prefix += chunk[:5]
                        size += len(chunk)
                        if size > settings.max_file_size_bytes:
                            raise AppError(413, "file_too_large", f"File too large: {filename}")
                        total += len(chunk)
                        if total > settings.max_total_bytes:
                            raise AppError(413, "upload_too_large", "Total upload too large")
                        digest.update(chunk)
                        await asyncio.to_thread(handle.write, chunk)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            finally:
                await upload.close()
            if not prefix.startswith(b"%PDF-"):
                tmp_path.unlink(missing_ok=True)
                raise AppError(400, "invalid_file_type", "Uploaded content is not a PDF")
            file_hash = digest.hexdigest()
            if file_hash in seen_hashes:
                tmp_path.unlink(missing_ok=True)
                skipped_duplicates += 1
                logger.info("Skipped duplicate upload %s", filename)
                continue
            seen_hashes.add(file_hash)
            stem = safe_document_stem(filename)
            final_path = raw_dir / f"{stem}-{file_hash[:12]}.pdf"
            os.replace(tmp_path, final_path)
            written.append(final_path)
        if not written:
            raise AppError(400, "no_files", "No new files were stored (all duplicates)")
        return written, seen_hashes, skipped_duplicates
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise


def _copy_previous_raw(corpus_id, from_version, to_raw_dir):
    source = store.version_dir(corpus_id, from_version) / "raw"
    target = Path(to_raw_dir)
    target.mkdir(parents=True, exist_ok=True)
    hashes = set()
    if source.exists():
        for path in sorted(source.glob("*.pdf")):
            shutil.copy2(path, target / path.name)
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            hashes.add(digest.hexdigest())
    return hashes


def _sanitize_error(message):
    cleaned = str(message)
    for prefix in (str(settings.data_dir), str(BASE_DIR)):
        cleaned = cleaned.replace(prefix, "")
    return cleaned[:300]


def _fail_version(job_id, corpus_id, version, exc):
    message = _sanitize_error(f"{type(exc).__name__}: {exc}")
    if store.corpus_dir(corpus_id).exists():
        try:
            manifest = store.load_manifest(corpus_id, version)
        except Exception:
            manifest = CorpusStore.new_manifest(corpus_id, version, job_id, settings.public_snapshot())
        manifest["status"] = "failed"
        manifest["stage"] = "failed"
        manifest["error"] = message
        try:
            store.write_manifest(corpus_id, version, manifest)
        except Exception:
            logger.exception("Could not persist failed manifest for job %s", job_id)
    _update_job(job_id, status="failed", stage="failed", error=message)


def _register_job(job_id, corpus_id, version, file_count=0):
    record = {"job_id": job_id, "corpus_id": corpus_id, "version": version, "status": "queued", "stage": "queued", "error": None, "created_at": time.time(), "updated_at": time.time(), "files": file_count}
    with _jobs_lock:
        _jobs[job_id] = record
    _update_job(job_id)
    return record


def _schedule_build(job_id, corpus_id, version):
    task = asyncio.create_task(_run_build_job(job_id, corpus_id, version))
    _job_tasks[job_id] = task
    task.add_done_callback(lambda _task, jid=job_id: _job_tasks.pop(jid, None))


async def create_corpus(files):
    async with _version_lock:
        corpus_id = store.new_corpus_id()
        version = 1
        job_id = uuid.uuid4().hex
        version_dir = store.version_dir(corpus_id, version)
        (version_dir / "raw").mkdir(parents=True, exist_ok=True)
        manifest = CorpusStore.new_manifest(corpus_id, version, job_id, settings.public_snapshot())
        store.write_manifest(corpus_id, version, manifest)
    _register_job(job_id, corpus_id, version)
    try:
        written, _hashes, skipped = await stream_uploads(files, version_dir / "raw")
    except BaseException as exc:
        _fail_version(job_id, corpus_id, version, exc)
        raise
    _update_job(job_id, files=len(written), duplicates_skipped=skipped)
    _schedule_build(job_id, corpus_id, version)
    return corpus_id, job_id, version


async def add_corpus_version(corpus_id, files):
    try:
        validate_corpus_id(corpus_id)
    except ValueError:
        raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
    async with _version_lock:
        base_version = store.latest_version(corpus_id)
        if base_version is None:
            raise AppError(404, "corpus_not_found", "Corpus not found")
        version = store.next_version(corpus_id)
        job_id = uuid.uuid4().hex
        version_dir = store.version_dir(corpus_id, version)
        (version_dir / "raw").mkdir(parents=True, exist_ok=True)
        manifest = CorpusStore.new_manifest(corpus_id, version, job_id, settings.public_snapshot())
        store.write_manifest(corpus_id, version, manifest)
        _register_job(job_id, corpus_id, version)
        try:
            existing = await run_in_threadpool(_copy_previous_raw, corpus_id, base_version, version_dir / "raw")
            written, _hashes, skipped = await stream_uploads(files, version_dir / "raw", existing)
        except BaseException as exc:
            _fail_version(job_id, corpus_id, version, exc)
            raise
        _update_job(job_id, files=len(written), duplicates_skipped=skipped)
        _schedule_build(job_id, corpus_id, version)
    return corpus_id, job_id, version


async def get_processor(corpus_id):
    try:
        validate_corpus_id(corpus_id)
    except ValueError:
        raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
    async with _processor_load_lock:
        version = store.current_version(corpus_id)
        if version is None:
            raise AppError(404, "corpus_not_found", "Corpus not found or not ready")
        key = (corpus_id, version)
        with _processor_lock:
            cached = _processor_cache.get(key)
        if cached is not None:
            return cached, version
        manifest = await run_in_threadpool(store.load_manifest, corpus_id, version)
        version_dir = store.version_dir(corpus_id, version)
        retriever = await run_in_threadpool(
            VectorRetriever,
            settings,
            version_dir / "vector_dbs",
            version_dir / "chunked",
            manifest.get("documents", []),
            llm_client,
        )
        processor = QuestionsProcessor(settings, retriever, llm_client)
        with _processor_lock:
            _processor_cache[key] = processor
            while len(_processor_cache) > 4:
                oldest = next(iter(_processor_cache))
                del _processor_cache[oldest]
        return processor, version


class QuestionRequest(BaseModel):
    model_config = {"populate_by_name": True}

    question: str = Field(min_length=1, max_length=settings.max_question_chars)
    schema_: str | None = Field(default=None, alias="schema")
    corpus_id: str | None = None


async def list_corpora_async():
    return await run_in_threadpool(store.list_corpora)


def latest_from(corpora):
    if not corpora:
        return None
    return corpora[-1]["corpus_id"]


@app.get("/healthz")
async def healthz():
    if settings.api_key:
        return {"ok": True, "config_loaded": True}
    corpora = await list_corpora_async()
    return {"ok": True, "config_loaded": True, "corpora": len(corpora)}


@app.get("/readyz")
async def readyz(request: Request):
    try:
        await run_in_threadpool(settings.data_dir.mkdir, parents=True, exist_ok=True)
    except OSError:
        return problem(request, 503, "not_ready", "Data directory is not writable")
    if settings.api_key:
        return {"ready": True}
    corpora = await list_corpora_async()
    return {"ready": True, "corpora": len(corpora)}


def _write_json_atomic(path, data):
    tmp_path = path.parent / f".{path.name}-{uuid.uuid4().hex}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _recover_interrupted_jobs():
    if not store.root.exists():
        return
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    for corpus_dir in store.root.iterdir():
        if not corpus_dir.is_dir():
            continue
        corpus_id = corpus_dir.name
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            continue
        try:
            current = store.current_version(corpus_id)
        except (ValueError, OSError, json.JSONDecodeError):
            current = None
        for version_dir in sorted(corpus_dir.iterdir()):
            if not version_dir.is_dir() or not version_dir.name.startswith("v"):
                continue
            try:
                version = int(version_dir.name[1:])
            except ValueError:
                continue
            manifest = _read_json_file(version_dir / "manifest.json")
            if manifest is None:
                continue
            status = manifest.get("status")
            if status in ("building", "queued"):
                manifest["status"] = "failed"
                manifest["stage"] = "failed"
                manifest["error"] = "InterruptedByRestart: build did not complete before restart"
                try:
                    _write_json_atomic(version_dir / "manifest.json", manifest)
                    job = _read_json_file(version_dir / "job.json")
                    if job is not None:
                        job["status"] = "failed"
                        job["stage"] = "failed"
                        job["error"] = manifest["error"]
                        _write_json_atomic(version_dir / "job.json", job)
                except OSError:
                    logger.exception("Could not mark interrupted job in %s", version_dir)
            elif status == "ready" and (current is None or version > current):
                try:
                    store.publish(corpus_id, version)
                    current = version
                except (ValueError, OSError):
                    logger.exception("Could not publish ready orphan version %s of %s", version, corpus_id)
            elif status == "failed":
                created_raw = manifest.get("created_at") or ""
                try:
                    created = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
                except ValueError:
                    continue
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if created < cutoff and version != current:
                    try:
                        shutil.rmtree(version_dir)
                    except OSError:
                        logger.exception("Could not prune failed version %s", version_dir)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"max_question_chars": settings.max_question_chars})


@app.post("/api/v1/corpora", status_code=202)
async def api_create_corpus(request: Request, files: list[UploadFile] = File(...), _auth=Depends(require_api_key)):
    check_limits(request, upload_limiter)
    corpus_id, job_id, version = await create_corpus(files)
    return {"corpus_id": corpus_id, "job_id": job_id, "version": version, "status": "queued"}


@app.post("/api/v1/corpora/{corpus_id}/versions", status_code=202)
async def api_add_version(corpus_id: str, request: Request, files: list[UploadFile] = File(...), _auth=Depends(require_api_key)):
    check_limits(request, upload_limiter)
    corpus_id, job_id, version = await add_corpus_version(corpus_id, files)
    return {"corpus_id": corpus_id, "job_id": job_id, "version": version, "status": "queued"}


@app.get("/api/v1/corpora")
async def api_list_corpora(request: Request, _auth=Depends(require_api_key)):
    check_limits(request, ask_limiter)
    return {"corpora": await list_corpora_async()}


@app.get("/api/v1/corpora/{corpus_id}")
async def api_get_corpus(corpus_id: str, request: Request, _auth=Depends(require_api_key)):
    check_limits(request, ask_limiter)
    try:
        validate_corpus_id(corpus_id)
    except ValueError:
        raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
    try:
        manifest = await run_in_threadpool(store.load_manifest, corpus_id)
    except ValueError:
        raise AppError(404, "corpus_not_found", "Corpus not found or not ready") from None
    public = {key: value for key, value in manifest.items() if key not in ("settings", "job_id")}
    return public


@app.delete("/api/v1/corpora/{corpus_id}")
async def api_delete_corpus(corpus_id: str, request: Request, _auth=Depends(require_api_key)):
    check_limits(request, upload_limiter)
    try:
        validate_corpus_id(corpus_id)
    except ValueError:
        raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
    if not store.corpus_dir(corpus_id).exists():
        raise AppError(404, "corpus_not_found", "Corpus not found")
    with _jobs_lock:
        job_ids = [job_id for job_id, record in _jobs.items() if record.get("corpus_id") == corpus_id]
    tasks = []
    for job_id in job_ids:
        task = _job_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            tasks.append(task)
        with _jobs_lock:
            _jobs.pop(job_id, None)
    if tasks:
        await asyncio.gather(*(asyncio.wait_for(asyncio.shield(task), timeout=30) for task in tasks), return_exceptions=True)
    async with _processor_load_lock:
        with _processor_lock:
            for key in [key for key in _processor_cache if key[0] == corpus_id]:
                del _processor_cache[key]
    await run_in_threadpool(store.delete, corpus_id)
    return {"deleted": True, "corpus_id": corpus_id}


@app.get("/api/v1/jobs/{job_id}")
async def api_get_job(job_id: str, request: Request, _auth=Depends(require_api_key)):
    check_limits(request, poll_limiter)
    record = await run_in_threadpool(_find_job, job_id)
    if record is None:
        raise AppError(404, "job_not_found", "Job not found")
    return record


async def _ask_corpus(corpus_id: str, payload: QuestionRequest, request: Request):
    try:
        processor, version = await get_processor(corpus_id)
    except (ValueError, OSError):
        logger.exception("Corpus loading failed")
        raise AppError(502, "corpus_load_failed", "Corpus could not be loaded") from None
    except RuntimeError:
        logger.exception("Corpus loading failed")
        raise AppError(502, "provider_error", "Corpus loading failed") from None
    try:
        result = await run_in_threadpool(processor.process_question, payload.question, payload.schema_ or "auto")
    except ValueError as exc:
        raise AppError(400, "invalid_question", str(exc)) from None
    except RuntimeError:
        logger.exception("Question processing failed")
        raise AppError(502, "provider_error", "Model provider failed") from None
    result["corpus_id"] = corpus_id
    result["corpus_version"] = version
    result["request_id"] = request.state.request_id
    return result


@app.post("/api/v1/corpora/{corpus_id}/questions")
async def api_ask(corpus_id: str, payload: QuestionRequest, request: Request, _auth=Depends(require_api_key)):
    check_limits(request, ask_limiter)
    return await _ask_corpus(corpus_id, payload, request)


@app.post("/api/v1/ask")
async def api_ask_latest(payload: QuestionRequest, request: Request, _auth=Depends(require_api_key)):
    check_limits(request, ask_limiter)
    corpus_id = payload.corpus_id or latest_from(await list_corpora_async())
    if corpus_id is None:
        raise AppError(404, "corpus_not_found", "No corpus available")
    return await _ask_corpus(corpus_id, payload, request)


def _html_error(status_code, message):
    return HTMLResponse(content=f"<div class='error'>{html.escape(message)}</div>", status_code=status_code)


@app.post("/upload_pdfs/", response_class=HTMLResponse)
async def upload_pdfs(request: Request, files: list[UploadFile] = File(...), _auth=Depends(require_api_key)):
    try:
        check_browser_origin(request)
        check_limits(request, upload_limiter)
    except AppError as exc:
        return _html_error(exc.status_code, exc.message)
    try:
        corpus_id, job_id, version = await create_corpus(files)
    except AppError as exc:
        return _html_error(exc.status_code, exc.message)
    return HTMLResponse(
        content=f"<div data-corpus-id=\"{html.escape(corpus_id)}\" data-job-id=\"{html.escape(job_id)}\">Processing started</div>"
    )


@app.post("/ask_question/", response_class=HTMLResponse)
async def ask_question(
    request: Request,
    question: str = Form(...),
    schema: str = Form("auto"),
    corpus_id: str = Form(""),
    _auth=Depends(require_api_key),
):
    try:
        check_browser_origin(request)
        check_limits(request, ask_limiter)
    except AppError as exc:
        return _html_error(exc.status_code, exc.message)
    target = corpus_id.strip() or latest_from(await list_corpora_async())
    if target is None:
        return _html_error(400, "No PDFs have been uploaded and processed yet")
    try:
        processor, _version = await get_processor(target)
    except AppError as exc:
        return _html_error(exc.status_code, exc.message)
    except (ValueError, RuntimeError, OSError):
        logger.exception("Corpus loading failed for legacy ask")
        return _html_error(502, "Corpus loading failed")
    try:
        result = await run_in_threadpool(processor.process_question, question, schema or "auto")
    except ValueError as exc:
        return _html_error(400, str(exc))
    except RuntimeError:
        logger.exception("Legacy question processing failed")
        return _html_error(502, "Model provider failed")
    final = result.get("final_answer", "N/A")
    if isinstance(final, list):
        final_text = ", ".join(str(item) for item in final)
    elif isinstance(final, bool):
        final_text = "Yes" if final else "No"
    else:
        final_text = str(final)
    citations_html = "".join(
        f"<li>{html.escape(str(c.get('filename') or c.get('document_id') or 'Unknown document'))} p.{html.escape(str(c.get('page') if c.get('page') is not None else '?'))}: {html.escape(str(c.get('quote', '') or ''))[:300]}</li>"
        for c in result.get("citations", [])
    )
    citations_block = f"<ul>{citations_html}</ul>" if citations_html else ""
    status_text = html.escape(str(result.get("status", "")))
    return HTMLResponse(content=f"<div><p>{html.escape(final_text)}</p><p><small>{status_text}</small></p>{citations_block}</div>")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, timeout_keep_alive=30)
