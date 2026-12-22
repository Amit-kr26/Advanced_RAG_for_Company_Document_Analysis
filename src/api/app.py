import logging
from contextlib import asynccontextmanager
from pathlib import Path

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.api.jobs import JobManager
from src.api.middleware import RateLimiters, install, require_api_key_factory
from src.api.routes import AnswerCache, ProcessorCache, RouterDeps, build_router
from src.llm import LLMClient
from src.pipeline import Pipeline
from src.retrieval.rerank import CrossEncoderReranker, LLMReranker
from src.store import CorpusStore

logger = logging.getLogger(__name__)


def create_app(settings, store=None, llm_client=None, pipeline_factory=None, processor_factory=None, reranker=None):
    store = store if store is not None else CorpusStore(settings.data_dir)
    llm_client = llm_client if llm_client is not None else LLMClient(settings)
    pipeline_factory = pipeline_factory if pipeline_factory is not None else (lambda: Pipeline(settings))
    if reranker is None and settings.reranker == "llm":
        reranker = LLMReranker(settings, llm_client)
    elif reranker is None and settings.reranker == "cross-encoder":
        reranker = CrossEncoderReranker(settings)
    jobs = JobManager(settings, store, pipeline_factory)
    limiters = RateLimiters(settings)
    require_api_key = require_api_key_factory(settings, limiters)
    cache = ProcessorCache(settings, store, llm_client, processor_factory, reranker)

    @asynccontextmanager
    async def lifespan(_app):
        jobs.bind_loop_primitives()
        cache.bind_loop_primitives()
        if settings.redis_url:
            # Queued builds survive restarts in Redis, so nothing is marked interrupted here.
            jobs.queue = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        else:
            await run_in_threadpool(jobs.recover_interrupted)
        yield
        if jobs.queue is not None:
            await jobs.queue.aclose()

    app = FastAPI(
        title="PDF Question Answering API",
        description="Upload PDFs and ask questions about their content.",
        version="2.1.0",
        lifespan=lifespan,
    )
    app.state.deps = RouterDeps(
        settings=settings,
        store=store,
        jobs=jobs,
        cache=cache,
        limiters=limiters,
        templates=Jinja2Templates(directory=str(Path(settings.base_dir) / "templates")),
        require_api_key=require_api_key,
        answer_cache=AnswerCache(settings.answer_cache_size),
    )
    install(app, settings)
    app.mount("/static", StaticFiles(directory=str(Path(settings.base_dir) / "static")), name="static")
    app.include_router(build_router(app.state.deps))
    if not settings.api_key and settings.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("API_KEY is not set and HOST=%s is not loopback; endpoints are unauthenticated", settings.host)
    return app
