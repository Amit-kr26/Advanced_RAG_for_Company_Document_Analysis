"""Build worker: `arq src.worker.WorkerSettings` (used when REDIS_URL is set)."""

import logging
from pathlib import Path

from arq.connections import RedisSettings

from src.api.jobs import JobManager
from src.config import Settings
from src.pipeline import Pipeline
from src.store import CorpusStore

settings = Settings.from_env(Path(__file__).resolve().parents[1])
logging.basicConfig(level=settings.log_level, format="%(asctime)s - %(levelname)s - %(message)s")


async def startup(ctx):
    ctx["jobs"] = JobManager(settings, CorpusStore(settings.data_dir), lambda: Pipeline(settings))


async def build_corpus(ctx, job_id, corpus_id, version):
    jobs = ctx["jobs"]
    if not jobs.store.version_dir(corpus_id, version).exists():
        return  # deleted while queued
    record = jobs.find(job_id) or {"job_id": job_id, "corpus_id": corpus_id, "version": version}
    jobs.jobs[job_id] = record
    try:
        await jobs.run_build(job_id, corpus_id, version)
    finally:
        jobs.jobs.pop(job_id, None)


class WorkerSettings:
    functions = [build_corpus]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(settings.redis_url or "redis://localhost:6379")
    # ponytail: one build at a time (parsing is CPU-bound and publishing assumes one writer);
    # per-corpus locks in Redis are needed before running several workers.
    max_jobs = 1
    health_check_interval = 30
    job_timeout = 3600
