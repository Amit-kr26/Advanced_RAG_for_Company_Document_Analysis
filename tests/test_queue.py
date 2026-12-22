from dataclasses import replace

import pytest
from test_api import FakePipeline

from src.api.jobs import JobManager
from src.api.middleware import AppError, RateLimiters
from src.store import CorpusStore


class FakeRedis:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def incrby(self, key, amount):
        self.data[key] = self.data.get(key, 0) + amount
        return self.data[key]

    def decrby(self, key, amount):
        return self.incrby(key, -amount)

    def expire(self, key, seconds):
        pass


def test_redis_limiter_enforces_budget(settings):
    limiters = RateLimiters(replace(settings, rate_limit_per_minute=2), client=FakeRedis())
    limiters.ask.check("ip", cost=2)
    with pytest.raises(AppError):
        limiters.ask.check("ip")
    assert limiters.ask.blocked("ip")
    limiters.upload.check("ip")


async def _enqueue(settings):
    queued = []

    class Queue:
        async def enqueue_job(self, *args, **kwargs):
            queued.append(args)

    store = CorpusStore(settings.data_dir)
    jobs = JobManager(settings, store, FakePipeline, queue=Queue())
    corpus_id = store.new_corpus_id()
    store.corpus_dir(corpus_id).mkdir(parents=True)
    jobs.register("job1", corpus_id, 1)
    await jobs.schedule_build("job1", corpus_id, 1)
    return jobs, queued, corpus_id


def test_queued_job_status_is_read_from_disk(settings):
    import asyncio

    jobs, queued, corpus_id = asyncio.run(_enqueue(settings))
    assert queued == [("build_corpus", "job1", corpus_id, 1)]
    assert jobs.jobs == {}
    assert jobs.find("job1")["status"] == "queued"
