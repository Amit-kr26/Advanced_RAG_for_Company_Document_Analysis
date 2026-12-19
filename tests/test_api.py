import time
from dataclasses import replace

from fastapi.testclient import TestClient

from src.api import create_app
from src.store import CorpusStore


class FakePipeline:
    def __init__(self, fail=False, leak_path=None):
        self.fail = fail
        self.leak_path = leak_path
        self.calls = 0

    def build(self, version_dir, progress=None):
        self.calls += 1
        if progress is not None:
            progress("parsing")
        if self.fail:
            raise RuntimeError(f"parse exploded at {self.leak_path}/secret")
        return [
            {
                "document_id": "doc1-abcdef123456",
                "filename": "report.pdf",
                "sha256": "abc",
                "company": "Acme",
                "year": 2023,
                "pages": 3,
            }
        ]


class FakeProcessor:
    calls = 0

    def __init__(self, settings, version_dir, documents, llm):
        self.documents = documents

    def process_question(self, question, schema="auto"):
        type(self).calls += 1
        if question == "boom":
            raise RuntimeError("provider down")
        if question == "bad":
            raise ValueError("Question is too long")
        return {
            "status": "answered",
            "schema": schema,
            "final_answer": 42,
            "reasoning_summary": "because",
            "citations": [{"document_id": "doc1", "filename": "report.pdf", "page": 3, "chunk_id": "doc1-c1", "quote": "q", "score": 0.9}],
            "verification": {"passed": True, "issues": []},
            "comparative": None,
            "usage": {},
        }


def make_client(settings, pipeline=None):
    store = CorpusStore(settings.data_dir)
    app = create_app(
        settings,
        store=store,
        llm_client=object(),
        pipeline_factory=lambda: pipeline or FakePipeline(),
        processor_factory=FakeProcessor,
    )
    return TestClient(app), store


def wait_for_job(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body.get("status") in ("ready", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_home_and_health(settings):
    client, _store = make_client(settings)
    with client:
        assert client.get("/").status_code == 200
        assert client.get("/healthz").json()["ok"] is True
        assert client.get("/readyz").json()["ready"] is True


def test_upload_validation(settings):
    client, _store = make_client(settings)
    with client:
        response = client.post("/api/v1/corpora", files={"files": ("x.txt", b"hello", "text/plain")})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_file_type"
        response = client.post("/api/v1/corpora", files={"files": ("x.pdf", b"not a pdf", "application/pdf")})
        assert response.status_code == 400


def test_upload_build_and_ask(settings):
    client, store = make_client(settings)
    with client:
        response = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")})
        assert response.status_code == 202, response.text
        created = response.json()
        job = wait_for_job(client, created["job_id"])
        assert job["status"] == "ready"
        assert store.current_version(created["corpus_id"]) == 1
        listed = client.get("/api/v1/corpora").json()["corpora"]
        assert listed[0]["corpus_id"] == created["corpus_id"]
        ask = client.post(
            f"/api/v1/corpora/{created['corpus_id']}/questions",
            json={"question": "What was revenue?", "schema": "number"},
        )
        assert ask.status_code == 200, ask.text
        body = ask.json()
        assert body["final_answer"] == 42
        assert body["corpus_version"] == 1
        assert body["request_id"]
        legacy = client.post("/ask_question/", data={"question": "hi", "schema": "number"})
        assert legacy.status_code == 200
        assert "42" in legacy.text


def test_failed_build_is_reported_and_not_published(settings):
    client, store = make_client(settings, pipeline=FakePipeline(fail=True, leak_path=settings.data_dir))
    with client:
        response = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")})
        created = response.json()
        job = wait_for_job(client, created["job_id"])
        assert job["status"] == "failed"
        assert "parse exploded" in job["error"]
        assert "secret" in job["error"]
        assert str(settings.data_dir) not in job["error"]
        assert store.current_version(created["corpus_id"]) is None


def test_ask_errors(settings):
    client, _store = make_client(settings)
    with client:
        response = client.post("/api/v1/ask", json={"question": ""})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
        response = client.post("/api/v1/ask", json={"question": "hello"})
        assert response.status_code == 404


def test_processor_errors_map_to_status_codes(settings):
    client, _store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        base = f"/api/v1/corpora/{created['corpus_id']}/questions"
        assert client.post(base, json={"question": "bad"}).status_code == 400
        assert client.post(base, json={"question": "boom"}).status_code == 502


def test_api_key_auth(settings):
    secured = replace(settings, api_key="secret")
    client, _store = make_client(secured)
    with client:
        assert client.get("/api/v1/corpora").status_code == 401
        assert client.get("/api/v1/corpora", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/api/v1/corpora", headers={"X-API-Key": "wrong"}).status_code == 401


def test_delete_corpus(settings):
    client, store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        response = client.delete(f"/api/v1/corpora/{created['corpus_id']}")
        assert response.status_code == 200
        assert not store.corpus_dir(created["corpus_id"]).exists()
        assert client.get(f"/api/v1/jobs/{created['job_id']}").status_code == 404


def test_unknown_job_and_corpus(settings):
    client, _store = make_client(settings)
    with client:
        assert client.get("/api/v1/jobs/" + "f" * 32).status_code == 404
        assert client.get("/api/v1/corpora/0123456789abcdef").status_code == 404
        assert client.get("/api/v1/corpora/not-valid").status_code == 400


def test_rate_limit_returns_429(settings):
    limited = replace(settings, rate_limit_per_minute=1)
    client, _store = make_client(limited)
    with client:
        assert client.get("/api/v1/corpora").status_code == 200
        response = client.get("/api/v1/corpora")
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "rate_limited"


def test_body_size_guard_rejects_oversized_ask(settings):
    client, _store = make_client(settings)
    with client:
        response = client.post("/api/v1/ask", json={"question": "x" * 200000})
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "body_too_large"


def test_html_upload_adapter(settings):
    client, _store = make_client(settings)
    with client:
        response = client.post("/upload_pdfs/", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")})
        assert response.status_code == 200
        assert "Processing started" in response.text
        assert "data-corpus-id=" in response.text


def test_processor_cache_evicted_on_delete(settings):
    client, store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        base = f"/api/v1/corpora/{created['corpus_id']}/questions"
        assert client.post(base, json={"question": "hi"}).status_code == 200
        assert client.delete(f"/api/v1/corpora/{created['corpus_id']}").status_code == 200
        assert client.post(base, json={"question": "hi"}).status_code == 404


def test_batch_questions(settings):
    client, _store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        base = f"/api/v1/corpora/{created['corpus_id']}/batch-questions"
        response = client.post(base, json={"questions": ["What was revenue?", "bad", "boom", ""]})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["corpus_version"] == 1
        statuses = [item["status"] for item in body["results"]]
        assert statuses == ["answered", "invalid_question", "provider_error", "invalid_question"]
        assert body["results"][0]["final_answer"] == 42
        assert client.post(base, json={"questions": []}).status_code == 422


def test_answer_cache_serves_repeats(settings):
    client, _store = make_client(settings)
    FakeProcessor.calls = 0
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        base = f"/api/v1/corpora/{created['corpus_id']}/questions"
        first = client.post(base, json={"question": "hi"}).json()
        second = client.post(base, json={"question": "hi"}).json()
        assert FakeProcessor.calls == 1
        assert first["final_answer"] == second["final_answer"]
        assert first["request_id"] != second["request_id"]
        client.post(base, json={"question": "hi", "schema": "number"})
        assert FakeProcessor.calls == 2


def test_upload_accepts_csv_and_rejects_unknown(settings):
    client, _store = make_client(settings)
    with client:
        accepted = client.post("/api/v1/corpora", files={"files": ("data.csv", b"Item,2022\nAssets,1\n", "text/csv")})
        assert accepted.status_code == 202, accepted.text
        rejected = client.post("/api/v1/corpora", files={"files": ("notes.txt", b"hello", "text/plain")})
        assert rejected.status_code == 400
        assert rejected.json()["error"]["code"] == "invalid_file_type"
