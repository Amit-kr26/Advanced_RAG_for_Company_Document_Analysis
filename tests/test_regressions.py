import sqlite3
from dataclasses import replace

import pytest
from test_api import FakePipeline, make_client, wait_for_job
from test_facts import FakeLLM, FakeRetriever, make_table, write_report

from src.facts import build_facts
from src.llm import LLMClient
from src.pipeline import Pipeline, display_filename
from src.questions_processing import QuestionsProcessor, infer_schema


def test_real_llm_client_constructs(settings):
    assert LLMClient(settings).client is not None


@pytest.mark.parametrize("name", ["data.csv", "notes.html"])
def test_upload_keeps_suffix_across_versions(settings, name):
    client, store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": (name, b"a,b\n1,2\n")}).json()
        wait_for_job(client, created["job_id"])
        added = client.post(f"/api/v1/corpora/{created['corpus_id']}/versions", files={"files": ("more.csv", b"c,d\n3,4\n")}).json()
        wait_for_job(client, added["job_id"])
    raw = sorted(path.suffix for path in (store.version_dir(created["corpus_id"], 2) / "raw").iterdir())
    assert raw == sorted([".csv", "." + name.rsplit(".", 1)[1]])


def test_display_filename_strips_hash_for_all_types():
    assert display_filename("data-0123456789ab-0123456789ab.csv") == "data.csv"
    assert display_filename("report-0123456789ab.pdf") == "report.pdf"


def test_csv_builds_through_real_pipeline(settings, tmp_path):
    class Embedder:
        def embed_texts(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    raw = tmp_path / "v1" / "raw"
    raw.mkdir(parents=True)
    (raw / "Acme_2023-0123456789ab.csv").write_text("Item,2023\nTotal assets,100\n")
    documents = Pipeline(settings, llm_client=Embedder()).build(tmp_path / "v1")
    assert documents[0]["filename"] == "Acme_2023.csv"
    assert documents[0]["company"] == "Acme"


def test_add_version_skips_failed_base(settings):
    pipeline = FakePipeline()
    client, store = make_client(settings, pipeline=pipeline)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("good.csv", b"a\n1\n")}).json()
        wait_for_job(client, created["job_id"])
        versions = f"/api/v1/corpora/{created['corpus_id']}/versions"
        pipeline.fail = True
        bad = client.post(versions, files={"files": ("bad.csv", b"a\n2\n")}).json()
        wait_for_job(client, bad["job_id"])
        pipeline.fail = False
        again = client.post(versions, files={"files": ("new.csv", b"a\n3\n")}).json()
        wait_for_job(client, again["job_id"])
    names = [path.name.split("-")[0] for path in (store.version_dir(created["corpus_id"], 3) / "raw").iterdir()]
    assert sorted(names) == ["good", "new"]


def test_facts_scale_comes_from_merged_caption_and_skips_ratios(tmp_path):
    rows = [["Item", "2022"], ["Revenue", "394,328"], ["Earnings per share", "6.11"], ["Gross margin", "43.3%"], ["Shares outstanding", "15"]]
    parsed = tmp_path / "parsed"
    write_report(parsed, "doc1", [make_table(rows)])
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "doc1.json").write_text('{"content": {"pages": [{"page": 12, "text": "(In millions, except per share data)"}]}}')
    db = tmp_path / "facts.db"
    build_facts(parsed, [{"document_id": "doc1", "company": "Acme", "year": 2022}], db, merged_dir=merged)
    with sqlite3.connect(db) as connection:
        values = dict(connection.execute("SELECT row_label, value_num FROM facts"))
    assert values == {"Revenue": "394328000000", "Earnings per share": "6.11", "Gross margin": "43.3"}


@pytest.mark.parametrize(
    "question",
    ["What was Acme deferred revenue in 2022?", "What was Acme revenue growth in 2022?", "What was Beta revenue in 2022?"],
)
def test_facts_path_rejects_unexplained_words(settings, tmp_path, question):
    parsed = tmp_path / "parsed"
    write_report(parsed, "doc1", [make_table([["Item", "2022"], ["Revenue", "100"]])])
    db = tmp_path / "facts.db"
    build_facts(parsed, [{"document_id": "doc1", "company": "Acme", "year": 2022}], db)
    processor = QuestionsProcessor(settings, FakeRetriever(), FakeLLM(), facts_db=db)
    assert processor._facts_lookup(question) is None
    assert processor._facts_lookup("What was Acme's total revenue in 2022?")["final_answer"] == 100


def test_recency_and_bounds_are_not_comparisons():
    assert infer_schema("What was the most recent total revenue?") == "number"
    assert infer_schema("How many people were employed, at least?") == "number"


def test_only_failed_auth_is_throttled(settings):
    client, _store = make_client(replace(settings, api_key="secret", rate_limit_per_minute=2))
    with client:
        for _ in range(5):
            assert client.get("/api/v1/jobs/" + "f" * 32, headers={"X-API-Key": "secret"}).status_code == 404
        codes = [client.get("/api/v1/corpora", headers={"X-API-Key": "no"}).status_code for _ in range(3)]
    assert codes == [401, 401, 429]


def test_question_route_has_question_sized_body_limit(settings):
    client, _store = make_client(settings)
    with client:
        response = client.post("/api/v1/corpora/0123456789abcdef/questions", json={"question": "x" * 200000})
    assert response.status_code == 413


def test_batch_is_charged_before_any_work(settings):
    client, _store = make_client(replace(settings, rate_limit_per_minute=2))
    with client:
        response = client.post("/api/v1/corpora/0123456789abcdef/batch-questions", json={"questions": ["a", "b", "c"]})
    assert response.status_code == 429
