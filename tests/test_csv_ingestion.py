import json
import sqlite3

import pytest

from src.parsing.base import Parser
from src.parsing.csv_tables import CsvTableParser
from src.parsing.docling_generic import DoclingParser
from src.pipeline import Pipeline


class FakeEmbeddingLLM:
    def __init__(self):
        self.embedded = []

    def embed_texts(self, texts):
        self.embedded.extend(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]


def write_csv(path):
    path.write_text("Item,2022,2023\nTotal assets,100,200\nRevenue,50,60\n")


def test_csv_parser_emits_table_report(tmp_path):
    csv_path = tmp_path / "data.csv"
    write_csv(csv_path)
    written = CsvTableParser().parse([csv_path], tmp_path / "parsed")
    assert len(written) == 1
    report = json.loads(written[0].read_text())
    table = report["tables"][0]
    assert "Total assets" in table["markdown"]
    assert "100" in table["markdown"]
    assert report["metainfo"]["source_filename"] == "data.csv"
    assert report["content"][0]["content"][0]["type"] == "table"


def test_csv_parser_rejects_empty_file(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("\n\n")
    with pytest.raises(ValueError):
        CsvTableParser().parse([csv_path], tmp_path / "parsed")


def test_pipeline_builds_csv_corpus_end_to_end(tmp_path, settings):
    raw = tmp_path / "v1" / "raw"
    raw.mkdir(parents=True)
    write_csv(raw / "acme.csv")
    documents = Pipeline(settings, llm_client=FakeEmbeddingLLM()).build(tmp_path / "v1")
    assert len(documents) == 1
    assert documents[0]["filename"] == "acme.csv"
    chunked = list((tmp_path / "v1" / "chunked").glob("*.json"))
    assert chunked
    report = json.loads(chunked[0].read_text())
    assert report["content"]["chunks"]
    assert (tmp_path / "v1" / "vector_dbs" / f"{documents[0]['document_id']}.faiss").exists()
    assert (tmp_path / "v1" / "vector_dbs" / f"{documents[0]['document_id']}.ids.json").exists()
    facts_db = tmp_path / "v1" / "facts.db"
    assert facts_db.exists()
    connection = sqlite3.connect(facts_db)
    try:
        rows = connection.execute("SELECT row_label, col_label, value_num FROM facts ORDER BY id").fetchall()
    finally:
        connection.close()
    assert ("Total assets", "2022", "100") in rows


def test_pipeline_rejects_unsupported_file(tmp_path, settings):
    raw = tmp_path / "v1" / "raw"
    raw.mkdir(parents=True)
    (raw / "notes.txt").write_text("hello")
    with pytest.raises(ValueError):
        Pipeline(settings, llm_client=FakeEmbeddingLLM()).build(tmp_path / "v1")


def test_pipeline_dedupes_identical_files(tmp_path, settings):
    raw = tmp_path / "v1" / "raw"
    raw.mkdir(parents=True)
    write_csv(raw / "a.csv")
    (raw / "b.csv").write_text((raw / "a.csv").read_text())
    documents = Pipeline(settings, llm_client=FakeEmbeddingLLM()).build(tmp_path / "v1")
    assert len(documents) == 1


def test_docling_parser_conforms_to_protocol():
    assert isinstance(DoclingParser(), Parser)
