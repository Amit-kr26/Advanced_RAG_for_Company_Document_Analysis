import json
import sqlite3
from types import SimpleNamespace

import pytest

from src.facts import build_facts, table_rows
from src.questions_processing import QuestionsProcessor


def make_table(rows, table_id=0, page=12, markdown="| ... |"):
    return {
        "table_id": table_id,
        "page": page,
        "markdown": markdown,
        "json": {"data": {"grid": [[{"text": cell} for cell in row] for row in rows]}},
    }


def write_report(directory, document_id, tables, filename="Acme_2023.pdf"):
    directory.mkdir(parents=True, exist_ok=True)
    report = {"metainfo": {"source_filename": filename}, "content": {"pages": []}, "tables": tables}
    (directory / f"{document_id}.json").write_text(json.dumps(report))


def test_table_rows_extracts_label_value_pairs():
    table = make_table(
        [
            ["Item", "2022", "2023"],
            ["Total assets", "100", "200"],
            ["Revenue", "50", "60"],
            ["", "", ""],
        ]
    )
    rows = [(label, col, raw, str(num)) for label, col, raw, num in table_rows(table)]
    assert ("Total assets", "2022", "100", "100") in rows
    assert ("Revenue", "2023", "60", "60") in rows
    assert all(label for label, _col, _raw, _num in rows)


def test_table_rows_skips_tables_without_data():
    assert table_rows(make_table([["Item", "2022"]])) == []


def test_build_facts_writes_rows(tmp_path):
    parsed_dir = tmp_path / "parsed"
    write_report(parsed_dir, "doc1", [make_table([["Item", "2022"], ["Total assets", "100"]])])
    documents = [{"document_id": "doc1", "company": "Acme", "year": 2023, "filename": "Acme_2023.pdf"}]
    db_path = tmp_path / "facts.db"
    count = build_facts(parsed_dir, documents, db_path)
    assert count == 1
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute("SELECT company, doc_year, page, row_label, col_label, value_num FROM facts").fetchone()
    finally:
        connection.close()
    assert row == ("Acme", 2023, 12, "Total assets", "2022", "100")


class FakeRetriever:
    documents = [{"document_id": "doc1", "filename": "Acme_2023.pdf", "company": "Acme", "year": 2023}]

    def __init__(self):
        self.calls = 0

    def retrieve(self, query, top_n=10, document_ids=None, candidate_n=50):
        self.calls += 1
        return [
            {
                "text": "Acme total assets were 100 in 2022.",
                "page": 12,
                "chunk_id": "doc1-c0",
                "document_id": "doc1",
                "filename": "Acme_2023.pdf",
                "company": "Acme",
                "year": 2023,
                "distance": 0.9,
                "bm25_score": 20.0,
                "score": 0.5,
            }
        ]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def extract(self, system, user, response_model):
        self.calls += 1
        from src.schemas import NumberExtraction

        extraction = NumberExtraction(
            status="answered",
            document_id="doc1",
            chunk_id="doc1-c0",
            page=12,
            quote="Acme total assets were 100 in 2022.",
            reasoning_summary="found",
            company="Acme",
            metric="total assets",
            value_raw="100",
            value_normalized="100",
            scale=None,
            currency=None,
            fiscal_period="FY2022",
            final_answer=100,
        )
        return extraction, {}


@pytest.fixture
def facts_db(tmp_path):
    parsed_dir = tmp_path / "parsed"
    write_report(parsed_dir, "doc1", [make_table([["Item", "2022"], ["Total assets", "100"]])])
    documents = [{"document_id": "doc1", "company": "Acme", "year": 2023, "filename": "Acme_2023.pdf"}]
    db_path = tmp_path / "facts.db"
    build_facts(parsed_dir, documents, db_path)
    return db_path


def make_processor(settings, facts_db):
    retriever = FakeRetriever()
    llm = FakeLLM()
    processor = QuestionsProcessor(settings, retriever, llm, facts_db=facts_db)
    return processor, retriever, llm


def test_facts_path_answers_without_llm(settings, facts_db):
    processor, retriever, llm = make_processor(settings, facts_db)
    result = processor.process_question("What were Acme total assets in 2022?", "number")
    assert result["status"] == "answered"
    assert result["final_answer"] == 100
    assert result["path"] == "facts_sql"
    assert result["citations"][0]["page"] == 12
    assert retriever.calls == 0
    assert llm.calls == 0


def test_facts_path_falls_back_on_year_mismatch(settings, facts_db):
    processor, retriever, llm = make_processor(settings, facts_db)
    result = processor.process_question("What were Acme total assets in 2019?", "number")
    assert result.get("path") != "facts_sql"
    assert retriever.calls == 1
    assert llm.calls == 1


def test_facts_path_requires_metric_match(settings, facts_db):
    processor, _retriever, _llm = make_processor(settings, facts_db)
    assert processor._facts_lookup("What was the dividend per share in 2022?") is None


def test_facts_path_requires_unambiguous_value(settings, tmp_path):
    parsed_dir = tmp_path / "parsed"
    write_report(
        parsed_dir,
        "doc1",
        [make_table([["Item", "2022", "2022"], ["Total assets", "100", "110"]])],
    )
    documents = [{"document_id": "doc1", "company": "Acme", "year": 2023, "filename": "Acme_2023.pdf"}]
    db_path = tmp_path / "facts.db"
    build_facts(parsed_dir, documents, db_path)
    processor, _retriever, _llm = make_processor(settings, db_path)
    assert processor._facts_lookup("What were Acme total assets in 2022?") is None


def test_no_facts_db_means_rag_path(settings):
    retriever = FakeRetriever()
    llm = FakeLLM()
    processor = QuestionsProcessor(settings, retriever, llm)
    result = processor.process_question("What were Acme total assets in 2022?", "number")
    assert result.get("path") != "facts_sql"
    assert llm.calls == 1


def test_units_and_currency_inferred_from_table_context(settings, tmp_path):
    parsed_dir = tmp_path / "parsed"
    write_report(
        parsed_dir,
        "doc1",
        [make_table([["Item", "2022"], ["Total assets", "100"]], markdown="(in $ millions)\n| Item | 2022 |")],
    )
    documents = [{"document_id": "doc1", "company": "Acme", "year": 2023, "filename": "Acme_2023.pdf"}]
    db_path = tmp_path / "facts.db"
    build_facts(parsed_dir, documents, db_path)
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute("SELECT value_num, currency, unit FROM facts").fetchone()
    finally:
        connection.close()
    assert row == ("100000000", "USD", "millions")


def test_column_year_wins_over_document_year(settings, facts_db):
    processor, _retriever, _llm = make_processor(settings, facts_db)
    assert processor._facts_lookup("What were Acme total assets in 2023?") is None
    assert processor._facts_lookup("What were Acme total assets in 2022?") is not None


def test_named_company_absent_falls_back(settings, facts_db):
    processor, _retriever, _llm = make_processor(settings, facts_db)
    assert processor._facts_lookup('What were "Beta" total assets in 2022?') is None


def test_currency_question_requires_matching_currency(settings, facts_db):
    processor, _retriever, _llm = make_processor(settings, facts_db)
    assert processor._facts_lookup("What were Acme total assets in 2022 in USD?") is None
    assert processor._facts_lookup("What were Acme total assets in 2022?") is not None


def test_corrupt_facts_db_falls_back(settings, tmp_path):
    db_path = tmp_path / "facts.db"
    db_path.write_bytes(b"this is not a sqlite database at all")
    processor, retriever, llm = make_processor(settings, db_path)
    result = processor.process_question("What were Acme total assets in 2022?", "number")
    assert result.get("path") != "facts_sql"
    assert llm.calls == 1


def test_stacked_header_rows_become_one_column_label():
    head = [{"text": "", "column_header": True}, {"text": "Years ended", "column_header": True}, {"text": "Years ended", "column_header": True}]
    years = [{"text": ""}, {"text": "2023", "column_header": True}, {"text": "2022", "column_header": True}]
    years[0] = {"text": "", "column_header": True}
    body = [{"text": "Net income"}, {"text": "97"}, {"text": "99"}]
    rows = table_rows({"json": {"data": {"grid": [head, years, body]}}})
    assert [(label, column, raw) for label, column, raw, _value in rows] == [
        ("Net income", "Years ended 2023", "97"),
        ("Net income", "Years ended 2022", "99"),
    ]


def test_dated_cells_win_over_change_columns_and_undated_ones(tmp_path):
    head = [{"text": "", "column_header": True}, {"text": "2023", "column_header": True}, {"text": "Change", "column_header": True}, {"text": "", "column_header": True}]
    body = [{"text": "Net income"}, {"text": "97"}, {"text": "8"}, {"text": "55"}]
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    table = {"table_id": 1, "page": 1, "markdown": "", "json": {"data": {"grid": [head, body]}}}
    (parsed / "d.json").write_text(json.dumps({"tables": [table]}))
    documents = [{"document_id": "d", "company": "Acme", "year": 2023, "filename": "a.pdf"}]
    build_facts(parsed, documents, tmp_path / "facts.db")
    processor = QuestionsProcessor.__new__(QuestionsProcessor)
    processor.facts_db = tmp_path / "facts.db"
    processor.retriever = type("R", (), {"documents": documents})()
    assert processor._facts_lookup("What was Acme net income in 2023?")["final_answer"] == 97


def test_negative_cells_are_left_to_retrieval_unless_a_loss_is_asked(settings, tmp_path):
    facts = tmp_path / "facts.db"
    with sqlite3.connect(facts) as connection:
        connection.execute(
            "CREATE TABLE facts (document_id, company, doc_year, page, table_id, row_label, col_label, value_raw, value_num, currency)"
        )
        connection.execute("INSERT INTO facts VALUES ('d1','Acme',2023,1,1,'Accounts receivable','2023','(586)','-586','USD')")
        connection.execute("INSERT INTO facts VALUES ('d1','Acme',2023,1,1,'Net loss','2023','(40)','-40','USD')")
    retriever = SimpleNamespace(documents=[{"document_id": "d1", "company": "Acme", "year": 2023}])
    processor = QuestionsProcessor(settings, retriever, llm_client=object(), facts_db=facts)
    assert processor._facts_lookup("What were Acme accounts receivable in 2023?") is None
    assert processor._facts_lookup("What was Acme net loss in 2023?")["final_answer"] == -40
