import json

from src.text_splitter import TextSplitter

TABLE_PAGE = {
    "page": 3,
    "text": "# Financials\nTotal assets:\n| Item | 2022 | 2023 |\n|---|---|---|\n| Assets | 100 | 200 |\n| Revenue | 50 | 60 |\nFootnote: amounts in USD thousands.",
}


def test_empty_page_yields_no_chunks():
    splitter = TextSplitter(chunk_size=300)
    assert splitter._split_page({"page": 1, "text": ""})[0] == []
    assert splitter._split_page({"page": 1, "text": "   "})[0] == []


def test_markdown_table_stays_intact():
    splitter = TextSplitter(chunk_size=300)
    chunks, _prefix = splitter._split_page(TABLE_PAGE)
    table_chunks = [chunk for chunk in chunks if chunk["type"] == "table"]
    assert table_chunks
    for chunk in table_chunks:
        assert "| Item | 2022 | 2023 |" in chunk["text"]
        assert "| Assets | 100 | 200 |" in chunk["text"]


def test_oversized_table_repeats_header():
    rows = "\n".join(f"| Row {index} | {index} | {index * 2} |" for index in range(50))
    page = {"page": 1, "text": "| Item | 2022 | 2023 |\n|---|---|---|\n" + rows}
    splitter = TextSplitter(chunk_size=40, chunk_overlap=5)
    chunks, _prefix = splitter._split_page(page)
    table_chunks = [chunk for chunk in chunks if chunk["type"] == "table"]
    assert len(table_chunks) > 1
    for chunk in table_chunks:
        assert chunk["text"].startswith("| Item | 2022 | 2023 |")
        assert chunk["length_tokens"] <= splitter.chunk_size + 12


def test_heading_prefix_carries_across_pages():
    splitter = TextSplitter(chunk_size=300)
    first = {"page": 1, "text": "## Risk Factors\nRisk text about markets and credit exposure."}
    second = {"page": 2, "text": "Continuation of risk discussion on the next page."}
    chunks_first, prefix = splitter._split_page(first)
    chunks_second, _prefix = splitter._split_page(second, prefix)
    assert chunks_first[0]["context_prefix"] == "Risk Factors"
    assert chunks_second[0]["context_prefix"] == "Risk Factors"


def test_heading_prefix_uses_heading_at_or_before_chunk():
    splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
    page = {"page": 1, "text": "# First\n" + ("alpha " * 30) + "\n## Second\n" + ("beta " * 30)}
    chunks, _prefix = splitter._split_page(page)
    after_heading = [
        chunk for chunk in chunks if "beta" in chunk["text"] and "## Second" not in chunk["text"]
    ]
    assert after_heading
    for chunk in after_heading:
        assert chunk["context_prefix"] == "Second"
    before_heading = [chunk for chunk in chunks if "alpha" in chunk["text"]]
    assert before_heading
    for chunk in before_heading:
        assert chunk["context_prefix"] == "First"


def test_split_report_assigns_unique_ids_and_table_ids():
    splitter = TextSplitter(chunk_size=300)
    report = {"content": {"pages": [TABLE_PAGE, TABLE_PAGE]}}
    result = splitter._split_report(report, "doc1")
    chunks = result["content"]["chunks"]
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids)) > 0
    table_ids = [chunk["table_id"] for chunk in chunks if chunk["type"] == "table"]
    assert table_ids and all(str(table_id).startswith("doc1-table-") for table_id in table_ids)
    assert len(set(table_ids)) == len(table_ids)


def test_split_report_tolerates_missing_content(tmp_path):
    splitter = TextSplitter(chunk_size=300)
    report = {"metainfo": {}}
    result = splitter._split_report(json.loads(json.dumps(report)), "doc1")
    assert result["content"]["chunks"] == []


def test_split_all_reports_writes_and_validates(tmp_path):
    source = tmp_path / "in"
    target = tmp_path / "out"
    source.mkdir()
    (source / "doc1.json").write_text(json.dumps({"content": {"pages": [TABLE_PAGE]}}))
    (source / "doc2.json").write_text(json.dumps({"content": {"pages": [{"page": 1, "text": ""}]}}))
    splitter = TextSplitter(chunk_size=300)
    written = splitter.split_all_reports(source, target)
    assert len(written) == 2
    doc2 = json.loads((target / "doc2.json").read_text())
    assert doc2["content"]["chunks"] == []
    doc1 = json.loads((target / "doc1.json").read_text())
    assert doc1["content"]["chunks"]


def test_split_all_reports_rejects_empty_input_dir(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    splitter = TextSplitter(chunk_size=300)
    try:
        splitter.split_all_reports(source, tmp_path / "out")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
