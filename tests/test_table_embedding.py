import json

from src.ingestion import VectorDBIngestor
from src.text_splitter import TextSplitter

TABLE_PAGE = {
    "page": 7,
    "text": "## Balance Sheet\n| Item | 2022 | 2023 |\n|---|---|---|\n| Total assets | 100 | 200 |\n| Revenue | 50 | 60 |",
}


def test_table_chunk_has_verbalized_embed_text():
    splitter = TextSplitter(chunk_size=300)
    chunks, _prefix = splitter._split_page(TABLE_PAGE)
    table = next(chunk for chunk in chunks if chunk["type"] == "table")
    assert table["text"].startswith("| Item |")
    embed_text = table["embed_text"]
    assert "Balance Sheet" in embed_text
    assert "Item: Total assets" in embed_text
    assert "2022: 100" in embed_text
    assert "|" not in embed_text


class CapturingLLM:
    def __init__(self):
        self.embedded = []

    def embed_texts(self, texts):
        self.embedded.extend(texts)
        return [[1.0, 0.0] for _ in texts]


def test_ingestion_embeds_verbalized_table_text(settings, tmp_path):
    llm = CapturingLLM()
    ingestor = VectorDBIngestor(settings, llm_client=llm)
    chunked_dir = tmp_path / "chunked"
    vector_dir = tmp_path / "vector"
    chunked_dir.mkdir()
    chunks = [
        {"id": "d1-c0", "text": "| Item | 2022 |\n|---|---|\n| Assets | 1 |", "embed_text": "Table on page 1. Item: Assets. 2022: 1.", "page": 1},
        {"id": "d1-c1", "text": "Plain prose.", "page": 2},
    ]
    (chunked_dir / "d1.json").write_text(json.dumps({"content": {"chunks": chunks}}))
    ingestor.process_reports(chunked_dir, vector_dir, [{"document_id": "d1", "company": "Acme", "year": 2022}])
    assert any("Item: Assets" in text for text in llm.embedded)
    assert not any("| Item |" in text for text in llm.embedded)
    assert any("Plain prose." in text for text in llm.embedded)


def test_row_labels_survive_an_unnamed_column_and_pieces_differ():
    rows = "\n".join(f"| Line item {n} | {n * 1000} |" for n in range(60))
    page = {"page": 1, "text": f"|  | 2023 |\n|---|---|\n{rows}"}
    chunks, _prefix = TextSplitter(chunk_size=100)._split_page(page)
    embedded = [chunk["embed_text"] for chunk in chunks if chunk["type"] == "table"]
    assert len(embedded) > 1 and len(set(embedded)) == len(embedded)
    assert "Line item 59; 2023: 59000." in embedded[-1]
    assert "Line item 59" not in embedded[0]
