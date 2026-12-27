from src.pdf_parsing import JsonReportProcessor


def test_text_nested_under_headings_and_tables_is_kept():
    data = {
        "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/tables/0"}]},
        "texts": [
            {"label": "section_header", "text": "Report", "children": [{"$ref": "#/texts/1"}]},
            {"label": "paragraph", "text": "Led by Jane Roe."},
            {"label": "caption", "text": "(In millions)"},
        ],
        "tables": [{"children": [{"$ref": "#/texts/2"}]}],
    }
    pages = JsonReportProcessor().assemble_content(data)
    assert [block.get("text") or block["type"] for block in pages[0]["content"]] == ["Report", "Led by Jane Roe.", "table", "(In millions)"]


def test_tables_without_page_numbers_share_the_page_of_their_text():
    data = {"tables": [{"data": {"grid": [], "num_rows": 0, "num_cols": 0}}]}
    processor = JsonReportProcessor()
    assert processor.assemble_tables([], data)[0]["page"] == 1
