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
