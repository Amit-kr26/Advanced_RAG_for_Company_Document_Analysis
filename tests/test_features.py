import json

import pytest
from test_api import make_client, wait_for_job

from src.source_view import render_page, search_phrases


def make_pdf(path, text):
    """Smallest one-page PDF with real, searchable text."""
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(data)
    data += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    data += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    path.write_bytes(data)


def test_render_highlights_quote_or_table_cells(tmp_path):
    pdf = tmp_path / "a.pdf"
    make_pdf(pdf, "Net sales 394,328")
    image, highlighted = render_page(pdf, 1, "Net sales 394,328")
    assert image.startswith(b"\x89PNG") and highlighted
    assert render_page(pdf, 1, "| Revenue | 394,328 |")[1]
    assert not render_page(pdf, 1, "nothing like it")[1]
    assert render_page(pdf, 1, "Revenue 2023: $ 394,328")[1]
    with pytest.raises(IndexError):
        render_page(pdf, 2)
    assert search_phrases("|---|:--|")[1] == []


def test_stream_emits_stages_then_result_and_records_metrics(settings):
    client, _store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        base = f"/api/v1/corpora/{created['corpus_id']}/questions"
        body = client.post(f"{base}/stream", json={"question": "hi"}).text
        events = [block.split("\n") for block in body.strip().split("\n\n")]
        assert [event[0] for event in events] == ["event: stage", "event: result"]
        assert json.loads(events[1][1].removeprefix("data: "))["final_answer"] == 42
        failed = client.post(f"{base}/stream", json={"question": "boom"}).text
        assert "event: error" in failed and "provider_error" in failed
        summary = client.get("/api/v1/metrics").json()
        assert summary["total"] == 1
        assert summary["by_status"] == {"answered": 1}
        assert "retrieve" in summary["stage_ms"]
        assert client.post("/api/v1/corpora/0123456789abcdef/questions/stream", json={"question": "hi"}).status_code == 404


def test_page_endpoint(settings):
    client, _store = make_client(settings)
    with client:
        created = client.post("/api/v1/corpora", files={"files": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")}).json()
        wait_for_job(client, created["job_id"])
        url = f"/api/v1/corpora/{created['corpus_id']}/documents/nope/pages/1"
        assert client.get(url).status_code == 404
