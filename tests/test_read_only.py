from dataclasses import replace

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_read_only_demo_refuses_uploads_and_deletes(settings):
    with TestClient(create_app(replace(settings, read_only=True))) as client:
        assert client.get("/api/v1/corpora").json()["read_only"] is True
        upload = client.post("/api/v1/corpora", files={"files": ("a.csv", b"Item,2023\n", "text/csv")})
        assert upload.status_code == 403
        assert client.delete("/api/v1/corpora/0123456789abcdef").status_code == 403
