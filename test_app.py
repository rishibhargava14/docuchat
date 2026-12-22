import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app

PASSAGES = [{"page": 2, "text": "Refunds take 14 days."}]


def fake_post(status, body, seen):
    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    return post


def test_generate_asks_gemini_and_returns_answer(monkeypatch):
    seen = {}
    body = {"candidates": [{"content": {"parts": [{"text": "14 days [1]."}]}}]}
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(app.httpx, "post", fake_post(200, body, seen))
    assert app.generate("How long?", PASSAGES) == "14 days [1]."
    assert "gemini" in seen["url"] and seen["headers"]["x-goog-api-key"] == "k"
    assert "Refunds take 14 days." in str(seen["json"])


def test_generate_reports_free_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(app.httpx, "post", fake_post(429, {}, {}))
    with pytest.raises(HTTPException) as error:
        app.generate("How long?", PASSAGES)
    assert error.value.status_code == 429


def test_generate_reports_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(HTTPException) as error:
        app.generate("How long?", PASSAGES)
    assert "GEMINI_API_KEY" in error.value.detail


def test_bad_pdf_is_rejected():
    response = TestClient(app.app).post("/upload", files={"file": ("x.pdf", b"nope")})
    assert response.status_code == 400


def test_unknown_document_is_rejected():
    response = TestClient(app.app).post("/ask", json={"doc_id": "gone", "question": "hello"})
    assert response.status_code == 404
