"""Tests for the serving scaffold.

Offline only: the keyword backend and a fake extractor stand in for the
model, so these tests need no GPU, no vLLM, and no network.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from serve import (  # noqa: E402
    KeywordExtractor,
    VllmExtractor,
    create_app,
    parse_model_output,
)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(KeywordExtractor()))


def test_health_reports_ok_and_backend(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "backend": "keyword",
        "model_loaded": False,
    }


def test_extract_returns_skills_and_backend(client):
    response = client.post(
        "/extract",
        json={
            "text": "We need Python, Docker, and machine learning experience.",
            "title": "ML Engineer",
            "company": "Acme Corp",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["backend"] == "keyword"
    assert body["skills"] == ["Python", "Docker", "machine learning"]


def test_extract_accepts_text_without_title_or_company(client):
    response = client.post("/extract", json={"text": "Strong SQL required."})
    assert response.status_code == 200
    assert response.json()["skills"] == ["SQL"]


def test_extract_returns_empty_list_when_nothing_matches(client):
    response = client.post(
        "/extract", json={"text": "A posting with no listed technologies."}
    )
    assert response.status_code == 200
    assert response.json()["skills"] == []


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_extract_rejects_empty_text(client, text):
    response = client.post("/extract", json={"text": text})
    assert response.status_code == 422


def test_extract_rejects_missing_text(client):
    response = client.post("/extract", json={"title": "ML Engineer"})
    assert response.status_code == 422


def test_parse_model_output_reads_dash_lines():
    output = "- Python\n- PostgreSQL\n\nsome stray text\n- Docker\n"
    assert parse_model_output(output) == ["Python", "PostgreSQL", "Docker"]


def test_parse_model_output_empty_for_no_dash_lines():
    assert parse_model_output("") == []
    assert parse_model_output("no skills here") == []


def test_vllm_extractor_does_not_load_until_first_extract(monkeypatch):
    extractor = VllmExtractor(adapter_path="outputs/lora-adapter")
    assert extractor.loaded is False

    # Simulate vLLM not being installed: the first extract must fail with
    # a clear error, and the app must turn it into a 503, not a crash.
    monkeypatch.setitem(sys.modules, "vllm", None)
    vllm_client = TestClient(create_app(extractor), raise_server_exceptions=False)

    health = vllm_client.get("/health")
    assert health.status_code == 200
    assert health.json()["backend"] == "vllm"
    assert health.json()["model_loaded"] is False

    response = vllm_client.post("/extract", json={"text": "Python role."})
    assert response.status_code == 503
    assert "vLLM is not installed" in response.json()["detail"]
