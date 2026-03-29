"""Unit tests for the Ingestion API.

All Kafka I/O is mocked — no real broker required.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from services.ingestion.main import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_accepts_text_file() -> None:
    # TODO(#10): Mock Kafka producer, assert 202 + job_id returned
    pass
