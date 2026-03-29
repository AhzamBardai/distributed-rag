"""Unit tests for the Ingestion API.

All external I/O (Kafka, Redis) is mocked — no real broker or cache required.
Tests verify: 202 on valid upload, 413 on oversized file, Kafka produce called,
Redis status written, /status/{id} reads Redis, 404 for unknown doc_id.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import fakeredis
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    """In-memory Redis replacement — no network required."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def mock_producer() -> MagicMock:
    """Kafka producer stub — records calls without connecting."""
    m = MagicMock()
    m.list_topics.return_value = MagicMock()
    return m


@pytest.fixture
def client(fake_redis: fakeredis.FakeRedis, mock_producer: MagicMock) -> TestClient:
    """TestClient with both Kafka producer and Redis patched to fakes."""
    with (
        patch("services.ingestion.main._redis_client", fake_redis),
        patch("services.ingestion.main._get_producer", return_value=mock_producer),
    ):
        from services.ingestion.main import app

        yield TestClient(app)


def test_health_returns_ok() -> None:
    """Liveness probe must return 200 with no external dependencies."""
    from services.ingestion.main import app

    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_accepts_text_file(
    client: TestClient, mock_producer: MagicMock
) -> None:
    """POST /ingest must return 202, a job_id, and call Kafka produce."""
    response = client.post(
        "/ingest",
        files={"file": ("test.txt", b"hello world " * 100, "text/plain")},
    )
    assert response.status_code == 202
    body = response.json()
    assert "job_id" in body
    assert body["status"] == "accepted"
    mock_producer.produce.assert_called_once()


def test_ingest_rejects_oversized_file(client: TestClient) -> None:
    """Files over 10MB must be rejected with 413."""
    oversized = b"x" * (10 * 1024 * 1024 + 1)
    response = client.post(
        "/ingest",
        files={"file": ("big.txt", oversized, "text/plain")},
    )
    assert response.status_code == 413


def test_status_returns_accepted(
    client: TestClient, fake_redis: fakeredis.FakeRedis
) -> None:
    """GET /status/{doc_id} must read status written by POST /ingest."""
    fake_redis.set("doc:abc123:status", "accepted")
    response = client.get("/status/abc123")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "accepted"
    assert body["doc_id"] == "abc123"


def test_status_returns_404_for_unknown(client: TestClient) -> None:
    """Unknown doc_id must return 404, not 500."""
    response = client.get("/status/doesnotexist")
    assert response.status_code == 404


def test_ingest_persists_status_to_redis(
    client: TestClient, fake_redis: fakeredis.FakeRedis, mock_producer: MagicMock
) -> None:
    """POST /ingest must persist 'accepted' status in Redis under doc:{id}:status."""
    response = client.post(
        "/ingest",
        files={"file": ("doc.txt", b"some content here", "text/plain")},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert fake_redis.get(f"doc:{job_id}:status") == "accepted"


def test_ready_returns_degraded_when_kafka_down(
    fake_redis: fakeredis.FakeRedis,
) -> None:
    """Readiness probe must return 503 when Kafka is unreachable."""
    broken_producer = MagicMock()
    broken_producer.list_topics.side_effect = Exception("connection refused")
    with (
        patch("services.ingestion.main._redis_client", fake_redis),
        patch("services.ingestion.main._get_producer", return_value=broken_producer),
    ):
        from services.ingestion.main import app

        response = TestClient(app).get("/ready")
    assert response.status_code == 503


def test_ready_returns_ok_when_all_healthy(
    client: TestClient, mock_producer: MagicMock
) -> None:
    """Readiness probe must return 200 when Kafka and Redis are healthy."""
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["kafka"] == "ok"
    assert body["redis"] == "ok"
