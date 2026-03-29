"""Unit tests for the Query Service.

All Qdrant and model calls are mocked — no vector DB or GPU required.
Tests verify each retrieval mode, error handling, input validation.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _make_mock_point(
    chunk_id: str = "chunk-001",
    doc_id: str = "doc-abc",
    text: str = "A message broker decouples producers.",
    score: float = 0.9,
) -> MagicMock:
    """Build a realistic Qdrant ScoredPoint mock."""
    pt = MagicMock()
    pt.id = chunk_id
    pt.score = score
    pt.payload = {"doc_id": doc_id, "text": text, "source": "test.txt"}
    return pt


@pytest.fixture
def mock_qdrant() -> MagicMock:
    mock = MagicMock()
    mock.query_points.return_value = MagicMock(points=[_make_mock_point()])
    mock.get_collections.return_value = MagicMock(collections=[])
    return mock


@pytest.fixture
def mock_dense_model() -> MagicMock:
    m = MagicMock()
    m.encode.return_value = np.zeros(384, dtype="float32")
    return m


@pytest.fixture
def mock_sparse_model() -> MagicMock:
    sparse_emb = MagicMock()
    sparse_emb.indices = np.array([1, 5, 10], dtype=np.int32)
    sparse_emb.values = np.array([0.5, 0.3, 0.2], dtype=np.float32)
    m = MagicMock()
    # side_effect creates a fresh iterator per call, preventing exhaustion
    # when _sparse_retrieve is invoked multiple times (e.g. in hybrid path)
    m.embed.side_effect = lambda x: iter([sparse_emb])
    return m


@pytest.fixture
def mock_reranker() -> MagicMock:
    m = MagicMock()
    m.predict.return_value = np.array([0.9])
    return m


@pytest.fixture
def client(
    mock_qdrant: MagicMock,
    mock_dense_model: MagicMock,
    mock_sparse_model: MagicMock,
    mock_reranker: MagicMock,
) -> TestClient:
    """Patch all external models before importing the app to avoid lifespan loading."""
    with (
        patch("services.query.main._qdrant", mock_qdrant),
        patch("services.query.main._dense_model", mock_dense_model),
        patch("services.query.main._sparse_model", mock_sparse_model),
        patch("services.query.main._reranker", mock_reranker),
    ):
        from services.query.main import app
        yield TestClient(app)


def test_health(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_ready(client: TestClient) -> None:
    assert client.get("/ready").status_code == 200


def test_dense_retrieval_returns_chunks(client: TestClient) -> None:
    """Dense mode must call Qdrant with the dense vector and return doc_id."""
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "dense"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) == 1
    assert body["chunks"][0]["doc_id"] == "doc-abc"
    assert body["chunks"][0]["source"] == "dense"
    assert body["retrieval_mode"] == "dense"


def test_bm25_retrieval_returns_chunks(client: TestClient) -> None:
    """BM25 mode must call Qdrant with a sparse vector and return chunks."""
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "bm25"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) == 1
    assert body["chunks"][0]["source"] == "bm25"


def test_hybrid_retrieval_returns_reranked_chunks(client: TestClient) -> None:
    """Hybrid mode must run both retrievals and return source='reranked'."""
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "hybrid"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) >= 1
    assert body["chunks"][0]["source"] == "reranked"


def test_empty_query_rejected(client: TestClient) -> None:
    """Empty query string must fail validation (422)."""
    response = client.post(
        "/query", json={"query": "", "top_k": 5, "retrieval_mode": "dense"}
    )
    assert response.status_code == 422


def test_top_k_out_of_range(client: TestClient) -> None:
    """top_k > 20 must fail validation (422)."""
    response = client.post(
        "/query", json={"query": "test", "top_k": 99, "retrieval_mode": "dense"}
    )
    assert response.status_code == 422


def test_latency_ms_in_response(client: TestClient) -> None:
    """Response must always include latency_ms > 0."""
    response = client.post(
        "/query",
        json={"query": "test query", "top_k": 5, "retrieval_mode": "dense"},
    )
    assert response.status_code == 200
    assert response.json()["latency_ms"] > 0


def test_retrieval_error_returns_500(client: TestClient, mock_qdrant: MagicMock) -> None:
    """Qdrant failures must surface as 500, not unhandled exceptions."""
    mock_qdrant.query_points.side_effect = Exception("connection lost")
    response = client.post(
        "/query",
        json={"query": "test", "top_k": 1, "retrieval_mode": "dense"},
    )
    assert response.status_code == 500
