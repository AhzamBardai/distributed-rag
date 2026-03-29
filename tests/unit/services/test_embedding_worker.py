"""Unit tests for the Embedding Worker.

The worker's testable pure functions are tested here in isolation.
The main consume loop (run_worker) requires real Kafka/Qdrant and is
covered by integration tests only.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import fakeredis
import numpy as np
import pytest

from services.embedding.worker import (
    _ensure_collection,
    _process_message,
    _upsert_batch,
)


def _make_event_message(job_id: str = "test-job-001", text: str = "hello world foo bar") -> MagicMock:
    """Build a mock Kafka Message containing a DocumentIngestedEvent JSON payload."""
    payload = {
        "schema_version": "1.0",
        "job_id": job_id,
        "source_filename": "test.txt",
        "content_type": "text/plain",
        "raw_text": text,
        "ingested_at": datetime.now(UTC).isoformat(),
    }
    msg = MagicMock()
    msg.value.return_value = json.dumps(payload).encode()
    return msg


def _make_sparse_emb(n_terms: int = 3) -> MagicMock:
    """Build a realistic sparse embedding mock with numpy arrays."""
    emb = MagicMock()
    emb.indices = np.arange(n_terms, dtype=np.int32)
    emb.values = np.ones(n_terms, dtype=np.float32) * 0.5
    return emb


@pytest.fixture
def mock_qdrant() -> MagicMock:
    """Qdrant client stub with empty collections list."""
    m = MagicMock()
    m.get_collections.return_value = MagicMock(collections=[])
    return m


@pytest.fixture
def mock_dense_model() -> MagicMock:
    """SentenceTransformer stub returning a zero 384-dim vector."""
    m = MagicMock()
    m.encode.return_value = np.zeros((1, 384), dtype=np.float32)
    return m


@pytest.fixture
def mock_sparse_model() -> MagicMock:
    """FastEmbed BM25 stub returning a sparse embedding per call."""
    m = MagicMock()
    m.embed.side_effect = lambda chunks: iter([_make_sparse_emb() for _ in chunks])
    return m


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


# ── _ensure_collection ────────────────────────────────────────────────────────

class TestEnsureCollection:
    def test_creates_collection_when_absent(self, mock_qdrant: MagicMock) -> None:
        """Must call create_collection when the target collection doesn't exist."""
        _ensure_collection(mock_qdrant)
        mock_qdrant.create_collection.assert_called_once()
        call_kwargs = mock_qdrant.create_collection.call_args.kwargs
        assert "dense" in call_kwargs["vectors_config"]
        assert "sparse" in call_kwargs["sparse_vectors_config"]

    def test_skips_creation_when_collection_exists(self, mock_qdrant: MagicMock) -> None:
        """Must NOT call create_collection when collection already exists."""
        existing_col = MagicMock()
        existing_col.name = "documents"
        mock_qdrant.get_collections.return_value = MagicMock(collections=[existing_col])
        _ensure_collection(mock_qdrant)
        mock_qdrant.create_collection.assert_not_called()


# ── _upsert_batch ─────────────────────────────────────────────────────────────

class TestUpsertBatch:
    def test_calls_qdrant_upsert(self, mock_qdrant: MagicMock) -> None:
        """Must delegate to client.upsert with the collection name."""
        from qdrant_client.models import PointStruct, SparseVector
        points = [
            PointStruct(
                id="test-chunk-id",
                vector={
                    "dense": [0.0] * 384,
                    "sparse": SparseVector(indices=[1, 2], values=[0.5, 0.3]),
                },
                payload={"doc_id": "doc-1", "text": "hello"},
            )
        ]
        _upsert_batch(mock_qdrant, points)
        mock_qdrant.upsert.assert_called_once()

    def test_reraises_on_failure(self, mock_qdrant: MagicMock) -> None:
        """Persistent Qdrant failure must propagate after retries are exhausted."""
        mock_qdrant.upsert.side_effect = Exception("connection error")
        # Patch retry settings to fail immediately without waiting
        with patch("services.embedding.worker.settings") as mock_settings:
            mock_settings.max_retries = 1
            mock_settings.retry_base_delay_seconds = 0.0
            mock_settings.qdrant_collection = "documents"
            with pytest.raises(Exception, match="connection error"):
                _upsert_batch(mock_qdrant, [])


# ── _process_message ──────────────────────────────────────────────────────────

class TestProcessMessage:
    def test_upserts_chunks_to_qdrant(
        self,
        mock_qdrant: MagicMock,
        mock_dense_model: MagicMock,
        mock_sparse_model: MagicMock,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """Must upsert at least one point per chunk to Qdrant."""
        text = " ".join(f"word{i}" for i in range(20))
        msg = _make_event_message(text=text)
        _process_message(msg, mock_dense_model, mock_sparse_model, mock_qdrant, fake_redis)
        mock_qdrant.upsert.assert_called()

    def test_updates_redis_status_to_embedded(
        self,
        mock_qdrant: MagicMock,
        mock_dense_model: MagicMock,
        mock_sparse_model: MagicMock,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """After successful upsert, Redis status must be updated to 'embedded'."""
        job_id = "job-status-test"
        msg = _make_event_message(job_id=job_id, text=" ".join(f"w{i}" for i in range(20)))
        _process_message(msg, mock_dense_model, mock_sparse_model, mock_qdrant, fake_redis)
        assert fake_redis.get(f"doc:{job_id}:status") == "embedded"

    def test_skips_empty_text(
        self,
        mock_qdrant: MagicMock,
        mock_dense_model: MagicMock,
        mock_sparse_model: MagicMock,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """Empty raw_text must produce no chunks and skip Qdrant upsert."""
        msg = _make_event_message(text="")
        _process_message(msg, mock_dense_model, mock_sparse_model, mock_qdrant, fake_redis)
        mock_qdrant.upsert.assert_not_called()

    def test_chunk_ids_are_deterministic(
        self,
        mock_qdrant: MagicMock,
        mock_dense_model: MagicMock,
        mock_sparse_model: MagicMock,
        fake_redis: fakeredis.FakeRedis,
    ) -> None:
        """Same (job_id, chunk_index) must produce the same chunk_id on re-ingestion."""
        text = " ".join(f"word{i}" for i in range(20))
        msg = _make_event_message(job_id="idempotent-job", text=text)

        captured_ids: list[list[str]] = []

        def capture_upsert(**kwargs: object) -> None:  # type: ignore[misc]
            points = kwargs.get("points", [])
            captured_ids.append([str(p.id) for p in points])  # type: ignore[union-attr]

        mock_qdrant.upsert.side_effect = capture_upsert

        _process_message(msg, mock_dense_model, mock_sparse_model, mock_qdrant, fake_redis)
        mock_qdrant.upsert.side_effect = capture_upsert
        msg2 = _make_event_message(job_id="idempotent-job", text=text)
        _process_message(msg2, mock_dense_model, mock_sparse_model, mock_qdrant, fake_redis)

        assert captured_ids[0] == captured_ids[1], "Chunk IDs must be deterministic"
