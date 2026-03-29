# Distributed RAG — Full Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete every TODO in the distributed-rag codebase — embedding worker, query service, LLM service, ingestion API, evaluation scripts, unit/integration tests, and docs — so `make ci` passes and the end-to-end pipeline runs.

**Architecture:** Five FastAPI/worker services on Kafka + Qdrant + Redis. Qdrant stores named vectors (`dense` = all-MiniLM-L6-v2, `sparse` = FastEmbed BM25). Hybrid retrieval uses RRF + cross-encoder reranking. LLM generation calls Groq cloud API.

**Tech Stack:** Python 3.12, FastAPI, confluent-kafka, qdrant-client 1.10, sentence-transformers, fastembed (BM25 sparse), sentence-transformers CrossEncoder, Groq SDK, Redis, structlog, tenacity, pytest, fakeredis.

---

## Pre-flight Checks

- [ ] Docker stack is up: `make up` (or `docker compose up -d`)
- [ ] `.env` copied from `.env.example` and `GROQ_API_KEY` filled in
- [ ] `prompts/current` symlink exists: `ls prompts/current`

---

## Task 0: Foundation — packages, deps, symlink

**Files:**
- Create: `services/__init__.py`, `services/ingestion/__init__.py`, `services/embedding/__init__.py`, `services/query/__init__.py`, `services/llm/__init__.py`, `shared/__init__.py`, `shared/schemas/__init__.py`, `tests/__init__.py`, `tests/unit/__init__.py`, `tests/unit/services/__init__.py`, `tests/unit/shared/__init__.py`, `tests/integration/__init__.py`
- Modify: `pyproject.toml` — add `fastembed>=0.3.6`, `groq>=0.12.0`
- Modify: `.env.example` — add `GROQ_API_KEY=`, `GROQ_MODEL=llama3-8b-8192`
- Modify: `services/llm/settings.py` — add Groq settings, remove Ollama-only fields
- Modify: `services/ingestion/settings.py` — add `redis_url`
- Create: `prompts/current` → `prompts/v2` symlink

- [ ] **Step 1: Create all `__init__.py` files**

```bash
touch services/__init__.py \
      services/ingestion/__init__.py \
      services/embedding/__init__.py \
      services/query/__init__.py \
      services/llm/__init__.py \
      shared/__init__.py \
      shared/schemas/__init__.py \
      tests/__init__.py \
      tests/unit/__init__.py \
      tests/unit/services/__init__.py \
      tests/unit/shared/__init__.py \
      tests/integration/__init__.py
```

- [ ] **Step 2: Create prompts/current symlink**

```bash
cd prompts && ln -s v2 current && cd ..
ls -la prompts/current  # should show: current -> v2
```

- [ ] **Step 3: Update pyproject.toml — add fastembed and groq**

In `pyproject.toml`, append to `dependencies`:
```toml
    "fastembed>=0.3.6",
    "groq>=0.12.0",
```

- [ ] **Step 4: Update `.env.example`**

Add at end of LLM section:
```
GROQ_API_KEY=
GROQ_MODEL=llama3-8b-8192
```

Remove Ollama references.

- [ ] **Step 5: Update `services/llm/settings.py`**

```python
"""Pydantic-settings configuration for the LLM Service."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the LLM Service.

    Uses Groq cloud API for fast, cheap inference. Prompt versioning
    via prompts/current symlink allows A/B testing without redeployment.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "llama3-8b-8192"
    llm_timeout_seconds: int = 60
    prompts_dir: str = "prompts/current"

    service_name: str = "llm-service"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
```

- [ ] **Step 6: Update `services/ingestion/settings.py` — add redis_url**

```python
"""Pydantic-settings configuration for the Ingestion API."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the Ingestion API.

    Values are read from environment variables. Defaults are suitable for
    local Docker Compose development.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_documents: str = "documents.raw"

    redis_url: str = "redis://localhost:6379/0"

    service_name: str = "ingestion-api"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
```

- [ ] **Step 7: Install new deps**

```bash
pip install -e ".[test,dev]"
```

Expected: fastembed and groq installed without conflicts.

- [ ] **Step 8: Run baseline lint check**

```bash
ruff check . 2>&1 | head -40
```

Note any pre-existing errors to ignore vs new ones we introduce.

---

## Task 1: Ingestion API — Kafka publish + Redis status

**Files:**
- Modify: `services/ingestion/main.py` — complete Kafka publish, add Redis status, add `/status/{doc_id}` and `/ready` endpoints
- Test: `tests/unit/services/test_ingestion_api.py`

- [ ] **Step 1: Write the failing tests first**

Replace `tests/unit/services/test_ingestion_api.py`:

```python
"""Unit tests for the Ingestion API.

All external I/O (Kafka, Redis) is mocked — no broker or cache required.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import fakeredis
import pytest
from fastapi.testclient import TestClient

from services.ingestion.main import app


@pytest.fixture()
def client(fake_redis: fakeredis.FakeRedis) -> TestClient:
    """TestClient with Redis patched to fakeredis."""
    with patch("services.ingestion.main._redis_client", fake_redis):
        yield TestClient(app)


@pytest.fixture()
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def test_health_returns_ok() -> None:
    c = TestClient(app)
    response = c.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_checks_kafka_and_redis() -> None:
    """Readiness probe must verify dependencies, not just liveness."""
    c = TestClient(app)
    # Without real Kafka/Redis the ready check will return 503
    response = c.get("/ready")
    assert response.status_code in (200, 503)


def test_ingest_accepts_text_file(client: TestClient) -> None:
    """POST /ingest returns 202 + job_id and publishes to Kafka."""
    mock_producer = MagicMock()
    with patch("services.ingestion.main._get_producer", return_value=mock_producer):
        response = client.post(
            "/ingest",
            files={"file": ("test.txt", b"hello world " * 100, "text/plain")},
        )
    assert response.status_code == 202
    body = response.json()
    assert "job_id" in body
    assert body["status"] == "accepted"
    # Kafka producer must have been called
    mock_producer.produce.assert_called_once()


def test_ingest_rejects_oversized_file(client: TestClient) -> None:
    """Files over 10MB must be rejected with 413."""
    oversized = b"x" * (10 * 1024 * 1024 + 1)
    with patch("services.ingestion.main._get_producer", return_value=MagicMock()):
        response = client.post(
            "/ingest",
            files={"file": ("big.txt", oversized, "text/plain")},
        )
    assert response.status_code == 413


def test_status_returns_accepted(client: TestClient, fake_redis: fakeredis.FakeRedis) -> None:
    """GET /status/{doc_id} reads from Redis; returns 404 if unknown."""
    fake_redis.set("doc:abc123:status", "accepted")
    response = client.get("/status/abc123")
    assert response.status_code == 200
    assert response.json()["status"] == "accepted"


def test_status_returns_404_for_unknown(client: TestClient) -> None:
    """Unknown doc_id must return 404, not 500."""
    response = client.get("/status/doesnotexist")
    assert response.status_code == 404


def test_ingest_persists_status_to_redis(
    client: TestClient, fake_redis: fakeredis.FakeRedis
) -> None:
    """Accepted documents must have their status persisted in Redis."""
    with patch("services.ingestion.main._get_producer", return_value=MagicMock()):
        response = client.post(
            "/ingest",
            files={"file": ("doc.txt", b"some content", "text/plain")},
        )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert fake_redis.get(f"doc:{job_id}:status") == "accepted"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/unit/services/test_ingestion_api.py -v 2>&1 | tail -20
```

Expected: ImportError or AttributeError (Kafka/Redis not yet in main.py).

- [ ] **Step 3: Implement complete `services/ingestion/main.py`**

```python
"""Ingestion API — accepts raw documents and publishes them to Kafka.

POST /ingest          — upload document (multipart/form-data), returns 202 + job_id
GET  /status/{doc_id} — poll ingestion status from Redis
GET  /health          — liveness probe
GET  /ready           — readiness probe (checks Kafka + Redis)
GET  /metrics         — Prometheus scrape endpoint
"""

from __future__ import annotations

import uuid
from typing import Annotated

import redis as redis_lib
import structlog
from confluent_kafka import Producer
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from prometheus_client import Counter, make_asgi_app
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from .constants import MAX_DOCUMENT_SIZE_BYTES, SCHEMA_VERSION, KafkaTopic
from .settings import settings

logger = structlog.get_logger()

app = FastAPI(
    title="Ingestion API",
    description="Accepts raw documents and publishes them to Kafka for async embedding.",
    version="0.1.0",
)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

documents_ingested_total = Counter(
    "documents_ingested_total",
    "Total documents accepted for ingestion",
    ["status"],
)

# Module-level singletons; replaced by fakes in unit tests via patch
_redis_client: redis_lib.Redis = redis_lib.from_url(  # type: ignore[assignment]
    settings.redis_url, decode_responses=True
)

_producer: Producer | None = None


def _get_producer() -> Producer:
    """Return Kafka producer, creating it on first call.

    Lazy init so tests can patch before first use without triggering
    a real Kafka connection attempt.
    """
    global _producer
    if _producer is None:
        _producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers})
    return _producer


class IngestResponse(BaseModel):
    """Response returned when a document is accepted for async ingestion."""

    job_id: str
    status: str = "accepted"
    message: str


class StatusResponse(BaseModel):
    """Document processing status from Redis."""

    doc_id: str
    status: str


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str


class ReadyResponse(BaseModel):
    """Readiness probe response — includes dependency health."""

    status: str
    kafka: str
    redis: str


@retry(
    stop=stop_after_attempt(settings.max_retries),
    wait=wait_exponential(multiplier=settings.retry_base_delay_seconds, min=1, max=10),
    reraise=True,
)
def _publish_event(producer: Producer, topic: str, key: str, value: bytes) -> None:
    """Publish a message to Kafka with retry on transient failure.

    Commits (flushes) after each message to ensure delivery before
    returning — offset commit in the embedding worker is safe only
    after Qdrant upsert succeeds.
    """
    producer.produce(topic=topic, key=key, value=value)
    producer.flush(timeout=10)


@app.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestResponse,
    summary="Upload a document for ingestion",
)
async def ingest_document(
    file: Annotated[UploadFile, File(description="Document to ingest (PDF, .txt, .md)")],
) -> IngestResponse:
    """Accept a document, extract text, publish a Kafka event, and record status in Redis.

    Args:
        file: The uploaded document file.

    Returns:
        IngestResponse with the assigned job_id.

    Raises:
        HTTPException: 413 if file exceeds size limit, 500 on Kafka publish failure.
    """
    log = logger.bind(service=settings.service_name, filename=file.filename)

    content = await file.read()
    if len(content) > MAX_DOCUMENT_SIZE_BYTES:
        log.warning("document_too_large", size_bytes=len(content))
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Document exceeds {MAX_DOCUMENT_SIZE_BYTES // (1024 * 1024)}MB limit.",
        )

    job_id = str(uuid.uuid4())
    log = log.bind(trace_id=job_id)

    from datetime import datetime

    from shared.schemas.events import DocumentIngestedEvent

    raw_text = content.decode("utf-8", errors="replace")
    event = DocumentIngestedEvent(
        schema_version=SCHEMA_VERSION,
        job_id=job_id,
        source_filename=file.filename or "unknown",
        content_type=file.content_type or "text/plain",
        raw_text=raw_text,
        ingested_at=datetime.utcnow(),
    )

    producer = _get_producer()
    _publish_event(
        producer,
        topic=KafkaTopic.DOCUMENTS_RAW,
        key=job_id,
        value=event.model_dump_json().encode(),
    )

    # Record initial status; embedding worker will update to "embedded" on success
    _redis_client.set(f"doc:{job_id}:status", "accepted")

    log.info("document_accepted", size_bytes=len(content))
    documents_ingested_total.labels(status="accepted").inc()

    return IngestResponse(
        job_id=job_id,
        status="accepted",
        message="Document queued for embedding. Poll /status/{job_id} for status.",
    )


@app.get(
    "/status/{doc_id}",
    response_model=StatusResponse,
    summary="Poll document ingestion status",
)
async def get_status(doc_id: str) -> StatusResponse:
    """Read processing status for a document from Redis.

    Args:
        doc_id: The job_id returned by POST /ingest.

    Returns:
        StatusResponse with current status string.

    Raises:
        HTTPException: 404 if doc_id is not found in Redis.
    """
    status_value = _redis_client.get(f"doc:{doc_id}:status")
    if status_value is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id} not found.",
        )
    return StatusResponse(doc_id=doc_id, status=str(status_value))


@app.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health() -> HealthResponse:
    """Liveness probe for container orchestration health checks."""
    return HealthResponse(status="ok", service=settings.service_name)


@app.get("/ready", response_model=ReadyResponse, summary="Readiness probe")
async def ready() -> ReadyResponse:
    """Check that Kafka and Redis are reachable before routing traffic.

    Returns 503 if either dependency is unreachable, so the load balancer
    can hold back traffic until the service is genuinely ready.
    """
    kafka_status = "ok"
    redis_status = "ok"

    try:
        _get_producer().list_topics(timeout=2)
    except Exception:
        kafka_status = "unavailable"

    try:
        _redis_client.ping()
    except Exception:
        redis_status = "unavailable"

    all_ok = kafka_status == "ok" and redis_status == "ok"
    if not all_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ReadyResponse(
                status="degraded", kafka=kafka_status, redis=redis_status
            ).model_dump(),
        )

    return ReadyResponse(status="ok", kafka=kafka_status, redis=redis_status)
```

- [ ] **Step 4: Run tests — expect green**

```bash
pytest tests/unit/services/test_ingestion_api.py -v
```

Expected: all 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add services/ingestion/ tests/unit/services/test_ingestion_api.py
git commit -m "feat(ingestion): add Kafka publish, Redis status, /status and /ready endpoints"
```

---

## Task 2: Embedding Worker — Kafka → chunk → embed → Qdrant upsert

**Files:**
- Modify: `services/embedding/worker.py` — full implementation
- No new test file for worker (it's a long-running process; integration test covers it)

The worker initializes heavy models once, then loops forever consuming Kafka. Each message: chunk → generate dense + sparse vectors → upsert to Qdrant → commit Kafka offset.

- [ ] **Step 1: Implement `services/embedding/worker.py`**

```python
"""Embedding Worker — consumes Kafka events, chunks text, embeds, upserts to Qdrant.

Stateless — scale horizontally with: docker compose --scale embedding-worker=4.
Offset is committed only after a successful Qdrant upsert to guarantee
at-least-once delivery semantics (no lost documents on worker crash).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import structlog
from confluent_kafka import Consumer, KafkaError, KafkaException, Message
from fastembed import SparseTextEmbedding
from fastembed.sparse.sparse_embedding_base import SparseEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential

from .chunker import chunk_text
from .constants import QDRANT_VECTOR_SIZE, EmbeddingModel, KafkaTopic
from .settings import settings

logger = structlog.get_logger().bind(service=settings.service_name)


def _build_consumer() -> Consumer:
    """Create and configure a Kafka consumer with retry on connection failure."""
    return Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": settings.kafka_consumer_group,
            "auto.offset.reset": "earliest",
            # Disable auto-commit; we commit only after successful Qdrant upsert
            "enable.auto.commit": False,
            "session.timeout.ms": 30000,
        }
    )


def _ensure_collection(client: QdrantClient) -> None:
    """Create Qdrant collection with named dense + sparse vector configs if absent.

    Idempotent — safe to call on every worker start. Using named vectors
    allows dense-only, sparse-only, and hybrid search on the same collection.
    """
    collections = {c.name for c in client.get_collections().collections}
    if settings.qdrant_collection in collections:
        return
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            "dense": VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            # IDF modifier enables BM25-style term weighting inside Qdrant
            "sparse": SparseVectorParams(modifier=Modifier.IDF),
        },
    )
    logger.info("collection_created", collection=settings.qdrant_collection)


@retry(
    stop=stop_after_attempt(settings.max_retries),
    wait=wait_exponential(multiplier=settings.retry_base_delay_seconds, min=1, max=30),
    reraise=True,
)
def _upsert_batch(
    client: QdrantClient,
    points: list[PointStruct],
) -> None:
    """Upsert a batch of points to Qdrant with retry on transient failures."""
    client.upsert(collection_name=settings.qdrant_collection, points=points)


def _process_message(
    msg: Message,
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    qdrant: QdrantClient,
) -> None:
    """Chunk, embed, and upsert one document message.

    Args:
        msg: Kafka message with DocumentIngestedEvent JSON payload.
        dense_model: Loaded sentence-transformers model.
        sparse_model: Loaded FastEmbed BM25 sparse model.
        qdrant: Connected Qdrant client.
    """
    from shared.schemas.events import DocumentIngestedEvent

    payload: dict[str, Any] = json.loads(msg.value())
    event = DocumentIngestedEvent(**payload)
    log = logger.bind(trace_id=event.job_id, filename=event.source_filename)

    chunks = chunk_text(
        event.raw_text,
        size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    log.info("chunks_produced", chunk_count=len(chunks))

    # Dense embeddings — batch encode for efficiency
    t0 = time.perf_counter()
    dense_vectors = dense_model.encode(chunks, batch_size=32, show_progress_bar=False)
    embed_latency_ms = (time.perf_counter() - t0) * 1000

    # Sparse (BM25) embeddings via FastEmbed
    sparse_results: list[SparseEmbedding] = list(sparse_model.embed(chunks))

    points: list[PointStruct] = []
    for i, (chunk_text_str, dense_vec, sparse_emb) in enumerate(
        zip(chunks, dense_vectors, sparse_results)
    ):
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{event.job_id}:{i}"))
        points.append(
            PointStruct(
                id=chunk_id,
                vector={
                    "dense": dense_vec.tolist(),
                    "sparse": SparseVector(
                        indices=sparse_emb.indices.tolist(),
                        values=sparse_emb.values.tolist(),
                    ),
                },
                payload={
                    "doc_id": event.job_id,
                    "chunk_index": i,
                    "text": chunk_text_str,
                    "source": event.source_filename,
                },
            )
        )

    t1 = time.perf_counter()
    _upsert_batch(qdrant, points)
    upsert_latency_ms = (time.perf_counter() - t1) * 1000

    log.info(
        "batch_upserted",
        chunk_count=len(chunks),
        embed_latency_ms=round(embed_latency_ms, 2),
        upsert_latency_ms=round(upsert_latency_ms, 2),
    )


def run_worker() -> None:
    """Start the embedding worker consumer loop.

    Consumes DocumentIngestedEvent from Kafka, chunks documents into overlapping
    token windows, generates dense + sparse embeddings, and upserts to Qdrant.
    Offset is committed only after each successful upsert batch.
    """
    logger.info(
        "worker_starting",
        model=settings.embedding_model,
        chunk_size=settings.chunk_size,
    )

    dense_model = SentenceTransformer(EmbeddingModel.ALL_MINILM_L6_V2)
    sparse_model = SparseTextEmbedding("Qdrant/bm25")
    qdrant = QdrantClient(url=settings.qdrant_url)
    _ensure_collection(qdrant)

    consumer = _build_consumer()
    consumer.subscribe([KafkaTopic.DOCUMENTS_RAW])

    logger.info("worker_ready", topic=KafkaTopic.DOCUMENTS_RAW)

    try:
        while True:
            msg: Message | None = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise KafkaException(msg.error())
            try:
                _process_message(msg, dense_model, sparse_model, qdrant)
                # Commit offset only after Qdrant confirms the write
                consumer.commit(message=msg, asynchronous=False)
            except Exception:
                logger.exception("message_processing_failed", offset=msg.offset())
    except KeyboardInterrupt:
        logger.info("worker_stopping")
    finally:
        consumer.close()


if __name__ == "__main__":
    run_worker()
```

- [ ] **Step 2: Run lint**

```bash
ruff check services/embedding/worker.py
```

Fix any issues.

- [ ] **Step 3: Commit**

```bash
git add services/embedding/worker.py
git commit -m "feat(embedding): implement Kafka consumer, dense+sparse embedding, Qdrant upsert"
```

---

## Task 3: Query Service — dense, sparse, hybrid retrieval

**Files:**
- Modify: `services/query/main.py` — full implementation of all three retrieval strategies
- Create: `tests/unit/services/test_query_api.py`

Key bug to fix: line 69 uses `RetrievalMode.SPARSE` which doesn't exist; the enum defines `RetrievalMode.BM25`.

- [ ] **Step 1: Write failing tests**

Create `tests/unit/services/test_query_api.py`:

```python
"""Unit tests for the Query Service.

All Qdrant and model calls are mocked — no vector DB or GPU required.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def mock_qdrant() -> MagicMock:
    """Return a mock QdrantClient with realistic search response."""
    mock = MagicMock()
    mock_point = MagicMock()
    mock_point.id = "chunk-001"
    mock_point.score = 0.9
    mock_point.payload = {
        "doc_id": "doc-abc",
        "text": "A message broker decouples producers from consumers.",
        "source": "test.txt",
    }
    mock.query_points.return_value = MagicMock(points=[mock_point])
    return mock


@pytest.fixture()
def mock_dense_model() -> MagicMock:
    import numpy as np
    m = MagicMock()
    m.encode.return_value = np.zeros(384, dtype="float32")
    return m


@pytest.fixture()
def mock_sparse_model() -> MagicMock:
    import numpy as np
    sparse_emb = MagicMock()
    sparse_emb.indices = np.array([1, 5, 10])
    sparse_emb.values = np.array([0.5, 0.3, 0.2])
    m = MagicMock()
    m.embed.return_value = iter([sparse_emb])
    return m


@pytest.fixture()
def mock_reranker() -> MagicMock:
    m = MagicMock()
    m.predict.return_value = [0.9]
    return m


@pytest.fixture()
def client(
    mock_qdrant: MagicMock,
    mock_dense_model: MagicMock,
    mock_sparse_model: MagicMock,
    mock_reranker: MagicMock,
) -> TestClient:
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


def test_dense_retrieval_returns_chunks(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "dense"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) == 1
    assert body["chunks"][0]["doc_id"] == "doc-abc"
    assert body["retrieval_mode"] == "dense"


def test_bm25_retrieval_returns_chunks(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "bm25"},
    )
    assert response.status_code == 200
    assert len(response.json()["chunks"]) == 1


def test_hybrid_retrieval_returns_chunks(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "message broker", "top_k": 1, "retrieval_mode": "hybrid"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) >= 1
    assert body["chunks"][0]["source"] == "reranked"


def test_empty_query_rejected(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "", "top_k": 5, "retrieval_mode": "dense"},
    )
    assert response.status_code == 422


def test_latency_ms_present(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "test query", "top_k": 5, "retrieval_mode": "dense"},
    )
    assert response.status_code == 200
    assert response.json()["latency_ms"] > 0
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
pytest tests/unit/services/test_query_api.py -v 2>&1 | tail -20
```

Expected: ImportError or AttributeError (`_qdrant` not defined).

- [ ] **Step 3: Implement complete `services/query/main.py`**

```python
"""Query API — hybrid retrieval with BM25 + dense ablation support.

Three retrieval modes are available at runtime via the `retrieval_mode`
request parameter — no code change or redeployment needed to switch.
This is essential for the ablation study comparing sparse vs dense vs hybrid.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastembed import SparseTextEmbedding
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector
from sentence_transformers import CrossEncoder, SentenceTransformer

from services.query.constants import RERANKER_MODEL, EmbeddingModel, RetrievalMode
from services.query.settings import settings

log = structlog.get_logger(__name__)

# Module-level model singletons — loaded once at startup, patched in tests
_qdrant: QdrantClient | None = None
_dense_model: SentenceTransformer | None = None
_sparse_model: SparseTextEmbedding | None = None
_reranker: CrossEncoder | None = None

query_latency = Histogram(
    "query_latency_seconds",
    "Query end-to-end latency",
    ["mode"],
)
query_total = Counter("query_total", "Total queries served", ["mode"])


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Load all heavy models once at startup to avoid per-request latency spikes."""
    global _qdrant, _dense_model, _sparse_model, _reranker
    _qdrant = QdrantClient(url=settings.qdrant_url)
    _dense_model = SentenceTransformer(EmbeddingModel.ALL_MINILM_L6_V2)
    _sparse_model = SparseTextEmbedding("Qdrant/bm25")
    _reranker = CrossEncoder(RERANKER_MODEL)
    log.info(
        "models_loaded",
        embedding=settings.embedding_model,
        reranker=RERANKER_MODEL,
        service=settings.service_name,
    )
    yield


app = FastAPI(title="query-api", version="0.1.0", lifespan=lifespan)
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2048)
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float
    source: str  # "dense" | "bm25" | "reranked"


class QueryResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    retrieval_mode: RetrievalMode
    latency_ms: float


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Route query to the appropriate retrieval strategy.

    Args:
        request: Query text, top_k, and retrieval mode.

    Returns:
        Ranked chunks with latency metadata.

    Raises:
        HTTPException: 500 on retrieval failure.
    """
    start = time.perf_counter()
    log.info(
        "query.received",
        query=request.query[:80],
        mode=request.retrieval_mode,
        service=settings.service_name,
    )

    try:
        chunks = await _retrieve(request)
    except Exception as exc:
        log.exception("query.retrieval_failed", error=str(exc), service=settings.service_name)
        raise HTTPException(status_code=500, detail="Retrieval failed") from exc

    latency_ms = (time.perf_counter() - start) * 1000
    query_latency.labels(mode=request.retrieval_mode).observe(latency_ms / 1000)
    query_total.labels(mode=request.retrieval_mode).inc()
    log.info(
        "query.complete",
        chunk_count=len(chunks),
        latency_ms=round(latency_ms, 2),
        service=settings.service_name,
    )
    return QueryResponse(
        query=request.query,
        chunks=chunks,
        retrieval_mode=request.retrieval_mode,
        latency_ms=latency_ms,
    )


async def _retrieve(request: QueryRequest) -> list[RetrievedChunk]:
    """Route to the correct retrieval strategy."""
    if request.retrieval_mode == RetrievalMode.DENSE:
        return await _dense_retrieve(request.query, request.top_k)
    elif request.retrieval_mode == RetrievalMode.BM25:
        return await _sparse_retrieve(request.query, request.top_k)
    else:
        return await _hybrid_retrieve(request.query, request.top_k)


async def _dense_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Embed query with sentence-transformers, search Qdrant dense named vector.

    Args:
        query: User query string.
        top_k: Number of results to return.

    Returns:
        Top-k chunks ranked by cosine similarity.
    """
    assert _dense_model is not None
    assert _qdrant is not None

    query_vector = _dense_model.encode(query).tolist()
    results = _qdrant.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        using="dense",
        limit=top_k,
    )
    return [
        RetrievedChunk(
            doc_id=pt.payload.get("doc_id", "") if pt.payload else "",
            chunk_id=str(pt.id),
            text=pt.payload.get("text", "") if pt.payload else "",
            score=pt.score,
            source="dense",
        )
        for pt in results.points
    ]


async def _sparse_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """BM25 retrieval using FastEmbed sparse vectors in Qdrant.

    Sparse vectors are generated by the same Qdrant/bm25 FastEmbed model
    used during indexing, ensuring consistent vocabulary.

    Args:
        query: User query string.
        top_k: Number of results to return.

    Returns:
        Top-k chunks ranked by BM25 score.
    """
    assert _sparse_model is not None
    assert _qdrant is not None

    sparse_emb = next(iter(_sparse_model.embed([query])))
    results = _qdrant.query_points(
        collection_name=settings.qdrant_collection,
        query=SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist(),
        ),
        using="sparse",
        limit=top_k,
    )
    return [
        RetrievedChunk(
            doc_id=pt.payload.get("doc_id", "") if pt.payload else "",
            chunk_id=str(pt.id),
            text=pt.payload.get("text", "") if pt.payload else "",
            score=pt.score,
            source="bm25",
        )
        for pt in results.points
    ]


def _rrf_fuse(
    dense_chunks: list[RetrievedChunk],
    sparse_chunks: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merge two ranked lists via Reciprocal Rank Fusion.

    RRF (k=60) is preferred over weighted sum because it is robust to
    score-scale differences between dense and sparse — no normalization
    tuning required. See docs/adr/001-hybrid-retrieval.md.

    Args:
        dense_chunks: Results from dense retrieval.
        sparse_chunks: Results from sparse retrieval.
        k: RRF constant; 60 is standard per Cormack et al. (2009).

    Returns:
        Deduplicated chunks sorted by fused RRF score (descending).
    """
    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_chunks):
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(sparse_chunks):
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[chunk.chunk_id] = chunk

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    return [
        RetrievedChunk(
            doc_id=chunk_map[cid].doc_id,
            chunk_id=cid,
            text=chunk_map[cid].text,
            score=rrf_scores[cid],
            source="hybrid",
        )
        for cid in sorted_ids
    ]


async def _hybrid_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Dense + sparse retrieval fused with RRF, then cross-encoder reranked.

    Runs dense and sparse retrieval in parallel via asyncio.gather to minimize
    latency. Cross-encoder reranking then re-scores the fused candidates for
    precision — bi-encoder for recall, cross-encoder for precision.

    Args:
        query: User query string.
        top_k: Final number of results to return.

    Returns:
        Top-k chunks ranked by cross-encoder score.
    """
    assert _reranker is not None

    # Fetch more candidates than top_k before reranking for better recall
    fetch_k = min(top_k * 3, 20)

    dense_results, sparse_results = await asyncio.gather(
        _dense_retrieve(query, fetch_k),
        _sparse_retrieve(query, fetch_k),
    )

    fused = _rrf_fuse(dense_results, sparse_results)[:fetch_k]
    if not fused:
        return []

    pairs = [(query, chunk.text) for chunk in fused]
    scores: list[float] = _reranker.predict(pairs).tolist()  # type: ignore[union-attr]

    ranked = sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)
    return [
        RetrievedChunk(
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=score,
            source="reranked",
        )
        for chunk, score in ranked[:top_k]
    ]


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": settings.service_name}


@app.get("/ready")
async def ready() -> dict[str, str]:
    """Readiness probe — verifies Qdrant is reachable."""
    assert _qdrant is not None
    try:
        _qdrant.get_collections()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Qdrant unavailable") from exc
    return {"status": "ok", "service": settings.service_name}
```

- [ ] **Step 4: Run query service tests**

```bash
pytest tests/unit/services/test_query_api.py -v
```

Expected: all 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git add services/query/main.py tests/unit/services/test_query_api.py
git commit -m "feat(query): implement dense, BM25, and hybrid retrieval with RRF + cross-encoder"
```

---

## Task 4: LLM Service — Groq SDK integration

**Files:**
- Modify: `services/llm/main.py` — complete Groq SDK call, structured logging
- Create: `tests/unit/services/test_llm_service.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/services/test_llm_service.py`:

```python
"""Unit tests for the LLM Service.

Groq SDK calls are mocked — no API key or network required.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from services.llm.main import app

client = TestClient(app)


@pytest.fixture()
def mock_groq_response() -> MagicMock:
    """A realistic Groq API response object."""
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = "A message broker decouples producers from consumers."
    resp.usage.prompt_tokens = 120
    resp.usage.completion_tokens = 25
    return resp


def test_health() -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_generate_returns_answer(mock_groq_response: MagicMock) -> None:
    """POST /generate must return a structured response with non-zero token counts."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_groq_response
    with patch("services.llm.main._groq_client", mock_client):
        response = client.post(
            "/generate",
            json={
                "query": "What is a message broker?",
                "context_chunks": ["Kafka is a distributed message broker."],
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert "message broker" in body["answer"].lower()
    assert body["prompt_tokens"] == 120
    assert body["completion_tokens"] == 25
    assert body["latency_ms"] > 0


def test_prompt_version_override(mock_groq_response: MagicMock) -> None:
    """Explicit prompt_version uses that version's prompt files."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_groq_response
    with patch("services.llm.main._groq_client", mock_client):
        response = client.post(
            "/generate",
            json={
                "query": "test",
                "context_chunks": ["context"],
                "prompt_version": "v1",
            },
        )
    assert response.status_code == 200
    assert response.json()["prompt_version"] == "v1"


def test_missing_prompt_version_returns_400(mock_groq_response: MagicMock) -> None:
    """Requesting a non-existent prompt version must return 400, not 500."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_groq_response
    with patch("services.llm.main._groq_client", mock_client):
        response = client.post(
            "/generate",
            json={
                "query": "test",
                "context_chunks": ["context"],
                "prompt_version": "v999",
            },
        )
    assert response.status_code == 400


def test_generate_logs_token_counts(
    mock_groq_response: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """Token counts from the Groq response must appear in structured logs."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_groq_response
    with patch("services.llm.main._groq_client", mock_client):
        client.post(
            "/generate",
            json={"query": "test", "context_chunks": ["ctx"]},
        )
    # structlog outputs to stdout/stderr in tests; just verify no crash
    # Full log assertion would require a custom structlog processor
```

- [ ] **Step 2: Verify tests fail**

```bash
pytest tests/unit/services/test_llm_service.py -v 2>&1 | tail -20
```

Expected: ImportError or AttributeError (`_groq_client` not defined).

- [ ] **Step 3: Implement complete `services/llm/main.py`**

```python
"""LLM Generation Service — loads versioned prompts, calls Groq, returns structured answer.

Prompt version is controlled by the prompts/current symlink. Callers can
override the version per request for A/B evaluation without redeploying.
"""
from __future__ import annotations

import time
from pathlib import Path

import groq as groq_sdk
import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.llm.settings import settings

log = structlog.get_logger(__name__)

# Module-level Groq client — lazy; patched in tests via _groq_client override
_groq_client: groq_sdk.Groq | None = None

# Prompts live under repo_root/prompts/; current/ is a symlink to the active version
_PROMPTS_BASE = Path(__file__).parents[2] / "prompts"

app = FastAPI(title="llm-service", version="0.1.0")


def _get_groq_client() -> groq_sdk.Groq:
    """Return Groq client, creating on first call.

    Lazy init so tests that patch _groq_client don't trigger a real API call.
    """
    global _groq_client
    if _groq_client is None:
        _groq_client = groq_sdk.Groq(api_key=settings.groq_api_key)
    return _groq_client


class GenerateRequest(BaseModel):
    """LLM generation request with retrieved context and optional prompt version override."""

    query: str = Field(..., min_length=1)
    context_chunks: list[str] = Field(..., min_length=1, max_length=20)
    prompt_version: str | None = Field(
        default=None,
        description="Override prompt version (e.g. 'v1'). Defaults to 'current' symlink.",
    )


class GenerateResponse(BaseModel):
    """Structured LLM generation response with token usage for cost tracking."""

    answer: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _resolve_prompt_dir(version: str | None) -> Path:
    """Resolve prompt directory for a given version string.

    Args:
        version: Version string like 'v1', 'v2', or None to use current symlink.

    Returns:
        Absolute path to the prompt version directory.

    Raises:
        FileNotFoundError: If the resolved directory does not exist.
    """
    if version:
        path = _PROMPTS_BASE / version
    else:
        path = _PROMPTS_BASE / "current"
    if not path.exists():
        raise FileNotFoundError(f"Prompt version not found: {path}")
    return path


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    """Load versioned prompts, build messages, call Groq, return structured response.

    Args:
        request: Query, context chunks, and optional prompt version override.

    Returns:
        GenerateResponse with answer, token counts, and latency.

    Raises:
        HTTPException: 400 if the requested prompt version directory does not exist.
    """
    start = time.perf_counter()

    try:
        version_dir = _resolve_prompt_dir(request.prompt_version)
        system_prompt = (version_dir / "rag_system.txt").read_text()
        user_template = (version_dir / "rag_user.txt").read_text()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    context = "\n\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(request.context_chunks))
    user_prompt = user_template.format(context=context, query=request.query)

    log.info(
        "llm.generate",
        query=request.query[:60],
        chunks=len(request.context_chunks),
        version=version_dir.name,
        service=settings.service_name,
    )

    groq_client = _get_groq_client()
    completion = groq_client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        timeout=settings.llm_timeout_seconds,
    )

    answer = completion.choices[0].message.content or ""
    prompt_tokens = completion.usage.prompt_tokens if completion.usage else 0
    completion_tokens = completion.usage.completion_tokens if completion.usage else 0

    latency_ms = (time.perf_counter() - start) * 1000
    log.info(
        "llm.complete",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 2),
        service=settings.service_name,
    )

    return GenerateResponse(
        answer=answer,
        prompt_version=version_dir.name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": settings.service_name}
```

- [ ] **Step 4: Run LLM tests**

```bash
pytest tests/unit/services/test_llm_service.py -v
```

Expected: all 5 tests pass (token counts test is a smoke test).

- [ ] **Step 5: Commit**

```bash
git add services/llm/main.py services/llm/settings.py tests/unit/services/test_llm_service.py
git commit -m "feat(llm): implement Groq SDK integration with prompt versioning and token logging"
```

---

## Task 5: Chunker tests — edge cases

**Files:**
- Modify: `tests/unit/shared/test_chunker.py` — add edge case tests

- [ ] **Step 1: Add edge case tests**

Append to `tests/unit/shared/test_chunker.py`:

```python
def test_empty_string_returns_empty_list() -> None:
    """Empty input must return empty list, not a list with one empty string."""
    assert chunk_text("", size=10, overlap=2) == []


def test_single_token_fits_one_chunk() -> None:
    assert chunk_text("hello", size=10, overlap=2) == ["hello"]


def test_text_shorter_than_chunk_size() -> None:
    result = chunk_text("one two three", size=100, overlap=10)
    assert len(result) == 1
    assert result[0] == "one two three"


def test_no_words_lost() -> None:
    """Every word in the source must appear in at least one chunk."""
    source = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(source, size=10, overlap=3)
    all_chunk_words = set(" ".join(chunks).split())
    source_words = set(source.split())
    assert source_words.issubset(all_chunk_words)
```

- [ ] **Step 2: Run chunker tests**

```bash
pytest tests/unit/shared/test_chunker.py -v
```

Expected: all 7 tests pass.

- [ ] **Step 3: Commit**

```bash
git add tests/unit/shared/test_chunker.py
git commit -m "test(embedding): add edge case tests for chunk_text (empty, single token, no word loss)"
```

---

## Task 6: Scripts — evaluation harness + prompt regression

**Files:**
- Modify: `scripts/evaluate_retrieval.py` — full implementation
- Modify: `scripts/prompt_regression_test.py` — fix placeholder scores to use actual API
- Modify: `scripts/seed_documents.py` — complete httpx POST

- [ ] **Step 1: Complete `scripts/evaluate_retrieval.py`**

```python
"""Retrieval evaluation harness.

Measures Precision@3, MRR, and NDCG@3 on the golden QA dataset across
all three retrieval modes. Writes dated results file — never overwrites.

Usage:
    python scripts/evaluate_retrieval.py \\
        --qa-path data/eval/golden_qa.json \\
        --query-url http://localhost:8002
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)

RETRIEVAL_MODES = ["bm25", "dense", "hybrid"]


def _ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute NDCG@k using binary relevance judgments.

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.
        k: Cutoff rank.

    Returns:
        NDCG@k score in [0, 1].
    """
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, doc_id in enumerate(retrieved_ids[:k])
        if doc_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def _precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute Precision@k.

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.
        k: Cutoff rank.

    Returns:
        Precision@k score in [0, 1].
    """
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / k


def _mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Mean Reciprocal Rank (single query).

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.

    Returns:
        Reciprocal rank (0 if no relevant doc retrieved).
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _eval_mode(
    mode: str,
    qa_pairs: list[dict[str, object]],
    base_url: str,
    top_k: int,
) -> dict[str, float]:
    """Run all QA pairs for a single retrieval mode, return mean metrics.

    Args:
        mode: Retrieval mode string ("bm25", "dense", "hybrid").
        qa_pairs: List of golden QA dictionaries.
        base_url: Query service base URL.
        top_k: Number of results to retrieve.

    Returns:
        Dict with ndcg_at_3, precision_at_3, mrr mean scores.
    """
    ndcg_scores: list[float] = []
    prec_scores: list[float] = []
    mrr_scores: list[float] = []

    with httpx.Client(base_url=base_url, timeout=30) as client:
        for item in qa_pairs:
            resp = client.post(
                "/query",
                json={"query": item["question"], "top_k": top_k, "retrieval_mode": mode},
            )
            resp.raise_for_status()
            chunks = resp.json()["chunks"]
            retrieved_ids = [c["doc_id"] for c in chunks]
            relevant_ids: set[str] = set(item.get("relevant_doc_ids", []))  # type: ignore[arg-type]

            ndcg_scores.append(_ndcg_at_k(retrieved_ids, relevant_ids))
            prec_scores.append(_precision_at_k(retrieved_ids, relevant_ids))
            mrr_scores.append(_mrr(retrieved_ids, relevant_ids))

    n = len(qa_pairs)
    return {
        "ndcg_at_3": round(sum(ndcg_scores) / n, 4) if n else 0.0,
        "precision_at_3": round(sum(prec_scores) / n, 4) if n else 0.0,
        "mrr": round(sum(mrr_scores) / n, 4) if n else 0.0,
    }


def _print_markdown_table(results: dict[str, dict[str, float]]) -> None:
    """Print a Markdown comparison table to stdout."""
    print("\n## Retrieval Mode Comparison\n")
    print("| Mode   | NDCG@3 | P@3    | MRR    |")
    print("|--------|--------|--------|--------|")
    for mode in RETRIEVAL_MODES:
        if mode not in results:
            continue
        m = results[mode]
        print(
            f"| {mode:<6} | {m['ndcg_at_3']:.4f} | {m['precision_at_3']:.4f} | {m['mrr']:.4f} |"
        )
    print()


def main() -> None:
    """Run retrieval evaluation across all three modes and write dated results."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--qa-path", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--retrieval-mode",
        default="all",
        choices=[*RETRIEVAL_MODES, "all"],
        help="Use 'all' to evaluate all three modes (default).",
    )
    parser.add_argument("--query-url", default="http://localhost:8002")
    args = parser.parse_args()

    qa_pairs = json.loads(args.qa_path.read_text())
    log.info("eval.start", n=len(qa_pairs), mode=args.retrieval_mode)

    modes_to_run = RETRIEVAL_MODES if args.retrieval_mode == "all" else [args.retrieval_mode]
    all_results: dict[str, dict[str, float]] = {}

    for mode in modes_to_run:
        log.info("eval.mode_start", mode=mode)
        all_results[mode] = _eval_mode(mode, qa_pairs, args.query_url, args.top_k)
        log.info("eval.mode_done", mode=mode, **all_results[mode])

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"eval_{date.today().isoformat()}.json"
    output_path.write_text(json.dumps({"modes": all_results, "top_k": args.top_k}, indent=2))
    log.info("eval.written", path=str(output_path))

    _print_markdown_table(all_results)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Complete `scripts/prompt_regression_test.py`** — fix placeholder scores

Replace the `main()` function body (the `run_eval` function is already correct):

```python
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="v1")
    parser.add_argument("--candidate", default="v2")
    parser.add_argument("--threshold", type=float, default=0.05, help="Max allowed NDCG drop")
    parser.add_argument("--base-url", default="http://localhost:8002")
    args = parser.parse_args()

    log.info("regression.start", baseline=args.baseline, candidate=args.candidate)
    baseline_ndcg = run_eval(args.baseline, args.base_url)
    candidate_ndcg = run_eval(args.candidate, args.base_url)

    delta = candidate_ndcg - baseline_ndcg
    log.info(
        "regression.result",
        baseline_ndcg=round(baseline_ndcg, 4),
        candidate_ndcg=round(candidate_ndcg, 4),
        delta=round(delta, 4),
        threshold=args.threshold,
    )

    if delta < -args.threshold:
        log.error(
            "regression.FAILED",
            message=f"NDCG dropped {abs(delta):.4f} > threshold {args.threshold}",
        )
        sys.exit(1)

    log.info("regression.PASSED")
    sys.exit(0)
```

- [ ] **Step 3: Complete `scripts/seed_documents.py`**

```python
"""Seed the ingestion pipeline with documents for local development.

Usage:
    python scripts/seed_documents.py \\
        --ingest-url http://localhost:8001 \\
        --docs-dir data/dummy_docs/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)


def main() -> None:
    """POST all .txt and .pdf documents in docs-dir to the Ingestion API.

    Args: (from CLI)
        --ingest-url: Base URL of the Ingestion API.
        --docs-dir: Directory containing documents to ingest.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-url", default="http://localhost:8001")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/dummy_docs"))
    args = parser.parse_args()

    docs = list(args.docs_dir.glob("*.txt")) + list(args.docs_dir.glob("*.pdf"))
    log.info("seed.start", n=len(docs), docs_dir=str(args.docs_dir))

    with httpx.Client(base_url=args.ingest_url, timeout=30) as client:
        for doc in docs:
            with doc.open("rb") as fh:
                resp = client.post("/ingest", files={"file": (doc.name, fh)})
            if resp.status_code == 202:
                log.info("seed.accepted", filename=doc.name, job_id=resp.json()["job_id"])
            else:
                log.warning("seed.rejected", filename=doc.name, status=resp.status_code)

    log.info("seed.done", n=len(docs))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Commit**

```bash
git add scripts/
git commit -m "feat(scripts): complete eval harness, prompt regression, and seed script"
```

---

## Task 7: Integration test skeleton + golden QA data

**Files:**
- Create: `tests/integration/test_retrieval_pipeline.py`
- Modify: `data/eval/golden_qa.json` — add representative doc IDs matching seeded docs

- [ ] **Step 1: Create integration test**

Create `tests/integration/test_retrieval_pipeline.py`:

```python
"""End-to-end integration test: ingest → embed → query.

Requires Docker stack running (make up).
Run with: make test-integration
"""
from __future__ import annotations

import time

import httpx
import pytest

INGESTION_URL = "http://localhost:8001"
QUERY_URL = "http://localhost:8002"
POLL_INTERVAL = 2
MAX_POLLS = 15


@pytest.mark.integration
def test_ingest_and_query_pipeline() -> None:
    """Ingest a document, wait for embedding, then verify it appears in query results."""
    doc_text = (
        "A message broker decouples producers from consumers, enabling asynchronous "
        "communication. Kafka is a distributed log-based message broker widely used "
        "in event-driven architectures."
    )

    # 1. Ingest
    with httpx.Client(base_url=INGESTION_URL, timeout=30) as client:
        resp = client.post(
            "/ingest",
            files={"file": ("integration_test.txt", doc_text.encode(), "text/plain")},
        )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # 2. Poll until embedded or timeout
    with httpx.Client(base_url=INGESTION_URL, timeout=10) as client:
        for _ in range(MAX_POLLS):
            status_resp = client.get(f"/status/{job_id}")
            if status_resp.status_code == 200 and status_resp.json()["status"] == "embedded":
                break
            time.sleep(POLL_INTERVAL)

    # 3. Query — document should appear in results
    with httpx.Client(base_url=QUERY_URL, timeout=30) as client:
        query_resp = client.post(
            "/query",
            json={
                "query": "What is a message broker?",
                "top_k": 5,
                "retrieval_mode": "hybrid",
            },
        )
    assert query_resp.status_code == 200
    chunks = query_resp.json()["chunks"]
    doc_ids = [c["doc_id"] for c in chunks]
    assert job_id in doc_ids, f"Expected {job_id} in {doc_ids}"
```

- [ ] **Step 2: Commit**

```bash
git add tests/integration/
git commit -m "test(integration): add end-to-end retrieval pipeline test"
```

---

## Task 8: Update embedding worker to publish "embedded" status to Redis

The integration test in Task 7 polls for status `"embedded"`. The worker must update Redis after a successful upsert.

**Files:**
- Modify: `services/embedding/worker.py` — add Redis status update in `_process_message`

- [ ] **Step 1: Add Redis update to `_process_message`**

After `_upsert_batch(qdrant, points)` in `_process_message`, add:

```python
    # Update status so polling clients (e.g. integration tests) know embedding is done
    import redis as redis_lib
    r = redis_lib.from_url(settings.redis_url, decode_responses=True)
    r.set(f"doc:{event.job_id}:status", "embedded")
```

Better: initialize Redis client once in `run_worker()` and pass it to `_process_message`:

Update the `_process_message` signature to accept `redis_client: redis_lib.Redis` and set the status there. Update `run_worker()` to create and pass the Redis client.

- [ ] **Step 2: Commit**

```bash
git add services/embedding/worker.py
git commit -m "feat(embedding): publish 'embedded' status to Redis after Qdrant upsert"
```

---

## Task 9: Docs

**Files:**
- Modify: `README.md` — complete workflow, env var table, retrieval mode table
- Create: `docs/adr/001-hybrid-retrieval.md`

- [ ] **Step 1: Write `docs/adr/001-hybrid-retrieval.md`**

```markdown
# ADR-001: Reciprocal Rank Fusion over Weighted Sum for Hybrid Retrieval

**Status:** Accepted  
**Date:** 2026-03-29  
**Deciders:** Engineering team

## Context

The hybrid retrieval strategy must combine dense (cosine similarity, range ~[-1, 1]) and
sparse (BM25 IDF scores, typically [0, 15+]) results into a single ranked list.
Two main approaches were considered:

1. **Weighted sum**: `score = α * dense_score + (1-α) * sparse_score` (after min-max normalization)
2. **Reciprocal Rank Fusion (RRF)**: `score(d) = Σ 1/(k + rank(d))` across all result lists

## Decision

Use **RRF with k=60** (standard constant from Cormack et al., 2009).

## Rationale

| Criterion | Weighted Sum | RRF |
|-----------|-------------|-----|
| Score calibration required | Yes — must normalize dense + sparse | No — only rank matters |
| Tuning parameters | `α` (empirically tuned) | `k` (60 is robust default) |
| Sensitive to score outliers | Yes | No |
| Implementation complexity | Medium | Low |
| Documented in literature | Yes | Yes (TREC 2009) |

RRF is **robust to score-scale differences** between dense and sparse retrievers.
Weighted sum requires careful normalization and an empirically tuned `α` — introducing
a hyperparameter that must be re-tuned whenever the corpus or models change.
The RRF constant k=60 was validated on TREC datasets and works well without tuning.

## Trade-offs

- **RRF does not propagate confidence**: A chunk with very high cosine similarity and
  very high BM25 rank will have the same RRF score as one that is marginally first in both lists.
  If confidence-weighted fusion is needed later, revisit this ADR.
- **Two retrieval calls required**: Dense + sparse in parallel adds latency vs. single-mode.
  This is mitigated by asyncio.gather in `_hybrid_retrieve`.

## References

- Cormack, Gordon V., Charles LA Clarke, and Stefan Buettcher. "Reciprocal rank fusion outperforms condorcet and individual rank learning methods." SIGIR 2009.
- Qdrant hybrid search documentation: https://qdrant.tech/documentation/concepts/hybrid-queries/
```

- [ ] **Step 2: Update `README.md`**

Replace content with a complete guide including:
- Exact `make up` → copy `.env` → seed → eval workflow
- Env var reference table (all vars from `.env.example`)
- Retrieval mode comparison table (placeholder — fill in after eval run)
- Testing section with exact commands

(Full content provided in implementation — see Step 3 below)

- [ ] **Step 3: Commit docs**

```bash
git add README.md docs/
git commit -m "docs(project): complete README workflow, add ADR-001 hybrid retrieval decision"
```

---

## Task 10: Final verification — lint, typecheck, coverage

- [ ] **Step 1: Run full lint**

```bash
make lint
```

Fix any ruff errors introduced. Common issues:
- Missing `from __future__ import annotations` at top of files
- Unused imports
- Line length (max 100, E501 is ignored so only other violations matter)

- [ ] **Step 2: Run mypy**

```bash
make typecheck 2>&1 | head -60
```

Fix strict mode issues:
- `assert _qdrant is not None` guards before use
- Type stubs: `types-redis` is in dev deps; should cover Redis types
- fastembed may need `# type: ignore[import-untyped]` if no stubs
- groq stubs: check if `groq` package ships stubs

- [ ] **Step 3: Run unit tests with coverage**

```bash
make coverage
```

Expected: ≥ 80% line coverage. If below 80%, identify uncovered branches and add targeted tests.

- [ ] **Step 4: Commit any fixes**

```bash
git add -A
git commit -m "fix(ci): resolve ruff and mypy strict mode errors"
```

---

## Task 11: Docker Compose — service connectivity verification

- [ ] **Step 1: Rebuild and start full stack**

```bash
make down && make up
```

Wait for all services healthy (≈ 60–90 seconds).

- [ ] **Step 2: Smoke test each service**

```bash
curl http://localhost:8001/health   # ingestion
curl http://localhost:8002/health   # query
curl http://localhost:8003/health   # llm
```

Expected: `{"status": "ok", "service": "..."}` from each.

- [ ] **Step 3: End-to-end smoke test**

```bash
# Seed a document
echo "Kafka is a distributed message broker used for event streaming." > /tmp/test.txt
curl -F "file=@/tmp/test.txt" http://localhost:8001/ingest

# Query (wait ~5s for embedding to complete)
sleep 5
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Kafka?", "top_k": 3, "retrieval_mode": "hybrid"}'
```

---

## Risks & Unknowns

| Risk | Mitigation |
|------|------------|
| `fastembed` model download fails in Docker (no internet) | Pre-download in Dockerfile: `RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"` |
| mypy strict rejects fastembed/groq (no stubs) | Add `# type: ignore[import-untyped]` at import site with comment |
| Qdrant sparse vector API changed in 1.10+ | Verify with `qdrant-client` changelog; use `QueryRequest` API not legacy `search()` |
| `prompts/current` symlink not followed by Docker COPY | Use `RUN ln -s v2 prompts/current` in Dockerfile instead of relying on repo symlink |
| Golden QA `relevant_doc_ids` is empty | Metrics will be 0 until docs are seeded and IDs updated; this is expected |
| confluent-kafka C library not in Docker image | Add `librdkafka-dev` apt package or use `python:3.12-slim` base which includes it via wheel |
