"""Ingestion API — accepts raw documents and publishes them to Kafka.

POST /ingest          — upload document (multipart/form-data), returns 202 + job_id
GET  /status/{doc_id} — poll ingestion status from Redis
GET  /health          — liveness probe
GET  /ready           — readiness probe (checks Kafka + Redis)
GET  /metrics         — Prometheus scrape endpoint
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated

import redis as redis_lib
import structlog
from confluent_kafka import Producer
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from prometheus_client import Counter, make_asgi_app
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from shared.schemas.events import DocumentIngestedEvent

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
    a real Kafka connection attempt at import time.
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
    """Readiness probe — includes dependency health."""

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

    Flushes after each message to guarantee delivery confirmation before
    returning — ensures the embedding worker can safely commit offsets.
    """
    producer.produce(topic=topic, key=key, value=value)
    producer.flush(timeout=10)


@app.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestResponse,
    summary="Upload a document for ingestion",
    description="Accepts PDF, plain text, or Markdown. Returns a job_id immediately; embedding is async.",
)
async def ingest_document(
    file: Annotated[UploadFile, File(description="Document to ingest (PDF, .txt, .md)")],
) -> IngestResponse:
    """Accept a document, publish a Kafka event, and record status in Redis.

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
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Document exceeds {MAX_DOCUMENT_SIZE_BYTES // (1024 * 1024)}MB limit.",
        )

    job_id = str(uuid.uuid4())
    log = log.bind(trace_id=job_id)

    raw_text = content.decode("utf-8", errors="replace")
    event = DocumentIngestedEvent(
        schema_version=SCHEMA_VERSION,
        job_id=job_id,
        source_filename=file.filename or "unknown",
        content_type=file.content_type or "text/plain",
        raw_text=raw_text,
        ingested_at=datetime.now(UTC),
    )

    producer = _get_producer()
    _publish_event(
        producer,
        topic=KafkaTopic.DOCUMENTS_RAW,
        key=job_id,
        value=event.model_dump_json().encode(),
    )

    # Record initial status; embedding worker updates to "embedded" on success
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

    Returns 503 if either dependency is unreachable so the load balancer
    withholds traffic until the service is genuinely ready.
    """
    kafka_status = "ok"
    redis_status_str = "ok"

    try:
        _get_producer().list_topics(timeout=2)
    except Exception:
        kafka_status = "unavailable"

    try:
        _redis_client.ping()
    except Exception:
        redis_status_str = "unavailable"

    all_ok = kafka_status == "ok" and redis_status_str == "ok"
    if not all_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ReadyResponse(
                status="degraded", kafka=kafka_status, redis=redis_status_str
            ).model_dump(),
        )

    return ReadyResponse(status="ok", kafka=kafka_status, redis=redis_status_str)
