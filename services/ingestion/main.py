"""Ingestion API — accepts raw documents and publishes them to Kafka.

POST /ingest        — upload document (multipart/form-data), returns 202 + job_id
GET  /ingest/{id}   — poll ingestion status
GET  /health        — liveness probe
GET  /metrics       — Prometheus scrape endpoint
"""

from __future__ import annotations

import uuid
from typing import Annotated

import structlog
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from prometheus_client import Counter, make_asgi_app
from pydantic import BaseModel

from .constants import MAX_DOCUMENT_SIZE_BYTES, SCHEMA_VERSION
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


class IngestResponse(BaseModel):
    """Response returned when a document is accepted for async ingestion."""

    job_id: str
    status: str = "accepted"
    message: str


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str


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
    """Accept a document, extract text, and publish a Kafka event.

    Args:
        file: The uploaded document file.

    Returns:
        IngestResponse with the assigned job_id.

    Raises:
        HTTPException: 413 if file exceeds size limit.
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
    log.info("document_accepted", size_bytes=len(content))

    # TODO(#1): Publish DocumentIngestedEvent to Kafka using confluent-kafka producer with tenacity retry
    # TODO(#2): Persist job status to Redis for polling endpoint

    documents_ingested_total.labels(status="accepted").inc()

    return IngestResponse(
        job_id=job_id,
        status="accepted",
        message="Document queued for embedding. Poll /ingest/{job_id} for status.",
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Returns 200 if the service is running.",
)
async def health() -> HealthResponse:
    """Liveness probe for container orchestration health checks."""
    return HealthResponse(status="ok", service=settings.service_name)
