"""Shared Kafka event schemas used across all services.

All inter-service messages are typed Pydantic models — no raw dicts on the bus.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DocumentIngestedEvent(BaseModel):
    """Published by Ingestion API; consumed by Embedding Worker."""

    schema_version: str = "1.0"
    job_id: str
    source_filename: str
    content_type: str
    raw_text: str
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
