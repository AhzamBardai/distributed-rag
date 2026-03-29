"""Constants for the Ingestion API service.

No bare string literals for topic names, status codes, or content types
in business logic — reference these instead.
"""

from enum import StrEnum


class KafkaTopic(StrEnum):
    """Kafka topic names used by this service."""

    DOCUMENTS_RAW = "documents.raw"


class ContentType(StrEnum):
    """Supported document content types."""

    TEXT_PLAIN = "text/plain"
    TEXT_MARKDOWN = "text/markdown"
    APPLICATION_PDF = "application/pdf"


SCHEMA_VERSION = "1.0"
MAX_DOCUMENT_SIZE_BYTES = 10 * 1024 * 1024  # 10MB
