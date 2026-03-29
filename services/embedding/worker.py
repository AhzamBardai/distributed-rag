"""Embedding Worker — consumes Kafka events, chunks text, embeds, upserts to Qdrant.

Stateless — scale horizontally with: docker compose --scale embedding-worker=4
"""

from __future__ import annotations

import structlog

from .settings import settings

logger = structlog.get_logger().bind(service=settings.service_name)


def run_worker() -> None:
    """Start the embedding worker consumer loop.

    Consumes DocumentIngestedEvent from Kafka, chunks documents into overlapping
    token windows, generates dense embeddings with sentence-transformers, and
    upserts vectors + payload to Qdrant.
    """
    logger.info("worker_starting", model=settings.embedding_model, chunk_size=settings.chunk_size)
    # TODO(#3): Initialize Kafka consumer (confluent-kafka) with tenacity retry on connection
    # TODO(#4): Initialize sentence-transformers model (EmbeddingModel enum for model name)
    # TODO(#5): Initialize Qdrant client; create collection if not exists
    # TODO(#6): Main consume loop — chunk → embed → upsert, with retry on transient failures
    # TODO(#7): Publish Redis pub/sub signal after each batch to refresh BM25 index in Query Service


if __name__ == "__main__":
    run_worker()
