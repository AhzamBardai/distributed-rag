"""Embedding Worker — consumes Kafka events, chunks text, embeds, upserts to Qdrant.

Stateless — scale horizontally with: docker compose --scale embedding-worker=4.
Offset committed only after successful Qdrant upsert: no document lost on crash.
Dense vectors: all-MiniLM-L6-v2 via sentence-transformers.
Sparse vectors: Qdrant/bm25 via fastembed — enables BM25 retrieval in the same collection.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import redis as redis_lib
import structlog
from confluent_kafka import Consumer, KafkaError, KafkaException, Message
from fastembed import SparseTextEmbedding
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

from shared.schemas.events import DocumentIngestedEvent

from .chunker import chunk_text
from .constants import QDRANT_VECTOR_SIZE, EmbeddingModel, KafkaTopic
from .settings import settings

logger = structlog.get_logger().bind(service=settings.service_name)


def _build_consumer() -> Consumer:
    """Create Kafka consumer with manual offset commit disabled for auto-commit.

    auto.offset.reset=earliest ensures we never miss a message if the consumer
    group is new. enable.auto.commit=False means we commit only after Qdrant
    confirms the write, preventing data loss on worker crash.
    """
    return Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": settings.kafka_consumer_group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "session.timeout.ms": 30000,
        }
    )


def _ensure_collection(client: QdrantClient) -> None:
    """Create Qdrant collection with named dense + sparse vector configs if absent.

    Named vectors allow dense-only, sparse-only, and hybrid search on the same
    collection without maintaining separate indexes. IDF modifier on sparse
    enables BM25-style inverse document frequency term weighting inside Qdrant.
    """
    existing = {c.name for c in client.get_collections().collections}
    if settings.qdrant_collection in existing:
        logger.info("collection_exists", collection=settings.qdrant_collection)
        return
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            "dense": VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(modifier=Modifier.IDF),
        },
    )
    logger.info("collection_created", collection=settings.qdrant_collection)


@retry(
    stop=stop_after_attempt(settings.max_retries),
    wait=wait_exponential(multiplier=settings.retry_base_delay_seconds, min=1, max=30),
    reraise=True,
)
def _upsert_batch(client: QdrantClient, points: list[PointStruct]) -> None:
    """Upsert a batch of points to Qdrant with exponential backoff retry.

    Reraises on final failure so the caller can skip the offset commit
    and the message will be reprocessed on next startup.
    """
    client.upsert(collection_name=settings.qdrant_collection, points=points)


def _process_message(
    msg: Message,
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    qdrant: QdrantClient,
    redis_client: redis_lib.Redis[str],
) -> None:
    """Chunk, embed (dense + sparse), upsert, and update Redis status for one document.

    Args:
        msg: Kafka message with DocumentIngestedEvent JSON payload.
        dense_model: Loaded sentence-transformers model for dense embeddings.
        sparse_model: Loaded FastEmbed BM25 model for sparse embeddings.
        qdrant: Connected Qdrant client.
        redis_client: Redis client for status updates.
    """
    raw = msg.value()
    if raw is None:
        return
    payload: dict[str, Any] = json.loads(raw)
    event = DocumentIngestedEvent(**payload)
    log = logger.bind(trace_id=event.job_id, filename=event.source_filename)

    chunks = chunk_text(
        event.raw_text,
        size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    if not chunks:
        log.warning("no_chunks_produced", raw_len=len(event.raw_text))
        return

    log.info("chunks_produced", chunk_count=len(chunks))

    # Dense embeddings — batch encode for GPU/CPU efficiency
    t0 = time.perf_counter()
    dense_vectors = dense_model.encode(chunks, batch_size=32, show_progress_bar=False)
    embed_latency_ms = (time.perf_counter() - t0) * 1000

    # Sparse (BM25) embeddings — same model used in query service for consistency
    sparse_results = list(sparse_model.embed(chunks))

    total_chunks = len(chunks)
    points: list[PointStruct] = []
    for i, (chunk_str, dense_vec, sparse_emb) in enumerate(
        zip(chunks, dense_vectors, sparse_results, strict=True)
    ):
        # Deterministic chunk ID from (job_id, index) so re-ingestion is idempotent
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{event.job_id}:{i}"))
        # Vectors are computed from clean chunk text to preserve retrieval quality.
        # The stored text prefixes the source filename so the LLM can cite documents
        # without requiring separate metadata injection in the application layer.
        display_text = (
            f"[Source: {event.source_filename} | Chunk {i + 1}/{total_chunks}]\n"
            f"{chunk_str}"
        )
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
                    "total_chunks": total_chunks,
                    "text": display_text,
                    "source": event.source_filename,
                },
            )
        )

    t1 = time.perf_counter()
    _upsert_batch(qdrant, points)
    upsert_latency_ms = (time.perf_counter() - t1) * 1000

    # Polling clients check this key to know embedding is done
    redis_client.set(f"doc:{event.job_id}:status", "embedded")

    log.info(
        "batch_upserted",
        chunk_count=len(chunks),
        embed_latency_ms=round(embed_latency_ms, 2),
        upsert_latency_ms=round(upsert_latency_ms, 2),
    )


def run_worker() -> None:
    """Start the embedding worker consumer loop.

    Loads all heavy models once at startup. Main loop polls Kafka indefinitely,
    processing each message synchronously before committing its offset.
    """
    logger.info(
        "worker_starting",
        model=settings.embedding_model,
        chunk_size=settings.chunk_size,
    )

    dense_model = SentenceTransformer(EmbeddingModel.ALL_MINILM_L6_V2)
    sparse_model = SparseTextEmbedding("Qdrant/bm25")
    qdrant = QdrantClient(url=settings.qdrant_url)
    redis_client: redis_lib.Redis[str] = redis_lib.from_url(
        settings.redis_url, decode_responses=True
    )

    _ensure_collection(qdrant)

    consumer = _build_consumer()
    consumer.subscribe([KafkaTopic.DOCUMENTS_RAW])
    logger.info("worker_ready", topic=KafkaTopic.DOCUMENTS_RAW)

    try:
        while True:
            msg: Message | None = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            err = msg.error()
            if err is not None:
                if err.code() == KafkaError._PARTITION_EOF:
                    continue
                # Topic not yet created (auto-create lag); back off and let ingestion publish first
                if err.code() == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    logger.warning("topic_not_ready", topic=KafkaTopic.DOCUMENTS_RAW)
                    time.sleep(2)
                    continue
                raise KafkaException(err)
            try:
                _process_message(msg, dense_model, sparse_model, qdrant, redis_client)
                # Safe to commit: Qdrant confirmed the write above
                consumer.commit(message=msg, asynchronous=False)
            except Exception:
                logger.exception(
                    "message_processing_failed",
                    offset=msg.offset(),
                    partition=msg.partition(),
                )
    except KeyboardInterrupt:
        logger.info("worker_stopping")
    finally:
        consumer.close()
        logger.info("worker_stopped")


if __name__ == "__main__":
    run_worker()
