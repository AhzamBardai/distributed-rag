"""Query API — hybrid retrieval with BM25 + dense ablation support.

Three retrieval modes are selectable at runtime via the `retrieval_mode` request
parameter — no code change needed to switch between experimental conditions.
This is the core of the ablation study.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
from fastapi import FastAPI, HTTPException
from fastembed import SparseTextEmbedding
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector
from sentence_transformers import CrossEncoder, SentenceTransformer

from services.query.constants import RERANKER_MODEL, EmbeddingModel, RetrievalMode
from services.query.settings import settings

log = structlog.get_logger(__name__)

# Module-level singletons — loaded at startup, patchable in tests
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
    """Load all heavy models once at startup to avoid per-request latency spikes.

    Using lifespan instead of @app.on_event("startup") is the current FastAPI
    recommendation and avoids deprecation warnings.
    """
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
    """Retrieval request with runtime-switchable mode for ablation study."""

    query: str = Field(..., min_length=1, max_length=2048)
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with provenance metadata."""

    doc_id: str
    chunk_id: str
    text: str
    score: float
    source: str  # "dense" | "bm25" | "reranked"


class QueryResponse(BaseModel):
    """Query result with ranked chunks and performance metadata."""

    query: str
    chunks: list[RetrievedChunk]
    retrieval_mode: RetrievalMode
    latency_ms: float


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Route to the selected retrieval strategy and return ranked chunks.

    Args:
        request: Query text, top_k result count, and retrieval mode.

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
    if request.retrieval_mode == RetrievalMode.BM25:
        return await _sparse_retrieve(request.query, request.top_k)
    return await _hybrid_retrieve(request.query, request.top_k)


async def _dense_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Embed query with sentence-transformers, run Qdrant cosine ANN on dense vector.

    Args:
        query: User query string.
        top_k: Number of results to return.

    Returns:
        Top-k chunks sorted by cosine similarity (descending).
    """
    assert _dense_model is not None, "dense_model not initialized — lifespan not run"
    assert _qdrant is not None, "qdrant not initialized — lifespan not run"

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
    """BM25 retrieval using FastEmbed sparse vectors stored in Qdrant.

    Uses the same Qdrant/bm25 FastEmbed model as the embedding worker to
    ensure vocabulary consistency between indexing and query time.

    Args:
        query: User query string.
        top_k: Number of results to return.

    Returns:
        Top-k chunks ranked by BM25 score.
    """
    assert _sparse_model is not None, "sparse_model not initialized — lifespan not run"
    assert _qdrant is not None, "qdrant not initialized — lifespan not run"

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
    bm25_weight: float = 1.5,
) -> list[RetrievedChunk]:
    """Merge two ranked lists via Reciprocal Rank Fusion with BM25 weight boost.

    RRF is preferred over weighted sum because it is robust to score-scale
    differences between dense (cosine ~[-1,1]) and sparse (BM25 [0,15+])
    with no normalization tuning. k=60 is the standard constant validated on
    TREC data (Cormack et al., 2009). See docs/adr/001-hybrid-retrieval.md.

    bm25_weight=1.5 reflects that compliance text favours exact-term matching
    (regulation codes, dollar thresholds, section references) over semantic
    similarity. Validated by ablation study showing BM25 outperforming dense
    retrieval on 7/10 compliance questions in the Meridian Bank golden set.

    Args:
        dense_chunks: Results from dense retrieval in rank order.
        sparse_chunks: Results from sparse retrieval in rank order.
        k: RRF constant; 60 is robust across retrieval system pairs.
        bm25_weight: Score multiplier for the sparse (BM25) ranked list.

    Returns:
        Deduplicated chunks sorted by RRF score (descending).
    """
    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_chunks):
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(sparse_chunks):
        rrf_scores[chunk.chunk_id] = (
            rrf_scores.get(chunk.chunk_id, 0.0) + bm25_weight / (k + rank + 1)
        )
        chunk_map[chunk.chunk_id] = chunk

    return [
        RetrievedChunk(
            doc_id=chunk_map[cid].doc_id,
            chunk_id=cid,
            text=chunk_map[cid].text,
            score=rrf_scores[cid],
            source="hybrid",
        )
        for cid in sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True)
    ]


async def _hybrid_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Dense + sparse retrieval fused with RRF, then cross-encoder reranked.

    Runs dense and sparse retrieval in parallel via asyncio.gather to minimize
    latency. Cross-encoder reranking re-scores the fused candidates:
    bi-encoder for recall, cross-encoder for precision.

    Args:
        query: User query string.
        top_k: Final number of results to return.

    Returns:
        Top-k chunks ranked by cross-encoder score with source="reranked".
    """
    assert _reranker is not None, "reranker not initialized — lifespan not run"

    # Fetch more candidates than top_k before reranking for better recall@top_k
    fetch_k = min(top_k * 3, 20)

    dense_results, sparse_results = await asyncio.gather(
        _dense_retrieve(query, fetch_k),
        _sparse_retrieve(query, fetch_k),
    )

    fused = _rrf_fuse(dense_results, sparse_results)[:fetch_k]
    if not fused:
        return []

    pairs = [(query, chunk.text) for chunk in fused]
    raw_scores = _reranker.predict(pairs)
    scores: list[float] = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)

    ranked = sorted(zip(fused, scores, strict=True), key=lambda x: x[1], reverse=True)
    return [
        RetrievedChunk(
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=float(score),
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
    """Readiness probe — verifies Qdrant is reachable before accepting traffic."""
    if _qdrant is None:
        raise HTTPException(status_code=503, detail="Models not yet loaded")
    try:
        _qdrant.get_collections()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Qdrant unavailable") from exc
    return {"status": "ok", "service": settings.service_name}
