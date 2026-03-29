"""Query API — hybrid retrieval with BM25 + dense ablation support."""
from __future__ import annotations

import time
from typing import Annotated

import structlog
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from services.query.constants import RetrievalMode
from services.query.settings import Settings

log = structlog.get_logger(__name__)
settings = Settings()
app = FastAPI(title="query-api", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2048)
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float
    source: str  # "dense" | "sparse" | "reranked"


class QueryResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    retrieval_mode: RetrievalMode
    latency_ms: float


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    log.info("query.received", query=request.query[:80], mode=request.retrieval_mode)

    try:
        chunks = await _retrieve(request)
    except Exception as exc:
        log.exception("query.retrieval_failed", error=str(exc))
        raise HTTPException(status_code=500, detail="Retrieval failed") from exc

    latency_ms = (time.perf_counter() - start) * 1000
    log.info("query.complete", chunk_count=len(chunks), latency_ms=round(latency_ms, 2))
    return QueryResponse(
        query=request.query,
        chunks=chunks,
        retrieval_mode=request.retrieval_mode,
        latency_ms=latency_ms,
    )


async def _retrieve(request: QueryRequest) -> list[RetrievedChunk]:
    """Route to appropriate retrieval strategy based on mode."""
    # TODO: implement each branch
    # DENSE: embed query -> Qdrant ANN search -> return top_k
    # SPARSE: BM25 via Qdrant sparse vectors or Whoosh -> return top_k
    # HYBRID: run DENSE + SPARSE -> RRF fusion -> rerank with cross-encoder -> return top_k
    if request.retrieval_mode == RetrievalMode.DENSE:
        return await _dense_retrieve(request.query, request.top_k)
    elif request.retrieval_mode == RetrievalMode.SPARSE:
        return await _sparse_retrieve(request.query, request.top_k)
    else:
        return await _hybrid_retrieve(request.query, request.top_k)


async def _dense_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Dense ANN retrieval via Qdrant."""
    # TODO: embed query with sentence-transformers, call qdrant_client.search()
    raise NotImplementedError


async def _sparse_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """BM25 sparse retrieval."""
    # TODO: tokenize query, score against BM25 index (Qdrant sparse vectors)
    raise NotImplementedError


async def _hybrid_retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Hybrid: dense + sparse fused via RRF, then cross-encoder reranking."""
    # TODO: parallel dense + sparse -> RRF fusion -> rerank with cross-encoder
    raise NotImplementedError


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
