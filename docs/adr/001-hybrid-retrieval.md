# ADR-001: Reciprocal Rank Fusion over Weighted Sum for Hybrid Retrieval

**Status:** Accepted  
**Date:** 2026-03-29  
**Deciders:** Engineering team

---

## Context

The hybrid retrieval strategy must combine dense (cosine similarity, range ≈ [-1, 1])
and sparse (BM25 IDF scores, range ≈ [0, 15+]) result lists into a single ranked list.
Two primary approaches were evaluated:

1. **Weighted sum**: `score(d) = α * dense_score(d) + (1−α) * sparse_score(d)`
   after per-list min-max normalization.
2. **Reciprocal Rank Fusion (RRF)**: `score(d) = Σ 1/(k + rank(d))` across lists,
   using only rank position with no raw scores.

---

## Decision

Use **RRF with k=60** (the standard constant from Cormack et al., SIGIR 2009).

Implementation in `services/query/main.py → _rrf_fuse()`.

---

## Rationale

| Criterion | Weighted Sum | RRF |
|-----------|-------------|-----|
| Score calibration required | Yes — must normalize dense + sparse to same scale | No — rank only |
| Tuning parameters | `α` (empirically tuned per corpus) | `k` (60 is corpus-agnostic default) |
| Sensitive to score distribution shifts | Yes — model upgrade changes scales | No |
| Sensitive to outlier scores | Yes | No |
| Implementation complexity | Medium | Low (10 lines) |
| Documented empirical validation | TREC papers | TREC 2009, Cormack et al. |

**RRF is robust to score-scale differences** between dense and sparse retrievers.
Dense cosine similarity outputs are bounded in [-1, 1] (after normalization typically [0, 1]),
while BM25 IDF scores are unbounded positives that vary with corpus statistics.
Any weighted sum requires re-normalization and re-tuning of `α` whenever:
- The embedding model is upgraded
- The corpus size changes significantly
- The chunking strategy changes

RRF requires no such calibration. The constant k=60 was validated across multiple TREC
tracks and consistently outperforms or matches weighted alternatives.

---

## Trade-offs Accepted

**Confidence not propagated:** A chunk ranked #1 with a very high cosine score vs. a chunk
ranked #1 with a marginal score will have identical RRF contributions. If downstream systems
need confidence-weighted fusion, revisit this decision and consider `score normalization + α-blend`.

**Two retrieval calls required:** Dense + sparse searches run in parallel via `asyncio.gather`,
but both must complete before RRF can run. This adds latency compared to single-mode retrieval.
Measured overhead is acceptable (< 50ms on local Qdrant).

**Qdrant-coupled:** The sparse vector search is implemented as named Qdrant vectors using
`SparseVectorParams(modifier=Modifier.IDF)`. This couples the BM25 implementation to Qdrant
rather than a generic BM25 library. The benefit: no separate index to maintain; Qdrant handles
persistence, replication, and scaling of both vector types.

---

## Alternatives Considered but Rejected

**`rank-bm25` in-memory index:** The `rank-bm25` package is already in dependencies.
Rejected because it requires loading the full corpus into worker memory, rebuilding on
each new document, and has no persistence across restarts. Qdrant sparse vectors solve
all three problems.

**SPLADE sparse vectors via FastEmbed:** `prithivida/Splade_PP_en_v1` was considered.
SPLADE produces dense sparse vectors with learned expansion. Rejected for initial release
because it requires a separate model download, adds GPU memory pressure alongside the
dense encoder, and complicates the embedding worker. BM25 with IDF weighting is a strong
and well-understood baseline.

---

## References

- Cormack, G.V., Clarke, C.L.A., and Buettcher, S. (2009). *Reciprocal rank fusion outperforms
  condorcet and individual rank learning methods.* SIGIR 2009.
- Qdrant hybrid search documentation: https://qdrant.tech/documentation/concepts/hybrid-queries/
- `services/query/main.py → _rrf_fuse()` — implementation
- `services/query/main.py → _hybrid_retrieve()` — full hybrid pipeline
