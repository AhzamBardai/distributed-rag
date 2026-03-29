"""Constants for the Query Service."""

from enum import StrEnum


class RetrievalMode(StrEnum):
    """Selectable retrieval strategies for the ablation study.

    Switched at runtime via `retrieval_mode` request parameter —
    no code change required between experimental conditions.
    """

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class EmbeddingModel(StrEnum):
    ALL_MINILM_L6_V2 = "all-MiniLM-L6-v2"
    BGE_SMALL_EN = "BAAI/bge-small-en-v1.5"


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
