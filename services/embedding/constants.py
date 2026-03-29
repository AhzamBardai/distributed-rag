"""Constants for the Embedding Worker."""

from enum import StrEnum


class EmbeddingModel(StrEnum):
    """Supported embedding models. Reference these — never bare strings."""

    ALL_MINILM_L6_V2 = "all-MiniLM-L6-v2"
    BGE_SMALL_EN = "BAAI/bge-small-en-v1.5"


class KafkaTopic(StrEnum):
    DOCUMENTS_RAW = "documents.raw"


QDRANT_VECTOR_SIZE = 384  # all-MiniLM-L6-v2 output dimension
QDRANT_DISTANCE = "Cosine"
