"""Pydantic-settings configuration for the Embedding Worker."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the Embedding Worker service."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_documents: str = "documents.raw"
    kafka_consumer_group: str = "embedding-workers"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    redis_url: str = "redis://localhost:6379/0"

    # Chunking — configurable for ablation study
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Model referenced via EmbeddingModel enum in constants.py — never a bare string
    embedding_model: str = "all-MiniLM-L6-v2"

    service_name: str = "embedding-worker"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
