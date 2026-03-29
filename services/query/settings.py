"""Pydantic-settings configuration for the Query Service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the Query Service."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    redis_url: str = "redis://localhost:6379/0"
    query_cache_ttl_seconds: int = 300

    embedding_model: str = "all-MiniLM-L6-v2"
    default_top_k: int = 10
    default_rerank_top_n: int = 3
    # Default to hybrid; ablation study switches this at runtime via request param
    default_retrieval_mode: str = "hybrid"

    llm_base_url: str = "http://localhost:8003"
    llm_timeout_seconds: int = 60

    service_name: str = "query-service"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
