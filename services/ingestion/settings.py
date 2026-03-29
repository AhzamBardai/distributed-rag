"""Pydantic-settings configuration for the Ingestion API."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the Ingestion API.

    Values are read from environment variables. Defaults are suitable for
    local Docker Compose development.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_documents: str = "documents.raw"

    redis_url: str = "redis://localhost:6379/0"

    service_name: str = "ingestion-api"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
