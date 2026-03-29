"""Pydantic-settings configuration for the LLM Proxy."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the LLM Proxy service."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    llm_timeout_seconds: int = 60
    # Prompt versioning: current/ symlink points to active prompt version directory
    prompts_dir: str = "prompts/current"

    service_name: str = "llm-proxy"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
