"""Pydantic-settings configuration for the LLM Service."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the LLM Service.

    Uses Groq cloud API for fast, cheap inference. Prompt versioning
    via prompts/current symlink allows A/B testing without redeployment.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "llama3-8b-8192"
    llm_timeout_seconds: int = 60
    prompts_dir: str = "prompts/current"

    service_name: str = "llm-service"
    log_level: str = "INFO"
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


settings = Settings()
