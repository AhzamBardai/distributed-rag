"""LLM Generation Service — loads versioned prompts, calls Groq, returns structured answer.

Prompt version is controlled by the prompts/current symlink. Callers can
override the version per request for A/B evaluation without redeploying.
"""
from __future__ import annotations

import time
from pathlib import Path

import groq as groq_sdk
import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.llm.settings import settings

log = structlog.get_logger(__name__)

# Module-level Groq client — lazy; patched in tests by overriding _groq_client
_groq_client: groq_sdk.Groq | None = None

# Prompts live under repo_root/prompts/; current/ is a symlink to the active version
_PROMPTS_BASE = Path(__file__).parents[2] / "prompts"

app = FastAPI(title="llm-service", version="0.1.0")


def _get_groq_client() -> groq_sdk.Groq:
    """Return Groq client, creating on first call.

    Lazy init so tests that patch _groq_client don't trigger a real API key check.
    """
    global _groq_client
    if _groq_client is None:
        _groq_client = groq_sdk.Groq(api_key=settings.groq_api_key)
    return _groq_client


class GenerateRequest(BaseModel):
    """LLM generation request with retrieved context and optional prompt version override."""

    query: str = Field(..., min_length=1)
    context_chunks: list[str] = Field(..., min_length=1, max_length=20)
    prompt_version: str | None = Field(
        default=None,
        description="Override prompt version (e.g. 'v1'). Defaults to 'current' symlink.",
    )


class GenerateResponse(BaseModel):
    """Structured LLM generation response with token usage for cost tracking."""

    answer: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _resolve_prompt_dir(version: str | None) -> Path:
    """Resolve prompt directory for a given version string.

    Args:
        version: Version string like 'v1', 'v2', or None to use current symlink.

    Returns:
        Absolute path to the prompt version directory.

    Raises:
        FileNotFoundError: If the resolved directory does not exist.
    """
    path = _PROMPTS_BASE / (version if version else "current")
    if not path.exists():
        raise FileNotFoundError(f"Prompt version not found: {path}")
    return path


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    """Load versioned prompts, build messages, call Groq, return structured response.

    Args:
        request: Query, context chunks, and optional prompt version override.

    Returns:
        GenerateResponse with answer, token counts, and latency.

    Raises:
        HTTPException: 400 if the requested prompt version directory does not exist.
    """
    start = time.perf_counter()

    try:
        version_dir = _resolve_prompt_dir(request.prompt_version)
        system_prompt = (version_dir / "rag_system.txt").read_text()
        user_template = (version_dir / "rag_user.txt").read_text()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    context = "\n\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(request.context_chunks))
    user_prompt = user_template.format(context=context, query=request.query)

    log.info(
        "llm.generate",
        query=request.query[:60],
        chunks=len(request.context_chunks),
        version=version_dir.name,
        service=settings.service_name,
    )

    client = _get_groq_client()
    completion = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        timeout=settings.llm_timeout_seconds,
    )

    answer = completion.choices[0].message.content or ""
    prompt_tokens = completion.usage.prompt_tokens if completion.usage else 0
    completion_tokens = completion.usage.completion_tokens if completion.usage else 0

    latency_ms = (time.perf_counter() - start) * 1000
    log.info(
        "llm.complete",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 2),
        service=settings.service_name,
    )

    return GenerateResponse(
        answer=answer,
        prompt_version=version_dir.name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": settings.service_name}
