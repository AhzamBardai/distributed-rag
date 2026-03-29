"""LLM Generation Service — loads versioned prompts, calls LLM, returns answer."""
from __future__ import annotations

import time
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.llm.settings import Settings

log = structlog.get_logger(__name__)
settings = Settings()
app = FastAPI(title="llm-service", version="0.1.0")

# Prompt version is a symlink: prompts/current -> prompts/v2
_PROMPTS_DIR = Path(__file__).parents[2] / "prompts" / "current"


def _load_prompt(name: str) -> str:
    """Load prompt text from versioned directory. Fails loudly if missing."""
    path = _PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text()


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1)
    context_chunks: list[str] = Field(..., min_items=1, max_items=20)
    prompt_version: str | None = Field(
        default=None,
        description="Override prompt version (e.g. 'v1'). Defaults to 'current' symlink.",
    )


class GenerateResponse(BaseModel):
    answer: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    start = time.perf_counter()

    # Allow A/B overriding prompt version for evaluation without redeploying
    prompts_base = _PROMPTS_DIR.parent
    version_dir = (
        prompts_base / request.prompt_version
        if request.prompt_version
        else _PROMPTS_DIR
    )
    try:
        system_prompt = (version_dir / "rag_system.txt").read_text()
        user_template = (version_dir / "rag_user.txt").read_text()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    context = "\n\n".join(f"[{i+1}] {chunk}" for i, chunk in enumerate(request.context_chunks))
    user_prompt = user_template.format(context=context, query=request.query)

    log.info(
        "llm.generate",
        query=request.query[:60],
        chunks=len(request.context_chunks),
        version=version_dir.name,
    )

    # TODO: call LLM (Groq/OpenAI) with system_prompt + user_prompt
    # Capture prompt_tokens and completion_tokens from API response
    answer = "TODO: LLM response"
    prompt_tokens = 0
    completion_tokens = 0

    latency_ms = (time.perf_counter() - start) * 1000
    return GenerateResponse(
        answer=answer,
        prompt_version=version_dir.name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
