"""Unit tests for the LLM Service.

Groq SDK calls are fully mocked — no API key or network required.
Tests verify: structured response, token counts, prompt version override,
missing version returns 400, health check.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from services.llm.main import app

_client = TestClient(app)


@pytest.fixture
def mock_groq() -> MagicMock:
    """Realistic Groq completion response mock."""
    usage = MagicMock()
    usage.prompt_tokens = 120
    usage.completion_tokens = 25
    msg = MagicMock()
    msg.content = "A message broker decouples producers from consumers."
    choice = MagicMock()
    choice.message = msg
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage = usage
    client = MagicMock()
    client.chat.completions.create.return_value = completion
    return client


def test_health() -> None:
    """Liveness probe must return 200 with no external dependencies."""
    response = _client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_generate_returns_structured_response(mock_groq: MagicMock) -> None:
    """POST /generate must return answer, token counts, and latency."""
    with patch("services.llm.main._groq_client", mock_groq):
        response = _client.post(
            "/generate",
            json={
                "query": "What is a message broker?",
                "context_chunks": ["Kafka is a distributed message broker."],
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert "broker" in body["answer"].lower()
    assert body["prompt_tokens"] == 120
    assert body["completion_tokens"] == 25
    assert body["latency_ms"] > 0
    assert body["prompt_version"] in ("current", "v2")  # current symlink -> v2


def test_prompt_version_override_v1(mock_groq: MagicMock) -> None:
    """Explicit prompt_version='v1' must use v1 prompts and return version='v1'."""
    with patch("services.llm.main._groq_client", mock_groq):
        response = _client.post(
            "/generate",
            json={
                "query": "test question",
                "context_chunks": ["some context text"],
                "prompt_version": "v1",
            },
        )
    assert response.status_code == 200
    assert response.json()["prompt_version"] == "v1"


def test_missing_prompt_version_returns_400(mock_groq: MagicMock) -> None:
    """Non-existent prompt version must return 400 Bad Request, not 500."""
    with patch("services.llm.main._groq_client", mock_groq):
        response = _client.post(
            "/generate",
            json={
                "query": "test",
                "context_chunks": ["context"],
                "prompt_version": "v999",
            },
        )
    assert response.status_code == 400
    assert "not found" in response.json()["detail"].lower()


def test_groq_called_with_both_prompt_roles(mock_groq: MagicMock) -> None:
    """Groq must be called with a system message and a user message."""
    with patch("services.llm.main._groq_client", mock_groq):
        _client.post(
            "/generate",
            json={"query": "test", "context_chunks": ["ctx"]},
        )
    call_kwargs = mock_groq.chat.completions.create.call_args
    messages = (
        call_kwargs.kwargs.get("messages")
        or (call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs["messages"])
    )
    roles = [m["role"] for m in messages]
    assert "system" in roles
    assert "user" in roles


def test_empty_query_rejected() -> None:
    """Empty query string must be rejected by Pydantic validation (422)."""
    response = _client.post(
        "/generate",
        json={"query": "", "context_chunks": ["ctx"]},
    )
    assert response.status_code == 422


def test_empty_context_chunks_rejected() -> None:
    """Empty context_chunks list must be rejected (422)."""
    response = _client.post(
        "/generate",
        json={"query": "test", "context_chunks": []},
    )
    assert response.status_code == 422
