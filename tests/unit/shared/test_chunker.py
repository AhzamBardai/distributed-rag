"""Property-based tests for the text chunker.

Tests chunk overlap invariants without any I/O dependencies.
"""

from __future__ import annotations

import pytest

from services.embedding.chunker import chunk_text


def test_chunks_are_non_empty() -> None:
    chunks = chunk_text("hello world foo bar baz", size=3, overlap=1)
    assert all(len(c) > 0 for c in chunks)


def test_chunk_overlap_invariant() -> None:
    """Consecutive chunks must share exactly `overlap` tokens."""
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, size=20, overlap=5)
    assert len(chunks) > 1
    for i in range(len(chunks) - 1):
        tail_words = chunks[i].split()[-5:]
        head_words = chunks[i + 1].split()[:5]
        assert tail_words == head_words


def test_overlap_must_be_less_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("some text", size=10, overlap=10)
