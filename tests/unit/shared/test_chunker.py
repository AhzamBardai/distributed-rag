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


def test_empty_string_returns_empty_list() -> None:
    """Empty input must return empty list, not a list with one empty string."""
    assert chunk_text("", size=10, overlap=2) == []


def test_single_token_fits_one_chunk() -> None:
    """Single word must produce exactly one chunk."""
    assert chunk_text("hello", size=10, overlap=2) == ["hello"]


def test_text_shorter_than_chunk_size() -> None:
    """Text shorter than chunk_size must fit in a single chunk unchanged."""
    result = chunk_text("one two three", size=100, overlap=10)
    assert len(result) == 1
    assert result[0] == "one two three"


def test_no_words_lost() -> None:
    """Every word in the source must appear in at least one chunk."""
    source = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(source, size=10, overlap=3)
    all_words = " ".join(chunks).split()
    # Words appear multiple times due to overlap, but all source words must be present
    assert set(source.split()).issubset(set(all_words))
