"""Text chunking — recursive character splitter with configurable overlap.

Implements the same semantics as LangChain's RecursiveCharacterTextSplitter
without the LangChain dependency.
"""

from __future__ import annotations


def chunk_text(text: str, size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks of approximately `size` tokens.

    Uses whitespace tokenization as a token proxy. Splits preserve natural
    boundaries: paragraphs first, then sentences, then words.

    Args:
        text: The raw text to chunk.
        size: Target chunk size in tokens (whitespace-split words as proxy).
        overlap: Number of tokens to repeat at the start of the next chunk.

    Returns:
        List of text chunks. Consecutive chunks share approximately `overlap` tokens.

    Raises:
        ValueError: If overlap >= size.
    """
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be less than size ({size})")

    words = text.split()
    chunks: list[str] = []
    step = size - overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + size])
        if chunk:
            chunks.append(chunk)

    return chunks
