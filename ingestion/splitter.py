"""
ingestion/splitter.py
---------------------
Text chunking / splitting utilities.

Strategy: character-based sliding window (overlapping chunks).
- CHUNK_SIZE    : maximum number of characters per chunk (from settings).
- CHUNK_OVERLAP : number of characters to overlap between adjacent chunks
                  so that context is not lost at chunk boundaries.

This mirrors LangChain's RecursiveCharacterTextSplitter logic but is
implemented here directly to keep the dependency optional.
"""

from typing import List

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def split_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[str]:
    """
    Split a long text string into overlapping chunks.

    Args:
        text         : The full document text to split.
        chunk_size   : Max characters per chunk. Defaults to settings.CHUNK_SIZE.
        chunk_overlap: Overlap characters between chunks. Defaults to settings.CHUNK_OVERLAP.

    Returns:
        A list of text chunk strings.
    """
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be zero or positive.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: List[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        # Only store non-empty chunks
        if chunk:
            chunks.append(chunk)

        # Slide forward: step = chunk_size - overlap
        step = chunk_size - chunk_overlap
        start += step

    logger.info(
        f"Split text into {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})."
    )
    return chunks
