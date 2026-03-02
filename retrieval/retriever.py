"""
retrieval/retriever.py
----------------------
Online retrieval: convert a user query to an embedding, then perform
cosine similarity search against stored document chunks.

Flow:
    User Query → embed_text() → similarity_search() → combined context string
"""

from typing import List, Tuple

from embeddings.embedding_model import embed_text
from db.operations import similarity_search
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def retrieve(query: str, top_k: int = None) -> str:
    """
    Retrieve the top-k most relevant text chunks for a given query.

    Args:
        query : The user's natural-language question.
        top_k : Number of chunks to retrieve. Defaults to settings.TOP_K.

    Returns:
        A single string that concatenates all retrieved chunks, separated
        by a divider line. This string becomes the "Context" in the prompt.
    """
    if top_k is None:
        top_k = settings.TOP_K

    logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:80]}...'")

    # Step 1: Embed the query locally (no API)
    query_embedding = embed_text(query)

    # Step 2: Search the database using cosine distance
    results: List[Tuple[int, str, float]] = similarity_search(
        query_embedding=query_embedding,
        top_k=top_k,
    )

    if not results:
        logger.warning("No results found in the database. Have you run ingestion?")
        return ""

    # Step 3: Concatenate retrieved chunks into a single context string
    separator = "\n" + "-" * 60 + "\n"
    context_parts = []
    for rank, (doc_id, content, distance) in enumerate(results, start=1):
        logger.debug(f"  Rank {rank}: id={doc_id}, distance={distance:.4f}")
        context_parts.append(f"[Chunk {rank}]\n{content}")

    context = separator.join(context_parts)
    logger.info(f"Retrieved {len(results)} chunks, total context length: {len(context)} chars.")
    return context
