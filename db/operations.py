"""
db/operations.py
----------------
All database read/write operations for the RAG project.

Functions:
    insert_document  – Store a single text chunk + its embedding.
    similarity_search – Find top-k chunks most similar to a query embedding.
    clear_documents   – (utility) Delete all rows from the documents table.
"""

from typing import List, Tuple

import psycopg2.extras

from db.connection import get_connection
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def insert_document(content: str, embedding: List[float]) -> None:
    """
    Insert a text chunk and its embedding vector into the documents table.

    Args:
        content   : The plain-text chunk to store.
        embedding : A list of 384 floats representing the chunk's embedding.
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO documents (content, embedding) VALUES (%s, %s::vector);",
                    (content, embedding)
                )
        logger.debug(f"Inserted document chunk ({len(content)} chars).")
    finally:
        conn.close()


def similarity_search(
    query_embedding: List[float],
    top_k: int = None,
) -> List[Tuple[int, str, float]]:
    """
    Find the top-k most similar documents using cosine distance (<=>).

    Args:
        query_embedding : The query's embedding vector (384 floats).
        top_k           : Number of results to return.
                          Defaults to settings.TOP_K.

    Returns:
        A list of (id, content, distance) tuples, sorted by similarity
        (lowest distance = most similar).
    """
    if top_k is None:
        top_k = settings.TOP_K

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, (embedding <=> %s::vector) AS distance
                FROM documents
                ORDER BY distance ASC
                LIMIT %s;
                """,
                (query_embedding, top_k),
            )
            results = cur.fetchall()

        logger.debug(f"Similarity search returned {len(results)} results.")
        return results   # list of (id, content, distance)
    finally:
        conn.close()


def clear_documents() -> None:
    """
    Delete ALL rows from the documents table.
    Useful for re-ingesting from scratch without dropping the schema.
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents;")
        logger.warning("All documents cleared from the database.")
    finally:
        conn.close()
