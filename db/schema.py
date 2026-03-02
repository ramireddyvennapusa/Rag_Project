"""
db/schema.py
------------
Creates the database schema required for the RAG project.

This module:
1. Enables the pgvector extension (must be installed in PostgreSQL).
2. Creates the `documents` table with a VECTOR(384) column for embeddings.

Run this once before ingesting any documents.
"""

from db.connection import get_connection
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def create_schema() -> None:
    """
    Enable pgvector and create the documents table if it doesn't exist.

    Table structure:
        id        SERIAL PRIMARY KEY   – auto-incremented row ID
        content   TEXT                 – the original text chunk
        embedding VECTOR(384)          – 384-dim embedding from MiniLM
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # Step 1: Enable the pgvector extension
                logger.info("Enabling pgvector extension...")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                # Step 2: Create the documents table
                logger.info("Creating 'documents' table...")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id        SERIAL PRIMARY KEY,
                        content   TEXT        NOT NULL,
                        embedding VECTOR({settings.EMBEDDING_DIM}) NOT NULL
                    );
                """)

                logger.info("Schema creation complete.")
    finally:
        conn.close()


def reset_schema() -> None:
    """
    DROP and recreate the documents table.

    Use this when the embedding dimension has changed (e.g. switching models)
    so that the stored vectors are incompatible with new queries.
    WARNING: this deletes ALL existing document data.
    """
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                logger.warning("Dropping existing 'documents' table (all data will be lost)...")
                cur.execute("DROP TABLE IF EXISTS documents;")
                logger.info("Enabling pgvector extension...")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                logger.info(f"Recreating 'documents' table with VECTOR({settings.EMBEDDING_DIM})...")
                cur.execute(f"""
                    CREATE TABLE documents (
                        id        SERIAL PRIMARY KEY,
                        content   TEXT        NOT NULL,
                        embedding VECTOR({settings.EMBEDDING_DIM}) NOT NULL
                    );
                """)
                logger.info("Schema reset complete.")
    finally:
        conn.close()


if __name__ == "__main__":
    import sys
    if "--reset" in sys.argv:
        reset_schema()
    else:
        create_schema()
