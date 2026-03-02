"""
ingestion/ingest_pipeline.py
-----------------------------
Orchestrates the full offline ingestion pipeline:

    Documents  →  Load  →  Split  →  Embed (LOCAL)  →  Store in PostgreSQL

Usage:
    from ingestion.ingest_pipeline import ingest_file, ingest_directory

    # Ingest a single file
    ingest_file("data/sample.txt")

    # Ingest all supported files in a directory
    ingest_directory("data/")
"""

import os
from typing import Optional

from ingestion.loader import load_document
from ingestion.splitter import split_text
from embeddings.embedding_model import embed_texts
from db.operations import insert_document
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# File extensions supported by the loader
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def ingest_file(
    file_path: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> int:
    """
    Run the full ingestion pipeline for a single document.

    Args:
        file_path     : Path to the document to ingest.
        chunk_size    : Override CHUNK_SIZE from settings (optional).
        chunk_overlap : Override CHUNK_OVERLAP from settings (optional).

    Returns:
        The number of chunks stored in the database.
    """
    logger.info(f"=== Ingesting: {file_path} ===")

    # --- Step 1: Load ---
    logger.info("Step 1/3: Loading document...")
    text = load_document(file_path)

    if not text.strip():
        logger.warning(f"File '{file_path}' appears to be empty. Skipping.")
        return 0

    # --- Step 2: Split ---
    logger.info("Step 2/3: Splitting into chunks...")
    chunks = split_text(
        text,
        chunk_size=chunk_size or settings.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or settings.CHUNK_OVERLAP,
    )

    if not chunks:
        logger.warning("No chunks produced. Skipping.")
        return 0

    # --- Step 3: Embed (local, no API) ---
    logger.info("Step 3/3: Generating embeddings locally...")
    embeddings = embed_texts(chunks)

    # --- Step 4: Store in PostgreSQL ---
    logger.info(f"Storing {len(chunks)} chunks in the database...")
    for chunk, embedding in zip(chunks, embeddings):
        insert_document(content=chunk, embedding=embedding)

    logger.info(f"[OK] Ingested {len(chunks)} chunks from '{file_path}'.")
    return len(chunks)


def ingest_directory(
    directory: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> int:
    """
    Ingest all supported documents in a directory (non-recursive).

    Args:
        directory     : Path to the directory containing documents.
        chunk_size    : Override CHUNK_SIZE from settings (optional).
        chunk_overlap : Override CHUNK_OVERLAP from settings (optional).

    Returns:
        Total number of chunks stored across all files.
    """
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"Not a directory: {directory}")

    total_chunks = 0
    files_processed = 0

    for filename in os.listdir(directory):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            logger.debug(f"Skipping unsupported file: {filename}")
            continue

        file_path = os.path.join(directory, filename)
        try:
            n = ingest_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            total_chunks += n
            files_processed += 1
        except Exception as e:
            logger.error(f"Failed to ingest '{filename}': {e}")

    logger.info(
        f"Directory ingestion complete. "
        f"Files processed: {files_processed}, total chunks: {total_chunks}."
    )
    return total_chunks
