"""
add_data.py
-----------
Offline ingestion script.

Run this FIRST to populate your PostgreSQL database with document embeddings.
This script sets up the database schema (if not already done) and then
ingests all supported documents found in the `data/` directory.

Usage:
    python add_data.py                  # ingest all files in data/
    python add_data.py data/my_doc.pdf  # ingest a specific file

Supported formats: .txt, .pdf, .docx
"""

import sys
import os

from config.settings import validate_settings
from db.schema import create_schema
from ingestion.ingest_pipeline import ingest_file, ingest_directory
from utils.logger import get_logger

logger = get_logger(__name__)

# Default data directory (relative to project root)
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    logger.info("=" * 60)
    logger.info("RAG Project – Data Ingestion")
    logger.info("=" * 60)

    # Step 1: Validate environment variables
    try:
        validate_settings()
    except EnvironmentError as e:
        # DB_PASSWORD is needed; GEMINI_API_KEY is not needed for ingestion
        # but we validate both early to surface issues
        logger.warning(f"Settings warning (OK if only GEMINI_API_KEY missing): {e}")

    # Step 2: Ensure the database schema exists
    logger.info("Setting up database schema...")
    create_schema()

    # Step 3: Ingest documents
    if len(sys.argv) > 1:
        # User passed a specific file path as CLI argument
        file_path = sys.argv[1]
        logger.info(f"Target: single file — {file_path}")
        n = ingest_file(file_path)
        logger.info(f"Done! Ingested {n} chunks from '{file_path}'.")
    else:
        # Default: ingest everything in the data/ directory
        logger.info(f"Target: directory — {DEFAULT_DATA_DIR}")
        total = ingest_directory(DEFAULT_DATA_DIR)
        logger.info(f"Done! Total chunks stored: {total}")

    logger.info("Ingestion complete. You can now run main.py to query the agent.")


if __name__ == "__main__":
    main()
