"""
config/settings.py
------------------
Central configuration module for the RAG project.

Reads all settings from the .env file using python-dotenv and
exposes them as typed Python variables throughout the project.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file in the project root
load_dotenv()

# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ---------------------------------------------------------------------------
# PostgreSQL connection settings
# ---------------------------------------------------------------------------
DB_NAME: str     = os.getenv("DB_NAME",     "rag_db")
DB_USER: str     = os.getenv("DB_USER",     "postgres")
DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
DB_HOST: str     = os.getenv("DB_HOST",     "localhost")
DB_PORT: int     = int(os.getenv("DB_PORT", "5432"))

# ---------------------------------------------------------------------------
# Embedding model (local HuggingFace, no API calls)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM: int = 384   # Dimension produced by all-MiniLM-L6-v2

# ---------------------------------------------------------------------------
# Text chunking parameters
# ---------------------------------------------------------------------------
CHUNK_SIZE: int    = int(os.getenv("CHUNK_SIZE",    "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# ---------------------------------------------------------------------------
# Retrieval parameters
# ---------------------------------------------------------------------------
TOP_K: int = int(os.getenv("TOP_K", "5"))

# ---------------------------------------------------------------------------
# Gemini generation model
# ---------------------------------------------------------------------------
GEMINI_MODEL: str = "gemini-2.0-flash-lite"


def validate_settings() -> None:
    """
    Validate that required settings are present.
    Call this at application start-up to fail early with a helpful message.
    """
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not DB_PASSWORD:
        missing.append("DB_PASSWORD")

    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Please check your .env file."
        )
