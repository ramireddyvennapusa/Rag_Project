"""
embeddings/embedding_model.py
------------------------------
Local embedding model wrapper using HuggingFace sentence-transformers.

Key design decisions:
- Uses sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, fast & free).
- Model is loaded ONCE as a module-level singleton to avoid repeated
  expensive downloads/initialisation across calls.
- No API calls are made - everything runs locally on CPU/GPU.
"""

from typing import List, Union

from sentence_transformers import SentenceTransformer

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Singleton: load the model once when this module is first imported.
# ---------------------------------------------------------------------------
logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
_model = SentenceTransformer(settings.EMBEDDING_MODEL)
logger.info("Embedding model loaded successfully.")


def embed_text(text: str) -> List[float]:
    """
    Generate an embedding for a single string.

    Args:
        text : The input text to embed.

    Returns:
        A list of 384 floats representing the text embedding.
    """
    embedding = _model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a batch of strings.

    Batching is more efficient than calling embed_text() in a loop
    because the model can parallelise computation internally.

    Args:
        texts : A list of strings to embed.

    Returns:
        A list of embeddings, one per input string.
    """
    logger.info(f"Embedding batch of {len(texts)} text chunks...")
    embeddings = _model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    logger.info("Batch embedding complete.")
    return [emb.tolist() for emb in embeddings]
