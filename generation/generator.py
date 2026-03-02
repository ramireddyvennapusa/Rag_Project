"""
generation/generator.py
------------------------
Sends the constructed prompt to the Gemini API and returns the answer.

This is the ONLY module in the project that makes an external API call.
All other processing (loading, splitting, embedding, retrieval) is local.

Model: gemini-1.5-flash (fast, generous free tier quota)
"""

import google.generativeai as genai

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configure the Gemini client once at module load time.
# ---------------------------------------------------------------------------
if not settings.GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY is not set. Please add it to your .env file."
    )

genai.configure(api_key=settings.GEMINI_API_KEY)

# Instantiate the model (lazy — no network call yet)
_gemini_model = genai.GenerativeModel(settings.GEMINI_MODEL)
logger.info(f"Gemini model ready: {settings.GEMINI_MODEL}")


def generate_answer(prompt: str) -> str:
    """
    Send a prompt to the Gemini API and return the generated text answer.

    Args:
        prompt : The fully constructed prompt (context + question).

    Returns:
        The model's text response as a string.

    Raises:
        google.api_core.exceptions.GoogleAPIError: On API failures.
    """
    logger.info("Sending prompt to Gemini API...")

    try:
        response = _gemini_model.generate_content(prompt)
        answer = response.text.strip()
        logger.info(f"Gemini response received ({len(answer)} chars).")
        return answer

    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        raise
