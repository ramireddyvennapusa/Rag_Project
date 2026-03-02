"""
generation/prompt_builder.py
-----------------------------
Builds a structured prompt from retrieved context and the user's question.

A well-crafted prompt is essential for getting accurate, grounded answers
from the Gemini API. This prompt instructs Gemini to:
  - Only use the provided context to answer.
  - Say "I don't know" when the context doesn't contain the answer.
  - Be concise and helpful.
"""

from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
_PROMPT_TEMPLATE = """\
You are a helpful AI assistant. Use ONLY the information provided in the
context below to answer the user's question. If the answer cannot be found
in the context, say: "I don't have enough information to answer that question."

Do NOT make up information or use knowledge outside the provided context.

=== CONTEXT ===
{context}
================

Question: {question}

Answer:"""


def build_prompt(context: str, question: str) -> str:
    """
    Construct the final prompt string to send to the Gemini API.

    Args:
        context  : Retrieved document chunks (already concatenated).
        question : The user's natural-language question.

    Returns:
        A formatted prompt string ready for the LLM.
    """
    if not context.strip():
        logger.warning(
            "Building prompt with empty context — Gemini may not find the answer."
        )

    prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
    logger.debug(f"Built prompt ({len(prompt)} chars).")
    return prompt
