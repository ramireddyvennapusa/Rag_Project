"""
main.py
-------
Online RAG query loop — the interactive entry point for the RAG agent.

Full flow for each question:
    1. Embed the user's query  (LOCAL – HuggingFace, no API)
    2. Similarity search in PostgreSQL/pgvector  (LOCAL)
    3. Build a structured prompt  (LOCAL)
    4. Send prompt to Gemini API  (EXTERNAL – only API call)
    5. Print the answer

Run:
    python main.py               # interactive CLI loop
    python main.py --once        # answer a single question then exit

Tip: Run `python add_data.py` first to populate the database.
"""

import sys
import io
import warnings

# Reconfigure stdout to UTF-8 so box-drawing / emoji chars render on Windows
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass  # already wrapped or no buffer (e.g. IDLE)

# Suppress the google.generativeai FutureWarning (deprecated lib)
warnings.filterwarnings("ignore", category=FutureWarning, module="google")

from config.settings import validate_settings
from retrieval.retriever import retrieve
from generation.prompt_builder import build_prompt
from generation.generator import generate_answer
from utils.logger import get_logger

logger = get_logger(__name__)


def answer_question(query: str, top_k: int = None) -> str:
    """
    Run the full RAG pipeline for a single query and return the answer.

    Args:
        query : The user's natural-language question.
        top_k : Override the number of chunks to retrieve (optional).

    Returns:
        The Gemini-generated answer string.
    """
    # Step 1 & 2: Embed query + retrieve context from DB
    context = retrieve(query, top_k=top_k)

    if not context:
        return (
            "⚠️  No relevant documents found in the database.\n"
            "Please run `python add_data.py` first to ingest your documents."
        )

    # Step 3: Build the structured prompt
    prompt = build_prompt(context=context, question=query)

    # Step 4: Generate answer via Gemini
    answer = generate_answer(prompt)

    return answer


def _print_banner():
    banner = """
+----------------------------------------------------------+
|        [RAG AI Agent]  (Gemini + pgvector)               |
|                                                          |
|  * Embeddings : HuggingFace (local, FREE)                |
|  * Vector DB  : PostgreSQL + pgvector                    |
|  * Generator  : Google Gemini API                        |
|                                                          |
|  Type your question and press Enter.                     |
|  Type  'exit'  or  'quit'  to stop.                      |
|  Type  'help'  for available commands.                   |
+----------------------------------------------------------+
"""
    print(banner)


def _print_help():
    help_text = """
Commands:
  exit / quit     – Exit the application
  clear           – Clear the terminal screen
  help            – Show this help message
  top <n>         – Set top-k retrieval (e.g. "top 3")

Just type any question to get an answer from your documents.
"""
    print(help_text)


def interactive_loop():
    """Run an interactive CLI question-answering loop."""
    _print_banner()
    top_k = None  # will use settings.TOP_K by default

    while True:
        try:
            query = input("\n>> Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! 👋")
            break

        if not query:
            continue

        # --- Built-in commands ---
        if query.lower() in ("exit", "quit"):
            print("Goodbye! 👋")
            break

        if query.lower() == "help":
            _print_help()
            continue

        if query.lower() == "clear":
            import os
            os.system("cls" if os.name == "nt" else "clear")
            _print_banner()
            continue

        if query.lower().startswith("top "):
            try:
                top_k = int(query.split()[1])
                print(f"✅ Top-k set to {top_k}.")
            except (IndexError, ValueError):
                print("❌ Usage: top <number>  (e.g. 'top 3')")
            continue

        # --- RAG pipeline ---
        print("\n[Thinking...]\n")
        try:
            answer = answer_question(query, top_k=top_k)
            print("-" * 60)
            print("[Answer]\n")
            print(answer)
            print("-" * 60)
        except Exception as e:
            logger.error(f"Error while processing query: {e}")
            print(f"\n❌ An error occurred: {e}")


def main():
    logger.info("Starting RAG agent...")

    # Validate that all required environment variables are set
    validate_settings()

    # Handle --once flag for non-interactive single-query mode
    if "--once" in sys.argv:
        idx = sys.argv.index("--once")
        if idx + 1 < len(sys.argv):
            query = " ".join(sys.argv[idx + 1:])
            print(f"\n🔍 Query: {query}\n")
            answer = answer_question(query)
            print("💡 Answer:\n")
            print(answer)
        else:
            print("Usage: python main.py --once <your question here>")
        return

    # Default: interactive loop
    interactive_loop()


if __name__ == "__main__":
    main()
