"""
ingestion/loader.py
-------------------
Document loaders for various file formats.

Supported formats (Bonus feature):
    .txt  – Plain text files
    .pdf  – PDF documents (requires pypdf)
    .docx – Microsoft Word documents (requires python-docx)

Usage:
    from ingestion.loader import load_document
    text = load_document("data/sample.txt")
"""

import os
from utils.logger import get_logger

logger = get_logger(__name__)


def load_txt(file_path: str) -> str:
    """Load a plain text file and return its content as a string."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    logger.info(f"Loaded TXT file: {file_path} ({len(text)} chars)")
    return text


def load_pdf(file_path: str) -> str:
    """
    Load a PDF file and return all pages concatenated as a string.
    Requires: pypdf
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError(
            "pypdf is required for PDF support. Install it with: pip install pypdf"
        )

    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages)
    logger.info(f"Loaded PDF file: {file_path} ({len(reader.pages)} pages, {len(text)} chars)")
    return text


def load_docx(file_path: str) -> str:
    """
    Load a DOCX file and return all paragraphs as a single string.
    Requires: python-docx
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX support. Install it with: pip install python-docx"
        )

    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    text = "\n".join(paragraphs)
    logger.info(f"Loaded DOCX file: {file_path} ({len(paragraphs)} paragraphs, {len(text)} chars)")
    return text


def load_document(file_path: str) -> str:
    """
    Auto-detect file format from extension and load the document.

    Args:
        file_path : Absolute or relative path to the document.

    Returns:
        The full text content of the document as a single string.

    Raises:
        FileNotFoundError : If the file does not exist.
        ValueError        : If the file extension is not supported.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    loaders = {
        ".txt":  load_txt,
        ".pdf":  load_pdf,
        ".docx": load_docx,
    }

    if ext not in loaders:
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types: {list(loaders.keys())}"
        )

    return loaders[ext](file_path)
