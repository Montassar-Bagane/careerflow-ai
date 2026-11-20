"""
PDF & DOCX parser — extracts text from uploaded resume files.
"""

from __future__ import annotations

from pathlib import Path


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract text from a PDF file using PyMuPDF."""
    import pymupdf

    text_parts: list[str] = []
    with pymupdf.open(str(file_path)) as doc:
        for page in doc:
            text_parts.append(page.get_text())

    return "\n".join(text_parts).strip()


def extract_text_from_docx(file_path: str | Path) -> str:
    """Extract text from a DOCX file using python-docx."""
    from docx import Document

    doc = Document(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_text_from_bytes(content: bytes, filename: str) -> str:
    """Extract text from file bytes (for uploaded files).

    Args:
        content: Raw file bytes.
        filename: Original filename (used to detect format).

    Returns:
        Extracted text string.
    """
    import tempfile

    suffix = Path(filename).suffix.lower()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            return extract_text_from_pdf(tmp_path)
        elif suffix in (".docx", ".doc"):
            return extract_text_from_docx(tmp_path)
        else:
            # Try to read as plain text
            return content.decode("utf-8", errors="replace")
    finally:
        Path(tmp_path).unlink(missing_ok=True)
