"""Document ingestion using langchain-paperpilot (with plain-text fallback) + chunking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str


def validate_extracted_text(text: str, min_readable_ratio: float = 0.7) -> str:
    """Ensure extracted text is non-empty and readable (rejects garbage/corrupted output)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Extracted text is empty (no text found or corrupted file).")
    readable = sum(1 for ch in stripped if ch.isalnum() or ch.isspace() or ch in ".,;:!?-'\"()[]")
    if (readable / len(stripped)) < min_readable_ratio:
        raise ValueError("Extracted text appears unreadable or corrupted.")
    return stripped


def load_document(path: str) -> str:
    """Load a document using langchain-paperpilot if installed, else read as UTF-8 text."""
    try:
        from langchain_paperpilot import PaperPilotLoader  # type: ignore

        docs = PaperPilotLoader(path).load()
        raw = "\n\n".join(d.page_content for d in docs)
    except ImportError:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    return validate_extracted_text(raw)


def chunk_text(text: str, doc_id: str, chunk_size: int = 300, overlap: int = 50) -> list[DocumentChunk]:
    """Split text into overlapping chunks with citation IDs."""
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(DocumentChunk(chunk_id=f"{doc_id}#c{idx}", doc_id=doc_id, text=text[start:end].strip()))
        if end == len(text):
            break
        start = end - overlap
        idx += 1
    return chunks
