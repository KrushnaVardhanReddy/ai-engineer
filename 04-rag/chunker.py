import re


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose a clean split index <= max_end, preferring paragraph/sentence/word boundaries."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_cut = max(1, len(window) // 2)

    for sep in ("\n\n", ". ", "? ", "! ", "\n", " "):
        idx = window.rfind(sep)
        if idx >= min_cut:
            return start + idx + len(sep)
    return max_end


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 300,
    overlap: int = 50,
    source: str = "",
) -> list[dict]:
    """Split text into overlapping, boundary-aware chunks with citation metadata."""
    if not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = re.sub(r"[ \t]+", " ", text.strip())
    if not cleaned:
        return []

    chunks: list[dict] = []
    start = 0
    idx = 0

    while start < len(cleaned):
        end = _find_split_end(cleaned, start, start + chunk_size)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}#c{idx}",
                    "doc_id": doc_id,
                    "source": source or doc_id,
                    "start_char": start,
                    "end_char": end,
                    "char_count": len(piece),
                    "text": piece,
                }
            )
            idx += 1

        if end >= len(cleaned):
            break
        next_start = max(start + 1, end - overlap)
        # Snap forward to a word boundary so overlapped chunks don't begin mid-word
        if next_start > 0 and cleaned[next_start - 1] not in (" ", "\n"):
            space_idx = cleaned.find(" ", next_start, end)
            if space_idx != -1:
                next_start = space_idx + 1
        start = next_start

    return chunks


if __name__ == "__main__":
    sample_doc = (
        "Authentication Runbook.\n\n"
        "If users encounter ERR_4092 during SSO login, the SAML signing certificate has likely expired. "
        "Open Admin > SSO > Certificates, upload the new IdP metadata XML, and clear the Redis session cache. "
        "Do not disable MFA enforcement while rotating certificates.\n\n"
        "For rate-limit errors (HTTP 429) on the token endpoint, inspect the gateway burst quota and "
        "verify clients use exponential backoff with jitter."
    )

    result = chunk_text(sample_doc, doc_id="auth_runbook", chunk_size=180, overlap=40, source="runbooks/auth.md")
    print(f"Generated {len(result)} chunks:")
    for chunk in result:
        print(f"- {chunk['chunk_id']} ({chunk['char_count']} chars, [{chunk['start_char']}:{chunk['end_char']}])")
        print(f"  {chunk['text']}\n")
