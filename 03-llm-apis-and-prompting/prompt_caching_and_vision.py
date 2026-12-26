"""Prompt caching layout (prefix-first) and base64 vision payload construction.

Run offline with mocked responses by default:
    python3 03-llm-apis-and-prompting/prompt_caching_and_vision.py
"""

from __future__ import annotations

import base64
from dataclasses import dataclass


# Tiny 1x1 PNG (valid base64) so the script runs without external image files.
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@dataclass(frozen=True)
class CacheMetrics:
    prompt_tokens: int
    cached_tokens: int
    uncached_tokens: int


def build_prefix_cached_messages(
    system_instructions: str,
    static_kb: str,
    user_query: str,
    image_b64: str | None = None,
) -> list[dict]:
    """Place static instructions and knowledge base first for prefix cache hits."""
    system_block = {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": f"{system_instructions}\n\n<knowledge_base>\n{static_kb}\n</knowledge_base>",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }

    user_content: list[dict] = [{"type": "text", "text": user_query}]
    if image_b64:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            }
        )

    return [system_block, {"role": "user", "content": user_content}]


def mock_llm_call(messages: list[dict], cache_warm: bool) -> tuple[str, CacheMetrics]:
    """Simulate token accounting for cold vs warm prefix cache."""
    static_text = messages[0]["content"][0]["text"]
    dynamic_text = messages[1]["content"][0]["text"]
    static_tokens = len(static_text.split())
    dynamic_tokens = len(dynamic_text.split())
    has_image = len(messages[1]["content"]) > 1
    image_tokens = 85 if has_image else 0

    total = static_tokens + dynamic_tokens + image_tokens
    cached = static_tokens if cache_warm else 0
    return (
        f"[mock response] Processed query ({'with image' if has_image else 'text-only'}).",
        CacheMetrics(
            prompt_tokens=total,
            cached_tokens=cached,
            uncached_tokens=total - cached,
        ),
    )


def main() -> None:
    system_instructions = "You are a concise incident-triage assistant."
    static_kb = " ".join(f"runbook_rule_{i}" for i in range(1, 51))

    # Validate base64 round-trip
    raw_bytes = base64.b64decode(TINY_PNG_B64)
    encoded_b64 = base64.b64encode(raw_bytes).decode("ascii")

    for turn, (query, warm) in enumerate(
        [("Summarize this dashboard screenshot.", False), ("What is the severity?", True)],
        start=1,
    ):
        payload = build_prefix_cached_messages(
            system_instructions=system_instructions,
            static_kb=static_kb,
            user_query=query,
            image_b64=encoded_b64 if turn == 1 else None,
        )
        reply, metrics = mock_llm_call(payload, cache_warm=warm)
        print(f"Turn {turn}: {reply}")
        print(f"  Metrics: {metrics}")


if __name__ == "__main__":
    main()
