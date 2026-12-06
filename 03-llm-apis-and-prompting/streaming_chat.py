import json
import os
import time

import httpx
from dotenv import load_dotenv

DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


def load_llm_config() -> tuple[str, str]:
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ValueError("LLM_BASE_URL and LLM_API_KEY must be set in .env")
    return base_url, api_key


def trim_history(messages: list[dict], max_turns: int = 4) -> list[dict]:
    """Keep the system message (if present) plus the last `max_turns` user/assistant pairs."""
    if max_turns <= 0:
        raise ValueError("max_turns must be positive")
    if not messages:
        return []

    has_system = messages[0].get("role") == "system"
    system_msgs = [messages[0]] if has_system else []
    conv = messages[1:] if has_system else messages
    return system_msgs + conv[-(max_turns * 2) :]


def stream_chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 256,
    timeout: float = 30.0,
    print_live: bool = True,
) -> dict:
    """Stream tokens from an OpenAI-compatible SSE endpoint and measure TTFT."""
    base_url, api_key = load_llm_config()
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    start = time.perf_counter()
    ttft_ms: float | None = None
    chunks = 0
    parts: list[str] = []

    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", url, headers=headers, json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[len("data:") :].strip()
                if raw == "[DONE]":
                    break

                event = json.loads(raw)
                delta = event["choices"][0].get("delta", {})
                token = delta.get("content")
                if not token:
                    continue

                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                chunks += 1
                parts.append(token)
                if print_live:
                    print(token, end="", flush=True)

    if print_live:
        print()

    total_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "text": "".join(parts),
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "chunks": chunks,
    }


if __name__ == "__main__":
    history: list[dict] = [
        {"role": "system", "content": "You are a concise AI engineering mentor."}
    ]

    for user_turn in [
        "In 2 short sentences, why does streaming improve chat UX?",
        "Now give one metric used to measure streaming responsiveness.",
    ]:
        history.append({"role": "user", "content": user_turn})
        window = trim_history(history, max_turns=4)
        print(f"\nUser: {user_turn}")
        print("Assistant: ", end="", flush=True)
        result = stream_chat(window)
        print(f"[TTFT: {result['ttft_ms']}ms | Total: {result['total_ms']}ms | Chunks: {result['chunks']}]")
        history.append({"role": "assistant", "content": result["text"]})

    print(f"\nTrimmed history check (max_turns=1): {len(trim_history(history, max_turns=1))} messages kept")
