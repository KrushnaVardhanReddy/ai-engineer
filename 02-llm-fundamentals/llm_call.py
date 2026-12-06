import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_counter import MODEL_PRICING, estimate_cost

DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def load_llm_config() -> tuple[str, str]:
    """Load LLM_BASE_URL and LLM_API_KEY from .env and validate they are set."""
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ValueError("LLM_BASE_URL and LLM_API_KEY must be set in .env")
    return base_url, api_key


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.RequestError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    reraise=True,
)
def _post_chat_completion(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()


def call_llm(
    prompt: str,
    system_prompt: str = "You are a concise AI engineering assistant.",
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 256,
    timeout: float = 30.0,
) -> dict:
    """Call an OpenAI-compatible chat completions endpoint with usage and cost logging."""
    if not prompt.strip():
        raise ValueError("prompt cannot be empty")
    if not (0.0 <= temperature <= 2.0):
        raise ValueError("temperature must be between 0.0 and 2.0")

    base_url, api_key = load_llm_config()
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    start = time.perf_counter()
    data = _post_chat_completion(url, headers, payload, timeout)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    choice = data["choices"][0]
    usage = data.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))

    cost_usd = 0.0
    if model in MODEL_PRICING:
        cost_usd = estimate_cost(prompt_tokens, completion_tokens, model)["total_cost_usd"]

    return {
        "text": choice["message"]["content"],
        "finish_reason": choice.get("finish_reason"),
        "model": data.get("model", model),
        "latency_ms": latency_ms,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens", prompt_tokens + completion_tokens)),
        },
        "estimated_cost_usd": cost_usd,
    }


if __name__ == "__main__":
    print("--- Basic LLM Call ---")
    res = call_llm("In 2 sentences, explain what a token is in an LLM.")
    print(f"Model:   {res['model']}")
    print(f"Latency: {res['latency_ms']}ms | Finish: {res['finish_reason']}")
    print(f"Usage:   {res['usage']} | Est. Cost: ${res['estimated_cost_usd']:.6f}")
    print(f"Answer:  {res['text']}\n")

    print("--- Temperature Comparison (0.0 vs 0.9) ---")
    creative_prompt = "Give one short metaphor for how embeddings work."
    for temp in (0.0, 0.9):
        out = call_llm(creative_prompt, temperature=temp, max_tokens=80)
        print(f"[temp={temp}] {out['text']}")
