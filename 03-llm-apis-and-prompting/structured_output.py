import json
import os
import re

import httpx
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
ALLOWED_CATEGORIES = {"billing", "bug", "feature_request", "account"}
ALLOWED_PRIORITIES = {"low", "medium", "high", "urgent"}

SYSTEM_PROMPT = """You extract structured support ticket JSON from raw user messages.
Return ONLY valid JSON with these exact keys:
- "category": one of ["billing", "bug", "feature_request", "account"]
- "priority": one of ["low", "medium", "high", "urgent"]
- "summary": concise string (<= 120 chars)
- "action_items": non-empty array of short imperative strings

Example input: "I was charged twice for my Pro plan this month."
Example output: {"category": "billing", "priority": "high", "summary": "Customer was double-charged for Pro plan.", "action_items": ["Verify duplicate charge in billing ledger", "Issue refund for extra charge"]}"""


def load_llm_config() -> tuple[str, str]:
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
def _chat(messages: list[dict], model: str, timeout: float = 30.0) -> str:
    base_url, api_key = load_llm_config()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 300},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def parse_and_validate_ticket(raw_output: str) -> dict:
    """Strip optional markdown fences, parse JSON, and validate ticket schema."""
    cleaned = raw_output.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e

    if not isinstance(data, dict):
        raise ValueError("Output must be a JSON object")

    required = {"category", "priority", "summary", "action_items"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Missing keys: {sorted(missing)}")

    if data["category"] not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category '{data['category']}'; expected one of {sorted(ALLOWED_CATEGORIES)}")
    if data["priority"] not in ALLOWED_PRIORITIES:
        raise ValueError(f"Invalid priority '{data['priority']}'; expected one of {sorted(ALLOWED_PRIORITIES)}")

    summary = data["summary"]
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 120:
        raise ValueError("summary must be a non-empty string <= 120 chars")

    items = data["action_items"]
    if not isinstance(items, list) or not items or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("action_items must be a non-empty list of non-empty strings")

    return {
        "category": data["category"],
        "priority": data["priority"],
        "summary": summary.strip(),
        "action_items": [x.strip() for x in items],
    }


def extract_ticket(raw_text: str, model: str = DEFAULT_MODEL, max_retries: int = 2) -> dict:
    """Extract a schema-validated support ticket, feeding validation errors back on retry."""
    if not raw_text.strip():
        raise ValueError("raw_text cannot be empty")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": raw_text},
    ]

    last_error = ""
    for attempt in range(max_retries + 1):
        reply = _chat(messages, model=model)
        try:
            return parse_and_validate_ticket(reply)
        except ValueError as err:
            last_error = str(err)
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your JSON failed validation: {last_error}. Return ONLY corrected valid JSON.",
                    }
                )

    raise ValueError(f"Failed to produce valid structured output after {max_retries + 1} attempts: {last_error}")


if __name__ == "__main__":
    # Offline unit check for parser/validator (handles markdown fences and rejects bad enums)
    fenced = '```json\n{"category":"bug","priority":"high","summary":"Login button freezes","action_items":["Check auth logs"]}\n```'
    print("Validator test:", parse_and_validate_ticket(fenced))

    samples = [
        "URGENT: Checkout fails with HTTP 502 for EU customers since 09:00 UTC! Please fix ASAP.",
        "Could you add dark mode to the analytics dashboard next quarter?",
    ]
    for sample in samples:
        print(f"\nInput: {sample}")
        print("Extracted:", json.dumps(extract_ticket(sample), indent=2))
