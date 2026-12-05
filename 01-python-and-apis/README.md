# Module 01: Python Functions & Resilient API Clients

**Duration:** 3 Days (Days 1–3 · Dec 5 – Dec 7, 2026)  
**Goal:** Build production-style Python utilities and API clients that handle real-world failures (timeouts, rate limits, bad payloads, concurrency limits)—the exact foundation every LLM/RAG service relies on.

---

## Quick Theory (The 20%)

1. **Typed Functions & Validation:**
   - Use type hints (`def fetch_user(user_id: int) -> dict:`) and explicit validation (`ValueError`) at system boundaries so bad data fails fast instead of causing mysterious bugs downstream.
2. **Resilient HTTP Calls:**
   - External APIs (especially LLM APIs) **will** fail: network blips, `429 Too Many Requests`, `502/503` server errors, and slow responses.
   - Always set explicit **timeouts**, **retry only transient errors** (`429`, `5xx`, timeouts) with **exponential backoff**, and **never retry `400/401/403`**.
3. **Controlled Concurrency:**
   - Sequential API calls are too slow for batch jobs (e.g., embedding 100 docs).
   - Unbounded `asyncio.gather()` will get you rate-limited (`429`). Use `asyncio.Semaphore(N)` to cap concurrent in-flight requests.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): LLM Config & Input Batch Validator (`validator.py`)
**Real Use Case:** Before sending user inputs to an LLM API, production services validate config parameters and sanitize/filter inputs to avoid wasted tokens and runtime crashes.
- Write `validate_config(config: dict) -> dict`:
  - Must require `model` (non-empty `str`) and `api_key` (non-empty `str`).
  - `temperature` (optional, default `0.7`) must be `0.0 <= temperature <= 2.0`.
  - `max_tokens` (optional, default `512`) must be a positive `int`.
  - Raise `ValueError` with a clear message on any invalid field.
- Write `prepare_prompts(raw_inputs: list[str], max_chars: int = 500) -> dict`:
  - Strip whitespace, drop empty strings, and separate valid prompts from oversized ones (`len > max_chars`).
  - Return `{"valid": [...], "rejected": [...], "total_chars": int}`.
- **Done when:** Running `python validator.py` tests both valid and invalid configs/inputs and prints clean results.

### Task 2 (Intermediate): Resilient API Client with Exponential Backoff (`api_client.py`)
**Real Use Case:** Calling an external API (like OpenAI/Gemini or a microservice) reliably when networks hiccup or rate limits hit.
- Install `httpx` and `python-dotenv`.
- Write `fetch_with_retry(url: str, max_retries: int = 3, timeout: float = 5.0) -> dict`:
  - Measure and log request latency (in ms).
  - Retry **only** on timeouts, network errors, `429`, or `5xx` status codes using exponential backoff (`1s`, `2s`, `4s` + small random jitter).
  - Fail immediately (no retry) on `400`, `401`, `404`.
- Test against a real API (e.g., `https://api.github.com/repos/openai/openai-python`) **and** a failing endpoint (e.g., `https://httpbin.org/status/503` or `https://httpbin.org/delay/10`) to verify retries and timeouts actually work.
- **Done when:** `503` / timeout triggers retries with backoff, `404` fails immediately, and `200` returns parsed JSON + latency.

### Task 3 (Complex): Rate-Limited Concurrent Batch Fetcher (`batch_fetcher.py`)
**Real Use Case:** Fetching 15–20 documents or running 20 LLM/embedding calls in parallel without triggering `429` rate limits.
- Use `httpx.AsyncClient`, `asyncio.gather`, and `asyncio.Semaphore(5)` to cap concurrency at 5 in-flight requests.
- Fetch 15 URLs (e.g., Hacker News top stories `https://hacker-news.firebaseio.com/v0/item/{id}.json` or GitHub repos).
- Return a summary: `{"succeeded": [...], "failed": [...], "total_time_sec": float}`—a single failed URL must **not** crash the whole batch.
- **Done when:** All 15 requests complete significantly faster than sequential execution, and individual failures are captured cleanly.

---

## Pitfalls & Important Things to Remember
- **No timeout = hung server:** `requests.get(url)` has *no timeout by default*. Always pass `timeout=...`.
- **Retrying `400/401`:** Retrying a bad request or invalid API key wastes time and quota. Only retry transient errors (`429`, `5xx`, timeouts).
- **Unbounded concurrency:** Firing 100 async requests at once will trigger `429` rate limits. Always bound with `asyncio.Semaphore`.
- **Leaking secrets:** Never commit `.env` (add it to `.gitignore`) and never log full headers/API keys in error messages.

---

## Interview Takeaway
> *"In production, I wrap external/LLM API calls with explicit timeouts, exponential backoff + jitter for transient `429/5xx` errors, and `asyncio.Semaphore` for bounded concurrency—so one slow or failed request doesn't crash a batch."*
