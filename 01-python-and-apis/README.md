# Module 01: Python Functions & Resilient API Clients

**Duration:** 3 Days (Days 1–3 · Dec 5 – Dec 7, 2026)  
**Goal:** Build production-style Python utilities and API clients that handle real-world failures (timeouts, rate limits, bad payloads, concurrency limits).

---

## What
Typed boundary validation, resilient HTTP clients with timeouts and exponential backoff + jitter, and bounded async concurrency using `asyncio.Semaphore`.

## Why
External LLM and data APIs **will** fail in production (`429 Too Many Requests`, `502/503`, network blips, slow responses). Without explicit timeouts, selective retries, and concurrency caps, a single bad request or burst will hang your server or exhaust rate limits.

## How
```python
import asyncio
import httpx

async def fetch_bounded(client: httpx.AsyncClient, url: str, sem: asyncio.Semaphore) -> dict:
    async with sem:  # Cap concurrent in-flight requests
        resp = await client.get(url, timeout=5.0)
        resp.raise_for_status()
        return resp.json()
```
- **Retry only transient errors:** `429`, `5xx`, and timeouts with exponential backoff + jitter.
- **Fail fast on client errors:** Never retry `400`, `401`, `403`, or `404`.

## Practical
1. **Simple — Config & Input Validator (`validator.py`):** Implement `validate_config()` and `prepare_prompts()` with type hints and `ValueError` boundary checks.
   - Run: `python validator.py`
2. **Intermediate — Resilient API Client (`api_client.py`):** Implement `fetch_with_retry(url, max_retries=3, timeout=5.0)` using `httpx` with latency logging and selective exponential backoff.
   - Run: `python api_client.py`
3. **Complex — Concurrent Batch Fetcher (`batch_fetcher.py`):** Fetch 15 URLs concurrently with `httpx.AsyncClient` + `asyncio.Semaphore(5)` and return `{"succeeded": [...], "failed": [...], "total_time_sec": float}`.
   - Run: `python batch_fetcher.py`
4. **Drills:** Practice additional patterns in [PYTHON_DRILLS.md](file:///home/krushna/Project/ai-engineer/01-python-and-apis/PYTHON_DRILLS.md).

---

## Interview Takeaway
> *"In production, I wrap external/LLM API calls with explicit timeouts, exponential backoff + jitter for transient `429/5xx` errors, and `asyncio.Semaphore` for bounded concurrency—so one slow or failed request doesn't crash a batch."*
