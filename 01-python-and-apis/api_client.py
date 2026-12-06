import random
import time
import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)


RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


# --- Approach 1: Manual retry loop (great for understanding how backoff works) ---
def fetch_with_retry(url: str, max_retries: int = 3, timeout: float = 5.0) -> dict:
    """Fetch JSON from a URL with timeouts and exponential backoff on transient errors."""
    last_error: Exception | None = None

    with httpx.Client(timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            start = time.perf_counter()
            try:
                response = client.get(url)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)

                if response.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Retryable status {response.status_code}",
                        request=response.request,
                        response=response,
                    )

                response.raise_for_status()
                return {
                    "status": response.status_code,
                    "latency_ms": latency_ms,
                    "data": response.json(),
                }

            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code not in RETRYABLE_STATUS_CODES:
                    raise  # Fail immediately on 400, 401, 403, 404, etc.
            except (httpx.TimeoutException, httpx.RequestError) as e:
                last_error = e

            if attempt < max_retries:
                backoff = (2 ** attempt) + random.uniform(0, 0.5)
                print(f"[Attempt {attempt + 1}/{max_retries}] Retrying {url} in {backoff:.2f}s...")
                time.sleep(backoff)

    raise RuntimeError(f"Failed after {max_retries + 1} attempts: {last_error}")


# --- Approach 2: Production style with tenacity ---
def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.RequestError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=10),
    reraise=True,
)
def fetch_with_tenacity(url: str, timeout: float = 5.0) -> dict:
    """Fetch JSON from a URL using tenacity for selective retries + backoff."""
    with httpx.Client(timeout=timeout) as client:
        start = time.perf_counter()
        response = client.get(url)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.raise_for_status()
        return {
            "status": response.status_code,
            "latency_ms": latency_ms,
            "data": response.json(),
        }


if __name__ == "__main__":
    print("--- Manual: Valid GitHub API ---")
    res = fetch_with_retry("https://api.github.com/repos/openai/openai-python")
    print(f"Status: {res['status']}, Latency: {res['latency_ms']}ms, Stars: {res['data'].get('stargazers_count')}")

    print("\n--- Tenacity: Valid GitHub API ---")
    res2 = fetch_with_tenacity("https://api.github.com/repos/openai/openai-python")
    print(f"Status: {res2['status']}, Latency: {res2['latency_ms']}ms, Stars: {res2['data'].get('stargazers_count')}")

    print("\n--- Tenacity: 404 (Fail Immediately, No Retry) ---")
    try:
        fetch_with_tenacity("https://httpbin.org/status/404")
    except httpx.HTTPStatusError as e:
        print(f"Failed fast as expected: {e.response.status_code}")

    print("\n--- Tenacity: 503 (Retry with Backoff) ---")
    try:
        fetch_with_tenacity("https://httpbin.org/status/503")
    except httpx.HTTPStatusError as e:
        print(f"Exhausted tenacity retries as expected: {e.response.status_code}")
