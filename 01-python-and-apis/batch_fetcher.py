import asyncio
import time
import httpx


async def _fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
) -> dict:
    """Fetch a single URL while respecting the concurrency semaphore."""
    async with sem:
        try:
            response = await client.get(url)
            response.raise_for_status()
            return {"url": url, "ok": True, "data": response.json()}
        except Exception as e:
            return {"url": url, "ok": False, "error": str(e)}


async def fetch_batch(
    urls: list[str],
    max_concurrency: int = 5,
    timeout: float = 5.0,
) -> dict:
    """Fetch multiple URLs concurrently with bounded concurrency."""
    sem = asyncio.Semaphore(max_concurrency)
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=timeout) as client:
        results = await asyncio.gather(*[_fetch_one(client, sem, u) for u in urls])

    total_time = round(time.perf_counter() - start, 2)
    succeeded = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]

    return {
        "succeeded": succeeded,
        "failed": failed,
        "total_time_sec": total_time,
    }


if __name__ == "__main__":
    # 14 valid Hacker News items + 1 bad URL to verify partial-failure handling
    hn_ids = [8863, 2921983, 121003, 37721156, 37721157, 37721158, 37721159,
              37721160, 37721161, 37721162, 37721163, 37721164, 37721165, 37721166]
    urls = [f"https://hacker-news.firebaseio.com/v0/item/{i}.json" for i in hn_ids]
    urls.append("https://httpbin.org/status/404")

    summary = asyncio.run(fetch_batch(urls, max_concurrency=5))
    print(f"Succeeded: {len(summary['succeeded'])}, Failed: {len(summary['failed'])}, Total time: {summary['total_time_sec']}s")
    if summary["failed"]:
        print("Sample failure:", summary["failed"][0])
