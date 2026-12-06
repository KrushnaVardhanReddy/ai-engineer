# Python Muscle-Memory Drills (Do Without AI!)

Spend 10–15 minutes on each drill in a file called `python_drills.py`. No AI autocomplete—write the logic yourself to rebuild your Python reflexes for live coding interviews.

---

### Drill 1: Token & Cost Calculator (Dicts + Loops)
**Input:**
```python
usage_logs = [
    {"model": "llama-70b", "tokens": 1200},
    {"model": "llama-8b", "tokens": 3000},
    {"model": "llama-70b", "tokens": 800},
]
```
**Task:** Write `summarize_usage(logs: list[dict]) -> dict` that totals tokens per model.  
**Expected Output:** `{"llama-70b": 2000, "llama-8b": 3000}`

---

### Drill 2: Filter & Sort Retrieved Chunks (List Comprehension + `sorted`)
**Input:**
```python
chunks = [
    {"id": "c1", "score": 0.42, "text": "irrelevant"},
    {"id": "c2", "score": 0.91, "text": "RAG uses embeddings"},
    {"id": "c3", "score": 0.78, "text": "Chunking splits docs"},
]
```
**Task:** Write `top_chunks(chunks: list[dict], min_score: float = 0.7) -> list[dict]` that keeps only chunks with `score >= min_score`, sorted highest score first.  
**Expected Output:** `[c2, c3]` (in that order).

---

### Drill 3: Safe JSON Extractor (`try / except` + String Slicing)
**Input:**
```python
raw_outputs = [
    '{"answer": "yes"}',
    'Here is the JSON: {"answer": "no"}',
    'Sorry, I cannot help.',
]
```
**Task:** Write `parse_llm_json(text: str) -> dict | None` that parses valid JSON, or extracts `{...}` if wrapped in extra text, and returns `None` (instead of crashing) if it's not valid JSON.

---

### Drill 4: Sliding-Window Text Chunker (String Slicing + `range`)
**Input:** `text = "abcdefghij"`, `chunk_size = 4`, `overlap = 1`  
**Task:** Write `chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]`.  
**Expected Output:** `["abcd", "defg", "ghij", "j"]` *(or stop cleanly at the end—your choice, just handle edge cases like `overlap >= chunk_size` by raising `ValueError`)*.

---

### Drill 5: Deduplicate Preserving Order (`set` + Loop)
**Input:** `sources = ["doc1", "doc2", "doc1", "doc3", "doc2"]`  
**Task:** Write `dedupe_sources(sources: list[str]) -> list[str]` without using `list(set(sources))` (which loses order).  
**Expected Output:** `["doc1", "doc2", "doc3"]`

---

### Drill 6: Simple Rate-Limit Counter (`collections.defaultdict` or `dict`)
**Task:** Write `is_allowed(user_id: str, counts: dict, limit: int = 3) -> bool` that tracks how many times `user_id` has called the API, increments it, and returns `True` if `<= limit`, else `False`.
