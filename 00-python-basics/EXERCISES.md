# Module 00: Python Warmup Exercises (25 Drills)

**Goal:** Rebuild your Python coding reflexes in **1–2 days** before moving back to `01-python-and-apis/`.  
**Rule:** Write these yourself in `exercises.py` (no AI autocomplete). Run `python exercises.py` after each one!

---

## Part 1: Strings & Variables (1–5)
1. **Clean whitespace & lowercase:** Given `s = "  Hello AI World  "`, return `"hello ai world"`.
2. **Count words:** Given `text = "RAG makes LLMs more accurate"`, return the word count (`5`).
3. **Check prefix/suffix:** Given `filename = "report_2026.pdf"`, return `True` if it ends with `".pdf"`, else `False`.
4. **Mask an API key:** Given `key = "sk-1234567890abcdef"`, return `"sk-1...cdef"` (first 4 + `"..."` + last 4).
5. **Replace placeholders:** Given `template = "Hello {name}, welcome to {topic}"`, `name = "Krushna"`, `topic = "RAG"`, return `"Hello Krushna, welcome to RAG"`.

---

## Part 2: Lists & Loops (6–10)
6. **Sum & average:** Given `scores = [80, 90, 75, 95]`, return `(340, 85.0)`.
7. **Filter positives:** Given `nums = [-3, 0, 4, -1, 9, 2]`, return `[4, 9, 2]`.
8. **Find max without `max()`:** Given `nums = [12, 45, 7, 89, 23]`, loop through and return `89`.
9. **Remove empty strings:** Given `items = ["a", "", "  ", "b", "c"]`, return `["a", "b", "c"]`.
10. **Flatten a 2D list:** Given `batches = [[1, 2], [3, 4], [5]]`, return `[1, 2, 3, 4, 5]`.

---

## Part 3: Dictionaries (11–15)
11. **Safe lookup:** Given `user = {"name": "Alice"}`, get `"role"` with a default of `"guest"` (without crashing).
12. **Count frequencies:** Given `tags = ["rag", "llm", "rag", "agent", "llm", "rag"]`, return `{"rag": 3, "llm": 2, "agent": 1}`.
13. **Merge two dicts:** Given `defaults = {"temp": 0.7, "max_tokens": 512}` and `overrides = {"temp": 0.2}`, return `{"temp": 0.2, "max_tokens": 512}`.
14. **Filter dict by value:** Given `scores = {"doc1": 0.9, "doc2": 0.3, "doc3": 0.8}`, return only items with score `>= 0.7` (`{"doc1": 0.9, "doc3": 0.8}`).
15. **Invert a dict:** Given `id_to_name = {1: "gpt", 2: "llama"}`, return `{"gpt": 1, "llama": 2}`.

---

## Part 4: Functions & Logic (16–20)
16. **Even or odd:** Write `is_even(n: int) -> bool`.
17. **Clamp a number:** Write `clamp(val: float, low: float = 0.0, high: float = 2.0) -> float` (e.g., `clamp(3.5)` → `2.0`, `clamp(-1)` → `0.0`).
18. **Palindrome check:** Write `is_palindrome(s: str) -> bool` (ignore case and spaces: `"Race car"` → `True`).
19. **Find duplicates:** Write `find_dupes(items: list[str]) -> list[str]` (e.g., `["a", "b", "a", "c", "b"]` → `["a", "b"]`).
20. **Chunk a list:** Write `chunk_list(items: list, size: int) -> list[list]` (e.g., `[1, 2, 3, 4, 5]` with `size=2` → `[[1, 2], [3, 4], [5]]`).

---

## Part 5: Error Handling & JSON (21–25)
21. **Safe int conversion:** Write `to_int(s: str, default: int = 0) -> int` using `try/except ValueError` (`"42"` → `42`, `"abc"` → `0`).
22. **Safe division:** Write `safe_divide(a: float, b: float) -> float | None` that returns `None` if `b == 0`.
23. **Validate non-empty:** Write `require_text(s: str) -> str` that strips `s` and raises `ValueError` if empty.
24. **Parse JSON string:** Given `raw = '{"model": "llama", "ok": true}'`, use `json.loads(raw)` to print `data["model"]`.
25. **Handle bad JSON:** Write `safe_json(raw: str) -> dict | None` using `try/except json.JSONDecodeError` (`"{bad"` → `None`).

---

## Part 6: Advanced Python (26–30)
26. **Dict comprehension:** Given `docs = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]`, build `{1: "a", 2: "b"}` in one line.
27. **Sort with `lambda`:** Given `results = [("doc1", 0.4), ("doc2", 0.9), ("doc3", 0.7)]`, sort by score descending → `[("doc2", 0.9), ("doc3", 0.7), ("doc1", 0.4)]`.
28. **Timing decorator:** Write a `@timer` decorator using `time.perf_counter()` that prints how many ms a function took to run.
29. **Generator (`yield`):** Write `batch_iter(items: list, size: int)` using `yield` so it yields one chunk at a time without building the whole list in memory.
30. **Dataclass:** Define a `@dataclass` `Message(role: str, content: str)` with a `to_dict() -> dict` method.
