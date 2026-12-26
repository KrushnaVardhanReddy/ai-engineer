# Module 00: Python Basics for AI Engineering

**Goal:** Build muscle memory with Python's core data structures, string/JSON manipulation, list comprehensions, and clean functions—the daily building blocks of every LLM and RAG pipeline.

---

## What
Core Python fundamentals: string normalization, dictionaries/lists, comprehensions, type hints, and file/JSON handling.

## Why
AI engineering is 80% data plumbing: cleaning messy user prompts, parsing JSON from LLM responses, chunking text, and transforming API payloads. Slow or buggy Python fundamentals bottleneck every downstream LLM/RAG task.

## How
```python
# Clean and normalize raw user prompts with a list comprehension
raw_prompts = ["  Explain RAG  ", "", "   ", "What is an embedding?"]
clean_prompts = [p.strip() for p in raw_prompts if p.strip()]
# -> ["Explain RAG", "What is an embedding?"]

# Safe dictionary access with defaults for API payloads
usage = {"prompt_tokens": 120, "completion_tokens": 45}
total = usage.get("total_tokens", usage["prompt_tokens"] + usage["completion_tokens"])
```

## Practical
- **String & Text Drills:** Complete [python_strings.py](file:///home/krushna/Project/ai-engineer/00-python-basics/python_strings.py) to practice slicing, stripping, formatting, and splitting text.
- **Core Exercises:** Work through [EXERCISES.md](file:///home/krushna/Project/ai-engineer/00-python-basics/EXERCISES.md) covering dicts, loops, comprehensions, and basic functions.
- **Done when:** All exercises in `EXERCISES.md` and `python_strings.py` run cleanly without errors.

---

## Interview Takeaway
> *"Clean Python data plumbing—type hints, `.get()` defaults, comprehensions, and explicit edge-case checks—prevents 90% of runtime bugs in LLM/RAG pipelines."*
