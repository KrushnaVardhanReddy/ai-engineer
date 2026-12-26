# Module 03: LLM APIs & Prompt Engineering

**Duration:** 13 Days (Days 8–20 · Dec 12 – Dec 24, 2026)  
**Goal:** Master multi-turn Messages API, SSE streaming, schema-validated structured outputs, and multi-step tool calling—leading into **Project 1** (`projects/01-tool-using-assistant/`).

---

## What
Production LLM interaction patterns: stateless `system`/`user`/`assistant` message history, Server-Sent Events (SSE) streaming, JSON schema validation with retry-on-error, and the tool-calling execution loop.

## Why
Raw LLM text is probabilistic and slow if buffered. Streaming cuts **Time To First Token (TTFT)** to ~200–500ms, schema validation prevents downstream crashes, and tool calling lets the model fetch live data or run exact math instead of hallucinating.

## How
```python
# Always preserve the system prompt when trimming conversation history
def trim_history(messages: list[dict], max_turns: int = 4) -> list[dict]:
    system = [m for m in messages if m["role"] == "system"][:1]
    rest = [m for m in messages if m["role"] != "system"]
    return system + rest[-(max_turns * 2):]
```
- **Tool Calling:** The LLM never runs code itself—it returns `tool_calls` (`name` + JSON `arguments`), Python executes from an explicit `TOOL_REGISTRY` allowlist, appends `role: "tool"`, and loops until `max_steps` or a final answer.

## Practical
1. **Simple — Streaming Chat & Sliding Window (`streaming_chat.py`):** Stream SSE tokens with `httpx.Client.stream()`, measure TTFT vs total latency, and trim history.
   - Run: `python streaming_chat.py`
2. **Intermediate — Schema-Validated Extraction (`structured_output.py`):** Implement `extract_ticket()` with few-shot prompting, enum/type validation, and self-correction retries.
   - Run: `python structured_output.py`
3. **Complex — Multi-Step Tool Loop (`tool_calling.py`):** Implement `run_tool_loop()` with `calculate`, `lookup_order`, and `get_weather`, bounded by `max_steps=5`.
   - Run: `python tool_calling.py`
4. **Capstone:** Build `projects/01-tool-using-assistant/` with Langfuse tracing and `pytest` unit tests.

---

## Interview Takeaway
> *"I treat LLM outputs as untrusted text—validating JSON against strict schemas with retry-on-error, preserving the `system` prompt in sliding-window history, and bounding tool loops with `max_steps` and an explicit `TOOL_REGISTRY` allowlist."*


---

## Prompt Caching & Multimodal Inputs

### 1. Prompt Caching (Prefix Caching)
- **What:** Reusing the computed KV-cache of a static prompt prefix (system prompt, tool definitions, or large reference docs) across requests.
- **Why:** Cuts input token costs by **50–90%** and reduces Time-To-First-Token (TTFT) on repeated long-context calls.
- **How:** Keep static instructions/docs at the **very top** of `messages` (before dynamic user input) so providers (OpenAI automatic prefix caching, Anthropic `cache_control`) hit the cache.
- **Practical:** Put your 2,000-token system prompt + schema first, and append the user's question last.

### 2. Multimodal (Vision / Document) Inputs
- **What:** Passing images, screenshots, or PDF page renders directly to vision-capable LLMs alongside text.
- **Why:** Real-world enterprise docs (invoices, charts, scanned forms) lose layout/table meaning in plain text extraction.
- **How:** Encode the image as base64 (or pass a URL) in the `image_url` content block and pair it with a Pydantic schema for structured extraction.
- **Practical:** Extract `{vendor, total, date}` from a receipt image using `response_format` + a vision model.
