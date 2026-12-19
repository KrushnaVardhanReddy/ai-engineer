# Module 03: LLM APIs & Prompt Engineering

**Duration:** 13 Days (Days 8–20 · Dec 12 – Dec 24, 2026)  
**Goal:** Master production LLM interaction patterns—multi-turn Messages API, Server-Sent Events (SSE) streaming, schema-validated structured outputs, and multi-step tool calling—leading into **Project 1** (`projects/01-tool-using-assistant/`).

---

## Quick Theory (The 20%)

1. **Messages API & Stateless History:**
   - Chat APIs take an ordered list of messages with roles: `system` (rules, persona, constraints), `user` (current input), and `assistant` (prior replies or few-shot examples).
   - The API is **stateless**: your app owns the conversation history and must trim old turns (sliding window) so the prompt never exceeds the context limit.

2. **Streaming (SSE) & TTFT:**
   - Waiting 4 seconds for a full paragraph feels broken; streaming tokens as they arrive reduces **Time To First Token (TTFT)** to ~200–500ms.
   - With `stream: true`, the server sends Server-Sent Events (`data: {...}\n\n`) ending with `data: [DONE]`.

3. **Structured Outputs & Prompt Engineering:**
   - LLMs generate probabilistic text, not guaranteed types. Production systems enforce a strict JSON schema, strip accidental markdown fences, validate fields/types/enums in code, and **retry with the validation error** as feedback.
   - Use **few-shot examples** and explicit output constraints (`"Return ONLY valid JSON..."`) instead of vague instructions.

4. **Tool / Function Calling Loop:**
   - The LLM **never runs code itself**. You pass tool JSON schemas (`tools`), the LLM returns `tool_calls` (`name` + JSON `arguments`), your Python runtime executes the function safely, appends a `role: "tool"` message with `tool_call_id`, and calls the LLM again until it produces a final answer (or hits `max_steps`).

5. **Observability & Deterministic Testing:**
   - **Langfuse** tracing for latency, token usage, cost, and prompt/response inspection.
   - **`pytest`** unit tests with mocked LLM responses and Pydantic schema validation.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): Streaming Chat with TTFT & Sliding Window (`streaming_chat.py`)
**Real Use Case:** Building a responsive chat UX that prints tokens immediately while measuring TTFT and keeping conversation history bounded.  
**What You're Learning:** SSE line parsing with `httpx.Client.stream()`, measuring TTFT vs total latency, and trimming multi-turn message history.

1. **`trim_history(messages: list[dict], max_turns: int = 4) -> list[dict]`**
   - **Input:** A full message list starting with `{"role": "system", ...}` followed by `user`/`assistant` turns.
   - **Expected Output:** Preserves the `system` message and keeps only the most recent `max_turns` user/assistant pairs.
2. **`stream_chat(messages: list[dict], ...) -> dict`**
   - **Input:** Message list + model/temperature settings.
   - **Expected Output:** Streams tokens live to stdout and returns:
     ```python
     {
         "text": "Full assembled reply...",
         "ttft_ms": 284.1,
         "total_ms": 910.4,
         "chunks": 38,
     }
     ```
- **Done when:** Running `python streaming_chat.py` streams a 2-turn conversation live and prints TTFT, total latency, and trimmed history length.

### Task 2 (Intermediate): Schema-Validated Structured Extraction (`structured_output.py`)
**Real Use Case:** Turning messy support tickets or emails into typed, validated JSON records for downstream databases or workflows.  
**What You're Learning:** Few-shot prompting, JSON extraction, schema/enum validation, and self-correction retries when the model returns invalid JSON or bad fields.

- **`extract_ticket(raw_text: str, max_retries: int = 2) -> dict`**
  - **Input:** Unstructured support message, e.g. `"URGENT: Checkout fails with HTTP 502 for EU customers since 09:00 UTC! Please fix ASAP."`
  - **Rules:** Output must be valid JSON with exact keys:
    - `category`: `"billing" | "bug" | "feature_request" | "account"`
    - `priority`: `"low" | "medium" | "high" | "urgent"`
    - `summary`: non-empty `str` (<= 120 chars)
    - `action_items`: `list[str]` (at least 1 item)
  - **Expected Output:**
    ```python
    {
        "category": "bug",
        "priority": "urgent",
        "summary": "Checkout returns HTTP 502 for EU customers since 09:00 UTC.",
        "action_items": ["Investigate EU checkout gateway logs for 502 errors"],
    }
    ```
- **Done when:** Running `python structured_output.py` extracts and validates multiple sample messages, and a bad-JSON test triggers the validation + retry helper cleanly.

### Task 3 (Complex): Multi-Step Tool-Calling Loop (`tool_calling.py`)
**Real Use Case:** Letting an assistant fetch live order status, check weather, or run exact math instead of hallucinating facts or failing arithmetic.  
**What You're Learning:** OpenAI-compatible `tools` schemas, safe tool dispatch (`TOOL_REGISTRY`), returning tool errors as strings instead of crashing, and bounding agent loops with `max_steps`.

- **`run_tool_loop(user_query: str, max_steps: int = 5) -> dict`**
  - **Tools available:** `calculate(expression: str)`, `lookup_order(order_id: str)`, `get_weather(city: str)`.
  - **Input:** e.g. `"Check order ORD-1042 and calculate the total with 8% tax."`
  - **Expected Output:**
    ```python
    {
        "answer": "Order ORD-1042 (shipped) is $120.00; with 8% tax the total is $129.60.",
        "steps": 3,
        "tool_calls_made": ["lookup_order", "calculate"],
    }
    ```
- **Done when:** Running `python tool_calling.py` executes multi-step tool calls, handles an unknown tool or invalid arguments gracefully, and prints the final answer + trace.

---

## Pitfalls & Important Things to Remember
- **Trusting raw LLM JSON:** Even with `temperature=0`, models occasionally wrap JSON in ` ```json ... ``` ` or violate an enum. Always parse and validate in Python.
- **Unbounded tool loops:** A confused model can call the same tool forever. Always enforce `max_steps` (e.g., `5`).
- **Executing arbitrary tool input:** Never pass LLM arguments to `eval()` or raw SQL. Use an explicit `TOOL_REGISTRY` allowlist and safe parsers.
- **Dropping the `system` prompt when trimming history:** When slicing `messages[-N:]`, always keep `messages[0]` if it has `role == "system"`.

---

## Interview Takeaway
> *"In production, I stream responses to minimize TTFT, validate every structured output against a strict schema with error-feedback retries, and run tool calling as a bounded `max_steps` loop over an explicit allowlisted tool registry."*
