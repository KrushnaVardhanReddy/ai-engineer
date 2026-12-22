# Module 02: LLM Fundamentals

**Duration:** 4 Days (Days 4–7 · Dec 8 – Dec 11, 2026)  
**Goal:** Understand how LLMs process text (tokens, context windows, sampling parameters, pricing) and build your first resilient, cost-logged LLM API call using `.env` configuration.

---

## Quick Theory (The 20%)

1. **Tokens & Context Windows:**
   - LLMs don't read characters or whole words—they process **tokens** (subword units; in English, roughly `1 token ≈ 4 chars` or `0.75 words`).
   - Both your **input** (`system` + `user` + history) and the model's **output** share the same **context window** (e.g., `8,192` or `128,000` tokens).
   - Exceeding the context window causes `400` errors or silent truncation, and larger inputs increase both latency and cost.

2. **Sampling Parameters (`temperature` & `top_p`):**
   - `temperature` (`0.0` to `2.0`) scales token probability randomness: use `0.0–0.2` for classification, extraction, and coding; `0.7–0.9` for brainstorming and open-ended writing.
   - `top_p` (nucleus sampling, `0.0` to `1.0`) restricts choices to the smallest token set whose probabilities sum to `p`. **Rule of thumb:** tune `temperature` OR `top_p`, not both at once.

3. **Model Selection & Cost Math:**
   - Pricing is quoted per **1M tokens**, and output tokens typically cost 3–5× more than input tokens:
     ```text
     total_cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
     ```
   - Use fast, inexpensive models (e.g., `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `gpt-4o-mini`) for routing, summaries, and extraction; reserve frontier reasoning models for hard tasks.

4. **Transformer Architecture (Self-Attention & Next-Token Prediction):**
   - Modern LLMs are **decoder-only Transformers** that predict one token at a time (**autoregressive**).
   - **Self-Attention** lets every token weigh its relationship to all prior tokens in the context window (using **Q/K/V** projections), which is why context length scales compute/memory and why **KV caching** speeds up generation.

5. **How Models Are Trained & Prompt Caching:**
   - **Pre-training:** Self-supervised next-token prediction on trillions of tokens (teaches world knowledge and language).
   - **Post-training (SFT + RLHF / DPO):** Supervised fine-tuning on instruction/response pairs, followed by preference alignment so the model follows instructions safely.
   - **Prompt Caching:** Providers cache repeated prompt prefixes (system instructions, few-shot examples, static docs) in KV memory, cutting input token cost and latency by ~50–90%.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): Token Estimator, Context Budgeter & Cost Calculator (`token_counter.py`)
**Real Use Case:** Before calling an LLM API in production, services estimate token counts to prevent context-overflow crashes and track per-request cost.  
**What You're Learning:** Token estimation heuristics, context-window budgeting, and input/output cost math.

1. **`estimate_tokens(text: str) -> int`**
   - **Input:** Any string (e.g., `"Explain Retrieval-Augmented Generation in 2 sentences."`).
   - **Rules:** Return `0` for empty/whitespace-only text; otherwise estimate token count using word/punctuation chunks (and note that production OpenAI pipelines use `tiktoken` for exact BPE counts).
   - **Expected Output:** An integer token estimate, e.g. `11`.

2. **`check_context_budget(system_prompt: str, user_prompt: str, context_limit: int = 8192, max_output_tokens: int = 512) -> dict`**
   - **Input:** System prompt, user prompt, model `context_limit`, and desired `max_output_tokens`.
   - **Expected Output:**
     ```python
     {
         "fits": True,
         "input_tokens": 24,
         "max_output_tokens": 512,
         "available_output_tokens": 8168,
         "remaining_tokens": 7656,
     }
     ```

3. **`estimate_cost(input_tokens: int, output_tokens: int, model: str) -> dict`**
   - **Input:** Token counts and model name from `MODEL_PRICING`.
   - **Expected Output:** Dict with `input_cost_usd`, `output_cost_usd`, and `total_cost_usd` rounded to 6 decimal places.
- **Done when:** Running `python token_counter.py` prints token estimates, a passing and failing context-budget check, and cost comparisons across models.

### Task 2 (Intermediate): Resilient LLM API Client with Usage & Cost Logging (`llm_call.py`)
**Real Use Case:** Calling an OpenAI-compatible LLM endpoint (Cloudflare Workers AI via `.env`) with proper timeouts, selective retries, and observability (latency, token usage, cost).  
**What You're Learning:** Loading `.env` secrets safely, OpenAI-compatible `/chat/completions` payloads, retrying transient `429/5xx` errors with `tenacity`, and comparing `temperature` behavior.

- Reads `LLM_BASE_URL` and `LLM_API_KEY` from `.env` using `python-dotenv` (fails fast with `ValueError` if missing).
- Sends a `POST` request to `{LLM_BASE_URL}/chat/completions` using `httpx` + `tenacity` (retries `429`, `5xx`, and timeouts; fails fast on `400/401/403/404`).
- **Input:** Prompt string, optional `system_prompt`, `model` (`@cf/meta/llama-3.3-70b-instruct-fp8-fast`), `temperature`, and `max_tokens`.
- **Expected Output:**
  ```python
  {
      "text": "...",
      "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
      "latency_ms": 412.5,
      "usage": {"prompt_tokens": 28, "completion_tokens": 45, "total_tokens": 73},
      "estimated_cost_usd": 0.000031,
  }
  ```
- **Done when:** Running `python llm_call.py` prints a live LLM response with latency, token usage, cost, and a side-by-side `temperature=0.0` vs `temperature=0.9` comparison.

---

## Pitfalls & Important Things to Remember
- **Char length ≠ tokens:** `len(text) // 4` is only an approximation for English prose. Code, JSON, and non-English text often take 2–3× more tokens per character.
- **Unbounded `max_tokens`:** Leaving `max_tokens` unset or huge risks slow responses and runaway output bills. Always set a sensible cap.
- **Ignoring `finish_reason`:** Always inspect `choices[0]["finish_reason"]`. If it is `"length"`, the answer was cut off mid-sentence.
- **Hardcoding API keys:** Always load `LLM_BASE_URL` and `LLM_API_KEY` from `.env`, and never print Authorization headers in logs.

---

## Interview Takeaway
> *"I budget both input and `max_tokens` output against the model's context window before calling the API, log `prompt_tokens`, `completion_tokens`, latency, and `finish_reason` on every call, and choose `temperature=0.0` for deterministic tasks while routing simpler work to smaller models."*
