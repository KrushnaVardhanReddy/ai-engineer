# Module 02: LLM Fundamentals

**Duration:** 4 Days (Days 4–7 · Dec 8 – Dec 11, 2026)  
**Goal:** Understand tokens, context windows, sampling parameters, transformer/KV-cache basics, and build a resilient, cost-logged LLM API call using `.env`.

---

## What
How LLMs process text (subword tokens, context windows, autoregressive self-attention + KV caching), sampling (`temperature`, `top_p`), post-training (SFT + RLHF/DPO), and token/cost accounting.

## Why
Exceeding the context window causes `400` errors or silent truncation, leaving `max_tokens` unbounded risks runaway bills, and ignoring `finish_reason == "length"` ships cut-off answers. Understanding token math and prompt caching directly controls latency and cost.

## How
```python
# Cost math (pricing is per 1M tokens; output tokens typically cost 3-5x input)
total_cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000

# Sampling rule of thumb: tune temperature OR top_p, not both
# temperature=0.0-0.2 -> extraction, classification, coding
# temperature=0.7-0.9 -> brainstorming, open-ended writing
```
- **Prompt Caching:** Providers cache repeated prompt prefixes (system instructions, few-shot examples) in KV memory, cutting input cost and latency by ~50–90%.

## Practical
1. **Simple — Token Estimator & Cost Calculator (`token_counter.py`):** Implement `estimate_tokens()`, `check_context_budget()`, and `estimate_cost()`.
   - Run: `python token_counter.py`
2. **Intermediate — Resilient LLM Client (`llm_call.py`):** Load `LLM_BASE_URL` and `LLM_API_KEY` from `.env`, call `/chat/completions` via `httpx` + `tenacity`, log latency/usage/cost, and compare `temperature=0.0` vs `0.9`.
   - Run: `python llm_call.py`

---

## Interview Takeaway
> *"I budget both input and `max_tokens` output against the model's context window before calling the API, log `prompt_tokens`, `completion_tokens`, latency, and `finish_reason` on every call, and choose `temperature=0.0` for deterministic tasks while routing simpler work to smaller models."*
