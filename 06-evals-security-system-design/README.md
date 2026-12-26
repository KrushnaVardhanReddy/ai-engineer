# Module 06: Evaluations, AI Security & System Design

**Duration:** 15 Days (Days 66–80 · Feb 8 – Feb 22, 2027)  
**Goal:** Replace "vibe checks" with automated evals, harden LLM/RAG apps against prompt injection and PII leaks, and design low-latency, cost-efficient AI systems.

---

## What
Two-layer evaluation (deterministic checks + calibrated LLM-as-a-Judge), **OWASP Top 10 for LLMs** defenses (PII redaction, direct/indirect prompt injection detection), and AI system design levers (semantic/prompt caching, model routing, **vLLM** self-hosting, and **RAG vs. Fine-Tuning** trade-offs).

## Why
An average score of `4.2/5` can hide 15% severe hallucinations, and unredacted PII in logs creates compliance incidents. Production AI systems require automated CI eval gates, defense-in-depth security, and cost/latency routing (sending simple queries to small models cuts spend by 60%+).

## How
```python
# Cost & latency model routing
def route_model(query: str, complexity_score: float) -> str:
    if complexity_score < 0.4:
        return "gpt-4o-mini"   # Fast, low cost (FAQ / classification)
    return "gpt-4o"            # Frontier reasoning
```
- **RAG vs. Fine-Tuning:** Use **RAG** for dynamic/private knowledge and citations; use **Fine-Tuning (SFT/LoRA/DPO)** for consistent style, format, or domain-specific behavior when prompting isn't enough.
- **vLLM:** High-throughput self-hosted serving (PagedAttention + continuous batching) when data cannot leave your VPC.

## Practical
1. **Simple — Prompt Injection & PII Guard (`prompt_guard.py`):** Redact emails/API keys before logging and block direct user or indirect RAG injection payloads.
   - Run: `python prompt_guard.py`
2. **Intermediate — Automated Eval & LLM-as-a-Judge (`llm_judge_eval.py`):** Score **Faithfulness**, **Relevance**, and **Citation Compliance** across a golden set and report pass rates.
   - Run: `python llm_judge_eval.py`
3. **Complex — Model Router & Cache Design:** Design a cache + complexity router for 20 mixed queries and compute cache hit rate, TTFT, and cost reduction vs. always calling a frontier model.

---

## Interview Takeaway
> *"I run a two-layer eval gate in CI—fast deterministic checks plus a calibrated LLM-as-a-Judge—and protect production traffic with pre-LLM PII redaction, injection checks, and cost-aware caching/routing."*


---

## Inference Optimization (KV Cache, Quantization & Batching)
- **What:** Techniques to serve LLMs faster and cheaper: **KV Caching** (reusing attention keys/values for past tokens), **Quantization** (INT8/INT4/AWQ/GGUF weights), and **Continuous Batching** (grouping incoming requests dynamically).
- **Why:** Frequently asked in AI System Design interviews to explain how to reduce **TTFT**, **TPOT** (time per output token), and GPU memory usage.
- **How:**
  - Use **4-bit/8-bit quantization** (e.g., AWQ/GGUF) to fit larger models on smaller GPUs with minimal quality loss.
  - Use **vLLM** or **TGI** for continuous batching + PagedAttention instead of naive sequential Flask/FastAPI loops.
- **Practical:** Compare latency and VRAM usage of a 7B model in FP16 vs. 4-bit quantized in Ollama/vLLM.
