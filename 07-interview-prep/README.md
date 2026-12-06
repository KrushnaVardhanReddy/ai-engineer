# Module 07: Dedicated AI Engineer Interview Prep

**Duration:** 10 Days (Days 81–90 · Feb 23 – Mar 4, 2027)  
**Goal:** Turn your 80 days of hands-on building into crisp 2-minute concept explanations, confident 45-minute AI system design walkthroughs, and bug-free live coding/debugging rounds.

> Use [CHEATSHEET.md](file:///home/krushna/Project/ai-engineer/07-interview-prep/CHEATSHEET.md) as your daily rapid-review reference before mock interviews.

---

## Quick Theory (The 20%)

1. **Always Frame Answers Around Trade-Offs:**
   - Interviewers rarely want a textbook definition alone—explain **accuracy vs. latency vs. cost** (e.g., why hybrid search + reranking beats naive top-$k$ vector search, or why a fixed workflow beats an autonomous agent for predictable pipelines).
2. **45-Minute AI System Design Structure:**
   - **Minutes 0–5 (Clarify):** QPS, p95 latency / TTFT SLA, corpus size, freshness requirements, security/compliance constraints, and budget.
   - **Minutes 5–15 (Architecture):** End-to-end flow (ingestion, retrieval/orchestration, model routing, caching, guardrails).
   - **Minutes 15–30 (Deep Dive):** Chunking & hybrid search, prompt/context management, HITL/tool boundaries, and fallback paths.
   - **Minutes 30–40 (Evals & Ops):** Offline golden sets, LLM-as-a-Judge metrics, online telemetry (TTFT, cost/req, user feedback).
   - **Minutes 40–45 (Failure Modes):** Rate limits (`429`), stale index, prompt injection, hallucination mitigation.
3. **Live Coding Signal:**
   - Expect practical Python problems: retry + backoff HTTP client, structured JSON extraction with retries, document chunking with overlap, or debugging a broken RAG/agent loop. Prioritize clean types, edge cases, and timeouts.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): 100-Question Core Concept Drill
**Real Use Case:** Passing rapid-fire technical screening rounds covering LLMs, RAG, Agents, Evals, and Security without rambling.  
**What You're Learning:** Explaining complex concepts in 60–90 seconds with concrete production examples.

- **Input:** Pick 15 questions per day across the 7 sections of [CHEATSHEET.md](file:///home/krushna/Project/ai-engineer/07-interview-prep/CHEATSHEET.md):
  1. When do you set `temperature=0` vs. `temperature=0.7`, and why not tune `top_p` at the same time?
  2. How do you distinguish **Recall@k** vs. **Faithfulness** vs. **Answer Relevance** when debugging a bad RAG answer?
  3. Why combine dense embeddings with BM25 + a cross-encoder reranker?
  4. When should you build a deterministic workflow instead of a ReAct agent?
  5. How do you mitigate indirect prompt injection hidden inside retrieved documents?
- **Expected Output:**
  - Written or recorded 3-sentence answers for each question following: **Definition → When to use → Production failure mode/fix**.
- **Done when:** You can answer all 7 core categories cold without checking notes.

### Task 2 (Intermediate): Portfolio Project Deep-Dive & STAR Stories
**Real Use Case:** Navigating the 20–30 minute "walk me through an AI system you built" round using `projects/01-tool-using-assistant/`, `projects/02-rag-app/`, and `projects/03-production-agent/`.  
**What You're Learning:** Communicating architecture decisions, measurable impact, and real debugging war stories.

- **Input:** For each of your 3 projects, answer these 5 interviewer follow-ups:
  1. *What was your baseline, and what metric proved your change (e.g., chunking, reranking, caching) actually improved quality?*
  2. *What broke first under failure testing (`429`, timeouts, malformed JSON, or runaway agent steps), and how did you fix it?*
  3. *What is the latency breakdown (TTFT, retrieval ms, total request ms) and estimated cost per 1,000 requests?*
  4. *Where could prompt injection or PII leakage occur in this system, and what guardrails block it?*
  5. *If traffic grew 100x tomorrow, what component breaks first and how would you redesign it?*
- **Expected Output:**
  - A 1-page architecture brief per project with concrete numbers, trade-offs, and 2 STAR stories (*Situation → Task → Action → Result*).
- **Done when:** You can whiteboard `projects/02-rag-app/` and `projects/03-production-agent/` in under 10 minutes each and handle follow-up probes smoothly.

### Task 3 (Complex): Timed 45-Minute System Design & Debugging Mocks
**Real Use Case:** Simulating onsite AI System Design and live debugging interviews under strict time limits.  
**What You're Learning:** Scoping ambiguity quickly, estimating token/cost math, and diagnosing multi-component production failures.

- **Input (Run 3 Timed 45-Minute Mock Sessions):**
  1. **Mock 1 — Enterprise Hybrid-RAG Support Assistant (100 QPS):** 500k internal docs updated hourly, `<1.5s` TTFT SLA, strict tenant access control (ACL), and citation requirement.
  2. **Mock 2 — Guardrailed Customer Ops Agent:** Can read billing/orders and trigger refunds/emails, must prevent infinite loops, block prompt injection, and enforce HITL approval above `$50`.
  3. **Mock 3 — High-Throughput Document Extraction Pipeline:** 100k PDFs/day into strict JSON schemas, `<$0.002/doc` budget, automated eval gate before model/prompt upgrades.
- **Expected Output (per mock):**
  - Clear requirements & back-of-the-envelope math (tokens/sec, cache hit assumptions, monthly API cost).
  - End-to-end architecture diagram + data/eval flow.
  - Concrete mitigation plan for top 3 failure modes (hallucination, latency spike, injection/PII).
- **Done when:** All 3 mocks are completed within 45 minutes each, reviewed against [CHEATSHEET.md](file:///home/krushna/Project/ai-engineer/07-interview-prep/CHEATSHEET.md), and weak areas are drilled.

---

## Pitfalls & Important Things to Remember
- **Jumping into architecture before clarifying constraints:** Designing for 100 QPS looks completely different from 1 QPS internal tooling—always ask about scale, latency SLA, and data freshness first.
- **Hand-waving evaluations:** Saying *"we'll check if it looks good"* fails senior screens. Name exact offline metrics (`Recall@k`, `Faithfulness`) and online signals (thumbs up/down, escalation rate, schema error rate).
- **Ignoring failure paths:** Always mention timeouts, retries with backoff, fallback models, and circuit breakers.
- **Over-engineering with agents:** Proposing a multi-agent swarm when a single structured LLM call or RAG pipeline solves the problem signals poor engineering judgment.

---

## Interview Takeaway
> *"Great AI engineering interviews aren't about memorizing buzzwords—they're about justifying every architecture choice with latency, cost, and evaluation data, and showing exactly how the system behaves when models hallucinate, tools fail, or traffic spikes."*
