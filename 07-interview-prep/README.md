# Module 07: Dedicated AI Engineer Interview Prep

**Duration:** 10 Days (Days 81–90 · Feb 23 – Mar 4, 2027)  
**Goal:** Turn 80 days of hands-on building into crisp 2-minute concept explanations, confident 45-minute AI system design walkthroughs, and bug-free live coding rounds.

---

## What
Structured interview preparation across three formats: rapid-fire concept drills ([CHEATSHEET.md](file:///home/krushna/Project/ai-engineer/07-interview-prep/CHEATSHEET.md)), portfolio project deep-dives (`projects/01`–`03`), and timed 45-minute AI System Design & debugging mocks.

## Why
Interviewers rarely want textbook definitions alone—they test whether you can justify **accuracy vs. latency vs. cost** trade-offs, estimate token/QPS math, and explain what happens when models hallucinate, tools fail, or traffic spikes.

## How
- **45-Minute System Design Pacing:**
  - `0–5 min`: Clarify QPS, TTFT/p95 SLA, corpus size, freshness, and security/ACL constraints.
  - `5–15 min`: End-to-end architecture (ingestion, retrieval/agents, routing, caching, guardrails).
  - `15–30 min`: Deep dive (chunking, hybrid RRF, context management, HITL, fallbacks).
  - `30–40 min`: Offline golden evals + online telemetry (TTFT, cost/req, escalation rate).
  - `40–45 min`: Failure modes (`429` rate limits, stale index, prompt injection, hallucinations).

## Practical
1. **Simple — 100-Question Concept Drill:** Pick 15 questions/day from [CHEATSHEET.md](file:///home/krushna/Project/ai-engineer/07-interview-prep/CHEATSHEET.md) and answer in 3 sentences: *Definition → When to use → Failure mode/fix*.
2. **Intermediate — Portfolio Deep-Dive:** Prepare a 1-page architecture brief + 2 STAR stories for `projects/01-tool-using-assistant/`, `projects/02-rag-app/`, and `projects/03-production-agent/`.
3. **Complex — 3 Timed 45-Min Mocks:**
   - *Mock 1:* Enterprise Hybrid-RAG Support Assistant (100 QPS, `<1.5s` TTFT, strict ACLs, citations).
   - *Mock 2:* Guardrailed Customer Ops Agent (loop prevention, injection defense, HITL above `$50`).
   - *Mock 3:* High-Throughput Document Extraction (100k PDFs/day, `<$0.002/doc`, CI eval gate).

---

## Interview Takeaway
> *"Great AI engineering interviews aren't about memorizing buzzwords—they're about justifying every architecture choice with latency, cost, and evaluation data, and showing exactly how the system behaves when models hallucinate, tools fail, or traffic spikes."*
