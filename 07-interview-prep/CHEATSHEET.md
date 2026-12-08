# AI Engineer Interview Cheatsheet

> Quick-reference guide for AI Engineer interviews. Update this as you build projects and learn new patterns.

---

## 1. LLM Fundamentals
- **Tokens:** Subword units (~0.75 words/token in English). Pricing and context limits are measured in tokens.
- **Context Window:** Max tokens (input + output) a model can process in one call.
- **Sampling Parameters:**
  - `temperature` (0.0–2.0): Controls randomness. Use `0` for deterministic/structured tasks, `0.7+` for creative tasks.
  - `top_p` (nucleus sampling): Considers top tokens whose cumulative probability $\ge p$. Usually tune either `temperature` or `top_p`, not both.
- **Model Selection Trade-offs:**
  - **Frontier/Large models:** Complex reasoning, planning, hard coding. Higher latency & cost.
  - **Small/Fast models:** Classification, extraction, routing, summarization. Low latency & cost.

---

## 2. LLM APIs & Orchestration
- **Messages Roles:** `system` (behavior/rules), `user` (input), `assistant` (model output), `tool` (tool execution result).
- **Streaming:** Sends tokens incrementally (SSE) to reduce **Time to First Token (TTFT)** and improve UX.
- **Structured Outputs:** Force valid JSON matching a schema (e.g., Pydantic) to prevent parsing failures in production.
- **Tool / Function Calling:** Model outputs a structured tool name + arguments; *your code* executes the function and returns the result to the model.
- **Reliability:** Always implement **timeouts**, **exponential backoff retries** (for rate limits / 5xx), and **token/cost logging**.

---

## 3. Prompt Engineering
- **Zero-shot:** Direct instruction without examples.
- **Few-shot:** Include 2–5 input/output examples to lock in format and edge-case behavior.
- **Chain-of-Thought (CoT):** Ask the model to reason step-by-step before giving the final answer (improves math/logic/multi-step tasks).
- **Prompt Optimization:** Be specific, define output format, state constraints clearly, and test against a fixed eval set.

---

## 4. RAG (Retrieval-Augmented Generation)
- **Why RAG?** Grounds answers in private/up-to-date data, reduces hallucinations, and provides citations without retraining.
- **Pipeline:** `Ingest → Chunk → Embed → Store (Vector DB) → Retrieve → Rerank → Generate`
- **Chunking:** Balance chunk size (too small = lost context; too large = noisy retrieval). Use overlap (e.g., 10–20%) or semantic/structure-aware splitting.
- **Hybrid Search:** Combine **Dense retrieval** (semantic/embeddings) + **Sparse retrieval** (BM25/keyword) for better recall on exact terms/IDs.
- **Reranking:** Use a cross-encoder reranker on top-$k$ retrieved chunks (e.g., top 20 → top 5) to boost precision.
- **Common Failure Modes:** Bad chunking, missing relevant docs (low recall), ignoring retrieved context (low faithfulness), or stale index.

---

## 5. AI Agents
- **Agent vs. Workflow:**
  - **Workflow:** Fixed, deterministic code paths with LLM calls at specific steps.
  - **Agent:** LLM dynamically decides which tools to call and when to stop (e.g., **ReAct**: Reason → Act → Observe loop).
- **Key Components:** Tools, Memory (short-term conversation + long-term external), Planning, and **Max-iteration / budget guardrails** to prevent infinite loops.
- **LangGraph (`StateGraph`):** Models cyclic agent workflows as a typed state graph (`TypedDict`/`Annotated` **reducers** like `add_messages` merge node updates rather than overwriting) with conditional edges, checkpointing, and **async state** execution (`ainvoke` / `astream`) for concurrent I/O and HITL pauses.
- **Human-in-the-Loop (HITL):** Require user approval before high-impact actions (e.g., sending emails, deleting data, payments).

---

## 6. Evaluations & Security
- **RAG Metrics:**
  - **Retrieval:** Recall@k, Precision@k, MRR, and **NDCG@k** (position-aware ranking quality with logarithmic discount).
  - **RAGAS / Context & Generation:** **Context Precision** (relevant chunks ranked above noise), **Context Recall** (ground-truth facts covered by retrieved chunks), **Faithfulness** (grounded in context, no hallucination), and **Answer Relevance** (answers the user's question).
- **LLM-as-a-Judge:** Use a strong LLM with a clear rubric to score outputs at scale; validate against human labels.
- **Security:**
  - **Prompt Injection:** Untrusted user/retrieved text hijacking system instructions. Mitigate with input/output guardrails, least-privilege tools, and strict data/instruction separation.
  - **PII & Secrets:** Redact sensitive data before sending to external LLM APIs or logging.

---

## 7. AI System Design & Production
- **Key Metrics:** **TTFT** (Time to First Token), **TPOT** (Time Per Output Token), **Latency**, **Throughput**, **Cost per request**.
- **Cost & Latency Optimizations:**
  - Prompt/semantic caching
  - Model routing (cheap model for simple tasks, strong model for hard tasks)
  - Shorter prompts & concise structured outputs
  - Async/concurrent tool & retrieval calls
