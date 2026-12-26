# AI Engineer 2–3 Month Roadmap

**Start Date:** Dec 5, 2026  
**Goal:** Learn AI Engineering from Python functions & APIs to production-ready systems, start interviewing around **Day 45 (Jan 18, 2027)**, and continue learning advanced topics in parallel.

**Reference:** [AI Engineering Roadmap 2026](https://ai-engineer-roadmap-2026.vercel.app/) | [100-Day Accelerated Track](https://ai-engineer-roadmap-2026.vercel.app/100-days/)

---

## Phase 1: Foundations & Core Building Blocks (Days 1–45)

### Days 1–3 (3 Days): Python Functions & Resilient APIs
- **Folder:** `01-python-and-apis/`
- **Topics:**
  - [ ] Python functions, type hints, validation (`ValueError`), `async`/`await`
  - [ ] Resilient REST API calls (`httpx`), timeouts, exponential backoff + jitter
  - [ ] Rate-limited concurrency (`asyncio.Semaphore`), `.env` secrets & `.gitignore`
- **Milestone:** Complete `validator.py`, `api_client.py`, and `batch_fetcher.py`.

### Days 4–7 (4 Days): LLM Fundamentals
- **Folder:** `02-llm-fundamentals/`
- **Topics:**
  - [ ] LLM 101: tokens, context windows, temperature/top-p, model selection & pricing
  - [ ] Calling your first LLM API with proper error handling and env config
- **Milestone:** Clean Python script calling an LLM API with token/cost logging.

### Days 8–20 (13 Days): LLM APIs & Prompt Engineering
- **Folders:** `03-llm-apis-and-prompting/`, `projects/01-tool-using-assistant/`
- **Topics:**
  - [ ] Messages API (system, user, assistant roles)
  - [ ] Streaming responses
  - [ ] Structured outputs (JSON mode / Pydantic schemas)
  - [ ] Tool / function calling & multi-step orchestration
  - [ ] Retries, timeouts, and observability (tracing with **Langfuse**)
  - [ ] Deterministic testing (`pytest` with mocked LLM responses & schema validation)
  - [ ] Prompt engineering (few-shot, chain-of-thought, prompt optimization)
- **Project 1 (`projects/01-tool-using-assistant/`):** Build a streaming, tool-using CLI or API assistant.

### Days 21–45 (25 Days): RAG (Retrieval-Augmented Generation) & Basic Evals
- **Folders:** `04-rag/`, `projects/02-rag-app/`
- **Topics:**
  - [ ] Document ingestion & layout-aware PDF parsing (`langchain-paperpilot`) + chunking strategies (pure Python + **LangChain** loaders/splitters)
  - [ ] Embeddings & vector databases (plus **LangChain** retriever/vector-store abstractions and **Postgres + `pgvector`** for production metadata filtering)
  - [ ] Hybrid search (dense + BM25/keyword) merged with **Reciprocal Rank Fusion (RRF)** & reranking
  - [ ] Query transformation, citation/grounding & **LangChain** runnable RAG chains
  - [ ] Basic RAG evaluation (faithfulness, relevance, retrieval recall)
  - [ ] *(Optional)* GraphRAG & Neo4j for multi-hop entity/relationship retrieval
- **Project 2 (`projects/02-rag-app/`):** Build and deploy an end-to-end **RAG Application** (pure-Python Hybrid RRF core + **LangChain** integration) wrapped in **FastAPI + Docker** with evaluation metrics (your primary interview anchor project).

---

## Checkpoint: Day 45 — Start Interviewing!
By Day 45, you should have:
- [ ] **2 working projects** (Tool-Using Assistant + End-to-End RAG App)
- [ ] Solid grasp of Python/APIs, LLM APIs, Prompting, and Core RAG
- [ ] Resume & GitHub updated with clear architecture READMEs

---

## Phase 2: Parallel Mode — Interviewing + Deepening (Days 46–90)

### Days 46–65 (20 Days): AI Agents & Context Engineering
- **Folders:** `05-agents/`, `projects/03-production-agent/`
- **Topics:**
  - [ ] ReAct / tool-use loops, planning, memory (pure Python fundamentals)
  - [ ] **LangGraph (`StateGraph`)**: `TypedDict` state + `Annotated[list, operator.add]` reducers, `async def` nodes, conditional edges, and self-correcting loops (query rewriting, document grading, adaptive retrieval)
  - [ ] Multi-step agent workflows, multi-agent orchestration (subagents/handoffs), human-in-the-loop (HITL), and concurrency (`asyncio` vs `multiprocessing`)
  - [ ] **MCP (Model Context Protocol), Agent Skills & A2A:** building/connecting MCP servers, packaging reusable Agent Skills, and Agent-to-Agent (A2A) delegation
  - [ ] **Tool Trajectory Evals:** evaluating *which* tools an agent called and in what order (e.g., asserting `search_docs` runs before `answer_user` without redundant loops)
  - [ ] Structured-data agents (text-to-SQL) & context engineering for long-horizon tasks
- **Project 3 (`projects/03-production-agent/`):** Build a production-style agent orchestrated with **LangGraph (`StateGraph`)** + **LangChain** tools, guardrails, and HITL gates.

### Days 66–80 (15 Days): Evals, Security & AI System Design
- **Folders:** `06-evals-security-system-design/`
- **Topics:**
  - [ ] LLM Evaluations (automated eval pipelines, LLM-as-a-judge, **Langfuse** evals)
  - [ ] AI Security (**OWASP Top 10 for LLMs**: prompt injection, insecure output handling, excessive agency, guardrails, PII/red-teaming)
  - [ ] AI System Design (latency, **Redis** caching, **model routing**—sending simple queries to fast/cheap models and complex ones to frontier models—scaling, LLMOps, and self-hosted open-weight models via **vLLM** / Hugging Face)
  - [ ] Enterprise AI Basics (document-level **RBAC/permissions** in RAG so users only retrieve authorized docs, plus **audit trails** for agent tool calls)

### Days 81–90 (10 Days): Dedicated Interview Prep
- **Folders:** `07-interview-prep/`
- **Topics:**
  - [ ] 100-question GenAI / AI Engineer interview bank
  - [ ] System design mock walkthroughs (using your RAG & Agent projects)
  - [ ] Mock interviews & gap-filling based on real interview feedback
