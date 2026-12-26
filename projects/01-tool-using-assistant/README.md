# Project 1: Tool-Using Assistant

**Phase:** Days 8–20 (Module 03)  
**Goal:** Build a streaming, tool-using CLI or FastAPI assistant with structured outputs, observability, and deterministic tests.

---

## Architecture & Core Features
- **Messages API & Sliding Window:** Stateless history management with `system` / `user` / `assistant` roles.
- **SSE Streaming:** Live token streaming with Time-to-First-Token (TTFT) and total latency tracking.
- **Structured Outputs:** Pydantic-validated JSON extraction with retry-on-validation-error.
- **Tool / Function Calling:** Safe tool registry, JSON schema dispatch, and multi-step execution loop (`max_steps`).
- **Prompt Caching:** Static system prompt and tool definitions placed first to maximize KV-cache hits and reduce latency/cost.
- *(Optional)* **Vision / Multimodal Input:** Support image + text content blocks in the Messages API.
- **Observability & Testing:**
  - **Langfuse** tracing for latency, token usage, and cost.
  - **`pytest`** unit tests with mocked LLM responses and schema validation.
