# Project 3: Production AI Agent

**Phase:** Days 46–65 (Module 05)  
**Goal:** Build a bounded, production-style AI agent orchestrated with **LangGraph (`StateGraph`)** + **LangChain** tools, guardrails, MCP integration, and Human-in-the-Loop (HITL) gates.

---

## Architecture & Core Features
- **LangGraph `StateGraph`:** `TypedDict` state + `Annotated[list, operator.add]` reducers, `async def` nodes, and conditional edges.
- **Self-Correcting Loops:** Query rewriting, document grading, and adaptive retrieval.
- **Multi-Agent & MCP:** Subagent handoffs, **MCP (Model Context Protocol)** servers/clients for standardized tool & data access, and structured-data (**text-to-SQL**) capabilities.
- **Guardrails & HITL:** `max_steps`, `token_budget`, strict argument validation, **OWASP Top 10 for LLMs** defenses, and Human-in-the-Loop confirmation for write/irreversible actions.
- **Observability & Audit Logging:** **Langfuse** tracing across agent steps and tool calls, plus **PII-redacted audit logging** for inputs, tool arguments, and outputs.
- **Evaluation:** **`pytest` Tool Trajectory Evals** asserting expected tool-call sequences, arguments, and termination conditions.
