# Module 05: AI Agents & Context Engineering

**Duration:** 20 Days (Days 46–65 · Jan 19 – Feb 7, 2027)  
**Goal:** Build bounded, production-ready AI agents in both pure Python (ReAct loop, budgets, HITL guardrails) and **LangGraph `StateGraph`** (typed state, `operator.add` reducers, `async def` nodes, conditional edges).

---

## What
Autonomous **ReAct** (`Reason → Act → Observe`) loops, context engineering (trimming/summarizing bulky tool outputs), safety guardrails (`max_steps`, `token_budget`, Human-in-the-Loop gates), and **LangGraph `StateGraph`** orchestration with **MCP (Model Context Protocol)** and `asyncio` vs. `multiprocessing` concurrency.

## Why
Autonomous loops can spin forever, burn token budgets, or run destructive actions. Knowing when to use a deterministic **workflow** vs. an **agent**, bounding loops with budgets/HITL, and using `Annotated[list, operator.add]` reducers to prevent parallel state race conditions are core production and interview skills.

## How
```python
from typing import Annotated, TypedDict
import operator

class AgentState(TypedDict):
    query: str
    # Reducer merges parallel async node deltas deterministically (no race conditions)
    tool_results: Annotated[list[str], operator.add]
```
- **`asyncio` vs. `multiprocessing`:** Use `asyncio` for I/O-bound LLM/HTTP/DB calls; use `ProcessPoolExecutor` for CPU-bound PDF/OCR or local embedding inference so you don't block the event loop.

## Practical
1. **Simple — ReAct Agent (`react_agent.py`):** Implement a `Thought → Action → Observation` loop with `lookup_order` and `calculator`, recovering cleanly from unknown tools.
   - Run: `python react_agent.py`
2. **Intermediate — Guardrailed Agent & HITL (`agent_with_guardrails.py`):** Enforce `max_steps`, `token_budget`, and an `approval_fn` HITL gate before `issue_refund`.
   - Run: `python agent_with_guardrails.py`
3. **Advanced — LangGraph `StateGraph` (`langgraph_agent.py`):** Fan out concurrently to `order_node` + `shipping_node` with `operator.add` reducers and conditional routing.
   - Run: `python langgraph_agent.py` (uses pure-Python async fallback if `langgraph` isn't installed; pass `--live` with `.env` for `ChatOpenAI`).
4. **Capstone:** Build `projects/03-production-agent/` with context-engineered observation truncation and structured JSON execution traces.

---

## Interview Takeaway
> *"I default to deterministic workflows and only use ReAct/LangGraph agents when the path can't be hard-coded—always enforcing `max_steps`, `token_budget`, HITL gates on write tools, and `operator.add` reducers for concurrent `async` nodes."*
