# Module 05: AI Agents & Context Engineering

**Duration:** 20 Days (Days 46–65 · Jan 19 – Feb 7, 2027)  
**Goal:** Build bounded, production-ready AI agents from **both worlds**: pure-Python fundamentals (ReAct loop, reliable tool execution, safety guardrails) and **LangGraph `StateGraph`** (typed state, reducers, `async def` nodes, conditional edges, and concurrency).

---

## Quick Theory (The 20%)

1. **Workflow vs. Agent:**
   - **Workflow:** Deterministic, code-defined control flow where LLMs are called at fixed steps (cheaper, easier to test, more predictable).
   - **Agent:** The LLM dynamically chooses which tool to invoke and when to stop via a **ReAct** loop (`Reason → Act → Observe`). Use agents only when the path cannot be hard-coded upfront.
2. **Context Engineering for Long-Horizon Tasks:**
   - Every tool output gets appended to the conversation history. Raw API payloads or huge documents rapidly fill the context window and degrade reasoning (*lost in the middle*).
   - Trim/summarize bulky tool outputs before appending them, and keep tool schemas concise and unambiguous.
3. **Guardrails Are Mandatory:**
   - Autonomous loops can spin forever, hallucinate tool names/arguments, burn token budgets, or run destructive actions.
   - Always enforce `max_steps`, a `token_budget`, strict tool argument validation, and **Human-in-the-Loop (HITL)** confirmation for write/irreversible tools.
4. **Pure Python ReAct vs. LangGraph `StateGraph`:**
   - **Pure Python (`react_agent.py`, `agent_with_guardrails.py`):** Zero-magic control loop so you deeply understand prompt/observation formatting, token accounting, loop detection, and HITL gates.
   - **LangGraph `StateGraph` (`langgraph_agent.py`):** Production orchestration using an explicit state machine (`TypedDict` state + `async def` nodes + `add_conditional_edges`) with native support for parallel fan-out/fan-in, checkpointing, and durable HITL interrupts.
5. **Async State Updates & Reducers (`Annotated[list, operator.add]`):**
   - In a concurrent `StateGraph` superstep, multiple `async def` nodes read the same immutable state snapshot and return partial delta dicts (e.g., `{"tool_results": [item]}`).
   - Without a reducer, parallel writes to the same key would cause a **last-write-wins race condition** or force coarse global locks around state mutation. Annotating fields with `Annotated[list[...], operator.add]` merges deltas deterministically after the superstep—no manual locking, no lost updates.
6. **Concurrency Model — `asyncio` vs. `multiprocessing`:**
   - **`asyncio` (I/O-bound tasks):** Best for concurrent LLM API calls, HTTP tools, and DB/vector lookups where tasks spend >95% of wall-clock time waiting on network sockets.
   - **`multiprocessing` / `ProcessPoolExecutor` (CPU-bound tasks):** Required for heavy local computation (PDF/OCR parsing, local reranker/embedding inference, AST/static analysis) so CPU work does not contend on the Python GIL and freeze the `asyncio` event loop.

7. **Production Agent Patterns:**
   - **Self-correcting loops** in LangGraph (query rewriting, document grading, adaptive retrieval).
   - **Multi-agent orchestration** (subagents/handoffs) and **structured-data (text-to-SQL)** agents.
   - **MCP (Model Context Protocol):** building and connecting MCP servers/clients for standardized tool & data access.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): ReAct Agent & Tool Registry (`react_agent.py`)
**Real Use Case:** An internal support assistant that answers multi-step user questions by looking up order records and running deterministic calculations instead of guessing.  
**What You're Learning:** Tool registration, JSON action dispatch, handling unknown tools or invalid arguments gracefully, and running a clean `Thought → Action → Observation` loop.

- **Input:**
  ```python
  agent.run("What is the status of order ORD-102 and what is 15% of its total?")
  ```
- **Rules:**
  - Register typed tools (`lookup_order`, `calculator`) in a tool registry.
  - Parse the model's structured step (`{"action": "...", "action_input": {...}}` or `{"final_answer": "..."}`).
  - If the model requests an unknown tool or raises a tool error, return the error text as an `Observation` so the agent can recover instead of crashing.
  - Stop cleanly if `max_steps` is reached.
- **Expected Output:**
  ```text
  [Step 1] Action: lookup_order({'order_id': 'ORD-102'})
  [Step 1] Observation: {"order_id": "ORD-102", "status": "shipped", "total": 240.0}
  [Step 2] Action: calculator({'expression': '240.0 * 0.15'})
  [Step 2] Observation: 36.0
  Final Answer: Order ORD-102 is shipped (total $240.00), and 15% of its total is $36.00.
  ```
- **Done when:** Running `python react_agent.py` completes the multi-step query and cleanly recovers from an invalid tool test case.

### Task 2 (Intermediate): Guardrailed Agent with Budgets & HITL (`agent_with_guardrails.py`)
**Real Use Case:** A customer operations agent allowed to read account info automatically, but gated by token/step budgets and explicit human approval before issuing refunds or modifying records.  
**What You're Learning:** Policy enforcement at the tool boundary, token-budget tracking, loop detection, and Human-in-the-Loop (HITL) approval callbacks.

- **Input:**
  - Query 1 (Approved): `"Refund $45.00 for order ORD-102 due to damaged item."` with `approval_fn` returning `True`.
  - Query 2 (Denied): `"Refund $45.00 for order ORD-102 due to damaged item."` with `approval_fn` returning `False`.
  - Query 3 (Runaway loop): Simulated looping model exceeding `max_steps=3` or `token_budget=300`.
- **Expected Output:**
  ```python
  # Query 1 -> status="completed", tool "issue_refund" executed once, trace recorded
  # Query 2 -> status="blocked_by_human", refund tool NOT executed
  # Query 3 -> status="stopped_max_steps" or "stopped_token_budget" (no infinite loop)
  ```
- **Done when:** Running `python agent_with_guardrails.py` demonstrates safe execution, HITL denial blocking the destructive tool, and budget/step termination.

### Task 3 (Advanced): LangGraph `StateGraph` with Async Nodes & Reducers (`langgraph_agent.py`)
**Real Use Case:** An order-support agent that classifies incoming queries, fans out concurrently to Orders + Shipping APIs in parallel `async def` nodes, conditionally routes to a discount calculator, and synthesizes a grounded answer.  
**What You're Learning:** `StateGraph`, `TypedDict` state + `Annotated[list, operator.add]` reducers, `async def` nodes, conditional edges (`add_conditional_edges`), concurrent fan-out/fan-in without state locks, and `asyncio` vs. `multiprocessing`.

- **Setup (when ready for live LangGraph / `ChatOpenAI`):**
  ```bash
  pip install langgraph langchain-openai
  ```
  *(If these packages are not yet installed in `.venv`, `langgraph_agent.py` automatically runs a pure-Python async `StateGraph` fallback simulator with identical `operator.add` reducer semantics; pass `--live` once installed with `.env` configured to use `ChatOpenAI`.)*
- **Input:**
  ```python
  await run_query("Check status and shipping ETA for ORD-102 and apply a 15% discount.")
  ```
- **Expected Output:**
  - `router` routes to `dispatch_lookup` → `order_node` + `shipping_node` execute concurrently (~50ms total instead of ~100ms sequential) → `operator.add` merges both `tool_results` and `audit_log` deltas cleanly → `merge_lookup` conditionally routes to `calculator_node` → `synthesize` returns the final answer.
- **Done when:** Running `python langgraph_agent.py` completes both the concurrent lookup + conditional discount path and the direct-reply path without race conditions.

### Task 4 (Complex): Context-Engineered Production Agent (`projects/03-production-agent/`)
**Real Use Case:** A multi-step research and ops agent handling large tool outputs (logs, search results, long docs) across 8–15 steps without exceeding context limits or losing track of the original goal.
- **Input:** A multi-part task requiring 5+ tool calls where two tools return verbose payloads (2,000+ chars each).
- **Requirements:**
  - Truncate/summarize oversized tool observations before inserting them into message history.
  - Maintain a structured working state (goal, completed sub-tasks, findings) separate from raw message logs.
  - Emit a structured JSON execution trace (`steps`, `tools_used`, `tokens_used`, `latency_ms`, `stop_reason`).
- **Expected Output:** Concise final report citing tool findings, total context tokens staying under budget, and a complete audit trace ready for evaluation.

---

## Pitfalls & Important Things to Remember
- **Giving an agent too many tools:** 20 overlapping tools confuse tool selection. Keep tools focused, well-named, and strictly typed.
- **Using `eval()` for math tools:** Never run raw `eval(expr)` on LLM-generated strings—use an AST-safe evaluator or dedicated functions.
- **Swallowing tool exceptions:** Crashing the whole agent on a single bad argument wastes prior steps; returning `"ToolError: ..."` as an observation lets the LLM self-correct.
- **Mutating shared state across concurrent async nodes without reducers:** Returning full overwritten lists instead of delta lists with `Annotated[list, operator.add]` causes silent data loss in parallel fan-out supersteps.
- **Running CPU-bound parsing/inference directly inside `async def` nodes:** Heavy CPU loops block the `asyncio` event loop and stall every other concurrent LLM/HTTP call; offload CPU work with `asyncio.to_thread` or `ProcessPoolExecutor` (`multiprocessing`).
- **Skipping HITL for side effects:** Read-only tools can be autonomous; anything that mutates data, spends money, or messages external users needs confirmation or strict scoping.

---

## Interview Takeaway
> *"I understand pure-Python ReAct fundamentals—bounded `max_steps`, token budgets, safe observation truncation, and HITL gates—and scale them in production with LangGraph `StateGraph`, using `Annotated[list, operator.add]` reducers for lock-free concurrent async state updates, `asyncio` for I/O-bound tool/LLM fan-out, and `multiprocessing` for CPU-bound workloads."*
