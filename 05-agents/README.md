# Module 05: AI Agents & Context Engineering

**Duration:** 20 Days (Days 46–65 · Jan 19 – Feb 7, 2027)  
**Goal:** Build bounded, production-ready AI agents using the ReAct loop, reliable tool execution, context management, and safety guardrails (step limits, token budgets, and human-in-the-loop approval).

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

### Task 3 (Complex): Context-Engineered Production Agent (`projects/03-production-agent/`)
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
- **Skipping HITL for side effects:** Read-only tools can be autonomous; anything that mutates data, spends money, or messages external users needs confirmation or strict scoping.

---

## Interview Takeaway
> *"I prefer deterministic workflows by default and reach for a ReAct agent only when dynamic tool routing is needed—always bounded by `max_steps`, token budgets, safe observation truncation, and human-in-the-loop gates on high-impact tools."*
