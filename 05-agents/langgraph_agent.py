"""LangGraph StateGraph agent with async nodes, reducers, and conditional routing.

Why reducers (`Annotated[list, operator.add]`) matter for async concurrency:
    In LangGraph, a graph executes in discrete supersteps. When two or more
    `async def` nodes run concurrently in the same superstep (e.g., fanning out
    to `order_node` and `shipping_node` in parallel), each node reads the same
    immutable pre-step state snapshot and returns only a partial delta dict:

        order_node    -> {"tool_results": [{"source": "orders", ...}]}
        shipping_node -> {"tool_results": [{"source": "shipping", ...}]}

    Without a reducer, concurrent writes to `"tool_results"` would either cause
    a last-write-wins race condition (silently dropping one node's output) or
    require coarse-grained state locks around every node. By annotating a field
    with `Annotated[list[...], operator.add]`, the runtime deterministically
    concatenates each node's returned list delta at the end of the superstep—no
    manual locks, no lost updates.

Concurrency model (`asyncio` vs `multiprocessing`):
    - Use `asyncio` (`async def` nodes) for I/O-bound agent work: concurrent LLM
      requests, HTTP tool calls, and database/vector lookups.
    - Offload CPU-bound work (local rerankers, OCR/PDF parsing, large document
      chunking) to `multiprocessing` / `ProcessPoolExecutor` so heavy CPU work
      does not block the `asyncio` event loop or contend on the GIL.

Usage:
    python langgraph_agent.py          # Mock/deterministic mode (or fallback if langgraph not installed)
    python langgraph_agent.py --live   # Live LLM mode via ChatOpenAI + .env (requires langgraph & langchain-openai)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import operator
import os
import re
import time
from typing import Annotated, Any, Callable, TypedDict

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in bare environments
    def load_dotenv() -> bool:
        return False

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"


DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


class AgentState(TypedDict):
    """Shared graph state with `operator.add` reducers for concurrent-safe list merges."""

    query: str
    order_id: str
    route: str
    steps: int
    max_steps: int
    needs_discount: bool
    use_live_llm: bool
    # Reducers prevent lost-update race conditions when parallel async nodes
    # return partial deltas for the same key during one superstep.
    audit_log: Annotated[list[str], operator.add]
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    final_answer: str


# ---------------------------------------------------------------------------
# Simulated Async I/O Tools (Orders API, Shipping API, Discount Calculator)
# ---------------------------------------------------------------------------

ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-101": {"order_id": "ORD-101", "status": "processing", "total": 89.50},
    "ORD-102": {"order_id": "ORD-102", "status": "shipped", "total": 240.00},
}

SHIPPING_DB: dict[str, dict[str, Any]] = {
    "ORD-101": {"carrier": "UPS", "eta_days": 3, "tracking": "1Z999AA101"},
    "ORD-102": {"carrier": "FedEx", "eta_days": 1, "tracking": "FX888BB102"},
}


async def fetch_order_status(order_id: str) -> dict[str, Any]:
    """Simulate an async I/O-bound call to an orders microservice."""
    await asyncio.sleep(0.05)
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"source": "orders_api", "error": f"Order '{order_id}' not found"}
    return {"source": "orders_api", **order}


async def fetch_shipping_eta(order_id: str) -> dict[str, Any]:
    """Simulate an async I/O-bound call to a shipping carrier API."""
    await asyncio.sleep(0.05)
    shipping = SHIPPING_DB.get(order_id.upper())
    if not shipping:
        return {"source": "shipping_api", "error": f"No shipment for '{order_id}'"}
    return {"source": "shipping_api", "order_id": order_id.upper(), **shipping}


async def compute_discount(total: float, rate: float = 0.15) -> dict[str, Any]:
    """Simulate a quick async tool step for discount math."""
    await asyncio.sleep(0.01)
    discount = round(total * rate, 2)
    return {
        "source": "discount_tool",
        "rate": rate,
        "discount_amount": discount,
        "discounted_total": round(total - discount, 2),
    }


def _extract_order_id(text: str) -> str:
    match = re.search(r"ORD-\d+", text.upper())
    return match.group(0) if match else ""


def _build_live_llm() -> Any:
    """Create a ChatOpenAI client from .env (`LLM_BASE_URL`, `LLM_API_KEY`)."""
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not base_url or not api_key:
        raise ValueError("LLM_BASE_URL and LLM_API_KEY must be set in .env for --live mode")
    return ChatOpenAI(base_url=base_url, api_key=api_key, model=model, temperature=0.0, max_tokens=300)


# ---------------------------------------------------------------------------
# Async StateGraph Nodes
# ---------------------------------------------------------------------------


async def router_node(state: AgentState) -> dict[str, Any]:
    """Classify the query and decide whether to fan out to lookup tools."""
    query = state["query"]
    order_id = _extract_order_id(query)
    needs_discount = any(tok in query.lower() for tok in ("discount", "15%", "percent"))

    if state.get("use_live_llm") and LANGGRAPH_AVAILABLE:
        llm = _build_live_llm()
        prompt = (
            "Return JSON only: {\"route\": \"lookup\" | \"direct\", \"order_id\": \"ORD-... or empty\"}. "
            f"Query: {query}"
        )
        resp = await llm.ainvoke([SystemMessage(content="You are a strict JSON router."), HumanMessage(content=prompt)])
        try:
            parsed = json.loads(str(resp.content).strip())
            route = parsed.get("route", "lookup" if order_id else "direct")
            order_id = parsed.get("order_id") or order_id
        except json.JSONDecodeError:
            route = "lookup" if order_id else "direct"
    else:
        route = "lookup" if order_id else "direct"

    return {
        "order_id": order_id,
        "route": route,
        "steps": state["steps"] + 1,
        "needs_discount": needs_discount,
        "audit_log": [f"[router] route={route} order_id={order_id or 'none'} needs_discount={needs_discount}"],
    }


async def dispatch_lookup_node(state: AgentState) -> dict[str, Any]:
    """Fan-out anchor node triggering parallel order + shipping lookups."""
    return {
        "steps": state["steps"] + 1,
        "audit_log": [f"[dispatch_lookup] fanning out concurrent async lookups for {state['order_id']}"],
    }


async def order_node(state: AgentState) -> dict[str, Any]:
    """Async branch 1: fetches order record concurrently with shipping_node."""
    result = await fetch_order_status(state["order_id"])
    return {
        "tool_results": [result],
        "audit_log": [f"[order_node] fetched {state['order_id']} status={result.get('status', 'error')}"],
    }


async def shipping_node(state: AgentState) -> dict[str, Any]:
    """Async branch 2: fetches carrier ETA concurrently with order_node."""
    result = await fetch_shipping_eta(state["order_id"])
    return {
        "tool_results": [result],
        "audit_log": [f"[shipping_node] fetched carrier={result.get('carrier', 'error')}"],
    }


async def merge_lookup_node(state: AgentState) -> dict[str, Any]:
    """Fan-in barrier: runs once after both async lookup branches have merged."""
    return {
        "audit_log": [f"[merge_lookup] merged {len(state['tool_results'])} concurrent tool result(s)"],
    }


async def calculator_node(state: AgentState) -> dict[str, Any]:
    """Optional conditional tool node: computes discount from fetched order total."""
    order_entry = next((r for r in state["tool_results"] if r.get("source") == "orders_api"), {})
    total = float(order_entry.get("total", 0.0))
    if total <= 0:
        return {
            "steps": state["steps"] + 1,
            "audit_log": ["[calculator_node] skipped discount (no valid order total)"],
        }
    calc = await compute_discount(total, rate=0.15)
    return {
        "steps": state["steps"] + 1,
        "tool_results": [calc],
        "audit_log": [f"[calculator_node] computed 15% discount=${calc['discount_amount']:.2f}"],
    }


async def synthesize_node(state: AgentState) -> dict[str, Any]:
    """Combine reduced tool_results into a grounded final answer."""
    results = state["tool_results"]
    if not results:
        answer = "No order lookup required. Ask me about an order like ORD-101 or ORD-102."
    elif state.get("use_live_llm") and LANGGRAPH_AVAILABLE:
        llm = _build_live_llm()
        resp = await llm.ainvoke(
            [
                SystemMessage(content="Summarize the order, shipping, and discount facts concisely."),
                HumanMessage(content=f"Query: {state['query']}\nTool Results: {json.dumps(results)}"),
            ]
        )
        answer = str(resp.content).strip()
    else:
        by_source = {item.get("source"): item for item in results}
        order = by_source.get("orders_api", {})
        ship = by_source.get("shipping_api", {})
        disc = by_source.get("discount_tool")
        if "error" in order:
            answer = f"Could not complete lookup: {order['error']}."
        else:
            answer = (
                f"Order {order['order_id']} is {order['status']} (total ${order['total']:.2f}), "
                f"shipping via {ship.get('carrier', 'N/A')} (ETA {ship.get('eta_days', '?')} day(s))."
            )
            if disc:
                answer += f" With 15% discount (-${disc['discount_amount']:.2f}), net total is ${disc['discounted_total']:.2f}."

    return {
        "steps": state["steps"] + 1,
        "final_answer": answer,
        "audit_log": ["[synthesize] produced final response"],
    }


# ---------------------------------------------------------------------------
# Conditional Edge Routers
# ---------------------------------------------------------------------------


def route_after_router(state: AgentState) -> str:
    """Route to concurrent lookup fan-out or direct synthesis."""
    if state["steps"] >= state["max_steps"]:
        return "synthesize"
    return "dispatch_lookup" if state["route"] == "lookup" else "synthesize"


def route_after_fanin(state: AgentState) -> str:
    """After parallel lookups merge, conditionally route to discount calculator."""
    if state["steps"] >= state["max_steps"]:
        return "synthesize"
    already_calculated = any(r.get("source") == "discount_tool" for r in state["tool_results"])
    if state.get("needs_discount") and not already_calculated:
        return "calculator_node"
    return "synthesize"


# ---------------------------------------------------------------------------
# Graph Builder (Real LangGraph + Pure-Python Async Reducer Fallback)
# ---------------------------------------------------------------------------


class _FallbackCompiledGraph:
    """Minimal pure-Python async StateGraph simulator used when langgraph is not installed.

    Mirrors LangGraph's superstep execution and `operator.add` reducer semantics
    so learners can run and inspect concurrent state merges before installing
    external packages.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, Callable[[AgentState], Any]] = {
            "router": router_node,
            "dispatch_lookup": dispatch_lookup_node,
            "order_node": order_node,
            "shipping_node": shipping_node,
            "merge_lookup": merge_lookup_node,
            "calculator_node": calculator_node,
            "synthesize": synthesize_node,
        }

    @staticmethod
    def _apply_deltas(state: AgentState, deltas: list[dict[str, Any]]) -> AgentState:
        merged = dict(state)
        for delta in deltas:
            for key, value in delta.items():
                if key in ("audit_log", "tool_results"):
                    merged[key] = operator.add(list(merged[key]), list(value))
                else:
                    merged[key] = value
        return merged  # type: ignore[return-value]

    async def ainvoke(self, initial_state: AgentState) -> AgentState:
        state = self._apply_deltas(initial_state, [await self.nodes["router"](initial_state)])
        next_step = route_after_router(state)

        if next_step == "dispatch_lookup":
            state = self._apply_deltas(state, [await self.nodes["dispatch_lookup"](state)])
            # Fan-out superstep: run both async nodes concurrently on the SAME snapshot
            snapshot: AgentState = dict(state)  # type: ignore[assignment]
            deltas = await asyncio.gather(
                self.nodes["order_node"](snapshot),
                self.nodes["shipping_node"](snapshot),
            )
            state = self._apply_deltas(state, list(deltas))
            state = self._apply_deltas(state, [await self.nodes["merge_lookup"](state)])

            if route_after_fanin(state) == "calculator_node":
                state = self._apply_deltas(state, [await self.nodes["calculator_node"](state)])

        state = self._apply_deltas(state, [await self.nodes["synthesize"](state)])
        return state


def build_agent_graph() -> Any:
    """Compile the LangGraph StateGraph (or return fallback simulator if uninstalled)."""
    if not LANGGRAPH_AVAILABLE:
        return _FallbackCompiledGraph()

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("dispatch_lookup", dispatch_lookup_node)
    builder.add_node("order_node", order_node)
    builder.add_node("shipping_node", shipping_node)
    builder.add_node("merge_lookup", merge_lookup_node)
    builder.add_node("calculator_node", calculator_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"dispatch_lookup": "dispatch_lookup", "synthesize": "synthesize"},
    )
    # Fan-out: both async nodes run concurrently in one superstep and share state safely via `operator.add`
    builder.add_edge("dispatch_lookup", "order_node")
    builder.add_edge("dispatch_lookup", "shipping_node")
    # Fan-in: merge_lookup runs once after both parallel branches finish
    builder.add_edge("order_node", "merge_lookup")
    builder.add_edge("shipping_node", "merge_lookup")
    builder.add_conditional_edges(
        "merge_lookup",
        route_after_fanin,
        {"calculator_node": "calculator_node", "synthesize": "synthesize"},
    )
    builder.add_edge("calculator_node", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


async def run_query(query: str, use_live_llm: bool = False) -> AgentState:
    graph = build_agent_graph()
    initial_state: AgentState = {
        "query": query,
        "order_id": "",
        "route": "",
        "steps": 0,
        "max_steps": 6,
        "needs_discount": False,
        "use_live_llm": use_live_llm,
        "audit_log": [],
        "tool_results": [],
        "final_answer": "",
    }
    return await graph.ainvoke(initial_state)


async def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph async StateGraph demo")
    parser.add_argument("--live", action="store_true", help="Use live ChatOpenAI from .env")
    args = parser.parse_args()

    if not LANGGRAPH_AVAILABLE:
        print(
            "[Fallback Mode] 'langgraph' / 'langchain-openai' not installed in .venv.\n"
            "Running pure-Python async StateGraph simulation with identical operator.add reducer semantics.\n"
            "Install real packages with: pip install langgraph langchain-openai\n"
        )
    elif args.live:
        print("[Live Mode] Using LangGraph StateGraph + ChatOpenAI from .env\n")
    else:
        print("[LangGraph Mock Mode] Using compiled LangGraph StateGraph (pass --live for LLM calls)\n")

    queries = [
        "Check status and shipping ETA for ORD-102 and apply a 15% discount.",
        "Hello! What can you help me with?",
    ]

    for idx, query in enumerate(queries, start=1):
        t0 = time.perf_counter()
        result = await run_query(query, use_live_llm=args.live)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(f"=== Run {idx}: {query} ===")
        print(f"Elapsed: {elapsed_ms:.1f} ms | Steps: {result['steps']}")
        for entry in result["audit_log"]:
            print(" ", entry)
        print("Tool Results (merged via operator.add):", json.dumps(result["tool_results"]))
        print("Final Answer:", result["final_answer"], "\n")


if __name__ == "__main__":
    asyncio.run(main())
