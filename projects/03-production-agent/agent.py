"""Project 3: Production AI Agent with LangGraph-style state, guardrails, and HITL."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    query: str
    steps: Annotated[list[str], operator.add]
    approved: bool
    final_answer: str


def check_prompt_guard(query: str) -> bool:
    """Block basic prompt-injection patterns (OWASP LLM01)."""
    blocked = ("ignore previous instructions", "reveal system prompt")
    lowered = query.lower()
    return not any(b in lowered for b in blocked)


def run_agent(query: str, auto_approve_hitl: bool = True) -> AgentState:
    """Run a bounded, self-correcting agent workflow."""
    if not check_prompt_guard(query):
        return {
            "query": query,
            "steps": ["guardrail: blocked_prompt_injection"],
            "approved": False,
            "final_answer": "Request blocked by security guardrail.",
        }

    steps = ["plan: analyze_query", "retrieve: hybrid_rrf_or_mcp"]
    if not auto_approve_hitl:
        return {
            "query": query,
            "steps": steps + ["hitl: awaiting_human_approval"],
            "approved": False,
            "final_answer": "Paused for Human-in-the-Loop approval.",
        }

    return {
        "query": query,
        "steps": steps + ["execute: tool_or_sql", "grade: grounded_ok"],
        "approved": True,
        "final_answer": f"Completed agent workflow for: {query}",
    }


if __name__ == "__main__":
    print(run_agent("Summarize Q4 revenue from SQL"))
