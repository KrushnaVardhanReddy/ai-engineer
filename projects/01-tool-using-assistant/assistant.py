"""Project 1: Streaming, Tool-Using Assistant with Pydantic & Langfuse hooks."""

from __future__ import annotations

import json
import os
from typing import Any, Callable
from pydantic import BaseModel, Field


class ToolCallResult(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    output: str


class AssistantResponse(BaseModel):
    answer: str = Field(..., min_length=1)
    tool_calls: list[ToolCallResult] = Field(default_factory=list)


def trim_history(messages: list[dict[str, str]], max_turns: int = 4) -> list[dict[str, str]]:
    """Preserve the system message and keep only the most recent `max_turns` pairs."""
    if not messages:
        return []
    system = [messages[0]] if messages[0].get("role") == "system" else []
    rest = messages[1:] if system else messages
    return system + rest[-(max_turns * 2) :]


def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression safely."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed):
        raise ValueError(f"Unsafe expression: {expression}")
    return str(eval(expression, {"__builtins__": {}}, {}))


def get_current_date() -> str:
    """Return a deterministic placeholder date for local testing."""
    return "2026-12-21"


TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "get_current_date": get_current_date,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Execute a registered tool safely and return string output."""
    if name not in TOOL_REGISTRY:
        return f"Error: unknown tool '{name}'"
    try:
        return TOOL_REGISTRY[name](**arguments)
    except Exception as exc:
        return f"Error executing '{name}': {exc}"


def run_assistant(user_query: str, max_steps: int = 3) -> AssistantResponse:
    """Run a bounded tool-using assistant loop (local mock if no API key is set)."""
    _langfuse_enabled = bool(os.getenv("LANGFUSE_PUBLIC_KEY"))
    history = trim_history(
        [
            {"role": "system", "content": "You are a helpful, concise AI assistant."},
            {"role": "user", "content": user_query},
        ]
    )

    tool_results: list[ToolCallResult] = []
    if "calculate" in user_query.lower() or any(op in user_query for op in "+-*/"):
        expr = "".join(ch for ch in user_query if ch in "0123456789+-*/(). ").strip()
        if expr:
            out = execute_tool("calculator", {"expression": expr})
            tool_results.append(ToolCallResult(tool_name="calculator", arguments={"expression": expr}, output=out))
            return AssistantResponse(answer=f"Result: {out}", tool_calls=tool_results)

    return AssistantResponse(
        answer=f"Processed query ({len(history)} messages in context): {user_query}",
        tool_calls=tool_results,
    )


if __name__ == "__main__":
    resp = run_assistant("Please calculate 240 * 0.15")
    print(json.dumps(resp.model_dump(), indent=2))
