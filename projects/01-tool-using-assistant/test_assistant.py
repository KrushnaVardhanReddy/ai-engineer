"""Deterministic unit tests for Project 1: Tool-Using Assistant."""

from assistant import execute_tool, run_assistant, trim_history


def test_trim_history_preserves_system():
    msgs = [{"role": "system", "content": "sys"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(12)
    ]
    trimmed = trim_history(msgs, max_turns=2)
    assert trimmed[0]["role"] == "system"
    assert len(trimmed) == 5


def test_execute_tool_calculator():
    assert execute_tool("calculator", {"expression": "10 + 5"}) == "15"
    assert "Error" in execute_tool("unknown_tool", {})


def test_run_assistant_with_calculation():
    res = run_assistant("calculate 12 * 3")
    assert "36" in res.answer
    assert len(res.tool_calls) == 1
