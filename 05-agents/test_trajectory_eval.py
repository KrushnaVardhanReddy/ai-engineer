"""Pytest-runnable tool trajectory evaluation for AI agents.

Run with:
    pytest 05-agents/test_trajectory_eval.py -v
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict


def run_mock_support_agent(user_prompt: str) -> list[ToolCall]:
    """Deterministic mock agent returning a tool trajectory."""
    if "refund" in user_prompt.lower():
        return [
            ToolCall("lookup_order", {"order_id": "ORD-123"}),
            ToolCall("check_refund_policy", {"days_since_purchase": 10}),
            ToolCall("issue_refund", {"order_id": "ORD-123", "amount": 49.0}),
        ]
    return [ToolCall("search_faq", {"query": user_prompt})]


def assert_trajectory(
    trajectory: list[ToolCall],
    expected_order: list[str],
    max_steps: int,
) -> None:
    assert len(trajectory) <= max_steps, (
        f"Exceeded step budget: {len(trajectory)} > {max_steps}"
    )
    actual_names = [call.name for call in trajectory]
    assert actual_names == expected_order, (
        f"Unexpected tool order: {actual_names} != {expected_order}"
    )


def test_refund_trajectory_order_and_budget() -> None:
    trajectory = run_mock_support_agent("Please issue a refund for ORD-123.")
    assert_trajectory(
        trajectory,
        expected_order=["lookup_order", "check_refund_policy", "issue_refund"],
        max_steps=4,
    )
    assert trajectory[-1].args["order_id"] == "ORD-123"


def test_faq_trajectory_stays_within_budget() -> None:
    trajectory = run_mock_support_agent("What are your support hours?")
    assert_trajectory(
        trajectory,
        expected_order=["search_faq"],
        max_steps=2,
    )
