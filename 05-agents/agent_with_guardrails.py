import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class StopReason(str, Enum):
    COMPLETED = "completed"
    BLOCKED_BY_HUMAN = "blocked_by_human"
    MAX_STEPS = "stopped_max_steps"
    TOKEN_BUDGET = "stopped_token_budget"
    REPEATED_ACTION = "stopped_repeated_action"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., str]
    requires_approval: bool = False


@dataclass
class GuardrailConfig:
    max_steps: int = 5
    token_budget: int = 1200
    max_observation_chars: int = 400


@dataclass
class GuardedAgentResult:
    status: StopReason
    answer: str
    steps_taken: int
    tokens_used: int
    trace: list[dict[str, Any]] = field(default_factory=list)


REFUND_LEDGER: list[dict[str, Any]] = []


def get_order(order_id: str) -> str:
    """Read-only tool: fetch sample order details."""
    return json.dumps({"order_id": order_id, "customer": "alice@example.com", "total": 45.0})


def issue_refund(order_id: str, amount: float, reason: str) -> str:
    """High-impact write tool: records a refund in the ledger."""
    if amount <= 0:
        raise ValueError("Refund amount must be positive")
    entry = {"order_id": order_id, "amount": amount, "reason": reason}
    REFUND_LEDGER.append(entry)
    return json.dumps({"refund_status": "issued", **entry})


def _estimate_tokens(text: str) -> int:
    """Fast token approximation (~4 chars/token) for local budget enforcement."""
    return max(1, len(text) // 4)


class GuardrailedAgent:
    """Agent enforcing step limits, token budgets, loop detection, and HITL gates."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, str]]], dict[str, Any]],
        tools: dict[str, ToolSpec],
        config: GuardrailConfig | None = None,
        approval_fn: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.tools = tools
        self.config = config or GuardrailConfig()
        self.approval_fn = approval_fn or (lambda _tool, _args: False)

    def run(self, query: str) -> GuardedAgentResult:
        messages = [{"role": "user", "content": query}]
        tokens_used = _estimate_tokens(query)
        trace: list[dict[str, Any]] = []
        seen_calls: set[str] = set()

        for step in range(1, self.config.max_steps + 1):
            if tokens_used >= self.config.token_budget:
                return GuardedAgentResult(
                    status=StopReason.TOKEN_BUDGET,
                    answer="Stopped: token budget exceeded.",
                    steps_taken=step - 1,
                    tokens_used=tokens_used,
                    trace=trace,
                )

            decision = self.llm_fn(messages)
            tokens_used += _estimate_tokens(json.dumps(decision))

            if "final_answer" in decision:
                return GuardedAgentResult(
                    status=StopReason.COMPLETED,
                    answer=str(decision["final_answer"]),
                    steps_taken=step,
                    tokens_used=tokens_used,
                    trace=trace,
                )

            action = str(decision.get("action", "")).strip()
            args = decision.get("action_input", {})
            call_sig = f"{action}:{json.dumps(args, sort_keys=True)}"

            if call_sig in seen_calls:
                return GuardedAgentResult(
                    status=StopReason.REPEATED_ACTION,
                    answer=f"Stopped: detected repeated identical tool call '{action}'.",
                    steps_taken=step,
                    tokens_used=tokens_used,
                    trace=trace,
                )
            seen_calls.add(call_sig)

            spec = self.tools.get(action)
            if spec is None:
                observation = f"ToolError: unknown tool '{action}'"
            else:
                if spec.requires_approval and not self.approval_fn(action, args):
                    trace.append({"step": step, "action": action, "args": args, "approved": False})
                    return GuardedAgentResult(
                        status=StopReason.BLOCKED_BY_HUMAN,
                        answer=f"Action '{action}' denied by human reviewer.",
                        steps_taken=step,
                        tokens_used=tokens_used,
                        trace=trace,
                    )
                try:
                    raw_obs = spec.fn(**args)
                    observation = raw_obs[: self.config.max_observation_chars]
                except Exception as exc:
                    observation = f"ToolError: {exc}"

            tokens_used += _estimate_tokens(observation)
            trace.append({"step": step, "action": action, "args": args, "observation": observation})
            messages.append({"role": "assistant", "content": json.dumps(decision)})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return GuardedAgentResult(
            status=StopReason.MAX_STEPS,
            answer="Stopped: reached max_steps limit.",
            steps_taken=self.config.max_steps,
            tokens_used=tokens_used,
            trace=trace,
        )


def _refund_mock_llm(messages: list[dict[str, str]]) -> dict[str, Any]:
    obs = [m["content"] for m in messages if m["content"].startswith("Observation:")]
    if "loop" in messages[0]["content"].lower():
        return {"action": "get_order", "action_input": {"order_id": "ORD-102"}}
    if not obs:
        return {"action": "get_order", "action_input": {"order_id": "ORD-102"}}
    if len(obs) == 1:
        return {
            "action": "issue_refund",
            "action_input": {"order_id": "ORD-102", "amount": 45.0, "reason": "damaged item"},
        }
    return {"final_answer": f"Refund completed: {obs[-1]}"}


if __name__ == "__main__":
    tools = {
        "get_order": ToolSpec(name="get_order", fn=get_order, requires_approval=False),
        "issue_refund": ToolSpec(name="issue_refund", fn=issue_refund, requires_approval=True),
    }

    print("--- 1. HITL Approved ---")
    approved_agent = GuardrailedAgent(
        llm_fn=_refund_mock_llm,
        tools=tools,
        approval_fn=lambda tool, args: True,
    )
    res1 = approved_agent.run("Refund $45.00 for order ORD-102 due to damaged item.")
    print(res1.status.value, "|", res1.answer, "| Ledger count:", len(REFUND_LEDGER))

    print("\n--- 2. HITL Denied ---")
    denied_agent = GuardrailedAgent(
        llm_fn=_refund_mock_llm,
        tools=tools,
        approval_fn=lambda tool, args: False,
    )
    res2 = denied_agent.run("Refund $45.00 for order ORD-102 due to damaged item.")
    print(res2.status.value, "|", res2.answer, "| Ledger count:", len(REFUND_LEDGER))

    print("\n--- 3. Loop Detection Guardrail ---")
    res3 = approved_agent.run("Trigger loop test")
    print(res3.status.value, "|", res3.answer)

    print("\n--- 4. Token Budget Guardrail ---")
    tight_agent = GuardrailedAgent(
        llm_fn=_refund_mock_llm,
        tools=tools,
        config=GuardrailConfig(max_steps=5, token_budget=25),
    )
    res4 = tight_agent.run("Refund $45.00 for order ORD-102 due to damaged item.")
    print(res4.status.value, "|", res4.answer)
