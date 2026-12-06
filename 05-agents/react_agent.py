import ast
import json
import operator
from dataclasses import dataclass, field
from typing import Any, Callable


ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-101": {"order_id": "ORD-101", "status": "processing", "total": 89.50},
    "ORD-102": {"order_id": "ORD-102", "status": "shipped", "total": 240.00},
}

_SAFE_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast(node: ast.AST) -> float:
    """Safely evaluate basic arithmetic AST nodes without using raw eval()."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast(node.operand)
    raise ValueError("Unsupported arithmetic expression")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '240.0 * 0.15'."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval_ast(tree)
    return str(round(result, 4))


def lookup_order(order_id: str) -> str:
    """Look up order status and total by order ID."""
    order = ORDERS_DB.get(order_id.strip().upper())
    if not order:
        raise ValueError(f"Order '{order_id}' not found")
    return json.dumps(order)


@dataclass
class AgentResult:
    answer: str
    steps_taken: int
    trace: list[dict[str, Any]] = field(default_factory=list)


class ReActAgent:
    """Minimal ReAct (Reason -> Act -> Observe) agent with bounded steps."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, str]]], dict[str, Any]],
        tools: dict[str, Callable[..., str]],
        max_steps: int = 5,
    ) -> None:
        self.llm_fn = llm_fn
        self.tools = tools
        self.max_steps = max_steps

    def run(self, query: str) -> AgentResult:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": f"Available tools: {', '.join(self.tools)}"},
            {"role": "user", "content": query},
        ]
        trace: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            decision = self.llm_fn(messages)

            if "final_answer" in decision:
                return AgentResult(
                    answer=str(decision["final_answer"]),
                    steps_taken=step,
                    trace=trace,
                )

            action = str(decision.get("action", "")).strip()
            action_input = decision.get("action_input", {})
            observation = self._execute_tool(action, action_input)

            trace.append(
                {
                    "step": step,
                    "thought": decision.get("thought", ""),
                    "action": action,
                    "action_input": action_input,
                    "observation": observation,
                }
            )
            messages.append({"role": "assistant", "content": json.dumps(decision)})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return AgentResult(
            answer="Stopped: reached max_steps without a final answer.",
            steps_taken=self.max_steps,
            trace=trace,
        )

    def _execute_tool(self, action: str, action_input: Any) -> str:
        if action not in self.tools:
            return f"ToolError: unknown tool '{action}'. Available: {list(self.tools)}"
        if not isinstance(action_input, dict):
            return "ToolError: action_input must be a JSON object"
        try:
            return self.tools[action](**action_input)
        except Exception as exc:
            return f"ToolError: {exc}"


def demo_mock_llm(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Deterministic mock LLM demonstrating multi-step ReAct and error recovery."""
    observations = [m["content"] for m in messages if m["content"].startswith("Observation:")]
    user_query = messages[1]["content"].lower()

    if "unknown_tool" in user_query and not observations:
        return {
            "thought": "Try a nonexistent tool first to test error recovery.",
            "action": "delete_everything",
            "action_input": {},
        }
    if "unknown_tool" in user_query and len(observations) == 1:
        return {"final_answer": f"Recovered gracefully after error -> {observations[0]}"}

    if not observations:
        return {
            "thought": "Look up order ORD-102 first to get its status and total.",
            "action": "lookup_order",
            "action_input": {"order_id": "ORD-102"},
        }
    if len(observations) == 1:
        order = json.loads(observations[0].removeprefix("Observation: ").strip())
        return {
            "thought": "Compute 15% of the order total using the calculator tool.",
            "action": "calculator",
            "action_input": {"expression": f"{order['total']} * 0.15"},
        }

    order = json.loads(observations[0].removeprefix("Observation: ").strip())
    pct = observations[1].removeprefix("Observation: ").strip()
    return {
        "final_answer": (
            f"Order {order['order_id']} is {order['status']} "
            f"(total ${order['total']:.2f}), and 15% of its total is ${float(pct):.2f}."
        )
    }


if __name__ == "__main__":
    agent = ReActAgent(
        llm_fn=demo_mock_llm,
        tools={"lookup_order": lookup_order, "calculator": calculator},
        max_steps=5,
    )

    result = agent.run("What is the status of order ORD-102 and what is 15% of its total?")
    for item in result.trace:
        print(f"[Step {item['step']}] Action: {item['action']}({item['action_input']})")
        print(f"[Step {item['step']}] Observation: {item['observation']}")
    print("Final Answer:", result.answer)

    print("\n--- Tool Error Recovery Demo ---")
    recovery = agent.run("Test unknown_tool recovery")
    print("Final Answer:", recovery.answer)
