import ast
import json
import operator
import os

import httpx
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Safe arithmetic evaluator (never use eval() on LLM input!)
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    raise ValueError("Unsupported arithmetic expression")


def calculate(expression: str) -> dict:
    """Safely evaluate a basic arithmetic expression (+, -, *, /)."""
    tree = ast.parse(expression, mode="eval")
    return {"expression": expression, "result": round(_eval_ast(tree.body), 4)}


def lookup_order(order_id: str) -> dict:
    """Look up a mock order status and subtotal by order ID."""
    orders = {
        "ORD-1042": {"order_id": "ORD-1042", "status": "shipped", "subtotal_usd": 120.0},
        "ORD-2088": {"order_id": "ORD-2088", "status": "processing", "subtotal_usd": 45.5},
    }
    if order_id not in orders:
        return {"error": f"Order '{order_id}' not found"}
    return orders[order_id]


def get_weather(city: str) -> dict:
    """Return mock current weather for a city."""
    data = {
        "san francisco": {"city": "San Francisco", "temp_c": 16, "condition": "foggy"},
        "new york": {"city": "New York", "temp_c": 8, "condition": "clear"},
    }
    return data.get(city.strip().lower(), {"city": city, "temp_c": 21, "condition": "partly cloudy"})


TOOL_REGISTRY = {
    "calculate": calculate,
    "lookup_order": lookup_order,
    "get_weather": get_weather,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic math expression (+, -, *, /).",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. '120 * 1.08'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order's status and subtotal in USD by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "e.g. 'ORD-1042'"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


def load_llm_config() -> tuple[str, str]:
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ValueError("LLM_BASE_URL and LLM_API_KEY must be set in .env")
    return base_url, api_key


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.RequestError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    reraise=True,
)
def _call_with_tools(messages: list[dict], model: str, timeout: float = 30.0) -> dict:
    base_url, api_key = load_llm_config()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 400,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]


def _execute_tool(name: str, raw_args: str) -> str:
    if name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        kwargs = json.loads(raw_args) if raw_args else {}
        result = TOOL_REGISTRY[name](**kwargs)
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def run_tool_loop(user_query: str, model: str = DEFAULT_MODEL, max_steps: int = 5) -> dict:
    """Run a bounded LLM tool-calling loop until a final answer or max_steps."""
    messages: list[dict] = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Use the provided tools for order lookups, weather, and math. Be concise.",
        },
        {"role": "user", "content": user_query},
    ]
    tool_calls_made: list[str] = []

    for step in range(1, max_steps + 1):
        assistant_msg = _call_with_tools(messages, model=model)
        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            return {
                "answer": (assistant_msg.get("content") or "").strip(),
                "steps": step,
                "tool_calls_made": tool_calls_made,
            }

        messages.append(assistant_msg)
        for call in tool_calls:
            fn = call["function"]
            fn_name = fn["name"]
            fn_args = fn.get("arguments", "{}")
            tool_calls_made.append(fn_name)
            tool_output = _execute_tool(fn_name, fn_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", fn_name),
                    "name": fn_name,
                    "content": tool_output,
                }
            )

    raise RuntimeError(f"Tool loop exceeded max_steps={max_steps}")


if __name__ == "__main__":
    query = "Check order ORD-1042 and calculate the final total with 8% tax."
    print(f"Query: {query}")
    res = run_tool_loop(query)
    print(f"Steps: {res['steps']} | Tools: {res['tool_calls_made']}")
    print(f"Answer: {res['answer']}")
