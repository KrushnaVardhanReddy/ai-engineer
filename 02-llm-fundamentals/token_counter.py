import math
import re

# Approximate USD pricing per 1,000,000 tokens (illustrative reference rates)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast": {"input": 0.29, "output": 2.25},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
}


def estimate_tokens(text: str) -> int:
    """Estimate token count for English/code text using a subword heuristic.

    Note: In production OpenAI pipelines, prefer `tiktoken` for exact BPE counts.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    stripped = text.strip()
    if not stripped:
        return 0

    # Split into word/number sequences and standalone punctuation symbols
    pieces = re.findall(r"\w+|[^\w\s]", stripped)
    word_heuristic = math.ceil(len(pieces) * 1.25)
    char_heuristic = math.ceil(len(stripped) / 4)
    return max(1, round((word_heuristic + char_heuristic) / 2))


def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> dict:
    """Calculate estimated USD cost from input/output token counts."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if model not in MODEL_PRICING:
        raise ValueError(f"Unknown model '{model}'. Available: {list(MODEL_PRICING)}")

    rates = MODEL_PRICING[model]
    input_cost = (input_tokens * rates["input"]) / 1_000_000
    output_cost = (output_tokens * rates["output"]) / 1_000_000
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(input_cost + output_cost, 6),
    }


def check_context_budget(
    system_prompt: str,
    user_prompt: str,
    context_limit: int = 8192,
    max_output_tokens: int = 512,
) -> dict:
    """Verify that estimated input tokens plus max_output_tokens fit in context_limit."""
    if context_limit <= 0 or max_output_tokens <= 0:
        raise ValueError("context_limit and max_output_tokens must be positive")

    input_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
    available_output = context_limit - input_tokens
    remaining = available_output - max_output_tokens

    return {
        "fits": remaining >= 0,
        "input_tokens": input_tokens,
        "max_output_tokens": max_output_tokens,
        "available_output_tokens": max(0, available_output),
        "remaining_tokens": remaining,
    }


if __name__ == "__main__":
    sys_msg = "You are a concise AI engineering tutor."
    usr_msg = "Explain why token limits and temperature matter in production LLM APIs."

    tokens = estimate_tokens(usr_msg)
    print(f"Estimated prompt tokens: {tokens}")

    ok_budget = check_context_budget(sys_msg, usr_msg, context_limit=8192, max_output_tokens=512)
    print("Budget check (8k window):", ok_budget)

    tight_budget = check_context_budget(sys_msg, "word " * 500, context_limit=512, max_output_tokens=256)
    print("Budget check (512 window):", tight_budget)

    print("\nEstimated cost for 2,000 input + 400 output tokens:")
    for model_name in MODEL_PRICING:
        print(" ", estimate_cost(2000, 400, model_name))
