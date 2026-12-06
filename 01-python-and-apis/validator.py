def validate_config(config: dict) -> dict:
    """Validate and normalize an LLM configuration dictionary."""
    result = config.copy()

    for mandatory_key in ["model", "api_key"]:
        val = result.get(mandatory_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing or empty mandatory key: {mandatory_key}")

    if "temperature" in result:
        temp = result["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not (0.0 <= temp <= 2.0):
            raise ValueError("Invalid temperature: must be a number between 0.0 and 2.0")
        result["temperature"] = float(temp)
    else:
        result["temperature"] = 0.7

    if "max_tokens" in result:
        max_tokens = result["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("Invalid max_tokens: must be a positive integer")
    else:
        result["max_tokens"] = 512

    return result


def prepare_prompts(raw_inputs: list[str], max_chars: int = 500) -> dict:
    """Strip, filter empty strings, and split prompts into valid vs. oversized."""
    valid_prompts: list[str] = []
    rejected_prompts: list[str] = []
    total_chars = 0

    for item in raw_inputs:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        if len(cleaned) > max_chars:
            rejected_prompts.append(cleaned)
        else:
            valid_prompts.append(cleaned)
            total_chars += len(cleaned)

    return {
        "valid": valid_prompts,
        "rejected": rejected_prompts,
        "total_chars": total_chars,
    }


if __name__ == "__main__":
    valid = validate_config({"model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "api_key": "abc123", "temperature": 0})
    print("Valid config:", valid)

    try:
        validate_config({})
    except ValueError as e:
        print("Caught expected error:", e)

    prompts_result = prepare_prompts(
        ["  Explain RAG  ", "", "   ", "What is an embedding?", "x" * 600]
    )
    print("Prompts result:", prompts_result)
