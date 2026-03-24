"""Context window management: token counting, message truncation, budget enforcement."""

from __future__ import annotations

import structlog

log = structlog.get_logger()

# Model context window sizes (tokens)
MODEL_CONTEXT_LIMITS = {
    "llama3.1:8b": 8192,
    "llama3.2:3b": 8192,
    "qwen2.5:14b": 32768,
    "qwen2.5:7b": 32768,
    "llama-3.3-70b-versatile": 32768,  # Groq
    "gemini-2.5-flash": 1048576,  # Gemini
    "gemini-2.5-pro": 1048576,
}

# Reserve tokens for: tool schemas (~2K) + LLM response (~2K) + safety margin
RESERVED_TOKENS = 4096

# Approximate token counting (fast, no dependency)
# Average: 1 token ≈ 4 characters for English text
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Fast approximate token count. ~4 chars per token for English."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_messages_tokens(messages: list[dict]) -> int:
    """Estimate total tokens across all messages."""
    total = 0
    for msg in messages:
        # Role + content + overhead per message (~4 tokens)
        content = msg.get("content", "") or ""
        total += estimate_tokens(content) + 4

        # Tool calls add tokens
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                total += estimate_tokens(fn.get("name", ""))
                total += estimate_tokens(fn.get("arguments", ""))
    return total


def estimate_tools_tokens(tools: list[dict]) -> int:
    """Estimate tokens used by tool schemas."""
    total = 0
    for tool in tools:
        fn = tool.get("function", {})
        total += estimate_tokens(fn.get("name", ""))
        total += estimate_tokens(fn.get("description", ""))
        total += estimate_tokens(str(fn.get("parameters", {})))
    return total


def get_context_limit(model: str) -> int:
    """Get the context window limit for a model."""
    # Strip provider prefix
    model_name = model.split("/")[-1] if "/" in model else model
    return MODEL_CONTEXT_LIMITS.get(model_name, 8192)  # Default to 8K


def trim_messages_to_budget(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str = "ollama/llama3.1:8b",
) -> list[dict]:
    """Trim conversation history to fit within the model's context window.

    Keeps: system message (first) + most recent messages.
    Removes: oldest non-system messages from the middle.
    """
    if not messages:
        return messages

    context_limit = get_context_limit(model)
    tool_tokens = estimate_tools_tokens(tools) if tools else 0
    available = context_limit - RESERVED_TOKENS - tool_tokens

    if available <= 0:
        log.warning("context_budget_exhausted_by_tools", tools=len(tools or []))
        # Keep only system message + last user message
        result = [m for m in messages if m.get("role") == "system"]
        if messages and messages[-1].get("role") == "user":
            result.append(messages[-1])
        return result

    # Check if we're within budget
    current_tokens = estimate_messages_tokens(messages)
    if current_tokens <= available:
        return messages  # No trimming needed

    # Separate system message from conversation
    system_msgs = [m for m in messages if m.get("role") == "system"]
    conv_msgs = [m for m in messages if m.get("role") != "system"]

    system_tokens = estimate_messages_tokens(system_msgs)
    remaining_budget = available - system_tokens

    # Keep most recent messages that fit
    trimmed = []
    running_tokens = 0
    for msg in reversed(conv_msgs):
        msg_tokens = estimate_tokens(msg.get("content", "") or "") + 4
        if running_tokens + msg_tokens > remaining_budget:
            break
        trimmed.insert(0, msg)
        running_tokens += msg_tokens

    removed = len(conv_msgs) - len(trimmed)
    if removed > 0:
        log.info(
            "context_trimmed",
            removed=removed,
            kept=len(trimmed),
            tokens_used=system_tokens + running_tokens,
            limit=available,
        )

    return system_msgs + trimmed
