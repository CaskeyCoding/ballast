"""Local token estimates and context-window guards (CORE-11).

These estimates require no tokenizer or provider call and do not use the whitespace-word
counts used by chunking. Non-empty text always counts as at least one token.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

CONTEXT_GUARD_FRACTION = 0.9

# Published context windows for supported Gemini API models (1M tokens = 1,048,576).
GEMINI_CONTEXT_LIMITS: dict[str, int] = {
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
    "gemini-2.0-flash": 1_048_576,
    "gemini-2.0-flash-lite": 1_048_576,
}


def estimate_tokens(text: str) -> int:
    """Approximate tokens as one per four characters, with a non-empty minimum of one."""
    return max(1, len(text) // 4) if text else 0


def estimate_prompt_tokens(messages: Sequence[Mapping[str, Any]], system: str | None = None) -> int:
    """Sum token estimates for the system string and every message's content."""
    return estimate_tokens(system or "") + sum(
        estimate_tokens(str(message["content"])) for message in messages
    )


def check_context_window(
    messages: Sequence[Mapping[str, Any]],
    *,
    model: str,
    system: str | None = None,
    max_tokens: int = 1024,
    context_limit: int | None = None,
    fraction: float = CONTEXT_GUARD_FRACTION,
) -> int:
    """Enforce the CORE-11 context-window guard; raise ContextOverflow before sending a call."""
    if context_limit is None:
        from ballast.core.cost import context_limit_for

        context_limit = context_limit_for(model)
    estimated = estimate_prompt_tokens(messages, system) + max_tokens
    if estimated > context_limit * fraction:
        from ballast.core.llm import ContextOverflow

        raise ContextOverflow(estimated, context_limit, model)
    return estimated
