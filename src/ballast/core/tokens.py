"""Local token estimates using a four-characters-per-token heuristic.

These estimates require no tokenizer or provider call and do not use the whitespace-word
counts used by chunking. Non-empty text always counts as at least one token.
"""

from __future__ import annotations

from collections.abc import Sequence

from ballast.core.llm import Message


def estimate_tokens(text: str) -> int:
    """Approximate tokens as one per four characters, with a non-empty minimum of one."""
    return max(1, len(text) // 4) if text else 0


def estimate_prompt_tokens(messages: Sequence[Message], system: str | None = None) -> int:
    """Sum token estimates for the system string and every message's content."""
    return estimate_tokens(system or "") + sum(
        estimate_tokens(message["content"]) for message in messages
    )
