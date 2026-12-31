"""Local token estimates using a four-characters-per-token heuristic.

These estimates require no tokenizer or provider call and do not use the whitespace-word
counts used by chunking. Non-empty text always counts as at least one token.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Minimum cacheable prefix lengths (in tokens) for Anthropic ephemeral prompt caching.
# Unlisted models fall back conservatively to 1,024 tokens.
PROMPT_CACHE_MIN_TOKENS: dict[str, int] = {
    "claude-opus-5-5": 512,
    "claude-sonnet-5-5": 512,
    "claude-haiku-5-5": 512,
    "claude-opus-4-8": 1024,
    "claude-sonnet-4-6": 1024,
    "claude-haiku-4-5-20251001": 4096,
}

_DEFAULT_PROMPT_CACHE_MIN_TOKENS = 1024


def min_prompt_cache_tokens(model: str) -> int:
    """Return the minimum prefix token count eligible for Anthropic prompt caching."""
    return PROMPT_CACHE_MIN_TOKENS.get(model, _DEFAULT_PROMPT_CACHE_MIN_TOKENS)


def message_text(message: Mapping[str, Any]) -> str:
    """Extract plain text from a chat message whose content is a string or content block list."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping):
                text = block.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def estimate_tokens(text: str) -> int:
    """Approximate tokens as one per four characters, with a non-empty minimum of one."""
    return max(1, len(text) // 4) if text else 0


def estimate_prompt_tokens(messages: Sequence[Mapping[str, Any]], system: str | None = None) -> int:
    """Sum token estimates for the system string and every message's content."""
    return estimate_tokens(system or "") + sum(
        estimate_tokens(message_text(message)) for message in messages
    )
