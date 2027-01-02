"""Token pricing and a per-run budget guard.

A price table maps model id to USD-per-million-tokens (input, output). `CostMeter` accumulates
spend across a run and raises `BudgetExceeded` before a call that would push it over the cap, so
an unattended loop or a 100-question eval cannot quietly run up a real bill. Prices are approximate
and live in one place; update them here, not at call sites.
"""

from __future__ import annotations

from dataclasses import dataclass

# (input_usd_per_mtok, output_usd_per_mtok). Claude 5.5 rows: first-party list prices as of 2026-10.
# GPT rows: OpenAI standard list prices as of 2026-12-30, without the 10% regional surcharge.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
    "fake-model": (0.0, 0.0),
}

# Models that charge more for a long prompt: (prompt tokens above which it applies, prices).
# The higher prices cover the whole request, input (including cache tokens) and output.
_LONG_PROMPT_PRICE: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
    "gpt-6.2-sol": (272_000, (4.0, 15.0)),
    "gpt-6.1-terra": (272_000, (2.0, 7.50)),
    "gpt-6-luna": (272_000, (0.20, 0.75)),
}

# What input tokens cost when a prompt cache serves or stores them, as a share of the input price.
# OpenAI caches long prompts by default. The shares are the same above the long-prompt threshold.
_CACHE_SHARE: dict[str, tuple[float, float]] = {  # model: (served, stored)
    "gpt-6.2-sol": (0.05, 1.25),
    "gpt-6.1-terra": (0.05, 1.25),
    "gpt-6-luna": (0.10, 1.25),
    "gpt-5.4-mini": (0.10, 1.0),
    "gpt-5.4-mini-2026-03-17": (0.10, 1.0),
}

# Unknown models fall back to Sonnet-class pricing rather than 0, so an unpriced model never
# silently looks free (Operational Lesson 1: never collapse a missing value to zero).
_FALLBACK_PRICE = (3.0, 15.0)

# Anthropic 5-minute ephemeral prompt-cache write multiplier across models.
PROMPT_CACHE_WRITE_MULTIPLIER = 1.25

# Model-specific Anthropic prompt-cache read multipliers (not uniform 0.10x).
PROMPT_CACHE_READ_MULTIPLIERS: dict[str, float] = {
    "claude-opus-5-5": 0.05,
    "claude-sonnet-5-5": 0.05,
    "claude-haiku-5-5": 0.10,
    "claude-opus-4-8": 0.10,
    "claude-sonnet-4-6": 0.10,
    "claude-haiku-4-5-20251001": 0.10,
}

# Conservative read multiplier for unknown models (never underprice unpriced models).
_DEFAULT_PROMPT_CACHE_READ_MULTIPLIER = 0.10

CONTEXT_LIMITS: dict[str, int] = {
    "claude-opus-5-5": 1_000_000,
    "claude-sonnet-5-5": 1_000_000,
    "claude-haiku-5-5": 1_000_000,
    "claude-opus-4-8": 1_000_000,
    "claude-sonnet-4-6": 1_000_000,
    "claude-haiku-4-5-20251001": 200_000,
    # OpenAI limits input separately: 922,000 of a 1,050,000 window, or 272,000 of 400,000.
    "gpt-6.2-sol": 922_000,
    "gpt-6.1-terra": 922_000,
    "gpt-6-luna": 922_000,
    "gpt-5.4-mini": 272_000,
    "gpt-5.4-mini-2026-03-17": 272_000,
    "fake-model": 8_000,
}


def context_limit_for(model: str) -> int:
    # Conservative for unknown models: never assume the large window.
    return CONTEXT_LIMITS.get(model, 200_000)


def price_for(model: str, input_tokens: int = 0) -> tuple[float, float]:
    """Return (input_usd_per_mtok, output_usd_per_mtok) for `model` at `input_tokens`."""
    if model in _LONG_PROMPT_PRICE:
        threshold, prices = _LONG_PROMPT_PRICE[model]
        if input_tokens > threshold:
            return prices
    return PRICE_TABLE.get(model, _FALLBACK_PRICE)


def cache_multipliers_for(model: str) -> tuple[float, float]:
    """Return (cache_write_multiplier, cache_read_multiplier) relative to base input rate."""
    read_mult = PROMPT_CACHE_READ_MULTIPLIERS.get(model, _DEFAULT_PROMPT_CACHE_READ_MULTIPLIER)
    return (PROMPT_CACHE_WRITE_MULTIPLIER, read_mult)


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> float:
    """Compute exact USD cost for OpenAI inclusive and Anthropic additive cache tokens."""
    total_prompt_tokens = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
    pin, pout = price_for(model, total_prompt_tokens)
    served, stored = _CACHE_SHARE.get(model, (1.0, 1.0))
    write_mult, read_mult = cache_multipliers_for(model)
    effective_input = (
        input_tokens
        + cached_input_tokens * (served - 1.0)
        + cache_write_tokens * (stored - 1.0)
        + cache_creation_input_tokens * write_mult
        + cache_read_input_tokens * read_mult
    )
    return (effective_input * pin + output_tokens * pout) / 1_000_000


class BudgetExceeded(RuntimeError):
    """Raised when a run's accumulated LLM cost would exceed its configured cap."""


@dataclass
class CostMeter:
    """Accumulates spend for one run and enforces a hard USD cap."""

    cap_usd: float
    spent_usd: float = 0.0

    def check(self) -> None:
        """Raise if we are already at or over the cap (called before each new call)."""
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceeded(
                f"run budget ${self.cap_usd:.4f} reached (spent ${self.spent_usd:.4f})"
            )

    def add(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
        cache_read_input_tokens: int = 0,
    ) -> float:
        """Record the cost of a completed call (including cache tokens) and return it."""
        c = cost_usd(
            model,
            input_tokens,
            output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        )
        self.spent_usd += c
        return c
