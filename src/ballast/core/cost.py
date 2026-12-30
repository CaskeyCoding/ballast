"""Token pricing and a per-run budget guard.

A price table maps model id to USD-per-million-tokens (input, output). `CostMeter` accumulates
spend across a run and raises `BudgetExceeded` before a call that would push it over the cap, so
an unattended loop or a 100-question eval cannot quietly run up a real bill. Prices are approximate
and live in one place; update them here, not at call sites.
"""

from __future__ import annotations

from dataclasses import dataclass

# (input_usd_per_mtok, output_usd_per_mtok). 5.5 rows: first-party list prices as of 2026-10.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
    "fake-model": (0.0, 0.0),
}

# Models that charge more for a long prompt: (prompt tokens above which it applies, prices). The
# higher prices cover the whole request, input and output.
_LONG_PROMPT_PRICE: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
}

# Unknown models fall back to Sonnet-class pricing rather than 0, so an unpriced model never
# silently looks free (Operational Lesson 1: never collapse a missing value to zero).
_FALLBACK_PRICE = (3.0, 15.0)

CONTEXT_LIMITS: dict[str, int] = {
    "claude-opus-5-5": 1_000_000,
    "claude-sonnet-5-5": 1_000_000,
    "claude-haiku-5-5": 1_000_000,
    "claude-opus-4-8": 1_000_000,
    "claude-sonnet-4-6": 1_000_000,
    "claude-haiku-4-5-20251001": 200_000,
    # The window is 400,000 tokens, of which at most 272,000 can be input.
    "gpt-5.4-mini": 272_000,
    "gpt-5.4-mini-2026-03-17": 272_000,
    "fake-model": 8_000,
}


def context_limit_for(model: str) -> int:
    # Conservative for unknown models: never assume the large window.
    return CONTEXT_LIMITS.get(model, 200_000)


def price_for(model: str, input_tokens: int = 0) -> tuple[float, float]:
    if model in _LONG_PROMPT_PRICE:
        threshold, prices = _LONG_PROMPT_PRICE[model]
        if input_tokens > threshold:
            return prices
    return PRICE_TABLE.get(model, _FALLBACK_PRICE)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = price_for(model, input_tokens)
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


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

    def add(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record the cost of a completed call and return it."""
        c = cost_usd(model, input_tokens, output_tokens)
        self.spent_usd += c
        return c
