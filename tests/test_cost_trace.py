"""CORE-6 + CORE-7: cost math, budget cap, trace serialization, metered client."""

from __future__ import annotations

import json

import pytest

from ballast.core.cost import (
    PRICE_TABLE,
    BudgetExceeded,
    CostMeter,
    context_limit_for,
    cost_usd,
    price_for,
)
from ballast.core.llm import LLMClient
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import MeteredClient, Trace


def test_cost_math_known_tokens() -> None:
    # Sonnet: 3/Mtok in, 15/Mtok out. 1000 in + 1000 out = 0.003 + 0.015 = 0.018
    assert cost_usd("claude-sonnet-4-6", 1000, 1000) == pytest.approx(0.018)


def test_claude_list_prices() -> None:
    claude = {model: price for model, price in PRICE_TABLE.items() if model.startswith("claude-")}
    assert claude == {
        "claude-opus-5-5": (4.0, 20.0),
        "claude-sonnet-5-5": (2.0, 10.0),
        "claude-haiku-5-5": (0.10, 0.50),
        "claude-opus-4-8": (5.0, 25.0),
        "claude-sonnet-4-6": (3.0, 15.0),
        "claude-haiku-4-5-20251001": (1.0, 5.0),
    }


def test_cost_math_claude_5_5() -> None:
    assert cost_usd("claude-haiku-5-5", 100_000, 1_000_000) == pytest.approx(0.51)
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 0) == pytest.approx(2.0)


@pytest.mark.parametrize("model", ["gpt-5.4-mini", "gpt-5.4-mini-2026-03-17"])
def test_openai_mini_prices_and_context_limits(model: str) -> None:
    assert cost_usd(model, 1_000_000, 1_000_000) == pytest.approx(5.25)
    assert context_limit_for(model) == 272_000  # the most input it accepts


@pytest.mark.parametrize(
    ("model", "prices", "long_prices"),
    [
        # input, cached input, cache write, output (OpenAI list prices, 2026-12-30)
        ("gpt-6.2-sol", (2.0, 0.10, 2.50, 10.0), (4.0, 0.20, 5.0, 15.0)),
        ("gpt-6.1-terra", (1.0, 0.05, 1.25, 5.0), (2.0, 0.10, 2.50, 7.50)),
        ("gpt-6-luna", (0.10, 0.01, 0.125, 0.50), (0.20, 0.02, 0.25, 0.75)),
        ("gpt-5.4-mini", (0.75, 0.075, 0.75, 4.50), (0.75, 0.075, 0.75, 4.50)),
    ],
)
def test_openai_list_prices(
    model: str, prices: tuple[float, ...], long_prices: tuple[float, ...]
) -> None:
    # The whole request moves to the long price, but only above 272,000 input tokens.
    for tokens, (plain, cached, stored, out) in ((272_000, prices), (272_001, long_prices)):
        share = tokens / 1_000_000
        assert cost_usd(model, tokens, 0) == pytest.approx(share * plain)
        assert cost_usd(model, tokens, 0, cached_input_tokens=tokens) == pytest.approx(
            share * cached
        )
        assert cost_usd(model, tokens, 0, cache_write_tokens=tokens) == pytest.approx(
            share * stored
        )
        assert cost_usd(model, tokens, 1_000_000) == pytest.approx(share * plain + out)


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"])
def test_gpt_6_input_limit(model: str) -> None:
    assert context_limit_for(model) == 922_000  # the most input it accepts


def test_unknown_model_not_free() -> None:
    # Operational Lesson 1: an unpriced model must not look free.
    assert price_for("some-future-model") == (3.0, 15.0)


def test_budget_cap_trips_before_overspend() -> None:
    meter = CostMeter(cap_usd=0.01)
    meter.add("claude-sonnet-4-6", 1000, 1000)  # 0.018, now over cap
    with pytest.raises(BudgetExceeded, match="run budget"):
        meter.check()


def test_trace_serializes_and_aggregates() -> None:
    trace = Trace(run_id="r1")
    base = FakeLLMClient(["hello there"])
    metered = MeteredClient(base, CostMeter(cap_usd=1.0), trace, clock=iter([0.0, 0.25]).__next__)
    assert isinstance(metered, LLMClient)
    trace.record_node("retrieve")
    metered.complete([{"role": "user", "content": "hi"}], model="claude-haiku-4-5-20251001")
    trace.record_decision("critic", "grounded", "supported")

    blob = json.dumps(trace.to_dict())
    data = json.loads(blob)
    assert data["run_id"] == "r1"
    assert data["nodes"][0]["name"] == "retrieve"
    assert len(data["calls"]) == 1
    assert data["calls"][0]["latency_s"] == pytest.approx(0.25)
    assert data["totals"]["tokens"] == trace.total_tokens
    assert data["decisions"][0]["outcome"] == "grounded"


def test_metered_client_enforces_budget() -> None:
    trace = Trace(run_id="r2")
    base = FakeLLMClient(["a", "b"])
    metered = MeteredClient(base, CostMeter(cap_usd=0.0), trace)
    with pytest.raises(BudgetExceeded):
        metered.complete([{"role": "user", "content": "hi"}], model="claude-sonnet-4-6")


def test_haiku_5_5_long_prompt_costs_more_for_the_whole_request() -> None:
    assert cost_usd("claude-haiku-5-5", 100_000, 1_000) == pytest.approx(0.0105)
    assert cost_usd("claude-haiku-5-5", 100_001, 1_000) == pytest.approx(0.0525, abs=1e-6)
    assert cost_usd("claude-sonnet-5-5", 200_000, 1_000) == pytest.approx(0.41)
    meter = CostMeter(cap_usd=1.0)
    meter.add("claude-haiku-5-5", 200_000, 0)
    assert meter.spent_usd == pytest.approx(0.10)
