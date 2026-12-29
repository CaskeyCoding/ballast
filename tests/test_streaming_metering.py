"""Streaming returns final usage and obeys the same metering guard as completion."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from ballast.core.cost import BudgetExceeded, CostMeter, cost_usd
from ballast.core.llm import ClaudeClient, LLMError, LLMResponse, StreamingClient
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import LLMCall, MeteredClient, Trace


def _exhaust(stream: Generator[str, None, LLMResponse]) -> tuple[list[str], LLMResponse]:
    chunks = []
    while True:
        try:
            chunks.append(next(stream))
        except StopIteration as finished:
            return chunks, finished.value


def test_metered_stream_records_final_usage_cost_and_whole_stream_latency() -> None:
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "hello there"}]
    kwargs = {"model": model, "system": "be precise", "max_tokens": 32, "temperature": 0.25}
    expected = FakeLLMClient(["a grounded reply"]).complete(messages, **kwargs)
    base = FakeLLMClient(["a grounded reply"])
    stream_call = Mock(wraps=base.stream)
    base.stream = stream_call  # type: ignore[method-assign]
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="stream")
    clock = Mock(side_effect=[10.0, 10.75])
    client = MeteredClient(base, meter, trace, clock=clock)
    assert isinstance(client, StreamingClient)

    stream = client.stream(messages, **kwargs)
    first = next(stream)
    assert clock.call_count == 1
    assert meter.spent_usd == 0.0
    assert trace.calls == []
    remaining, response = _exhaust(stream)

    assert remaining
    assert "".join([first, *remaining]) == "a grounded reply"
    assert response == expected
    assert (response.input_tokens, response.output_tokens) == (5, 4)
    stream_call.assert_called_once_with(messages, **kwargs)
    assert len(base.calls) == 1
    cost = cost_usd(model, 5, 4)
    assert meter.spent_usd > 0.0
    assert meter.spent_usd == cost
    assert clock.call_count == 2
    assert trace.calls == [
        LLMCall(model=model, input_tokens=5, output_tokens=4, cost_usd=cost, latency_s=0.75)
    ]


def test_stream_budget_guard_fires_before_first_chunk() -> None:
    base = FakeLLMClient(["must not be consumed"])
    meter = CostMeter(cap_usd=0.01, spent_usd=0.01)
    trace = Trace(run_id="capped")
    clock = Mock()
    client = MeteredClient(base, meter, trace, clock=clock)
    stream = client.stream([{"role": "user", "content": "hello"}], model="claude-sonnet-5-5")

    with pytest.raises(BudgetExceeded, match="run budget"):
        next(stream)

    assert base.calls == []
    assert trace.calls == []
    assert meter.spent_usd == 0.01
    clock.assert_not_called()


def test_metered_stream_rejects_base_without_streaming() -> None:
    base = SimpleNamespace(complete=Mock())
    trace = Trace(run_id="unsupported")
    meter = CostMeter(cap_usd=1.0)
    stream = MeteredClient(base, meter, trace).stream([], model="claude-sonnet-5-5")

    with pytest.raises(LLMError, match="^base client does not support streaming$"):
        next(stream)

    base.complete.assert_not_called()
    assert meter.spent_usd == 0.0
    assert trace.calls == []


@pytest.mark.parametrize("reply", ["a grounded reply", "word", "x", ""])
def test_fake_stream_returns_completion_usage_in_multiple_chunks(reply: str) -> None:
    messages = [{"role": "user", "content": "hello"}]
    expected = FakeLLMClient([reply]).complete(messages, model="", system="context")
    fake = FakeLLMClient([reply])

    chunks, response = _exhaust(fake.stream(messages, model="", system="context"))

    assert len(chunks) >= 2
    assert "".join(chunks) == reply
    assert response == expected
    assert len(fake.calls) == 1


def test_claude_stream_returns_final_usage_inside_sdk_context() -> None:
    final = SimpleNamespace(
        content=[SimpleNamespace(text="hello "), SimpleNamespace(text="world")],
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=41, output_tokens=23),
        stop_reason="end_turn",
    )
    active = False

    def get_final_message() -> Any:
        assert active, "final usage must be fetched before the SDK context closes"
        return final

    get_final = Mock(side_effect=get_final_message)

    @contextmanager
    def sdk_stream(**_: Any) -> Iterator[SimpleNamespace]:
        nonlocal active
        active = True
        try:
            yield SimpleNamespace(
                text_stream=iter(["hello ", "world"]), get_final_message=get_final
            )
        finally:
            active = False

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=sdk_stream))
    client = ClaudeClient("sk-test", client_factory=lambda _key: sdk)
    assert isinstance(client, StreamingClient)

    chunks, response = _exhaust(client.stream([], model="claude-sonnet-5-5"))

    assert chunks == ["hello ", "world"]
    assert response == LLMResponse("hello world", "claude-sonnet-5-5", 41, 23, "end_turn")
    assert response.raw is final
    get_final.assert_called_once_with()
    assert not active


def test_claude_stream_wraps_final_message_failure() -> None:
    failure = ValueError("final message unavailable")

    @contextmanager
    def sdk_stream(**_: Any) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(
            text_stream=iter(["partial"]), get_final_message=Mock(side_effect=failure)
        )

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=sdk_stream))
    client = ClaudeClient("sk-test", client_factory=lambda _key: sdk)
    stream = client.stream([], model="claude-sonnet-5-5")

    assert next(stream) == "partial"
    with pytest.raises(LLMError, match="streaming failed.*final message unavailable") as raised:
        next(stream)
    assert raised.value.__cause__ is failure
