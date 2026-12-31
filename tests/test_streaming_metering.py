"""Streaming returns final usage and obeys the same metering guard as completion."""

from __future__ import annotations

import gc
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
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


MODEL = "claude-haiku-4-5-20251001"
QUESTION = [{"role": "user", "content": "hello there"}]


def _claude(
    chunks: list[str | Exception], *, usage: tuple[int, int] | None = (1000, 1)
) -> ClaudeClient:
    """A ClaudeClient over a fake SDK stream. The usage is what the SDK knows before the end."""

    class Stream:
        def __init__(self) -> None:
            self.text_stream = self._text()

        def _text(self) -> Iterator[str]:
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        @property
        def current_message_snapshot(self) -> Any:
            assert usage is not None, "no message_start event yet"
            tokens = SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1])
            return SimpleNamespace(content=[], model=MODEL, usage=tokens)

        def get_final_message(self) -> Any:
            tokens = SimpleNamespace(input_tokens=1000, output_tokens=500)
            text = "".join(chunk for chunk in chunks if isinstance(chunk, str))
            return SimpleNamespace(
                content=[SimpleNamespace(text=text)],
                model=MODEL,
                usage=tokens,
                stop_reason="end_turn",
            )

    @contextmanager
    def sdk_stream(**_: Any) -> Iterator[Stream]:
        yield Stream()

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=sdk_stream))
    return ClaudeClient("sk-test", client_factory=lambda _key: sdk)


def _metered(base: Any, cap_usd: float = 1.0) -> tuple[MeteredClient, CostMeter, Trace]:
    meter, trace = CostMeter(cap_usd=cap_usd), Trace(run_id="partial")
    return MeteredClient(base, meter, trace), meter, trace


def test_closing_a_stream_early_records_partial_usage_once() -> None:
    client, meter, trace = _metered(_claude(["Hel", "lo"]))
    stream = client.stream(QUESTION, model=MODEL)
    assert next(stream) == "Hel"
    stream.close()
    stream.close()

    (call,) = trace.calls
    assert (call.model, call.input_tokens, call.output_tokens) == (MODEL, 1000, 1)
    assert call.partial is True
    assert meter.spent_usd == call.cost_usd == cost_usd(MODEL, 1000, 1)


def test_dropping_a_stream_without_closing_it_records_partial_usage() -> None:
    client, _, trace = _metered(_claude(["Hel", "lo"]))
    for _chunk in client.stream(QUESTION, model=MODEL):
        break
    gc.collect()
    assert [call.input_tokens for call in trace.calls] == [1000]


def test_a_stream_that_fails_partway_records_partial_usage_and_keeps_its_error() -> None:
    failure = ConnectionError("connection reset")
    client, meter, trace = _metered(_claude(["Hel", failure]))
    stream = client.stream(QUESTION, model=MODEL)
    assert next(stream) == "Hel"
    with pytest.raises(LLMError, match="streaming failed.*connection reset") as raised:
        next(stream)

    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    (call,) = trace.calls
    assert (call.input_tokens, call.partial) == (1000, True)
    assert meter.spent_usd == call.cost_usd > 0


def test_received_text_raises_an_output_count_the_service_has_not_updated_yet() -> None:
    # Output usage only arrives near the end, so a long partial answer still reports 1 token.
    client, _, trace = _metered(_claude(["x" * 4000, "more"]))
    stream = client.stream(QUESTION, model=MODEL)
    next(stream)
    stream.close()
    assert trace.calls[0].output_tokens == 1000


def test_abandoned_streams_count_toward_the_budget() -> None:
    client, meter, trace = _metered(_claude(["Hel", "lo"]), cap_usd=0.0015)
    started = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(20):
            stream = client.stream(QUESTION, model=MODEL)
            next(stream)
            started += 1
            stream.close()
    assert started == len(trace.calls) == 2  # each costs just over 0.001, so the third is refused
    assert meter.spent_usd == pytest.approx(2 * cost_usd(MODEL, 1000, 1))


def test_usage_is_estimated_when_the_client_reports_none() -> None:
    client, _, trace = _metered(FakeLLMClient(["a grounded reply"]))
    stream = client.stream(QUESTION, model=MODEL, system="be precise")
    assert next(stream) == "a ground"
    stream.close()
    (call,) = trace.calls
    assert (call.input_tokens, call.output_tokens, call.partial) == (5, 2, True)


def test_a_stream_that_never_produced_anything_records_nothing() -> None:
    client, meter, trace = _metered(_claude([ConnectionError("refused")], usage=None))
    client.stream(QUESTION, model=MODEL).close()  # never started, so no request was made
    with pytest.raises(LLMError, match="refused"):
        next(client.stream(QUESTION, model=MODEL))
    assert trace.calls == []
    assert meter.spent_usd == 0.0


def test_a_finished_stream_is_recorded_once_with_its_final_usage() -> None:
    client, _, trace = _metered(_claude(["Hel", "lo"]))
    stream = client.stream(QUESTION, model=MODEL)
    _exhaust(stream)
    stream.close()
    (call,) = trace.calls
    assert (call.input_tokens, call.output_tokens, call.partial) == (1000, 500, False)
