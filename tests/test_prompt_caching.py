"""Offline verification of opt-in Anthropic provider prompt caching and exact cost metering.

Uses a mocked Anthropic SDK + MeteredClient + CostMeter + Trace (zero network or paid calls).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from ballast.core import cache, llm
from ballast.core.config import Settings
from ballast.core.cost import (
    BudgetExceeded,
    CostMeter,
    cache_multipliers_for,
    cost_usd,
)
from ballast.core.llm import (
    DEFAULT_MAX_TOKENS,
    ClaudeClient,
    LLMClient,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
    StreamingClient,
    _accepts_temperature,
    attach_partial,
)
from ballast.core.tokens import min_prompt_cache_tokens
from ballast.core.trace import MeteredClient, Trace

_ASK = [{"role": "user", "content": "What is diversification?"}]


def _raw(
    text: str = "Grounded answer.",
    *,
    model: str = "claude-sonnet-5-5",
    input_tokens: int = 100,
    output_tokens: int = 50,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    stop_reason: str | None = "end_turn",
) -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(text=text)] if text else [],
        model=model,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        ),
        stop_reason=stop_reason,
    )


class _SDK:
    """Mock Anthropic SDK capturing exact request kwargs for complete() and stream()."""

    def __init__(self, reply: Callable[[dict[str, Any]], Any]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._reply = reply
        self.messages = SimpleNamespace(create=self._create, stream=self._stream)

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return self._reply(kwargs)

    @contextmanager
    def _stream(self, **kwargs: Any) -> Iterator[Any]:
        raw = self._create(**kwargs)
        yield SimpleNamespace(
            text_stream=[b.text for b in raw.content],
            get_final_message=lambda: raw,
            current_message_snapshot=raw,
        )


def _claude(sdk: _SDK, *, prompt_caching: bool = False) -> ClaudeClient:
    return ClaudeClient(
        "fake-api-key",
        client_factory=lambda _key: sdk,
        sleep=lambda _s: None,
        prompt_caching=prompt_caching,
    )


def _count_cache_markers(request: dict[str, Any]) -> int:
    count = 0
    system = request.get("system")
    if isinstance(system, list):
        count += sum(1 for blk in system if isinstance(blk, dict) and "cache_control" in blk)
    for msg in request.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            count += sum(1 for blk in content if isinstance(blk, dict) and "cache_control" in blk)
    return count


# --- 1. Default OFF: exact unconfigured request shape preserved ---------------------------------


@pytest.mark.parametrize("streaming", [False, True])
def test_default_off_preserves_plain_string_system_and_base_pricing(streaming: bool) -> None:
    assert Settings(_env_file=None).prompt_caching is False  # type: ignore[call-arg]
    long_system = "x" * 20_000  # ~5,000 tokens, well above every model's threshold
    sdk = _SDK(
        lambda _req: _raw(
            "Answer.",
            model="claude-sonnet-5-5",
            input_tokens=5_000,
            output_tokens=200,
        )
    )
    meter, trace = CostMeter(1.0), Trace("default-off")
    client = MeteredClient(_claude(sdk, prompt_caching=False), meter, trace)

    if streaming:
        chunks = list(client.stream(_ASK, model="claude-sonnet-5-5", system=long_system))
        assert "".join(chunks) == "Answer."
    else:
        resp = client.complete(_ASK, model="claude-sonnet-5-5", system=long_system)
        assert resp.text == "Answer."

    [req] = sdk.requests
    assert req["system"] == long_system
    assert isinstance(req["system"], str)
    assert req["messages"] == _ASK
    assert _count_cache_markers(req) == 0

    expected_cost = cost_usd("claude-sonnet-5-5", 5_000, 200)
    assert meter.spent_usd == pytest.approx(expected_cost)
    assert trace.calls[0].cache_creation_input_tokens == 0
    assert trace.calls[0].cache_read_input_tokens == 0
    assert trace.calls[0].cached is False


@pytest.mark.parametrize("streaming", [False, True])
def test_default_off_strips_internal_cache_markers_without_altering_plain_messages(
    streaming: bool,
) -> None:
    sdk = _SDK(lambda _req: _raw("Answer.", model="claude-sonnet-5-5"))
    client = _claude(sdk, prompt_caching=False)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "stable context", "cacheable": True},
        {"role": "assistant", "content": "ok", "stable_prefix": True},
        {"role": "user", "content": "plain question"},
    ]

    if streaming:
        assert (
            "".join(client.stream(messages, model="claude-sonnet-5-5", system="sys")) == "Answer."
        )
    else:
        assert client.complete(messages, model="claude-sonnet-5-5", system="sys").text == "Answer."

    [req] = sdk.requests
    assert req["system"] == "sys"
    assert req["messages"] == [
        {"role": "user", "content": "stable context"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "plain question"},
    ]
    assert _count_cache_markers(req) == 0


# --- 2. Opt-in thresholds, stable prefixes only, volatile turn excluded, max 4 breakpoints ------


@pytest.mark.parametrize(
    ("model", "expected_min"),
    [
        ("claude-opus-5-5", 512),
        ("claude-sonnet-5-5", 512),
        ("claude-haiku-5-5", 512),
        ("claude-opus-4-8", 1024),
        ("claude-sonnet-4-6", 1024),
        ("claude-haiku-4-5-20251001", 4096),
        ("claude-unlisted-future", 1024),
    ],
)
def test_per_model_minimum_thresholds_gate_system_cache_control(
    model: str, expected_min: int
) -> None:
    assert min_prompt_cache_tokens(model) == expected_min
    below = "a" * ((expected_min - 1) * 4)
    at_min = "a" * (expected_min * 4)

    sdk = _SDK(lambda _req: _raw("ok", model=model))
    client = _claude(sdk, prompt_caching=True)

    client.complete(_ASK, model=model, system=below)
    client.complete(_ASK, model=model, system=at_min)

    below_req, at_req = sdk.requests
    assert below_req["system"] == below
    assert isinstance(below_req["system"], str)
    assert _count_cache_markers(below_req) == 0

    assert at_req["system"] == [
        {"type": "text", "text": at_min, "cache_control": {"type": "ephemeral"}}
    ]
    assert _count_cache_markers(at_req) == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_stable_prefix_blocks_cached_volatile_final_turn_never_cached_and_max_4_breakpoints(
    streaming: bool,
) -> None:
    model = "claude-sonnet-5-5"
    big = "k" * (512 * 4)
    small = "short prefix"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": big, "cacheable": True},
        {"role": "assistant", "content": "Acknowledged context."},
        {"role": "user", "content": small, "cacheable": True},  # below threshold -> plain string
        {"role": "assistant", "content": "Ok."},
        {"role": "user", "content": big, "cacheable": True},
        {"role": "assistant", "content": "Ok 2."},
        {"role": "user", "content": big, "cacheable": True},
        {"role": "assistant", "content": "Ok 3."},
        {"role": "user", "content": big, "cacheable": True},  # 5th candidate -> capped at 4 total
        {"role": "assistant", "content": "Ok 4."},
        # Volatile final user turn must NEVER be cached even if marked cacheable and long.
        {"role": "user", "content": big + " final question?", "cacheable": True},
    ]

    sdk = _SDK(lambda _req: _raw("ok", model=model))
    client = _claude(sdk, prompt_caching=True)

    if streaming:
        list(client.stream(messages, model=model, system=big))
    else:
        client.complete(messages, model=model, system=big)

    [req] = sdk.requests
    assert _count_cache_markers(req) == 4
    # System took breakpoint #1; messages[0], [4], [6] took #2, #3, #4.
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Short marked message stayed a plain uncached string.
    assert req["messages"][2]["content"] == small
    assert "cacheable" not in req["messages"][2]
    # 5th candidate did not exceed Anthropic's 4-breakpoint cap.
    assert req["messages"][8]["content"] == big
    # Final user turn NEVER has cache_control or internal markers.
    final_turn = req["messages"][-1]
    assert final_turn["content"] == big + " final question?"
    assert "cacheable" not in final_turn
    assert "cache_control" not in final_turn


def test_opt_in_write_premium_bills_1_25x_and_enforces_budget_exceeded() -> None:
    # claude-sonnet-5-5: base input $2.00/MTok, write $2.50/MTok (1.25x), output $10.00/MTok.
    # For 1,000,000 cache_creation tokens and 0 output:
    #   base 1.0x would be $2.00, whereas verified 1.25x write is $2.50.
    # With cap_usd = $2.25, the 1.25x write premium alone tips spend past budget.
    model = "claude-sonnet-5-5"
    big_system = "s" * (512 * 4)
    sdk = _SDK(
        lambda _req: _raw(
            "first",
            model=model,
            input_tokens=0,
            output_tokens=0,
            cache_creation_input_tokens=1_000_000,
            cache_read_input_tokens=0,
        )
    )
    meter, trace = CostMeter(cap_usd=2.25), Trace("write-budget")
    client = MeteredClient(_claude(sdk, prompt_caching=True), meter, trace)

    client.complete(_ASK, model=model, system=big_system)
    assert meter.spent_usd == pytest.approx(2.50)
    assert trace.calls[0].cache_creation_input_tokens == 1_000_000
    assert trace.calls[0].cache_read_input_tokens == 0
    assert trace.total_tokens == 1_000_000

    # Subsequent call must raise BudgetExceeded before hitting SDK again.
    with pytest.raises(BudgetExceeded, match="run budget"):
        client.complete(_ASK, model=model, system=big_system)
    assert len(sdk.requests) == 1


# --- 3. Verified model-specific write/read multipliers & Haiku 5.5 100k tier boundary -----------


@pytest.mark.parametrize(
    ("model", "write_per_mtok", "read_per_mtok", "expected_read_mult"),
    [
        ("claude-opus-5-5", 5.00, 0.20, 0.05),
        ("claude-sonnet-5-5", 2.50, 0.10, 0.05),
        ("claude-haiku-5-5", 0.125, 0.01, 0.10),
        ("claude-opus-4-8", 6.25, 0.50, 0.10),
        ("claude-sonnet-4-6", 3.75, 0.30, 0.10),
        ("claude-haiku-4-5-20251001", 1.25, 0.10, 0.10),
        ("unknown-future-model", 3.75, 0.30, 0.10),
    ],
)
def test_verified_write_and_model_specific_read_rates(
    model: str,
    write_per_mtok: float,
    read_per_mtok: float,
    expected_read_mult: float,
) -> None:
    write_mult, read_mult = cache_multipliers_for(model)
    assert write_mult == pytest.approx(1.25)
    assert read_mult == pytest.approx(expected_read_mult)

    # Test with 10,000 tokens (stays below Haiku 5.5's 100,000 combined-prompt tier boundary).
    write_cost = cost_usd(model, 0, 0, cache_creation_input_tokens=10_000)
    read_cost = cost_usd(model, 0, 0, cache_read_input_tokens=10_000)
    assert write_cost == pytest.approx(write_per_mtok * 0.01)
    assert read_cost == pytest.approx(read_per_mtok * 0.01)


def test_haiku_5_5_combined_prompt_100k_tier_boundary() -> None:
    model = "claude-haiku-5-5"
    # Exactly 100,000 combined prompt tokens -> lower tier ($0.10 in, $0.125 write, $0.01 read).
    at_boundary = cost_usd(
        model,
        input_tokens=10_000,
        output_tokens=1_000,
        cache_creation_input_tokens=20_000,
        cache_read_input_tokens=70_000,
    )
    expected_low = (10_000 * 0.10 + 20_000 * 0.125 + 70_000 * 0.01 + 1_000 * 0.50) / 1_000_000
    assert at_boundary == pytest.approx(expected_low)

    # 100,001 combined prompt tokens -> higher tier ($0.50 in, $0.625 write, $0.05 read, $2.50 out).
    over_boundary = cost_usd(
        model,
        input_tokens=10_000,
        output_tokens=1_000,
        cache_creation_input_tokens=20_000,
        cache_read_input_tokens=70_001,
    )
    expected_high = (10_000 * 0.50 + 20_000 * 0.625 + 70_001 * 0.05 + 1_000 * 2.50) / 1_000_000
    assert over_boundary == pytest.approx(expected_high)
    assert over_boundary > at_boundary


def test_subsequent_cache_read_meters_exact_read_rate_in_cost_meter_and_trace() -> None:
    model = "claude-opus-5-5"
    big_system = "p" * (512 * 4)
    responses = iter(
        [
            _raw(
                "write answer",
                model=model,
                input_tokens=200,
                output_tokens=100,
                cache_creation_input_tokens=10_000,
                cache_read_input_tokens=0,
            ),
            _raw(
                "read answer",
                model=model,
                input_tokens=200,
                output_tokens=100,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=10_000,
            ),
        ]
    )
    sdk = _SDK(lambda _req: next(responses))
    meter, trace = CostMeter(cap_usd=1.0), Trace("write-then-read")
    client = MeteredClient(_claude(sdk, prompt_caching=True), meter, trace)

    r1 = client.complete(_ASK, model=model, system=big_system)
    r2 = client.complete(_ASK, model=model, system=big_system)

    assert r1.cache_creation_input_tokens == 10_000
    assert r2.cache_read_input_tokens == 10_000

    c1 = cost_usd(model, 200, 100, cache_creation_input_tokens=10_000)
    c2 = cost_usd(model, 200, 100, cache_read_input_tokens=10_000)
    assert trace.calls[0].cost_usd == pytest.approx(c1)
    assert trace.calls[1].cost_usd == pytest.approx(c2)
    assert meter.spent_usd == pytest.approx(c1 + c2)
    assert trace.to_dict()["calls"][1]["cache_read_input_tokens"] == 10_000


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("stop_reason", "error_cls"),
    [("refusal", LLMRefusal), ("max_tokens", LLMIncomplete)],
)
def test_refused_and_cutoff_calls_still_meter_provider_cache_tokens(
    streaming: bool, stop_reason: str, error_cls: type[Exception]
) -> None:
    model = "claude-sonnet-5-5"
    sdk = _SDK(
        lambda _req: _raw(
            "partial",
            model=model,
            input_tokens=500,
            output_tokens=400,
            cache_creation_input_tokens=2_000,
            cache_read_input_tokens=8_000,
            stop_reason=stop_reason,
        )
    )
    meter, trace = CostMeter(cap_usd=1.0), Trace("unusable-cache")
    client = MeteredClient(_claude(sdk, prompt_caching=True), meter, trace)

    with pytest.raises(error_cls):
        if streaming:
            list(client.stream(_ASK, model=model))
        else:
            client.complete(_ASK, model=model)

    expected = cost_usd(
        model,
        500,
        400,
        cache_creation_input_tokens=2_000,
        cache_read_input_tokens=8_000,
    )
    [call] = trace.calls
    assert call.partial is False
    assert call.cache_creation_input_tokens == 2_000
    assert call.cache_read_input_tokens == 8_000
    assert call.cost_usd == pytest.approx(expected)
    assert meter.spent_usd == pytest.approx(expected)


def test_stream_eof_llm_incomplete_with_none_stop_reason_records_partial_true() -> None:
    model = "claude-sonnet-5-5"

    class _EOFStreamingClient:
        def complete(self, *_args: Any, **_kwargs: Any) -> LLMResponse:
            raise AssertionError("not used")

        def stream(self, *_args: Any, **_kwargs: Any) -> Iterator[str]:
            yield "partial text"
            err = LLMIncomplete("stream ended at EOF without stop_reason")
            attach_partial(
                err,
                LLMResponse(
                    text="partial text",
                    model=model,
                    input_tokens=500,
                    output_tokens=120,
                    stop_reason=None,
                    cache_read_input_tokens=4_000,
                ),
            )
            raise err

    meter, trace = CostMeter(cap_usd=1.0), Trace("eof-truncated-stream")
    client = MeteredClient(_EOFStreamingClient(), meter, trace)  # type: ignore[arg-type]

    with pytest.raises(LLMIncomplete, match="EOF"):
        list(client.stream(_ASK, model=model))

    [call] = trace.calls
    assert call.partial is True
    assert call.input_tokens == 500
    assert call.output_tokens == 120
    assert call.cache_read_input_tokens == 4_000
    expected = cost_usd(model, 500, 120, cache_read_input_tokens=4_000)
    assert call.cost_usd == pytest.approx(expected)
    assert meter.spent_usd == pytest.approx(expected)


def test_interrupted_stream_meters_partial_provider_cache_tokens() -> None:
    model = "claude-haiku-5-5"

    class _PartialStream:
        def __init__(self) -> None:
            self.text_stream = iter(["chunk1", "chunk2"])

        @property
        def current_message_snapshot(self) -> Any:
            return SimpleNamespace(
                content=[],
                model=model,
                usage=SimpleNamespace(
                    input_tokens=1_000,
                    output_tokens=5,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=120_000,  # >100k combined -> high tier
                ),
            )

        def get_final_message(self) -> Any:
            raise AssertionError("stream closed early")

    @contextmanager
    def _sdk_stream(**_kwargs: Any) -> Iterator[_PartialStream]:
        yield _PartialStream()

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=_sdk_stream))
    client_raw = ClaudeClient("fake-key", client_factory=lambda _k: sdk, prompt_caching=True)
    meter, trace = CostMeter(cap_usd=1.0), Trace("partial-cache")
    client = MeteredClient(client_raw, meter, trace)

    gen = client.stream(_ASK, model=model)
    assert next(gen) == "chunk1"
    gen.close()

    [call] = trace.calls
    assert call.partial is True
    assert call.cache_read_input_tokens == 120_000
    expected = cost_usd(model, 1_000, 5, cache_read_input_tokens=120_000)
    assert call.cost_usd == pytest.approx(expected)
    assert meter.spent_usd == pytest.approx(expected)


# --- 4. Signature defaults & temperature compatibility ------------------------------------------


def test_signature_defaults_and_temperature_rules_intact() -> None:
    assert DEFAULT_MAX_TOKENS == 4096
    for fn in (
        LLMClient.complete,
        StreamingClient.stream,
        llm.ClaudeClient.complete,
        llm.ClaudeClient.stream,
        MeteredClient.complete,
        MeteredClient.stream,
        cache.CachingClient.complete,
        cache.CachingClient.stream,
    ):
        sig = inspect.signature(fn)
        assert sig.parameters["max_tokens"].default == 4096, fn
        assert sig.parameters["temperature"].default == 0.0, fn
        assert sig.parameters["system"].default is None, fn

    assert _accepts_temperature("claude-sonnet-4-6") is True
    assert _accepts_temperature("claude-haiku-4-5-20251001") is True
    assert _accepts_temperature("claude-opus-5-5") is False
    assert _accepts_temperature("claude-sonnet-5-5") is False
    assert _accepts_temperature("claude-haiku-5-5") is False
    assert _accepts_temperature("claude-opus-4-8") is False


def test_cache_write_and_read_tokens_accurately_enforced_against_dollar_cap() -> None:
    # A call with 10,800 cache_creation_input_tokens + 150 plain input + 10 output on
    # claude-sonnet-5-5 ($2.00/MTok base, $2.50/MTok write, $10.00/MTok output) costs:
    #   (150 * 2.0 + 10,800 * 2.5 + 10 * 10.0) / 1e6 = $0.0274 (not $0.0004 without cache writes).
    model = "claude-sonnet-5-5"
    big_system = "s" * (512 * 4)
    uncached_only = cost_usd(model, 150, 10)
    full_cost = cost_usd(model, 150, 10, cache_creation_input_tokens=10_800)
    assert uncached_only == pytest.approx(0.0004)
    assert full_cost == pytest.approx(0.0274)

    sdk = _SDK(
        lambda _req: _raw(
            "cached write reply",
            model=model,
            input_tokens=150,
            output_tokens=10,
            cache_creation_input_tokens=10_800,
            cache_read_input_tokens=0,
        )
    )
    meter, trace = CostMeter(cap_usd=0.02), Trace("dollar-cap-cache-write")
    client = MeteredClient(_claude(sdk, prompt_caching=True), meter, trace)

    client.complete(_ASK, model=model, system=big_system)
    assert meter.spent_usd == pytest.approx(0.0274)
    assert trace.total_cost_usd == pytest.approx(0.0274)

    # Because full cache write spend ($0.0274) exceeded the $0.02 cap, the next call stops.
    with pytest.raises(BudgetExceeded, match="run budget"):
        client.complete(_ASK, model=model, system=big_system)
    assert len(sdk.requests) == 1
