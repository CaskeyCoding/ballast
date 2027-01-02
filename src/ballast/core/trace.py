"""Run trace: the shared record of what happened in one ask or eval, serializable to JSON.

A `Trace` collects the sequence of node events and LLM calls (with tokens, cost, latency) plus
arbitrary decision records (a guardrail block, a critic verdict). The CLI prints it, observability
stores it, and the eval perf metrics aggregate latency and cost from it.

`MeteredClient` wraps any `LLMClient` to time each call, price it via the `CostMeter`, enforce the
budget, and append an `LLMCall` to the trace. It is what RAG and the gateway actually call, so cost
and tracing are automatic rather than something each node must remember to do.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ballast.core.cost import CostMeter, context_limit_for
from ballast.core.llm import (
    DEFAULT_MAX_TOKENS,
    ContextOverflow,
    LLMClient,
    LLMError,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
    Message,
    StreamingClient,
    partial_of,
)
from ballast.core.redact import redact
from ballast.core.tokens import estimate_prompt_tokens, message_text

CONTEXT_GUARD_FRACTION = 0.9


@dataclass
class LLMCall:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    partial: bool = False  # the stream was closed or failed early, so tokens may be estimated
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cached: bool = False  # served from local runtime cache ($0.00 marginal spend)


CallRecord = LLMCall


@dataclass
class NodeEvent:
    name: str
    detail: str = ""


@dataclass
class Decision:
    kind: str  # e.g. "critic", "guardrail", "fallback"
    outcome: str
    reason: str = ""
    rule: str = ""
    hook: str = ""  # the guard that decided; one guard may enforce several rules


@dataclass
class Trace:
    run_id: str
    nodes: list[NodeEvent] = field(default_factory=list)
    calls: list[LLMCall] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)

    def record_node(self, name: str, detail: str = "") -> None:
        self.nodes.append(NodeEvent(name=name, detail=detail))

    def record_call(self, call: LLMCall) -> None:
        self.calls.append(call)

    def record_decision(
        self, kind: str, outcome: str, reason: str = "", *, rule: str = "", hook: str = ""
    ) -> None:
        self.decisions.append(
            Decision(kind=kind, outcome=outcome, reason=reason, rule=rule, hook=hook)
        )

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_latency_s(self) -> float:
        return sum(c.latency_s for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(
            c.input_tokens
            + c.cache_creation_input_tokens
            + c.cache_read_input_tokens
            + c.output_tokens
            for c in self.calls
        )

    def to_dict(self) -> dict[str, Any]:
        # Redact free-text fields so PII/secrets never land in a serialized trace (SEC-5).
        return {
            "run_id": self.run_id,
            "nodes": [{"name": n.name, "detail": redact(n.detail)} for n in self.nodes],
            "calls": [asdict(c) for c in self.calls],
            "decisions": [
                {
                    "kind": d.kind,
                    "outcome": d.outcome,
                    "reason": redact(d.reason),
                    "rule": d.rule,
                    "hook": d.hook,
                }
                for d in self.decisions
            ],
            "totals": {
                "cost_usd": self.total_cost_usd,
                "latency_s": self.total_latency_s,
                "tokens": self.total_tokens,
            },
        }


class MeteredClient:
    """An `LLMClient` decorator that times, prices, budget-guards, and traces every call."""

    def __init__(
        self,
        base: LLMClient,
        meter: CostMeter,
        trace: Trace,
        *,
        clock: Callable[[], float] = time.perf_counter,
        context_guard_fraction: float = CONTEXT_GUARD_FRACTION,
    ) -> None:
        self._base = base
        self._meter = meter
        self._trace = trace
        self._clock = clock
        self._context_guard_fraction = context_guard_fraction

    def _check_context(
        self, messages: Sequence[Message], system: str | None, model: str, max_tokens: int
    ) -> None:
        estimated = estimate_prompt_tokens(messages, system) + max_tokens
        limit = context_limit_for(model)
        fraction = self._context_guard_fraction
        if estimated > limit * fraction:
            self._trace.record_decision(
                "context_guard",
                "degraded",
                f"estimated {estimated} tokens exceeds {fraction:.0%} of {limit} for {model}",
            )
            raise ContextOverflow(estimated, limit, model)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self._meter.check()  # raises BudgetExceeded before overspending
        self._check_context(messages, system, model, max_tokens)
        start = self._clock()
        try:
            resp = self._base.complete(
                messages,
                model=model,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except LLMError as exc:
            # A refused or cut-off reply is billed like any other, so it is recorded like one.
            unusable = partial_of(exc)
            if unusable is not None:
                self._record(unusable, self._clock() - start)
            raise
        self._record(resp, self._clock() - start)
        return resp

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> Generator[str, None, LLMResponse]:
        """Stream a reply and record its usage, even if it is closed early or fails partway.

        Limits: the service reports output tokens only near the end of a stream, so an interrupted
        one is recorded with the larger of that count and an estimate from the text received. It can
        still be billed for more, because the service may have written text that never arrived.
        Latency includes any time the caller spends between chunks.
        """
        self._meter.check()
        self._check_context(messages, system, model, max_tokens)
        if not isinstance(self._base, StreamingClient):
            raise LLMError("base client does not support streaming")
        start = self._clock()
        inner = self._base.stream(
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        received: list[str] = []
        try:
            while True:
                try:
                    chunk = next(inner)
                except StopIteration as finished:
                    resp: LLMResponse = finished.value
                    break
                received.append(chunk)
                try:
                    yield chunk
                except BaseException as exc:
                    # Stop the base stream too, so it closes its connection and reports its usage.
                    with contextlib.suppress(StopIteration):
                        inner.throw(exc)
                    raise
        except BaseException as exc:
            latency = self._clock() - start
            if isinstance(exc, LLMRefusal | LLMIncomplete):
                unusable = partial_of(exc)
                if unusable is not None:
                    self._record(unusable, latency, partial=unusable.stop_reason is None)
                    raise
            prompt = (system or "") + "".join(message_text(m) for m in messages)
            self._record_partial(partial_of(exc), model, prompt, received, latency_s=latency)
            raise
        self._record(resp, self._clock() - start)
        return resp

    def _record(self, resp: LLMResponse, latency_s: float, *, partial: bool = False) -> None:
        if resp.cached:
            cost = 0.0
        else:
            cost = self._meter.add(
                resp.model,
                resp.input_tokens,
                resp.output_tokens,
                cached_input_tokens=resp.cached_input_tokens,
                cache_write_tokens=resp.cache_write_tokens,
                cache_creation_input_tokens=resp.cache_creation_input_tokens,
                cache_read_input_tokens=resp.cache_read_input_tokens,
            )
        self._trace.record_call(
            LLMCall(
                model=resp.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=cost,
                latency_s=latency_s,
                partial=partial,
                cached_input_tokens=resp.cached_input_tokens,
                cache_write_tokens=resp.cache_write_tokens,
                cache_creation_input_tokens=resp.cache_creation_input_tokens,
                cache_read_input_tokens=resp.cache_read_input_tokens,
                cached=resp.cached,
            )
        )

    def _record_partial(
        self,
        partial: LLMResponse | None,
        model: str,
        prompt: str,
        received: list[str],
        *,
        latency_s: float,
    ) -> None:
        if partial is None and not received:
            return  # nothing came back, so there is no usage to record (the same as `complete`)
        output_tokens = _estimate_tokens("".join(received))
        cached_input = 0
        cache_write = 0
        cache_creation = 0
        cache_read = 0
        if partial is None:
            input_tokens = _estimate_tokens(prompt)
        else:
            model = partial.model
            input_tokens = partial.input_tokens
            output_tokens = max(partial.output_tokens, output_tokens)
            cached_input = partial.cached_input_tokens
            cache_write = partial.cache_write_tokens
            cache_creation = partial.cache_creation_input_tokens
            cache_read = partial.cache_read_input_tokens
        cost = self._meter.add(
            model,
            input_tokens,
            output_tokens,
            cached_input_tokens=cached_input,
            cache_write_tokens=cache_write,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )
        self._trace.record_call(
            LLMCall(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
                latency_s=latency_s,
                partial=True,
                cached_input_tokens=cached_input,
                cache_write_tokens=cache_write,
                cache_creation_input_tokens=cache_creation,
                cache_read_input_tokens=cache_read,
                cached=False,
            )
        )


def _estimate_tokens(text: str) -> int:
    """Roughly four characters per token, for streams whose real count never arrived."""
    return len(text) // 4
