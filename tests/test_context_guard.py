"""CORE-11: context limits reject oversized calls and route RAG failures to fallback."""

from __future__ import annotations

import pytest

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry
from ballast.core.cost import BudgetExceeded, CostMeter, context_limit_for
from ballast.core.llm import ContextOverflow, LLMError, Message
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.tokens import estimate_prompt_tokens, estimate_tokens
from ballast.core.trace import MeteredClient, Trace
from ballast.rag.graph import build_rag_graph
from ballast.rag.nodes import INSUFFICIENT


def _call(
    client: MeteredClient,
    messages: list[Message],
    *,
    streaming: bool,
    system: str | None = None,
    max_tokens: int = 1024,
) -> str:
    if streaming:
        return "".join(
            client.stream(messages, model="fake-model", system=system, max_tokens=max_tokens)
        )
    return client.complete(messages, model="fake-model", system=system, max_tokens=max_tokens).text


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_context_guard_rejects_above_threshold_without_base_call(streaming: bool) -> None:
    base = FakeLLMClient(["must not be requested"])
    trace = Trace(run_id="overflow")
    client = MeteredClient(base, CostMeter(cap_usd=1.0), trace)
    system = "s" * 400
    messages = [
        {"role": "user", "content": "a" * 24000},
        {"role": "assistant", "content": "b" * 400},
        {"role": "user", "content": "c" * 400},
    ]
    assert estimate_prompt_tokens(messages, system) + 901 == 7201

    with pytest.raises(ContextOverflow) as caught:
        _call(client, messages, streaming=streaming, system=system, max_tokens=901)

    assert isinstance(caught.value, LLMError)
    assert caught.value.estimated_tokens == 7201
    assert caught.value.limit == 8000
    assert caught.value.model == "fake-model"
    assert len(base.calls) == 0
    assert trace.calls == []
    assert len(trace.decisions) == 1
    decision = trace.decisions[0]
    assert decision.kind == "context_guard"
    assert decision.outcome == "degraded"
    assert decision.reason == "estimated 7201 tokens exceeds 90% of 8000 for fake-model"


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_clean_call_proceeds_without_context_decision(streaming: bool) -> None:
    base = FakeLLMClient(["a clean reply"])
    trace = Trace(run_id="clean")
    client = MeteredClient(base, CostMeter(cap_usd=1.0), trace)

    reply = _call(client, [{"role": "user", "content": "hello"}], streaming=streaming)

    assert reply == "a clean reply"
    assert len(base.calls) == 1
    assert len(trace.calls) == 1
    assert trace.decisions == []


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_exact_context_threshold_is_allowed(streaming: bool) -> None:
    base = FakeLLMClient(["at the boundary"])
    trace = Trace(run_id="exact")
    client = MeteredClient(base, CostMeter(cap_usd=1.0), trace)
    messages = [{"role": "user", "content": "a" * (6200 * 4)}]
    assert estimate_prompt_tokens(messages, None) + 1000 == 7200

    assert _call(client, messages, streaming=streaming, max_tokens=1000) == "at the boundary"
    assert len(base.calls) == 1
    assert trace.decisions == []


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_context_guard_fraction_can_be_overridden(streaming: bool) -> None:
    base = FakeLLMClient(["must not be requested"])
    trace = Trace(run_id="custom-fraction")
    client = MeteredClient(base, CostMeter(cap_usd=1.0), trace, context_guard_fraction=0.5)

    with pytest.raises(ContextOverflow) as caught:
        _call(
            client,
            [{"role": "user", "content": "a" * (3901 * 4)}],
            streaming=streaming,
            max_tokens=100,
        )

    assert caught.value.estimated_tokens == 4001
    assert len(base.calls) == 0
    assert len(trace.decisions) == 1
    assert trace.decisions[0].reason == "estimated 4001 tokens exceeds 50% of 8000 for fake-model"


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_cost_budget_is_checked_before_context_guard(streaming: bool) -> None:
    base = FakeLLMClient(["must not be requested"])
    trace = Trace(run_id="exhausted-cost")
    client = MeteredClient(base, CostMeter(cap_usd=0.0), trace)

    with pytest.raises(BudgetExceeded):
        _call(client, [{"role": "user", "content": "a" * 40000}], streaming=streaming)

    assert len(base.calls) == 0
    assert trace.decisions == []


def test_unknown_model_uses_conservative_context_limit() -> None:
    assert context_limit_for("some-unknown-model") == 200_000


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5-5", 1_000_000),
        ("claude-sonnet-5-5", 1_000_000),
        ("claude-haiku-5-5", 1_000_000),
        ("claude-opus-4-8", 1_000_000),
        ("claude-sonnet-4-6", 1_000_000),
        ("claude-haiku-4-5-20251001", 200_000),
        ("fake-model", 8000),
    ],
)
def test_known_model_context_limits(model: str, expected: int) -> None:
    assert context_limit_for(model) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 0), ("a", 1), ("abc", 1), ("abcd", 1), ("a" * 400, 100)],
)
def test_token_estimate(text: str, expected: int) -> None:
    assert estimate_tokens(text) == expected


def test_prompt_estimate_includes_system_and_every_message() -> None:
    messages = [
        {"role": "user", "content": "abcd"},
        {"role": "assistant", "content": "b" * 400},
        {"role": "user", "content": "c" * 8},
    ]
    assert estimate_prompt_tokens(messages, "s" * 40) == 113
    assert estimate_prompt_tokens(messages, None) == 103
    assert estimate_prompt_tokens([], "") == 0
    assert estimate_prompt_tokens([], None) == 0


class _OneChunkRetriever:
    def retrieve(self, query: str, k: int = 4) -> list[Retrieved]:
        return [
            Retrieved(
                chunk=Chunk(
                    text="Index funds track an index.",
                    source="test",
                    url="https://example.test/funds",
                    title="Funds",
                    heading_path="Overview",
                    chunk_id="funds#0",
                ),
                score=1.0,
            )
        ]


def test_generation_context_overflow_routes_to_graph_fallback() -> None:
    trace = Trace(run_id="graph-overflow")
    base = FakeLLMClient(['{"relevant_indices": [0]}'])
    registry = ModelRegistry().with_override("generation", "fake-model")
    graph = build_rag_graph(
        _OneChunkRetriever(), MeteredClient(base, CostMeter(cap_usd=1.0), trace), registry, trace
    )

    result = graph.invoke(
        {
            "question": "What do index funds track?",
            "retries": 0,
            "history": [{"question": "Earlier question", "answer": "a" * 30000}],
        }
    )

    assert result["failed"] is True
    assert result["answer"] == INSUFFICIENT
    assert result["citations"] == []
    assert [node.name for node in trace.nodes] == [
        "retrieve",
        "grade_documents",
        "generate",
        "fallback",
    ]
    assert trace.nodes[2].detail == "FAILED"
    guards = [decision for decision in trace.decisions if decision.kind == "context_guard"]
    assert len(guards) == 1
    assert guards[0].outcome == "degraded"
    assert "fake-model" in guards[0].reason
    failures = [decision for decision in trace.decisions if decision.kind == "node_error"]
    assert len(failures) == 1
    assert failures[0].outcome == "generate"
    assert "fake-model" in failures[0].reason
    assert any(
        decision.kind == "fallback" and decision.outcome == "declined"
        for decision in trace.decisions
    )
    assert len(base.calls) == 1
    assert base.calls[0]["model"] == registry.resolve("grader")
