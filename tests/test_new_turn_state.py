"""Each new turn of a saved conversation starts clean, and the conversation itself is kept."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry
from ballast.core.llm import LLMResponse, Message
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.rag.aexec import ainvoke
from ballast.rag.graph import build_rag_graph
from ballast.rag.nodes import INSUFFICIENT
from ballast.rag.state import RAGState
from ballast.rag.stream import iter_node_events

DOWN = "<the model call fails>"
KEEP = '{"relevant_indices": [0]}'
KEEP_NONE = '{"relevant_indices": []}'
PASS = '{"grounded": true, "relevant": true, "reason": "ok"}'
GOOD_TURN = [KEEP, "a good answer [1]", PASS]
CONFIG = {"configurable": {"thread_id": "saved"}}


class _Client(FakeLLMClient):
    """Replies from the script, and raises where the script says the call fails."""

    def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        response = super().complete(messages, **kwargs)
        if response.text == DOWN:
            raise RuntimeError("model unavailable")
        return response


class _Retriever:
    """Returns one chunk named after the query, or raises on the chosen calls."""

    def __init__(self, fail_on: Sequence[int] = ()) -> None:
        self.calls = 0
        self.fail_on = fail_on

    def _hit(self, query: str) -> list[Retrieved]:
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("store unavailable")
        chunk = Chunk(
            text=f"text about {query}",
            source="test",
            url="https://example.test/doc",
            title="Doc",
            heading_path="Top",
            chunk_id=f"{query}#0",
        )
        return [Retrieved(chunk=chunk, score=1.0)]

    def retrieve(self, query: str, k: int = 4) -> list[Retrieved]:
        return self._hit(query)


class _PrefixRetriever(_Retriever):
    def __init__(self, fail_on: Sequence[int] = ()) -> None:
        super().__init__(fail_on)
        self.priors: list[list[str] | None] = []

    def retrieve_with_prefix(
        self, query: str, k: int = 4, *, prior_prefix_ids: Sequence[str] | None = None
    ) -> list[Retrieved]:
        self.priors.append(None if prior_prefix_ids is None else list(prior_prefix_ids))
        return self._hit(query)


def _graph(
    client: FakeLLMClient,
    *,
    retriever: _Retriever | None = None,
    trace: Trace | None = None,
    saver: InMemorySaver | None = None,
) -> Any:
    return build_rag_graph(
        retriever or _Retriever(),
        client,
        ModelRegistry(),
        trace or Trace("t"),
        checkpointer=saver or InMemorySaver(),
    ).with_config(CONFIG)


def _sync(graph: Any, state: RAGState) -> Any:
    return graph.invoke(state)


def _async(graph: Any, state: RAGState) -> Any:
    return asyncio.run(ainvoke(graph, state))


def _stream(graph: Any, state: RAGState) -> Any:
    assert list(iter_node_events(graph, state))
    return graph.get_state(CONFIG).values


@pytest.mark.parametrize("run", [_sync, _async, _stream])
@pytest.mark.parametrize(
    ("first_turn", "retrieval_fails"),
    [
        ([], True),
        ([DOWN], False),
        ([KEEP, DOWN], False),
        ([KEEP, "an answer [1]", DOWN], False),
        ([KEEP_NONE, DOWN], False),
    ],
    ids=["retrieve", "grade", "generate", "critic", "rewrite"],
)
def test_turn_after_a_failed_call_is_answered(
    run: Callable[[Any, RAGState], Any], first_turn: list[str], retrieval_fails: bool
) -> None:
    client = _Client([*first_turn, *GOOD_TURN])
    graph = _graph(client, retriever=_Retriever([1] if retrieval_fails else []))

    assert run(graph, {"question": "one", "retries": 0})["answer"] == INSUFFICIENT
    second = run(graph, {"question": "two", "retries": 0})

    assert second["answer"] == "a good answer [1]"
    assert not second.get("failed")
    assert [t["question"] for t in second["history"]] == ["one", "two"]


def test_failure_is_still_reported_in_its_own_turn() -> None:
    result = _graph(_Client([DOWN])).invoke({"question": "one", "retries": 0})
    assert result["failed"] is True


def test_conversation_saved_with_the_failed_flag_recovers() -> None:
    """The older graph had no step that clears `failed` when a turn starts."""
    saver = InMemorySaver()
    old = StateGraph(RAGState)
    old.add_node("fallback", lambda state: {"failed": True, "answer": INSUFFICIENT})
    old.add_edge(START, "fallback")
    old.add_edge("fallback", END)
    old_graph = old.compile(checkpointer=saver).with_config(CONFIG)
    old_graph.invoke({"question": "one", "retries": 0})
    assert old_graph.get_state(CONFIG).values["failed"] is True

    result = _graph(_Client(GOOD_TURN), saver=saver).invoke({"question": "two", "retries": 0})
    assert result["answer"] == "a good answer [1]"


def test_each_turn_gets_its_own_retries_when_the_caller_omits_them() -> None:
    two_retries_then_decline = [KEEP_NONE, "rewrite 1", KEEP_NONE, "rewrite 2", KEEP_NONE]
    client = _Client([*two_retries_then_decline, KEEP_NONE, "rewrite 3", *GOOD_TURN])
    graph = _graph(client)

    first = graph.invoke({"question": "one"})
    assert (first["answer"], first["retries"]) == (INSUFFICIENT, 2)
    second = graph.invoke({"question": "two"})
    assert (second["answer"], second["retries"]) == ("a good answer [1]", 1)


def test_first_turn_keeps_the_retries_the_caller_passed() -> None:
    client = _Client([KEEP_NONE])
    result = _graph(client).invoke({"question": "one", "retries": 2})
    assert (result["answer"], result["retries"]) == (INSUFFICIENT, 2)
    assert len(client.calls) == 1


def test_correction_applies_only_to_its_own_turn() -> None:
    client = _Client([*GOOD_TURN, *GOOD_TURN])
    graph = _graph(client)

    graph.invoke({"question": "one", "correction": "Cite every claim."})
    graph.invoke({"question": "two"})

    first, second = (str(client.calls[i]["messages"]) for i in (1, 4))
    assert "Cite every claim." in first
    assert "IMPORTANT" not in second


def test_failed_retrieval_does_not_reuse_the_previous_turn() -> None:
    client = _Client([*GOOD_TURN, KEEP])
    graph = _graph(client, retriever=_Retriever(fail_on=[2]))

    assert graph.invoke({"question": "one", "retries": 0})["grounded"] is True
    second = graph.invoke({"question": "two", "retries": 0})

    assert second["answer"] == INSUFFICIENT
    assert second["documents"] == []
    assert not any(second[field] for field in ("grounded", "relevant", "critique"))
    assert len(client.calls) == 3  # the first turn's sources are not graded for the second question


def test_history_and_prefix_survive_a_failed_retrieval() -> None:
    client = _Client([*GOOD_TURN, *GOOD_TURN])
    retriever = _PrefixRetriever(fail_on=[2])
    graph = _graph(client, retriever=retriever)

    for question in ("one", "two", "three"):
        result = graph.invoke({"question": question, "retries": 0})

    assert retriever.priors == [None, ["one#0"], ["one#0"]]
    assert [t["answer"] for t in result["history"]] == [
        "a good answer [1]",
        INSUFFICIENT,
        "a good answer [1]",
    ]
    assert "a good answer" in str(client.calls[4]["messages"])
