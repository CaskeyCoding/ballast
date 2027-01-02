"""A turn of a saved conversation that stops partway continues where it stopped."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry
from ballast.core.llm import LLMResponse, Message
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.rag.aexec import ainvoke
from ballast.rag.graph import build_rag_graph
from ballast.rag.nodes import INSUFFICIENT
from ballast.rag.stream import iter_node_events

DOWN = "<the model call fails>"
KILL = "<the process stops here>"
KEEP = '{"relevant_indices": [0]}'
KEEP_NONE = '{"relevant_indices": []}'
PASS = '{"grounded": true, "relevant": true, "reason": "ok"}'
FAIL = '{"grounded": false, "relevant": true, "reason": "no"}'
GOOD_TURN = [KEEP, "a good answer [1]", PASS]
CONFIG = {"configurable": {"thread_id": "saved"}}
MAX_RESUMES = 10


class _Killed(BaseException):
    """Not an `Exception`, so no node can turn it into an ordinary failed call."""


class _Client(FakeLLMClient):
    def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        response = super().complete(messages, **kwargs)
        if response.text == DOWN:
            raise RuntimeError("model unavailable")
        if response.text == KILL:
            raise _Killed
        return response


class _Retriever:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_next = fail_first

    def retrieve(self, query: str, k: int = 4) -> list[Retrieved]:
        if self.fail_next:
            self.fail_next = False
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


def _graph(client: FakeLLMClient, *, pause_before: str = "", fail_retrieval: bool = False) -> Any:
    graph = build_rag_graph(
        _Retriever(fail_first=fail_retrieval),
        client,
        ModelRegistry(),
        Trace("t"),
        checkpointer=InMemorySaver(),
    )
    if pause_before:
        graph.interrupt_before_nodes = [pause_before]
    return graph.with_config(CONFIG)


def _sync(graph: Any, state: Any) -> None:
    graph.invoke(state)


def _async(graph: Any, state: Any) -> None:
    asyncio.run(ainvoke(graph, state))


def _stream(graph: Any, state: Any) -> None:
    list(iter_node_events(graph, state))


Run = Callable[[Any, Any], None]
every_path = pytest.mark.parametrize("run", [_sync, _async, _stream])


def _resume_until_done(run: Run, graph: Any) -> Any:
    """Resume with no new input until the turn ends, and return the saved state."""
    for _ in range(MAX_RESUMES):
        if not graph.get_state(CONFIG).next:
            break
        run(graph, None)
    state = graph.get_state(CONFIG)
    assert not state.next, f"the turn had not ended after {MAX_RESUMES} resumes"
    return state.values


@every_path
def test_turn_paused_before_every_grading_step_ends(run: Run) -> None:
    client = _Client([KEEP_NONE, "rewritten"] * (MAX_RESUMES + 1))
    graph = _graph(client, pause_before="grade_documents")

    run(graph, {"question": "one", "retries": 0})
    result = _resume_until_done(run, graph)

    assert result["answer"] == INSUFFICIENT
    assert result["retries"] == 2
    assert len(client.calls) == 5  # three gradings and two rewrites, as without the pauses


@every_path
@pytest.mark.parametrize(
    ("script", "calls"),
    [
        ([KEEP_NONE, "rw", KEEP_NONE, "rw", KILL, KEEP_NONE], 6),
        ([KEEP, "a", FAIL, "rw", KEEP, "b", FAIL, "rw", KEEP, "c", KILL, FAIL], 12),
    ],
    ids=["third-grading", "third-answer-check"],
)
def test_killed_turn_keeps_its_retry_count(run: Run, script: list[str], calls: int) -> None:
    client = _Client([*script, *[KEEP_NONE, "rw"] * 5])
    graph = _graph(client)

    with pytest.raises(_Killed):
        run(graph, {"question": "one", "retries": 0})
    result = _resume_until_done(run, graph)

    assert result["answer"] == INSUFFICIENT
    assert result["retries"] == 2
    assert len(client.calls) == calls


@every_path
def test_failed_retrieval_is_remembered_across_a_pause(run: Run) -> None:
    client = _Client([KEEP_NONE, "rewritten", *GOOD_TURN])
    graph = _graph(client, pause_before="grade_documents", fail_retrieval=True)

    run(graph, {"question": "one", "retries": 0})
    result = _resume_until_done(run, graph)

    assert result["answer"] == INSUFFICIENT
    assert result["failed"] is True
    assert client.calls == []


@every_path
@pytest.mark.parametrize(
    "script",
    [[DOWN], [KEEP, DOWN], [KEEP, "an answer [1]", DOWN], [KEEP_NONE, DOWN]],
    ids=["grade", "generate", "critic", "rewrite"],
)
def test_failed_call_is_remembered_across_a_pause(run: Run, script: list[str]) -> None:
    graph = _graph(_Client(script), pause_before="fallback")

    run(graph, {"question": "one", "retries": 0})
    result = _resume_until_done(run, graph)

    assert result["answer"] == INSUFFICIENT
    assert result["failed"] is True


@every_path
def test_killed_turn_keeps_its_correction(run: Run) -> None:
    client = _Client([KEEP, KILL, "a good answer [1]", PASS])
    graph = _graph(client)

    with pytest.raises(_Killed):
        run(graph, {"question": "one", "correction": "Cite every claim."})
    result = _resume_until_done(run, graph)

    assert result["answer"] == "a good answer [1]"
    assert "Cite every claim." in str(client.calls[2]["messages"])


@every_path
def test_new_question_after_a_killed_turn_starts_clean(run: Run) -> None:
    client = _Client(
        [KEEP_NONE, "rw", KEEP_NONE, "rw", KEEP, KILL, KEEP_NONE, "rw", *GOOD_TURN],
    )
    graph = _graph(client)

    with pytest.raises(_Killed):
        run(graph, {"question": "one", "correction": "Cite every claim."})
    run(graph, {"question": "two"})

    result = graph.get_state(CONFIG).values
    assert result["answer"] == "a good answer [1]"
    assert result["retries"] == 1
    assert "Cite every claim." in str(client.calls[5]["messages"])
    assert "Cite every claim." not in str(client.calls[9]["messages"])
