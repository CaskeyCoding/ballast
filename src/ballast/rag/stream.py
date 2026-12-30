"""Node-event and safe gateway streaming over a compiled LangGraph graph (RAG-9).

LangGraph's `stream` / `astream` yield a state update per node as it completes:
- `iter_node_events` yields node names as they finish.
- `iter_rag_stream_events` and `aiter_rag_stream_events` yield typed `StreamEvent` phase updates
  and return the final `Answer` while guaranteeing cleanup on early close or cancellation.
- `stream_answer_tokens` wraps a `StreamingClient` (such as `MeteredClient`) so early consumer
  close triggers `GeneratorExit` on the underlying stream and records partial usage.
- `StreamingRAGHandler` adapts a compiled RAG graph for `Gateway.process`, `Gateway.aprocess`,
  `Gateway.stream`, and `Gateway.astream`.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Generator, Iterator, Sequence
from typing import Any

from ballast.core.llm import Message, StreamingClient
from ballast.gateway.types import Answer, StreamEvent, StreamPhase
from ballast.rag.aexec import ainvoke
from ballast.rag.state import RAGState

_NODE_TO_PHASE: dict[str, StreamPhase] = {
    "retrieve": "retrieve",
    "grade_documents": "grade",
    "generate": "generate",
    "critic": "critique",
    "rewrite_query": "retrieve",
    "fallback": "generate",
}


def iter_node_events(graph: Any, state: RAGState) -> Iterator[str]:
    """Yield each node name as it finishes executing in the graph."""
    for event in graph.stream(state):
        yield from event


def _answer_from_state(state: dict[str, Any]) -> Answer:
    raw_citations = state.get("citations", [])
    citations = [dict(c) for c in raw_citations] if isinstance(raw_citations, list) else []
    return Answer(text=str(state.get("answer", "")), citations=citations)


def iter_rag_stream_events(graph: Any, state: RAGState) -> Generator[StreamEvent, None, Answer]:
    """Stream typed phase `StreamEvent`s from a compiled RAG graph and return the final `Answer`."""
    merged: dict[str, Any] = dict(state)
    raw_stream = graph.stream(state)
    try:
        for event in raw_stream:
            if isinstance(event, dict):
                for node_name, update in event.items():
                    if isinstance(update, dict):
                        merged.update(update)
                    phase = _NODE_TO_PHASE.get(str(node_name))
                    if phase is not None:
                        yield StreamEvent(type="phase", phase=phase, detail=str(node_name))
    finally:
        close = getattr(raw_stream, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()
    return _answer_from_state(merged)


async def aiter_rag_stream_events(
    graph: Any, state: RAGState
) -> AsyncIterator[StreamEvent | Answer]:
    """Async stream of typed phase `StreamEvent`s followed by the final `Answer`."""
    merged: dict[str, Any] = dict(state)
    raw_stream = graph.astream(state)
    try:
        async for event in raw_stream:
            if isinstance(event, dict):
                for node_name, update in event.items():
                    if isinstance(update, dict):
                        merged.update(update)
                    phase = _NODE_TO_PHASE.get(str(node_name))
                    if phase is not None:
                        yield StreamEvent(type="phase", phase=phase, detail=str(node_name))
    finally:
        aclose = getattr(raw_stream, "aclose", None)
        if callable(aclose):
            with contextlib.suppress(Exception):
                await aclose()
    yield _answer_from_state(merged)


def stream_answer_tokens(
    client: StreamingClient,
    messages: Sequence[Message],
    *,
    model: str,
    system: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    citations: Sequence[dict[str, str]] = (),
) -> Generator[str, None, Answer]:
    """Yield text deltas from a `StreamingClient`, closing cleanly so partial usage is metered."""
    inner = client.stream(
        messages,
        model=model,
        system=system,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    parts: list[str] = []
    try:
        while True:
            try:
                chunk = next(inner)
            except StopIteration:
                break
            parts.append(chunk)
            yield chunk
    finally:
        inner.close()
    return Answer(text="".join(parts), citations=[dict(c) for c in citations])


class StreamingRAGHandler:
    """Adapter exposing sync/async invoke and safe phase streaming over a compiled RAG graph."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def __call__(self, question: str, correction: str | None = None) -> Answer:
        result: RAGState = self._graph.invoke(
            {"question": question, "correction": correction or "", "retries": 0}
        )
        return _answer_from_state(dict(result))

    async def arun(self, question: str, correction: str | None = None) -> Answer:
        result = await ainvoke(
            self._graph,
            {"question": question, "correction": correction or "", "retries": 0},
        )
        return _answer_from_state(dict(result))

    def stream(
        self, question: str, correction: str | None = None
    ) -> Generator[StreamEvent, None, Answer]:
        return iter_rag_stream_events(
            self._graph,
            {"question": question, "correction": correction or "", "retries": 0},
        )

    def astream(
        self, question: str, correction: str | None = None
    ) -> AsyncIterator[StreamEvent | Answer]:
        return aiter_rag_stream_events(
            self._graph,
            {"question": question, "correction": correction or "", "retries": 0},
        )
