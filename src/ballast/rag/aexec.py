"""Async execution of the RAG graph (RAG-10) and Gateway async integration.

LangGraph compiled graphs expose `ainvoke`; sync nodes run in a threadpool, so the I/O-bound LLM and
store calls do not block the event loop. `ainvoke` is the documented async graph entry point, and
`AsyncRAGHandler` / `make_async_rag_handler` adapt a compiled graph directly into `Gateway.aprocess`
and `Gateway.process`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from ballast.gateway.types import Answer
from ballast.rag.state import RAGState


async def ainvoke(graph: Any, state: RAGState) -> RAGState:
    """Run the compiled graph asynchronously and return the final state."""
    result: RAGState = await graph.ainvoke(state)
    return result


def _answer_from_state(state: RAGState) -> Answer:
    citations = [{str(k): str(v) for k, v in c.items()} for c in state.get("citations", [])]
    return Answer(text=state.get("answer", ""), citations=citations)


class AsyncRAGHandler:
    """Dual sync/async adapter wrapping a compiled RAG graph for `Gateway`."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def __call__(self, question: str, correction: str | None = None) -> Answer:
        result: RAGState = self._graph.invoke(
            {"question": question, "correction": correction or "", "retries": 0}
        )
        return _answer_from_state(result)

    async def arun(self, question: str, correction: str | None = None) -> Answer:
        result = await ainvoke(
            self._graph,
            {"question": question, "correction": correction or "", "retries": 0},
        )
        return _answer_from_state(result)


def make_async_rag_handler(graph: Any) -> Callable[[str, str | None], Awaitable[Answer]]:
    """Build a coroutine handler `(question, correction) -> Awaitable[Answer]` over `ainvoke`."""
    adapter = AsyncRAGHandler(graph)

    async def _handle(question: str, correction: str | None = None) -> Answer:
        return await adapter.arun(question, correction)

    return _handle
