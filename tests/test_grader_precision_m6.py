"""Offline regression coverage for strict topical document grading (M6)."""

from __future__ import annotations

from collections.abc import Sequence

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry
from ballast.core.llm import LLMError, Message
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.rag.graph import _route_after_grade
from ballast.rag.nodes import grade_documents_node
from ballast.rag.state import RAGState


def _doc(chunk_id: str, text: str) -> Retrieved:
    return Retrieved(
        chunk=Chunk(
            text=text,
            source=f"{chunk_id.split('#')[0]}.md",
            url=f"https://example.test/{chunk_id}",
            title=chunk_id,
            heading_path="Overview",
            chunk_id=chunk_id,
        ),
        score=1.0,
    )


def _grade(
    documents: list[Retrieved], client: FakeLLMClient, question: str = "What is an index fund?"
) -> tuple[RAGState, Trace]:
    trace = Trace(run_id="grader-precision-test")
    update = grade_documents_node(
        {"question": question, "documents": documents},
        client=client,
        registry=ModelRegistry(),
        trace=trace,
    )
    return update, trace


def _chunk_ids(update: RAGState) -> list[str]:
    return [document.chunk.chunk_id for document in update["documents"]]


class _OutageClient(FakeLLMClient):
    def _next_text(self, messages: Sequence[Message]) -> str:
        raise LLMError("simulated grader outage")


def test_grader_prompt_requires_direct_support_and_preserves_schema_instructions() -> None:
    client = FakeLLMClient(['{"relevant_indices": [0]}'])

    update, _ = _grade([_doc("index-funds#0", "An index fund tracks a market index.")], client)

    assert _chunk_ids(update) == ["index-funds#0"]
    assert len(client.calls) == 1
    system = client.calls[0]["system"]
    assert isinstance(system, str)
    assert (
        "Return the 0-based indices of the chunks relevant to answering the question, "
        'as JSON {"relevant_indices": [..]}. Be strict: drop chunks that are off-topic.'
    ) in system
    assert "directly helps answer the exact question" in system
    assert "merely share keywords or cover the same general topic" in system
    assert "keep every chunk that supports a needed part of the answer" in system
    assert (
        "Respond with ONLY a single JSON object that validates against this JSON Schema." in system
    )
    assert "No prose, no code fence." in system
    assert "\u2014" not in system


def test_grade_documents_excludes_model_rejected_tangential_chunk() -> None:
    documents = [
        _doc("index-funds#0", "An index fund tracks a market index."),
        _doc("dollar-cost-averaging#0", "Investing regularly can build a consistent habit."),
        _doc("index-funds#1", "Passive funds hold the securities in their chosen index."),
    ]
    client = FakeLLMClient(['{"relevant_indices": [0, 2]}'])

    update, trace = _grade(documents, client)

    assert _chunk_ids(update) == ["index-funds#0", "index-funds#1"]
    assert len(client.calls) == 1
    assert [(node.name, node.detail) for node in trace.nodes] == [("grade_documents", "kept 2/3")]
    assert [(decision.kind, decision.outcome) for decision in trace.decisions] == [
        ("grade_documents", "kept")
    ]


def test_grade_documents_keeps_all_model_approved_supporting_chunks() -> None:
    documents = [
        _doc("credit-and-debt-basics#0", "High-interest debt grows through interest charges."),
        _doc("index-funds#0", "Index fund returns are uncertain and track a market index."),
        _doc("compound-interest#0", "Avoided interest can remain available to compound."),
    ]
    client = FakeLLMClient(['{"relevant_indices": [0, 1, 2]}'])

    update, trace = _grade(
        documents,
        client,
        "Why might someone pay off high-interest debt before investing in an index fund?",
    )

    assert _chunk_ids(update) == [
        "credit-and-debt-basics#0",
        "index-funds#0",
        "compound-interest#0",
    ]
    assert len(client.calls) == 1
    assert trace.nodes[0].detail == "kept 3/3"


def test_empty_grade_preserves_rewrite_and_fallback_routes() -> None:
    client = FakeLLMClient(['{"relevant_indices": []}'])

    update, trace = _grade([_doc("background#0", "General investing background.")], client)

    assert update == {"documents": []}
    assert _route_after_grade(update, max_retries=2) == "rewrite_query"
    assert _route_after_grade(update, max_retries=0) == "fallback"
    assert [(decision.kind, decision.outcome) for decision in trace.decisions] == [
        ("grade_documents", "none_relevant")
    ]


def test_malformed_grade_uses_existing_single_structured_repair() -> None:
    client = FakeLLMClient(["not json", '{"relevant_indices": [1]}'])
    documents = [
        _doc("background#0", "General investing background."),
        _doc("index-funds#0", "An index fund tracks a market index."),
    ]

    update, trace = _grade(documents, client)

    assert _chunk_ids(update) == ["index-funds#0"]
    assert len(client.calls) == 2
    assert client.calls[0]["system"] == client.calls[1]["system"]
    repair_messages = client.calls[1]["messages"]
    assert isinstance(repair_messages, list)
    assert "That did not validate" in repair_messages[-1]["content"]
    assert not any(decision.kind == "node_error" for decision in trace.decisions)


def test_grader_llm_error_preserves_failure_tri_state() -> None:
    client = _OutageClient([])

    update, trace = _grade([_doc("index-funds#0", "An index fund tracks an index.")], client)

    assert update == {"failed": True}
    assert _route_after_grade(update, max_retries=2) == "fallback"
    assert len(client.calls) == 1
    assert [(node.name, node.detail) for node in trace.nodes] == [("grade_documents", "FAILED")]
    assert [(decision.kind, decision.outcome, decision.reason) for decision in trace.decisions] == [
        ("node_error", "grade_documents", "simulated grader outage")
    ]


def test_empty_retrieval_makes_no_grader_model_call() -> None:
    client = FakeLLMClient([])

    update, trace = _grade([], client)

    assert update == {"documents": []}
    assert client.calls == []
    assert trace.nodes == []
    assert trace.decisions == []
