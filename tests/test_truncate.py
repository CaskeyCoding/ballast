"""RAG-16: keep the strongest context and expose exactly those sources downstream."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry, Settings
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.tokens import estimate_tokens
from ballast.core.trace import Trace
from ballast.rag.graph import build_baseline_graph, build_rag_graph
from ballast.rag.nodes import generate_node
from ballast.rag.truncate import format_context, truncate_context


def _documents(count: int, *, words: int = 200) -> list[Retrieved]:
    return [
        Retrieved(
            chunk=Chunk(
                text=f"Evidence {i:02d}: " + "supporting " * words,
                source="test",
                url=f"https://example.test/{i}",
                title=f"Source {i}",
                heading_path="Evidence",
                chunk_id=f"chunk-{i}",
            ),
            score=10.0 if i == 11 else 20.0 if i == 49 else (i + 1) / 1000,
        )
        for i in range(count)
    ]


@dataclass
class _Retriever:
    documents: list[Retrieved]

    def retrieve(self, query: str, k: int = 4) -> list[Retrieved]:
        return self.documents


def test_oversized_context_keeps_top_scores_within_budget_in_original_order() -> None:
    documents = _documents(60)

    result = truncate_context(documents, budget_tokens=2_000)

    assert documents[11] in result.kept and documents[49] in result.kept
    top = sorted(documents, key=lambda item: item.score, reverse=True)[: len(result.kept)]
    assert result.kept == [item for item in documents if item in top]
    assert [documents.index(item) for item in result.kept] == sorted(
        documents.index(item) for item in result.kept
    )
    assert all(item is documents[documents.index(item)] for item in result.kept)
    assert result.dropped >= 50
    assert result.dropped == len(documents) - len(result.kept)
    assert result.estimated_tokens_before == estimate_tokens(format_context(documents))
    assert result.estimated_tokens_after == estimate_tokens(format_context(result.kept))
    assert result.estimated_tokens_after <= 2_000 < result.estimated_tokens_before


def test_clean_context_returns_same_objects_and_order_untouched() -> None:
    documents = _documents(3, words=3)
    estimate = estimate_tokens(format_context(documents))

    result = truncate_context(documents, budget_tokens=estimate)

    assert result.kept is documents
    assert all(kept is original for kept, original in zip(result.kept, documents, strict=True))
    assert result.dropped == 0
    assert result.estimated_tokens_before == result.estimated_tokens_after == estimate


def test_budget_smaller_than_every_chunk_still_keeps_one_highest_score() -> None:
    documents = _documents(60)

    result = truncate_context(documents, budget_tokens=1)

    assert result.kept == [documents[49]]
    assert result.kept[0] is documents[49]
    assert result.dropped == 59
    assert result.estimated_tokens_after == estimate_tokens(format_context(result.kept)) > 1


def test_empty_context_remains_empty_even_below_placeholder_budget() -> None:
    documents: list[Retrieved] = []

    result = truncate_context(documents, budget_tokens=0)

    assert result.kept is documents
    assert result.dropped == 0
    assert result.estimated_tokens_before == result.estimated_tokens_after


def test_formatted_headers_and_separators_count_against_budget() -> None:
    documents = _documents(3, words=1)
    text_only = sum(estimate_tokens(item.chunk.text) for item in documents)
    assert text_only < estimate_tokens(format_context(documents))

    result = truncate_context(documents, budget_tokens=text_only)

    assert result.dropped > 0
    assert result.estimated_tokens_after == estimate_tokens(format_context(result.kept))
    assert result.estimated_tokens_after <= text_only


@pytest.mark.parametrize("oversized", [True, False], ids=["oversized", "clean"])
def test_graph_traces_only_dropped_context_and_shares_kept_sources(oversized: bool) -> None:
    documents = _documents(60) if oversized else _documents(3, words=3)
    trace = Trace(run_id="truncate")
    client = FakeLLMClient(
        [
            json.dumps({"relevant_indices": list(range(len(documents)))}),
            "Supported answer [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    graph = build_rag_graph(
        _Retriever(documents),
        client,
        ModelRegistry(),
        trace,
        settings=Settings(context_budget_tokens=2_000),
    )

    result = graph.invoke({"question": "What does the evidence show?", "documents": documents})

    kept = result["documents"]
    assert result["answer"] == "Supported answer [1]."
    assert result["grounded"] and result["relevant"]
    assert len(client.calls) == 3
    generation_prompt = client.calls[1]["messages"][0]["content"]
    critic_prompt = client.calls[2]["messages"][0]["content"]
    assert f"Sources:\n{format_context(kept)}\n\n" in generation_prompt
    assert f"Sources:\n{format_context(kept)}\n\n" in critic_prompt
    assert [citation["chunk_id"] for citation in result["citations"]] == [
        item.chunk.chunk_id for item in kept
    ]
    for item in documents:
        assert (item.chunk.text in generation_prompt) == (item in kept)
        assert (item.chunk.text in critic_prompt) == (item in kept)
    events = [node for node in trace.nodes if node.name == "truncate"]
    if oversized:
        assert 0 < len(kept) <= 10
        assert estimate_tokens(format_context(kept)) <= 2_000
        assert len(events) == 1
        assert events[0].detail == (
            f"kept {len(kept)} of {len(documents)} chunks, "
            f"{estimate_tokens(format_context(documents))} -> "
            f"{estimate_tokens(format_context(kept))} est tokens"
        )
        assert [node.name for node in trace.nodes] == [
            "retrieve",
            "grade_documents",
            "truncate",
            "generate",
            "critic",
        ]
    else:
        assert kept == documents
        assert all(item is original for item, original in zip(kept, documents, strict=True))
        assert events == []


def test_graph_uses_environment_context_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_BUDGET_TOKENS", "1")
    documents = _documents(3, words=3)
    trace = Trace(run_id="env-budget")
    client = FakeLLMClient(["Supported answer [1]."])
    graph = build_baseline_graph(_Retriever(documents), client, ModelRegistry(), trace)

    result = graph.invoke({"question": "What does the evidence show?"})

    assert result["documents"] == [documents[2]]
    assert len(result["citations"]) == 1
    assert [node.name for node in trace.nodes] == ["retrieve", "truncate", "generate"]


def test_default_context_budget_is_six_thousand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONTEXT_BUDGET_TOKENS", raising=False)
    assert Settings(_env_file=None).context_budget_tokens == 6_000


def test_generation_failure_still_returns_kept_documents() -> None:
    documents = _documents(3, words=3)
    trace = Trace(run_id="failed-generation")

    result = generate_node(
        {"question": "Evidence?", "documents": documents},
        client=FakeLLMClient(),
        registry=ModelRegistry(),
        trace=trace,
        settings=Settings(context_budget_tokens=1),
    )

    assert result["failed"]
    assert result["documents"] == [documents[2]]
    assert [node.name for node in trace.nodes] == ["truncate", "generate"]
    assert trace.decisions[0].kind == "node_error"
    assert trace.decisions[0].outcome == "generate"
