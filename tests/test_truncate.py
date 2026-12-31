"""RAG-16: keep the strongest context and expose exactly those sources downstream."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry, Settings
from ballast.core.rerank import LLMReranker
from ballast.core.retrieve import RerankingRetriever
from ballast.core.store import Retrieved
from ballast.core.testing import FakeLLMClient
from ballast.core.tokens import estimate_tokens
from ballast.core.trace import Trace
from ballast.rag.graph import build_baseline_graph, build_rag_graph
from ballast.rag.nodes import generate_node
from ballast.rag.truncate import format_context, truncate_context, truncate_sources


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


def test_post_rerank_truncation_keeps_rerank_top1_over_higher_raw_vector_score() -> None:
    low_vec_rerank_1 = Retrieved(
        chunk=Chunk(
            text="Reranker #1 evidence: " + "relevant " * 80,
            source="test",
            url="https://example.test/rerank-1",
            title="Reranked Top",
            heading_path="Primary",
            chunk_id="rerank-1#0",
        ),
        score=0.12,
    )
    high_vec_rerank_2 = Retrieved(
        chunk=Chunk(
            text="Raw vector #1 evidence: " + "lexical " * 80,
            source="test",
            url="https://example.test/vec-1",
            title="Vector Top",
            heading_path="Secondary",
            chunk_id="vec-1#0",
        ),
        score=0.98,
    )
    reranked_docs = [low_vec_rerank_1, high_vec_rerank_2]
    one_chunk_budget = estimate_tokens(format_context([low_vec_rerank_1])) + 5

    # Without rerank awareness, raw score wins.
    raw_res = truncate_sources(reranked_docs, budget_tokens=one_chunk_budget)
    assert raw_res.kept == [high_vec_rerank_2]

    # With post-rerank order priority, rerank #1 survives despite lower raw vector score.
    order_res = truncate_sources(reranked_docs, budget_tokens=one_chunk_budget, prefer_order=True)
    assert order_res.kept == [low_vec_rerank_1]
    assert order_res.dropped == 1

    # Explicit rerank_order also beats stale raw vector scores.
    explicit_order_res = truncate_sources(
        [high_vec_rerank_2, low_vec_rerank_1],
        budget_tokens=one_chunk_budget,
        rerank_order=["rerank-1#0", "vec-1#0"],
    )
    assert explicit_order_res.kept == [low_vec_rerank_1]

    # Even when budget is smaller than a single chunk, the #1 reranked chunk is retained.
    tiny_res = truncate_sources(reranked_docs, budget_tokens=1, prefer_order=True)
    assert tiny_res.kept == [low_vec_rerank_1]
    assert tiny_res.dropped == 1


def test_rag_graph_with_reranking_retriever_truncates_by_post_rerank_priority() -> None:
    high_vec = Retrieved(
        chunk=Chunk(
            text="High vector score but less relevant: " + "noise " * 80,
            source="test",
            url="https://example.test/high-vec",
            title="High Vector",
            heading_path="Noise",
            chunk_id="high-vec#0",
        ),
        score=0.99,
    )
    mid_vec = Retrieved(
        chunk=Chunk(
            text="Supporting context ranked second: " + "support " * 80,
            source="test",
            url="https://example.test/mid-vec",
            title="Second Best",
            heading_path="Support",
            chunk_id="mid-vec#0",
        ),
        score=0.50,
    )
    low_vec_best = Retrieved(
        chunk=Chunk(
            text="Lower vector score but exact answer: " + "answer " * 80,
            source="test",
            url="https://example.test/low-vec-best",
            title="Exact Match",
            heading_path="Answer",
            chunk_id="low-vec-best#0",
        ),
        score=0.15,
    )
    two_chunk_budget = estimate_tokens(format_context([low_vec_best, mid_vec])) + 5
    assert two_chunk_budget < 6_000

    # Reranker orders candidates as [low_vec_best (2), mid_vec (1), high_vec (0)].
    client = FakeLLMClient(
        [
            '{"order": [2, 1, 0]}',
            '{"relevant_indices": [0, 1, 2]}',
            "Exact answer supported [1][2].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    registry = ModelRegistry()
    reranking_retriever = RerankingRetriever(
        base=_Retriever([high_vec, mid_vec, low_vec_best]),
        reranker=LLMReranker(client, registry),
        pool=4,
    )
    trace = Trace(run_id="rerank-truncate")
    graph = build_rag_graph(
        reranking_retriever,
        client,
        registry,
        trace,
        k=3,
        settings=Settings(rerank=True, context_budget_tokens=two_chunk_budget),
    )

    result = graph.invoke({"question": "What is the exact answer?", "retries": 0})

    assert [d.chunk.chunk_id for d in result["documents"]] == ["low-vec-best#0", "mid-vec#0"]
    assert [c["chunk_id"] for c in result["citations"]] == ["low-vec-best#0", "mid-vec#0"]
    assert any(n.name == "truncate" for n in trace.nodes)

    # Under a sub-chunk budget, at least the #1 reranked chunk still survives.
    tiny_client = FakeLLMClient(
        [
            '{"order": [2, 1, 0]}',
            '{"relevant_indices": [0, 1, 2]}',
            "Exact answer supported [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    tiny_retriever = RerankingRetriever(
        base=_Retriever([high_vec, mid_vec, low_vec_best]),
        reranker=LLMReranker(tiny_client, registry),
        pool=4,
    )
    tiny_graph = build_rag_graph(
        tiny_retriever,
        tiny_client,
        registry,
        Trace(run_id="rerank-truncate-tiny"),
        k=3,
        settings=Settings(rerank=True, context_budget_tokens=1),
    )
    tiny_result = tiny_graph.invoke({"question": "What is the exact answer?", "retries": 0})
    assert [d.chunk.chunk_id for d in tiny_result["documents"]] == ["low-vec-best#0"]
    assert [c["chunk_id"] for c in tiny_result["citations"]] == ["low-vec-best#0"]
