"""RAG node implementations and the prompt that keeps generation grounded.

Nodes are plain functions of the state; dependencies (retriever, client, registry, trace) are bound
in graph.py. The generate node is instructed to answer only from the provided sources and to decline
when they do not support an answer, which is what makes the critic and self-heal loop meaningful.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from ballast.core.config import ModelRegistry, Settings
from ballast.core.llm import LLMClient
from ballast.core.retrieve import RerankingRetriever, RetrieverLike
from ballast.core.store import Retrieved
from ballast.core.structured import complete_structured
from ballast.core.submodular import SubmodularRetriever
from ballast.core.trace import Trace
from ballast.rag.content_defense import scan_retrieved_chunks
from ballast.rag.prompts import GENERATION_PROMPTS
from ballast.rag.state import Citation, RAGState, Turn
from ballast.rag.truncate import format_context as format_context
from ballast.rag.truncate import truncate_sources

INSUFFICIENT = "I do not have enough information to answer that from the available material."


@runtime_checkable
class PrefixAwareRetriever(Protocol):
    def retrieve_with_prefix(
        self, query: str, k: int = 4, *, prior_prefix_ids: Sequence[str] | None = None
    ) -> list[Retrieved]: ...


class DocGrades(BaseModel):
    relevant_indices: list[int]


class Critique(BaseModel):
    grounded: bool
    relevant: bool  # does the answer actually address the question (distinct from groundedness)
    reason: str


GENERATE_SYSTEM = GENERATION_PROMPTS["default"]


def citations_from(documents: list[Retrieved]) -> list[Citation]:
    return [
        Citation(
            title=r.chunk.title, source=r.chunk.source, url=r.chunk.url, chunk_id=r.chunk.chunk_id
        )
        for r in documents
    ]


def _node_failure(trace: Trace, node: str, exc: Exception) -> RAGState:
    # Tri-state: a failed external call records the failure and routes to fallback (Lesson 1),
    # never a silent empty/zero result that downstream nodes would treat as real.
    trace.record_node(node, "FAILED")
    trace.record_decision("node_error", node, str(exc))
    return {"failed": True}


def _uses_reranker(retriever: RetrieverLike) -> bool:
    """Return True if the retriever stack includes a `RerankingRetriever`."""
    cur: object | None = retriever
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        if isinstance(cur, RerankingRetriever):
            return True
        visited.add(id(cur))
        cur = getattr(cur, "base", None)
    return False


def _reconcile_prefix_chunk_ids(
    state: RAGState, surviving_documents: Sequence[Retrieved]
) -> list[str] | None:
    """Prune dropped chunk IDs from `prefix_chunk_ids` when prefix tracking is active."""
    if state.get("prefix_chunk_ids") is None:
        return None
    return list(dict.fromkeys(d.chunk.chunk_id for d in surviving_documents))


def retrieve_node(state: RAGState, *, retriever: RetrieverLike, k: int, trace: Trace) -> RAGState:
    prior_prefix = state.get("prefix_chunk_ids")
    if isinstance(retriever, RerankingRetriever):
        try:
            base = retriever.base
            if isinstance(base, PrefixAwareRetriever):
                candidates = base.retrieve_with_prefix(
                    state["question"], k=retriever.pool, prior_prefix_ids=prior_prefix
                )
                prefix_tracked = True
            elif isinstance(base, SubmodularRetriever):
                candidates = base.retrieve(
                    state["question"], k=retriever.pool, prior_prefix_ids=prior_prefix
                )
                prefix_tracked = True
            else:
                candidates = base.retrieve(state["question"], k=retriever.pool)
                prefix_tracked = False
        except Exception as exc:  # noqa: BLE001 - any retrieval failure degrades to fallback
            return _node_failure(trace, "retrieve", exc)

        defense = scan_retrieved_chunks(candidates, trace=trace)
        if candidates and not defense.clean_chunks:
            trace.record_decision(
                "retrieved_content_defense",
                "abstain",
                "all retrieved chunks quarantined",
                hook="retrieved_content_defense",
            )
            trace.record_node("retrieve", "0 chunks")
            rerank_quarantined: RAGState = {
                "documents": [],
                "failed": True,
                "content_quarantined_all": True,
                "reranked": True,
                "rerank_order": [],
            }
            if prefix_tracked or prior_prefix is not None:
                rerank_quarantined["prefix_chunk_ids"] = []
            return rerank_quarantined

        try:
            clean_docs = retriever.reranker.rerank(state["question"], defense.clean_chunks, k)
        except Exception as exc:  # noqa: BLE001 - any reranker failure degrades to fallback
            return _node_failure(trace, "retrieve", exc)

        trace.record_node("retrieve", f"{len(clean_docs)} chunks")
        rerank_update: RAGState = {
            "documents": clean_docs,
            "failed": False,
            "content_quarantined_all": False,
            "reranked": True,
            "rerank_order": [d.chunk.chunk_id for d in clean_docs],
        }
        if prefix_tracked:
            rerank_update["prefix_chunk_ids"] = [d.chunk.chunk_id for d in clean_docs]
        return rerank_update

    try:
        if isinstance(retriever, PrefixAwareRetriever):
            docs = retriever.retrieve_with_prefix(
                state["question"], k=k, prior_prefix_ids=prior_prefix
            )
            prefix_tracked = True
        elif isinstance(retriever, SubmodularRetriever):
            docs = retriever.retrieve(state["question"], k=k, prior_prefix_ids=prior_prefix)
            prefix_tracked = True
        else:
            docs = retriever.retrieve(state["question"], k=k)
            prefix_tracked = False
    except Exception as exc:  # noqa: BLE001 - any retrieval failure degrades to fallback
        return _node_failure(trace, "retrieve", exc)

    reranked = _uses_reranker(retriever)
    defense = scan_retrieved_chunks(docs, trace=trace)
    clean_docs = defense.clean_chunks
    if docs and not clean_docs:
        trace.record_decision(
            "retrieved_content_defense",
            "abstain",
            "all retrieved chunks quarantined",
            hook="retrieved_content_defense",
        )
        trace.record_node("retrieve", "0 chunks")
        quarantined_update: RAGState = {
            "documents": [],
            "failed": True,
            "content_quarantined_all": True,
            "reranked": reranked,
            "rerank_order": [],
        }
        if prefix_tracked or prior_prefix is not None:
            quarantined_update["prefix_chunk_ids"] = []
        return quarantined_update

    trace.record_node("retrieve", f"{len(clean_docs)} chunks")
    update: RAGState = {
        "documents": clean_docs,
        "failed": False,
        "content_quarantined_all": False,
        "reranked": reranked,
        "rerank_order": [d.chunk.chunk_id for d in clean_docs] if reranked else [],
    }
    if prefix_tracked:
        update["prefix_chunk_ids"] = [d.chunk.chunk_id for d in clean_docs]
    return update


def generate_node(
    state: RAGState,
    *,
    client: LLMClient,
    registry: ModelRegistry,
    trace: Trace,
    system_prompt: str = GENERATE_SYSTEM,
    settings: Settings | None = None,
) -> RAGState:
    documents = state.get("documents", [])
    if state.get("content_quarantined_all") and not documents:
        abstain_update: RAGState = {
            "answer": INSUFFICIENT,
            "citations": [],
            "documents": [],
        }
        reconciled = _reconcile_prefix_chunk_ids(state, [])
        if reconciled is not None:
            abstain_update["prefix_chunk_ids"] = reconciled
        return abstain_update

    defense = scan_retrieved_chunks(documents, trace=trace)
    if documents and not defense.clean_chunks:
        trace.record_decision(
            "retrieved_content_defense",
            "abstain",
            "all retrieved chunks quarantined",
            hook="retrieved_content_defense",
        )
        blocked_update: RAGState = {
            "answer": INSUFFICIENT,
            "citations": [],
            "documents": [],
            "failed": True,
            "content_quarantined_all": True,
        }
        reconciled = _reconcile_prefix_chunk_ids(state, [])
        if reconciled is not None:
            blocked_update["prefix_chunk_ids"] = reconciled
        return blocked_update

    documents = defense.clean_chunks
    effective_settings = settings or Settings()
    truncated = truncate_sources(
        documents,
        budget_tokens=effective_settings.context_budget_tokens,
        prefer_order=bool(state.get("reranked") or effective_settings.rerank),
        rerank_order=state.get("rerank_order") or None,
        rerank_scores=state.get("rerank_scores") or None,
    )
    if truncated.dropped:
        trace.record_node(
            "truncate",
            f"kept {len(truncated.kept)} of {len(documents)} chunks, "
            f"{truncated.estimated_tokens_before} -> "
            f"{truncated.estimated_tokens_after} est tokens",
        )
    documents = truncated.kept
    reconciled_prefix = _reconcile_prefix_chunk_ids(state, documents)
    context = format_context(documents)
    correction = state.get("correction", "")
    extra = f"\n\nIMPORTANT: {correction}" if correction else ""
    history = state.get("history", [])
    prior = "".join(f"\nEarlier Q: {t['question']}\nEarlier A: {t['answer']}" for t in history)
    convo = f"\n\nConversation so far:{prior}" if prior else ""
    messages = [
        {
            "role": "user",
            "content": f"Sources:\n{context}{convo}\n\nQuestion: {state['question']}{extra}",
        }
    ]
    try:
        resp = client.complete(messages, model=registry.resolve("generation"), system=system_prompt)
    except Exception as exc:  # noqa: BLE001 - degrade to fallback rather than crash the graph
        fail_update: RAGState = {**_node_failure(trace, "generate", exc), "documents": documents}
        if reconciled_prefix is not None:
            fail_update["prefix_chunk_ids"] = reconciled_prefix
        return fail_update
    trace.record_node("generate", f"{resp.output_tokens} out tokens")
    gen_update: RAGState = {
        "answer": resp.text.strip(),
        "citations": citations_from(documents),
        "documents": documents,
    }
    if reconciled_prefix is not None:
        gen_update["prefix_chunk_ids"] = reconciled_prefix
    return gen_update


def grade_documents_node(
    state: RAGState, *, client: LLMClient, registry: ModelRegistry, trace: Trace
) -> RAGState:
    """CRAG-style: keep only the retrieved chunks relevant to the question."""
    documents = state.get("documents", [])
    if not documents:
        empty_update: RAGState = {"documents": []}
        reconciled = _reconcile_prefix_chunk_ids(state, [])
        if reconciled is not None:
            empty_update["prefix_chunk_ids"] = reconciled
        return empty_update
    listing = "\n\n".join(f"[{i}] {r.chunk.text}" for i, r in enumerate(documents))
    try:
        grades = complete_structured(
            client,
            [{"role": "user", "content": f"Question: {state['question']}\n\nChunks:\n{listing}"}],
            DocGrades,
            model=registry.resolve("grader"),
            system=(
                "Return the 0-based indices of the chunks relevant to answering the question, "
                'as JSON {"relevant_indices": [..]}. Be strict: drop chunks that are off-topic.'
            ),
        )
    except Exception as exc:  # noqa: BLE001 - degrade to fallback rather than crash
        return _node_failure(trace, "grade_documents", exc)
    keep = [documents[i] for i in grades.relevant_indices if 0 <= i < len(documents)]
    trace.record_node("grade_documents", f"kept {len(keep)}/{len(documents)}")
    trace.record_decision("grade_documents", "kept" if keep else "none_relevant")
    grade_update: RAGState = {"documents": keep}
    reconciled = _reconcile_prefix_chunk_ids(state, keep)
    if reconciled is not None:
        grade_update["prefix_chunk_ids"] = reconciled
    return grade_update


def critic_node(
    state: RAGState, *, client: LLMClient, registry: ModelRegistry, trace: Trace
) -> RAGState:
    """Decide whether the answer is supported by the cited sources."""
    context = format_context(state.get("documents", []))
    try:
        verdict = complete_structured(
            client,
            [
                {
                    "role": "user",
                    "content": (
                        f"Question: {state['question']}\n\nSources:\n{context}\n\n"
                        f"Answer:\n{state.get('answer', '')}"
                    ),
                }
            ],
            Critique,
            model=registry.resolve("critic"),
            system=(
                "You check the answer on two axes. Return JSON "
                '{"grounded": bool, "relevant": bool, "reason": str}. grounded is false if the '
                "answer asserts anything the sources do not support, or answers when the sources "
                "lack the information. relevant is false if the answer does not address the "
                "question (for example it is evasive or off-topic), even if claims are supported."
            ),
        )
    except Exception as exc:  # noqa: BLE001 - degrade to fallback rather than crash
        return _node_failure(trace, "critic", exc)
    ok = verdict.grounded and verdict.relevant
    trace.record_node("critic", verdict.reason)
    trace.record_decision("critic", "pass" if ok else "fail", verdict.reason)
    update: RAGState = {
        "critique": verdict.reason,
        "grounded": verdict.grounded,
        "relevant": verdict.relevant,
    }
    if ok:  # remember this turn for follow-up questions on the same thread (RAG-11)
        update["history"] = [Turn(question=state["question"], answer=state.get("answer", ""))]
    return update


def rewrite_query_node(
    state: RAGState, *, client: LLMClient, registry: ModelRegistry, trace: Trace
) -> RAGState:
    """Reformulate the question to retrieve better sources, and count the retry."""
    try:
        resp = client.complete(
            [
                {
                    "role": "user",
                    "content": (
                        f"The question '{state['question']}' did not retrieve usable sources. "
                        "Rewrite it to surface better matches. Return only the rewritten question."
                    ),
                }
            ],
            model=registry.resolve("generation"),
        )
    except Exception as exc:  # noqa: BLE001 - degrade to fallback rather than crash
        return _node_failure(trace, "rewrite_query", exc)
    retries = state.get("retries", 0) + 1
    trace.record_node("rewrite_query", f"retry {retries}")
    return {"question": resp.text.strip(), "retries": retries}


def fallback_node(state: RAGState, *, trace: Trace) -> RAGState:
    """Decline gracefully rather than guess once the self-heal budget is exhausted."""
    trace.record_node("fallback", "insufficient information")
    trace.record_decision("fallback", "declined")
    return {
        "answer": INSUFFICIENT,
        "citations": [],
        "history": [Turn(question=state["question"], answer=INSUFFICIENT)],
    }
