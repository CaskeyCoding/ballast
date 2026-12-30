"""Select the strongest sources that fit a formatted generation-context budget."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ballast.core.store import Retrieved
from ballast.core.tokens import estimate_tokens


def format_context(documents: list[Retrieved]) -> str:
    blocks = []
    for i, r in enumerate(documents, start=1):
        c = r.chunk
        blocks.append(f"[{i}] ({c.title} - {c.heading_path})\n{c.text}")
    return "\n\n".join(blocks) if blocks else "(no sources retrieved)"


@dataclass(frozen=True)
class TruncationResult:
    kept: list[Retrieved]
    dropped: int
    estimated_tokens_before: int
    estimated_tokens_after: int


def _priority_indices(
    documents: list[Retrieved],
    *,
    prefer_order: bool,
    rerank_order: Sequence[str] | None,
    rerank_scores: Mapping[str, float] | None,
) -> list[int]:
    indices = list(range(len(documents)))
    if rerank_scores:
        return sorted(
            indices,
            key=lambda i: (
                1 if documents[i].chunk.chunk_id in rerank_scores else 0,
                rerank_scores.get(documents[i].chunk.chunk_id, documents[i].score),
                -i,
            ),
            reverse=True,
        )
    if rerank_order:
        rank_by_id: dict[str, int] = {}
        for rank, cid in enumerate(rerank_order):
            if cid not in rank_by_id:
                rank_by_id[cid] = rank
        fallback = len(rank_by_id)
        return sorted(
            indices,
            key=lambda i: (rank_by_id.get(documents[i].chunk.chunk_id, fallback + i), i),
        )
    if prefer_order:
        return indices
    return sorted(indices, key=lambda i: documents[i].score, reverse=True)


def truncate_sources(
    documents: list[Retrieved],
    *,
    budget_tokens: int,
    prefer_order: bool = False,
    rerank_order: Sequence[str] | None = None,
    rerank_scores: Mapping[str, float] | None = None,
) -> TruncationResult:
    """Keep the highest-priority sources within budget while preserving presentation order.

    By default, priority follows `Retrieved.score` descending. When post-rerank priority is
    available (`rerank_scores`, `rerank_order`, or `prefer_order=True`), truncation selects chunks
    by post-rerank priority instead of raw pre-rerank vector scores. Estimates include the entire
    formatted context (headers and separators), and at least one top-priority source is always
    retained so the caller's hard context guard can degrade explicitly.
    """
    before = estimate_tokens(format_context(documents))
    if not documents or before <= budget_tokens:
        return TruncationResult(documents, 0, before, before)

    kept_indices: list[int] = []
    after = before
    for index in _priority_indices(
        documents,
        prefer_order=prefer_order,
        rerank_order=rerank_order,
        rerank_scores=rerank_scores,
    ):
        candidate_indices = sorted([*kept_indices, index])
        candidate = [documents[i] for i in candidate_indices]
        estimate = estimate_tokens(format_context(candidate))
        if not kept_indices or estimate <= budget_tokens:
            kept_indices = candidate_indices
            after = estimate

    kept = [documents[i] for i in kept_indices]
    return TruncationResult(kept, len(documents) - len(kept), before, after)


truncate_context = truncate_sources
