"""Select the strongest sources that fit a formatted generation-context budget."""

from __future__ import annotations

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


def truncate_context(documents: list[Retrieved], *, budget_tokens: int) -> TruncationResult:
    """Prefer higher scores, retaining source order and at least one nonempty source list.

    Estimates include the entire formatted context, including headers and separators. A single
    oversized source is retained so the caller's hard context guard can degrade explicitly.
    """
    before = estimate_tokens(format_context(documents))
    if not documents or before <= budget_tokens:
        return TruncationResult(documents, 0, before, before)

    kept_indices: list[int] = []
    after = before
    for index in sorted(range(len(documents)), key=lambda i: documents[i].score, reverse=True):
        candidate_indices = sorted([*kept_indices, index])
        candidate = [documents[i] for i in candidate_indices]
        estimate = estimate_tokens(format_context(candidate))
        if not kept_indices or estimate <= budget_tokens:
            kept_indices = candidate_indices
            after = estimate

    kept = [documents[i] for i in kept_indices]
    return TruncationResult(kept, len(documents) - len(kept), before, after)
