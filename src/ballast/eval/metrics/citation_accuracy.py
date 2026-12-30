"""Citation accuracy (EVAL-21): are the answer's core claims grounded in its cited chunks?

Faithfulness (EVAL-3) is binary, so a faithful-sounding answer can still lean on cherry-picked
citations. This metric decomposes the answer into its core claims and checks each claim against
the text of the chunks the answer cited, reporting two rates:

  - support_precision: supported claims / all claims. Catches an answer that cites a chunk but
    makes claims the chunk does not back.
  - support_recall: chunks supporting at least one claim / cited chunks. Catches decorative
    citations: chunks cited to look grounded but backing nothing in the answer.

Both steps are cheap judges behind the same swappable client seam as every other metric. That is
normally two judge calls, and up to four because each may be repaired once; an answer with no claims
or no cited chunks skips the second step. One verdict per claim is returned so a trace can show
exactly which claim failed.

Verdicts are matched to the extracted claims by text, ignoring case and spacing. A repeated verdict
adds its chunks to the same claim, a verdict for a claim that was never extracted is ignored, and a
claim with no verdict is unsupported. So a judge that rewords a claim lowers the score; it can never
raise it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from ballast.core.config import ModelRegistry
from ballast.core.llm import LLMClient
from ballast.core.structured import complete_structured


class ClaimExtraction(BaseModel):
    claims: list[str]


class ClaimSupport(BaseModel):
    claim: str
    supporting_chunks: list[int]  # 1-based indices into the cited chunk list


class ClaimSupportBatch(BaseModel):
    verdicts: list[ClaimSupport]


@dataclass(frozen=True)
class CitationAccuracy:
    n_claims: int
    n_supported: int
    n_chunks_cited: int
    n_chunks_used: int
    support_precision: float
    support_recall: float
    verdicts: tuple[ClaimSupport, ...]


def _claim_key(claim: str) -> str:
    return " ".join(claim.casefold().split())


def _extract_claims(client: LLMClient, answer: str, *, registry: ModelRegistry) -> list[str]:
    extraction = complete_structured(
        client,
        [{"role": "user", "content": f"Answer:\n{answer}"}],
        ClaimExtraction,
        model=registry.resolve("judge"),
        system=(
            "List the core factual claims the answer asserts, each as a single self-contained "
            "sentence. Skip hedges, transitions, and restatements of the question. Return JSON "
            '{"claims": [str, ...]}. An answer that asserts nothing returns an empty list.'
        ),
    )
    unique: dict[str, str] = {}
    for claim in extraction.claims:
        unique.setdefault(_claim_key(claim), claim)
    return list(unique.values())


def _judge_support(
    client: LLMClient,
    claims: Sequence[str],
    cited_chunk_texts: Sequence[str],
    *,
    registry: ModelRegistry,
) -> list[ClaimSupport]:
    chunks = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(cited_chunk_texts))
    claim_list = "\n".join(f"- {claim}" for claim in claims)
    batch = complete_structured(
        client,
        [{"role": "user", "content": f"Cited chunks:\n{chunks}\n\nClaims:\n{claim_list}"}],
        ClaimSupportBatch,
        model=registry.resolve("judge"),
        system=(
            "For each claim, list the 1-based indices of the cited chunks whose text fully backs "
            "that claim, copying the claim verbatim. A chunk supports a claim only if the claim "
            "follows from the chunk text alone. Return JSON "
            '{"verdicts": [{"claim": str, "supporting_chunks": [int, ...]}, ...]} with one entry '
            "per claim, in order; an unsupported claim gets an empty list."
        ),
    )
    return batch.verdicts


def citation_accuracy_score(
    client: LLMClient,
    answer: str,
    cited_chunk_texts: Sequence[str],
    *,
    registry: ModelRegistry,
) -> CitationAccuracy:
    """Score how many of the answer's core claims are grounded in the cited chunks.

    Vacuous cases follow the harness convention for empty metric inputs (runner.py defaults
    empty means to 1.0): no claims is a pass on both rates; claims with zero cited chunks cannot
    be grounded, so precision is 0.0 while recall is vacuously 1.0.
    """
    claims = _extract_claims(client, answer, registry=registry)
    n_cited = len(cited_chunk_texts)
    if not claims:
        return CitationAccuracy(0, 0, n_cited, 0, 1.0, 1.0, ())
    if n_cited == 0:
        unsupported = tuple(ClaimSupport(claim=c, supporting_chunks=[]) for c in claims)
        return CitationAccuracy(len(claims), 0, 0, 0, 0.0, 1.0, unsupported)

    judged = _judge_support(client, claims, cited_chunk_texts, registry=registry)
    support: dict[str, set[int]] = {_claim_key(claim): set() for claim in claims}
    for verdict in judged:
        chunks = support.get(_claim_key(verdict.claim))
        if chunks is not None:
            chunks.update(i for i in verdict.supporting_chunks if 1 <= i <= n_cited)
    n_supported = sum(1 for chunks in support.values() if chunks)
    used = set().union(*support.values())
    return CitationAccuracy(
        n_claims=len(claims),
        n_supported=n_supported,
        n_chunks_cited=n_cited,
        n_chunks_used=len(used),
        support_precision=n_supported / len(claims),
        support_recall=len(used) / n_cited,
        verdicts=tuple(
            ClaimSupport(claim=claim, supporting_chunks=sorted(support[_claim_key(claim)]))
            for claim in claims
        ),
    )
