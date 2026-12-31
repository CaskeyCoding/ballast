"""The graph state threaded through the RAG pipeline.

`total=False` so nodes can return partial updates. `retries` exists from the start because the
self-heal loop (RAG-3..6) increments it; the baseline graph just leaves it at zero.

With a checkpointer, a plain field is saved with the conversation and is still set when the next
turn starts. The fields marked `UntrackedValue` describe one turn only: they are never saved, so
each turn starts without them, including turns of conversations saved before they were marked.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.channels import UntrackedValue

from ballast.core.store import Retrieved


class Turn(TypedDict):
    question: str
    answer: str


class Citation(TypedDict):
    title: str
    source: str
    url: str
    chunk_id: str


class RAGState(TypedDict, total=False):
    question: str
    documents: list[Retrieved]
    prefix_chunk_ids: list[str]
    reranked: bool  # retrieved documents are ordered by a post-retrieval reranker (RAG-16)
    rerank_order: list[str]  # chunk_ids in post-rerank priority order (RAG-16)
    answer: str
    citations: list[Citation]
    critique: Annotated[str, UntrackedValue]
    grounded: Annotated[bool, UntrackedValue]
    relevant: Annotated[bool, UntrackedValue]
    # a node's LLM/store call failed; route to fallback, never emit a silent zero
    failed: Annotated[bool, UntrackedValue]
    # a gateway auto-retry correction instruction for generation (GW-12)
    correction: Annotated[str, UntrackedValue]
    history: Annotated[list[Turn], operator.add]  # prior turns, persisted by thread (RAG-11)
    retries: Annotated[int, UntrackedValue]
