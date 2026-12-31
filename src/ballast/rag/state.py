"""The graph state threaded through the RAG pipeline.

`total=False` so nodes can return partial updates. `retries` exists from the start because the
self-heal loop (RAG-3..6) increments it; the baseline graph just leaves it at zero.

With a checkpointer, every field is saved with the conversation, so a turn that stops partway can be
resumed. The fields that describe one turn only are cleared by `start_turn_node` when the next turn
starts. `history` and `prefix_chunk_ids` carry over.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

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
    critique: str
    grounded: bool
    relevant: bool
    failed: bool  # a node's LLM/store call failed; route to fallback, never emit a silent zero
    correction: str  # a gateway auto-retry correction instruction for generation (GW-12)
    turn_correction: str  # the correction for the running turn, moved here when the turn starts
    history: Annotated[list[Turn], operator.add]  # prior turns, persisted by thread (RAG-11)
    retries: int
