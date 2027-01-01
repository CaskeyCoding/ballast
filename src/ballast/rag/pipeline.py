"""One config-driven assembler for the retriever and the RAG graph (RAG-12).

Strategy choices (hybrid retrieval, query transform, reranking, retry cap) all come from `Settings`,
so the eval matrix can vary them via config without touching code. `ask` and the eval runner both go
through here, so there is a single place that wires the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ballast.core.config import ModelRegistry, Settings
from ballast.core.embed import Embedder
from ballast.core.index import RetrievalIndex, validate_retrieval_index_match
from ballast.core.llm import LLMClient
from ballast.core.rerank import LLMReranker
from ballast.core.retrieve import RerankingRetriever, RetrieverLike, build_retriever
from ballast.core.store import VectorStore
from ballast.core.trace import Trace
from ballast.rag.graph import build_rag_graph
from ballast.rag.prompts import get_prompt
from ballast.rag.transform import HyDERetriever, MultiQueryRetriever


def assemble_retriever(
    settings: Settings,
    store: VectorStore | None,
    embedder: Embedder | None,
    client: LLMClient,
    registry: ModelRegistry,
    *,
    chunks: Sequence[tuple[str, str]] = (),
    retrieval_index: RetrievalIndex | None = None,
) -> RetrieverLike:
    """Build the retriever stack from config: base -> query transform -> rerank."""
    if retrieval_index is not None:
        resolved_store = retrieval_index.store
        resolved_embedder = retrieval_index.embedder
        retriever: RetrieverLike = retrieval_index.as_retriever(settings)
    else:
        if store is None or embedder is None:
            raise ValueError("store and embedder are required when retrieval_index is not provided")
        resolved_store = store
        resolved_embedder = embedder
        retriever = build_retriever(
            settings.retrieval,
            resolved_store,
            resolved_embedder,
            chunks=chunks,
            budget_tokens=settings.retrieval_budget_tokens,
            pool=settings.retrieval_pool,
        )
    if settings.query_transform == "multi_query":
        retriever = MultiQueryRetriever(retriever, client, registry)
    elif settings.query_transform == "hyde":
        retriever = HyDERetriever(resolved_store, resolved_embedder, client, registry)
    if settings.rerank:
        retriever = RerankingRetriever(retriever, LLMReranker(client, registry))
    return retriever


def build_pipeline(
    settings: Settings,
    client: LLMClient,
    registry: ModelRegistry,
    trace: Trace,
    *,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    chunks: Sequence[tuple[str, str]] = (),
    retrieval_index: RetrievalIndex | None = None,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    checkpointer: Any = None,
) -> Any:
    """Assemble the configured retriever and compile the self-healing graph around it."""
    if retrieval_index is not None:
        validate_retrieval_index_match(
            retrieval_index,
            corpus_dir=corpus_dir,
            strict_frontmatter=strict_frontmatter,
            embedder=embedder,
            explicit_settings=settings if embedder is None else None,
        )
    retriever = assemble_retriever(
        settings,
        store,
        embedder,
        client,
        registry,
        chunks=chunks,
        retrieval_index=retrieval_index,
    )
    return build_rag_graph(
        retriever,
        client,
        registry,
        trace,
        max_retries=settings.max_retries,
        checkpointer=checkpointer,
        system_prompt=get_prompt(settings.generation_prompt),
        settings=settings,
    )
