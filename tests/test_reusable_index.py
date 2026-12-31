"""Tests for reusable warm CorpusIndex, deterministic fingerprinting, and pipeline wiring."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ballast.core import index as index_mod
from ballast.core.config import ModelRegistry, Settings
from ballast.core.embed import CachedEmbedder, EmbeddingCache, HashingEmbedder, Vector
from ballast.core.index import CorpusIndex, build_index
from ballast.core.retrieve import HybridRetriever, RerankingRetriever, Retriever
from ballast.core.store import InMemoryVectorStore
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.rag.ask import build_gateway
from ballast.rag.pipeline import assemble_retriever, build_pipeline
from ballast.rag.transform import HyDERetriever, MultiQueryRetriever


def _settings(**kwargs: object) -> Settings:
    params: dict[str, object] = {"embedder": "hashing", "vector_store": "memory"}
    params.update(kwargs)
    return Settings(_env_file=None, **params)  # type: ignore[arg-type]


class BatchCountingEmbedder:
    """Wraps HashingEmbedder and counts batch document embeds vs single query embeds."""

    def __init__(self, inner: HashingEmbedder | None = None) -> None:
        self._inner = inner or HashingEmbedder()
        self.batch_calls = 0
        self.single_calls = 0
        self.single_texts: list[str] = []

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(self, text: str) -> Vector:
        self.single_calls += 1
        self.single_texts.append(text)
        return self._inner.embed(text)

    def embed_batch(self, texts: Sequence[str]) -> Vector:
        self.batch_calls += 1
        return self._inner.embed_batch(texts)


class SingleOnlyCountingEmbedder:
    """Minimal Embedder (no embed_batch) that tracks every text ever embedded."""

    def __init__(self, inner: HashingEmbedder | None = None) -> None:
        self._inner = inner or HashingEmbedder()
        self.embedded_texts: list[str] = []

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(self, text: str) -> Vector:
        self.embedded_texts.append(text)
        return self._inner.embed(text)


def _seed_user_corpus(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "ops.txt").write_text(
        "Pager escalation triggers after three consecutive failed health probes.",
        encoding="utf-8",
    )
    (root / "deploy.md").write_text(
        "# Deployment Windows\n\nProduction releases run Tuesday through Thursday mornings.\n",
        encoding="utf-8",
    )
    return root


def test_corpus_index_embeds_documents_once_across_five_queries(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = BatchCountingEmbedder()

    idx = build_index(corpus_dir, settings=_settings(), embedder=embedder)
    assert isinstance(idx, CorpusIndex)
    assert idx.doc_count == 2
    assert idx.chunk_count >= 2
    assert idx.corpus_dir == corpus_dir
    assert len(idx.fingerprint) == 64
    assert embedder.batch_calls == 1
    assert embedder.single_calls == 0

    queries = [
        "when do production releases run",
        "what triggers pager escalation",
        "failed health probes",
        "deployment windows",
        "morning release schedule",
    ]
    retriever = idx.as_retriever()
    for query in queries:
        hits = retriever.retrieve(query, k=2)
        assert hits

    # Documents were embedded once in build_index; queries never re-embedded documents.
    assert embedder.batch_calls == 1
    assert embedder.single_calls == len(queries)
    assert embedder.single_texts == queries

    # Building multiple retrievers (e.g. hybrid) also never re-embeds documents.
    hybrid = idx.as_retriever(_settings(retrieval="hybrid"))
    assert isinstance(hybrid, HybridRetriever)
    assert hybrid.retrieve("pager escalation", k=1)[0].chunk.url == "local:ops.txt"
    assert embedder.batch_calls == 1


def test_corpus_index_single_embedder_embeds_docs_once_across_five_queries(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = SingleOnlyCountingEmbedder()

    idx = build_index(corpus_dir, settings=_settings(), embedder=embedder)
    doc_embed_count = len(embedder.embedded_texts)
    assert doc_embed_count == idx.chunk_count

    retriever = idx.as_retriever()
    for i in range(5):
        retriever.retrieve(f"production releases query {i}", k=1)

    assert len(embedder.embedded_texts) == doc_embed_count + 5


def test_fingerprints_are_deterministic_and_isolate_distinct_corpora(tmp_path: Path) -> None:
    corpus_a = _seed_user_corpus(tmp_path / "corpus_a")
    corpus_b = tmp_path / "corpus_b"
    corpus_b.mkdir()
    (corpus_b / "billing.txt").write_text("Invoices settle net 30 days.", encoding="utf-8")

    emb_a = HashingEmbedder(dim=4096)
    idx_a1 = build_index(corpus_a, settings=_settings(), embedder=emb_a)
    idx_a2 = build_index(corpus_a, settings=_settings(), embedder=emb_a)
    idx_b = build_index(corpus_b, settings=_settings(), embedder=emb_a)

    assert idx_a1.fingerprint == idx_a2.fingerprint
    assert idx_a1.collection_name == idx_a2.collection_name
    assert idx_a1.fingerprint != idx_b.fingerprint
    assert idx_a1.collection_name != idx_b.collection_name

    # Different chunk settings or embedder id produce distinct fingerprints.
    idx_small_chunk = build_index(
        corpus_a, settings=_settings(), embedder=emb_a, max_tokens=128, overlap_tokens=16
    )
    idx_other_emb = build_index(corpus_a, settings=_settings(), embedder=HashingEmbedder(dim=1024))
    assert idx_small_chunk.fingerprint != idx_a1.fingerprint
    assert idx_other_emb.fingerprint != idx_a1.fingerprint


def test_chroma_store_receives_fingerprint_isolated_collection_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_a = _seed_user_corpus(tmp_path / "a")
    corpus_b = tmp_path / "b"
    corpus_b.mkdir()
    (corpus_b / "other.txt").write_text("Completely different domain content.", encoding="utf-8")

    created: dict[str, InMemoryVectorStore] = {}
    calls: list[tuple[Path, str]] = []

    class FakeChromaStore(InMemoryVectorStore):
        def __init__(self, persist_dir: Path, collection: str = "corpus") -> None:
            super().__init__()
            calls.append((persist_dir, collection))
            # Share backing items across instances opening the same collection name
            backing = created.setdefault(collection, InMemoryVectorStore())
            self._items = backing._items

    monkeypatch.setattr(index_mod, "ChromaStore", FakeChromaStore)
    chroma_dir = tmp_path / "chroma"
    cfg = _settings(vector_store="chroma", chroma_dir=chroma_dir)

    emb_a = BatchCountingEmbedder()
    idx_a = build_index(corpus_a, settings=cfg, embedder=emb_a)
    emb_b = BatchCountingEmbedder()
    idx_b = build_index(corpus_b, settings=cfg, embedder=emb_b)

    assert len(calls) == 2
    assert calls[0] == (chroma_dir, idx_a.collection_name)
    assert calls[1] == (chroma_dir, idx_b.collection_name)
    assert idx_a.collection_name != idx_b.collection_name
    # Two corpora share the same persist_dir without bleeding into each other
    hits_a = idx_a.as_retriever().retrieve("domain content", k=5)
    hits_b = idx_b.as_retriever().retrieve("pager escalation", k=5)
    assert all(h.chunk.url != "local:other.txt" for h in hits_a)
    assert all(h.chunk.url != "local:ops.txt" for h in hits_b)

    # Re-opening the same corpus fingerprint reuses persisted embeddings without re-embedding
    emb_a_reopen = BatchCountingEmbedder()
    idx_a_reopen = build_index(corpus_a, settings=cfg, embedder=emb_a_reopen)
    assert idx_a_reopen.fingerprint == idx_a.fingerprint
    assert emb_a_reopen.batch_calls == 0


def test_pipeline_accepts_warm_corpus_index(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = BatchCountingEmbedder()
    idx = build_index(corpus_dir, settings=_settings(), embedder=embedder)

    reg = ModelRegistry()
    fake = FakeLLMClient([])
    assert isinstance(
        assemble_retriever(_settings(), None, None, fake, reg, index=idx),
        Retriever,
    )
    assert isinstance(
        assemble_retriever(_settings(retrieval="hybrid"), None, None, fake, reg, index=idx),
        HybridRetriever,
    )
    assert isinstance(
        assemble_retriever(
            _settings(query_transform="multi_query"), None, None, fake, reg, index=idx
        ),
        MultiQueryRetriever,
    )
    assert isinstance(
        assemble_retriever(_settings(query_transform="hyde"), None, None, fake, reg, index=idx),
        HyDERetriever,
    )
    assert isinstance(
        assemble_retriever(_settings(rerank=True), None, None, fake, reg, index=idx),
        RerankingRetriever,
    )

    with pytest.raises(ValueError, match="store and embedder are required"):
        assemble_retriever(_settings(), None, None, fake, reg)

    client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Production releases run Tuesday through Thursday mornings [1].",
            '{"grounded": true, "relevant": true, "reason": "grounded"}',
        ]
    )
    graph: Any = build_pipeline(
        _settings(max_retries=1),
        client,
        reg,
        Trace("warm-index-test"),
        index=idx,
    )
    result = graph.invoke({"question": "when do production releases run", "retries": 0})
    assert "Tuesday through Thursday" in result["answer"]
    assert any(c["url"].startswith("local:") for c in result["citations"])
    assert embedder.batch_calls == 1


def test_build_gateway_reuses_warm_corpus_index_and_custom_policy(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    base_emb = BatchCountingEmbedder()
    cache = EmbeddingCache(enabled=True)
    cached_emb = CachedEmbedder(base_emb, cache)
    cfg = _settings(pre_hooks=[], post_hooks=["schema", "policy"], max_retries=0)

    warm = build_index(corpus_dir, settings=cfg, embedder=cached_emb)
    assert base_emb.batch_calls == 1

    custom_policy = tmp_path / "custom_policy.yaml"
    custom_policy.write_text(
        "rules:\n"
        "  - name: must-cite\n"
        "    type: require_citation\n"
        "    message: citations required\n"
        "  - name: no-forbidden-code\n"
        "    type: forbid_patterns\n"
        "    message: forbidden code phrase\n"
        "    patterns:\n"
        "      - 'cobalt launch'\n",
        encoding="utf-8",
    )

    client_ok = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Production releases run Tuesday through Thursday mornings [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    gw_ok = build_gateway(
        Trace("warm-ok"),
        base_client=client_ok,
        settings=cfg,
        corpus_index=warm,
        policy_path=custom_policy,
    )
    resp_ok = gw_ok.process("when do production releases run")
    assert not resp_ok.blocked
    assert any(c["url"] == "local:deploy.md" for c in resp_ok.answer.citations)

    client_block = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "The cobalt launch happens tomorrow [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
            '{"relevant_indices": [0]}',
            "Still mentioning cobalt launch [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    gw_block = build_gateway(
        Trace("warm-block"),
        base_client=client_block,
        settings=cfg,
        corpus_index=warm,
        policy_path=custom_policy,
    )
    resp_block = gw_block.process("tell me about releases")
    assert resp_block.blocked
    assert any(e.rule == "policy:no-forbidden-code" for e in resp_block.audit)

    # Documents were embedded in one batch during build_index and never re-embedded across gateways.
    assert base_emb.batch_calls == 1
