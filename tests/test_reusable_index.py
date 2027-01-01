"""Tests for reusable warm RetrievalIndex, deterministic fingerprinting, and pipeline wiring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ballast.core import index as index_mod
from ballast.core.chunk import Chunk
from ballast.core.config import ModelRegistry, Settings
from ballast.core.embed import (
    CachedEmbedder,
    EmbeddingCache,
    HashingEmbedder,
    Vector,
    get_embedder,
)
from ballast.core.index import RetrievalIndex, build_retrieval_index, embedder_identifier
from ballast.core.ingest import CORPUS_DIR, build_index
from ballast.core.retrieve import HybridRetriever, RerankingRetriever, Retriever
from ballast.core.store import ChromaStore, InMemoryVectorStore, VectorStore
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

    @property
    def cache_id(self) -> str:
        return self._inner.cache_id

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

    @property
    def cache_id(self) -> str:
        return self._inner.cache_id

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


def test_retrieval_index_embeds_documents_once_across_five_queries(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = BatchCountingEmbedder()

    idx = build_retrieval_index(corpus_dir, settings=_settings(), embedder=embedder)
    assert isinstance(idx, RetrievalIndex)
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

    # Documents were embedded once in build_retrieval_index; queries never re-embedded documents.
    assert embedder.batch_calls == 1
    assert embedder.single_calls == len(queries)
    assert embedder.single_texts == queries

    # Building multiple retrievers (e.g. hybrid) also never re-embeds documents.
    hybrid = idx.as_retriever(_settings(retrieval="hybrid"))
    assert isinstance(hybrid, HybridRetriever)
    assert hybrid.retrieve("pager escalation", k=1)[0].chunk.url == "local:ops.txt"
    assert embedder.batch_calls == 1


def test_retrieval_index_single_embedder_embeds_docs_once_across_five_queries(
    tmp_path: Path,
) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = SingleOnlyCountingEmbedder()

    idx = build_retrieval_index(corpus_dir, settings=_settings(), embedder=embedder)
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
    idx_a1 = build_retrieval_index(corpus_a, settings=_settings(), embedder=emb_a)
    idx_a2 = build_retrieval_index(corpus_a, settings=_settings(), embedder=emb_a)
    idx_b = build_retrieval_index(corpus_b, settings=_settings(), embedder=emb_a)

    assert idx_a1.fingerprint == idx_a2.fingerprint
    assert idx_a1.fingerprint != idx_b.fingerprint

    # Different chunk settings or embedder id produce distinct fingerprints.
    idx_small_chunk = build_retrieval_index(
        corpus_a, settings=_settings(), embedder=emb_a, max_tokens=128, overlap_tokens=16
    )
    idx_other_emb = build_retrieval_index(
        corpus_a, settings=_settings(), embedder=HashingEmbedder(dim=1024)
    )
    assert idx_small_chunk.fingerprint != idx_a1.fingerprint
    assert idx_other_emb.fingerprint != idx_a1.fingerprint


def test_chroma_store_receives_fingerprint_isolated_subfolders(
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
            # Share backing items across instances opening the same database directory + collection
            backing = created.setdefault(f"{persist_dir}::{collection}", InMemoryVectorStore())
            self._items = backing._items

        def keep_only(self, chunk_ids: Sequence[str]) -> None:
            for chunk_id in set(self._items) - set(chunk_ids):
                del self._items[chunk_id]

    monkeypatch.setattr(index_mod, "ChromaStore", FakeChromaStore)
    chroma_dir = tmp_path / "chroma"
    cfg = _settings(vector_store="chroma", chroma_dir=chroma_dir)

    emb_a = BatchCountingEmbedder()
    idx_a = build_retrieval_index(corpus_a, settings=cfg, embedder=emb_a)
    emb_b = BatchCountingEmbedder()
    idx_b = build_retrieval_index(corpus_b, settings=cfg, embedder=emb_b)

    assert len(calls) == 2
    assert calls[0] == (chroma_dir / f"index_{idx_a.fingerprint[:32]}", "corpus")
    assert calls[1] == (chroma_dir / f"index_{idx_b.fingerprint[:32]}", "corpus")
    assert calls[0][0] != calls[1][0]
    # Two corpora share the same persist_dir without bleeding into each other
    hits_a = idx_a.as_retriever().retrieve("domain content", k=5)
    hits_b = idx_b.as_retriever().retrieve("pager escalation", k=5)
    assert all(h.chunk.url != "local:other.txt" for h in hits_a)
    assert all(h.chunk.url != "local:ops.txt" for h in hits_b)

    # Re-opening the same corpus fingerprint reuses persisted embeddings without re-embedding
    emb_a_reopen = BatchCountingEmbedder()
    idx_a_reopen = build_retrieval_index(corpus_a, settings=cfg, embedder=emb_a_reopen)
    assert idx_a_reopen.fingerprint == idx_a.fingerprint
    assert emb_a_reopen.batch_calls == 0


def test_pipeline_accepts_warm_retrieval_index(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    embedder = BatchCountingEmbedder()
    idx = build_retrieval_index(corpus_dir, settings=_settings(), embedder=embedder)

    reg = ModelRegistry()
    fake = FakeLLMClient([])
    assert isinstance(
        assemble_retriever(_settings(), None, None, fake, reg, retrieval_index=idx),
        Retriever,
    )
    assert isinstance(
        assemble_retriever(
            _settings(retrieval="hybrid"), None, None, fake, reg, retrieval_index=idx
        ),
        HybridRetriever,
    )
    assert isinstance(
        assemble_retriever(
            _settings(query_transform="multi_query"), None, None, fake, reg, retrieval_index=idx
        ),
        MultiQueryRetriever,
    )
    assert isinstance(
        assemble_retriever(
            _settings(query_transform="hyde"), None, None, fake, reg, retrieval_index=idx
        ),
        HyDERetriever,
    )
    assert isinstance(
        assemble_retriever(_settings(rerank=True), None, None, fake, reg, retrieval_index=idx),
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
        retrieval_index=idx,
    )
    result = graph.invoke({"question": "when do production releases run", "retries": 0})
    assert "Tuesday through Thursday" in result["answer"]
    assert any(c["url"].startswith("local:") for c in result["citations"])
    assert embedder.batch_calls == 1


def test_build_gateway_reuses_warm_retrieval_index_and_custom_policy(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    base_emb = BatchCountingEmbedder()
    cache = EmbeddingCache(enabled=True)
    cached_emb = CachedEmbedder(base_emb, cache)
    cfg = _settings(pre_hooks=[], post_hooks=["schema", "policy"], max_retries=0)

    warm = build_retrieval_index(corpus_dir, settings=cfg, embedder=cached_emb)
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
        retrieval_index=warm,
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
        retrieval_index=warm,
        policy_path=custom_policy,
    )
    resp_block = gw_block.process("tell me about releases")
    assert resp_block.blocked
    assert any(e.rule == "policy:no-forbidden-code" for e in resp_block.audit)

    # Documents were embedded in one batch during build_index and never re-embedded across gateways.
    assert base_emb.batch_calls == 1


def test_real_chroma_many_corpus_indices_coexist_with_bundled_gateway(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    chroma_dir = tmp_path / "shared_chroma"

    # Open bundled corpus gateway on shared CHROMA_DIR first.
    bundled_cfg = _settings(
        vector_store="chroma",
        chroma_dir=chroma_dir,
        pre_hooks=[],
        post_hooks=[],
        max_retries=0,
    )
    bundled_client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Diversification spreads risk [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    bundled_gw = build_gateway(
        Trace("bundled-chroma"),
        corpus_dir=CORPUS_DIR,
        base_client=bundled_client,
        settings=bundled_cfg,
    )

    # Build 16 distinct RetrievalIndex folders against the exact same CHROMA_DIR and query each.
    idx_cfg = _settings(vector_store="chroma", chroma_dir=chroma_dir)
    folders: list[Path] = []
    indices: list[RetrievalIndex] = []
    for i in range(16):
        folder = tmp_path / f"folder_{i:02d}"
        folder.mkdir()
        (folder / "note.txt").write_text(
            f"Folder {i:02d} unique marker token_{i:02d}_cobalt governs deployment step {i}.",
            encoding="utf-8",
        )
        folders.append(folder)
        built = build_retrieval_index(folder, settings=idx_cfg, embedder=HashingEmbedder())
        hits_i = built.as_retriever().retrieve(f"token_{i:02d}_cobalt", k=1)
        assert hits_i and f"token_{i:02d}_cobalt" in hits_i[0].chunk.text
        indices.append(built)

    # Each fingerprint lives in its own subfolder DB; root CHROMA_DIR keeps only bundled "corpus".
    import chromadb

    assert len(list(chroma_dir.glob("index_*"))) == 16
    root_collections = [
        c.name for c in chromadb.PersistentClient(path=str(chroma_dir)).list_collections()
    ]
    assert root_collections == ["corpus"]

    # Earliest index, a cold reopen of the earliest folder, and bundled gateway all stay healthy.
    earliest_hits = indices[0].as_retriever().retrieve("token_00_cobalt deployment", k=2)
    assert earliest_hits
    assert earliest_hits[0].chunk.url == "local:note.txt"
    assert "token_00_cobalt" in earliest_hits[0].chunk.text
    assert all("token_15_cobalt" not in h.chunk.text for h in earliest_hits)

    class _CountingHash(HashingEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.batch_calls = 0

        def embed_batch(self, texts: Sequence[str]) -> Vector:
            self.batch_calls += 1
            return super().embed_batch(texts)

    reopen_emb = _CountingHash()
    reopened = build_retrieval_index(folders[0], settings=idx_cfg, embedder=reopen_emb)
    assert reopened.fingerprint == indices[0].fingerprint
    assert reopen_emb.batch_calls == 0
    reopened_hits = reopened.as_retriever().retrieve("token_00_cobalt", k=1)
    assert reopened_hits and "token_00_cobalt" in reopened_hits[0].chunk.text

    bundled_resp = bundled_gw.process("Why does diversification reduce risk?")
    assert not bundled_resp.blocked
    assert bundled_resp.answer.citations
    assert all("token_" not in c["url"] for c in bundled_resp.answer.citations)


def test_embedder_identifier_and_fingerprint_invariant_across_cache_toggle(tmp_path: Path) -> None:
    corpus_dir = _seed_user_corpus(tmp_path / "docs")

    raw_hash = HashingEmbedder()
    cached_hash = CachedEmbedder(HashingEmbedder(), EmbeddingCache(enabled=True))
    assert embedder_identifier(raw_hash) == embedder_identifier(cached_hash)

    idx_raw = build_retrieval_index(corpus_dir, settings=_settings(), embedder=raw_hash)
    idx_cached = build_retrieval_index(corpus_dir, settings=_settings(), embedder=cached_hash)
    assert idx_raw.fingerprint == idx_cached.fingerprint

    # SentenceTransformerEmbedder identifier stays identical when CACHE_ENABLED toggles
    # without forcing lazy model download.
    st_off = get_embedder(
        "sentence-transformers",
        model_name="all-MiniLM-L6-v2",
        settings=_settings(cache_enabled=False),
    )
    st_on = get_embedder(
        "sentence-transformers",
        model_name="all-MiniLM-L6-v2",
        settings=_settings(cache_enabled=True, cache_dir=tmp_path / "cache"),
    )
    assert (
        embedder_identifier(st_off)
        == embedder_identifier(st_on)
        == ("sentence-transformers:all-MiniLM-L6-v2")
    )


def test_settled_public_api_names(tmp_path: Path) -> None:
    assert not hasattr(index_mod, "CorpusIndex")
    assert not hasattr(index_mod, "build_index")
    assert not hasattr(index_mod, "build_corpus_index")
    assert hasattr(index_mod, "RetrievalIndex")
    assert hasattr(index_mod, "build_retrieval_index")

    corpus_dir = _seed_user_corpus(tmp_path / "docs")
    idx = index_mod.build_retrieval_index(
        corpus_dir, settings=_settings(), embedder=HashingEmbedder()
    )
    assert not hasattr(idx, "collection_name")
    assert not hasattr(idx, "configured_embedder")

    reg = ModelRegistry()
    fake = FakeLLMClient([])
    for bad_kw in ("index", "corpus_index"):
        with pytest.raises(TypeError):
            assemble_retriever(_settings(), None, None, fake, reg, **{bad_kw: idx})  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            build_pipeline(_settings(), fake, reg, Trace("t"), **{bad_kw: idx})  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            build_gateway(Trace("t"), base_client=fake, settings=_settings(), **{bad_kw: idx})  # type: ignore[call-arg]


def test_retrieval_index_mismatch_validation_and_custom_embedder_chroma_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder_a = _seed_user_corpus(tmp_path / "folder_a")
    folder_b = tmp_path / "folder_b"
    folder_b.mkdir()
    (folder_b / "other.txt").write_text("Other folder text.", encoding="utf-8")

    hashing_cfg = _settings(embedder="hashing", pre_hooks=[], post_hooks=[], max_retries=0)
    idx_a = index_mod.build_retrieval_index(folder_a, settings=hashing_cfg)

    # Mismatched corpus_dir rejected.
    with pytest.raises(ValueError, match="corpus_dir"):
        build_gateway(
            Trace("mismatch-dir"),
            base_client=FakeLLMClient([]),
            settings=hashing_cfg,
            corpus_dir=folder_b,
            retrieval_index=idx_a,
        )

    # Mismatched strict_frontmatter rejected.
    with pytest.raises(ValueError, match="strict_frontmatter"):
        build_gateway(
            Trace("mismatch-strict"),
            base_client=FakeLLMClient([]),
            settings=hashing_cfg,
            strict_frontmatter=True,
            retrieval_index=idx_a,
        )

    # Mismatched explicit settings embedder rejected WITHOUT loading sentence-transformers.
    st_cfg = _settings(
        embedder="sentence-transformers",
        embed_model="all-MiniLM-L6-v2",
        pre_hooks=[],
        post_hooks=[],
    )
    with pytest.raises(ValueError, match="embedder"):
        build_gateway(
            Trace("mismatch-settings"),
            base_client=FakeLLMClient([]),
            settings=st_cfg,
            retrieval_index=idx_a,
        )

    # Mismatched explicit embedder rejected on build_gateway and build_pipeline.
    other_emb = HashingEmbedder(dim=1024)
    with pytest.raises(ValueError, match="embedder"):
        build_gateway(
            Trace("mismatch-embedder"),
            base_client=FakeLLMClient([]),
            settings=hashing_cfg,
            embedder=other_emb,
            retrieval_index=idx_a,
        )
    with pytest.raises(ValueError, match="embedder"):
        build_pipeline(
            hashing_cfg,
            FakeLLMClient([]),
            ModelRegistry(),
            Trace("mismatch-pipeline"),
            embedder=other_emb,
            retrieval_index=idx_a,
        )

    # Ambient Settings embedder drift rejected when retrieval_index was built from Settings.
    monkeypatch.setenv("EMBEDDER", "sentence-transformers")
    monkeypatch.setenv("OFFLINE", "false")
    with pytest.raises(ValueError, match="embedder"):
        build_gateway(
            Trace("mismatch-ambient"),
            base_client=FakeLLMClient([]),
            retrieval_index=idx_a,
        )

    # Custom identifiable embedder works cleanly via build_gateway(retrieval_index=idx)
    # even when ambient EMBEDDER=hashing is set in the shell.
    class CustomIdentifiableEmbedder:
        embedder_id = "custom-acme-embedder-v1"
        dim = 64

        def embed(self, text: str) -> Vector:
            return HashingEmbedder(dim=64).embed(text)

    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("OFFLINE", "true")
    custom_idx = index_mod.build_retrieval_index(folder_a, embedder=CustomIdentifiableEmbedder())
    client_ok = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Releases run Tuesday through Thursday [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    gw = build_gateway(Trace("custom-ok"), base_client=client_ok, retrieval_index=custom_idx)
    resp = gw.process("when do production releases run")
    assert not resp.blocked

    # Unidentifiable custom embedder: allowed in memory, refused for Chroma (even wrapped in cache).
    class UnidentifiableEmbedder:
        dim = 64

        def embed(self, text: str) -> Vector:
            return HashingEmbedder(dim=64).embed(text)

    mem_idx = index_mod.build_retrieval_index(
        folder_a,
        settings=_settings(vector_store="memory"),
        embedder=UnidentifiableEmbedder(),
    )
    assert mem_idx.chunk_count >= 2

    chroma_cfg = _settings(vector_store="chroma", chroma_dir=tmp_path / "chroma_guard")
    with pytest.raises(ValueError, match="embedder_id"):
        index_mod.build_retrieval_index(
            folder_a, settings=chroma_cfg, embedder=UnidentifiableEmbedder()
        )
    spoofed_cached = CachedEmbedder(UnidentifiableEmbedder(), EmbeddingCache(enabled=True))
    with pytest.raises(ValueError, match="embedder_id"):
        index_mod.build_retrieval_index(folder_a, settings=chroma_cfg, embedder=spoofed_cached)


def test_build_gateway_loads_corpus_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ballast.core import corpus as corpus_mod
    from ballast.core import ingest as ingest_mod

    folder = _seed_user_corpus(tmp_path / "once_docs")
    load_calls = 0
    real_load = corpus_mod.load_corpus

    def counting_load(corpus_dir: Path | str, *, strict_frontmatter: bool = False) -> Any:
        nonlocal load_calls
        load_calls += 1
        return real_load(corpus_dir, strict_frontmatter=strict_frontmatter)

    monkeypatch.setattr(corpus_mod, "load_corpus", counting_load)
    monkeypatch.setattr(ingest_mod, "load_corpus", counting_load)

    build_gateway(
        Trace("load-once"),
        corpus_dir=folder,
        base_client=FakeLLMClient([]),
        settings=_settings(embedder="hashing", pre_hooks=[], post_hooks=[]),
    )
    assert load_calls == 1


def test_ready_made_index_with_provenance_grades_user_folder_cited_and_rejects_bundled(
    tmp_path: Path,
) -> None:
    from ballast.core.epistemic import EpistemicGrade

    folder = _seed_user_corpus(tmp_path / "prov_user_docs")
    cfg = _settings(pre_hooks=[], post_hooks=["schema"], max_retries=0)
    idx = build_retrieval_index(folder, settings=cfg, embedder=HashingEmbedder())

    # Supported cited answer from .md doc grades CITED (1.0, accepted, critic_supported).
    client_md = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Production releases run Tuesday through Thursday mornings [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    gw_md = build_gateway(
        Trace("prov-warm-md"),
        base_client=client_md,
        settings=cfg,
        retrieval_index=idx,
        include_provenance=True,
    )
    resp_md = gw_md.process("when do production releases run")
    assert resp_md.blocked is False
    assert resp_md.provenance is not None
    assert resp_md.provenance.grade == EpistemicGrade.CITED
    assert resp_md.provenance.confidence_cap == 1.0
    assert resp_md.provenance.answer_accepted is True
    assert resp_md.provenance.critic_supported is True
    assert resp_md.provenance.cited_chunk_ids == ("deploy#0",)

    # Supported cited answer from .txt doc also grades CITED.
    client_txt = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Pager escalation triggers after three consecutive failed health probes [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    gw_txt = build_gateway(
        Trace("prov-warm-txt"),
        base_client=client_txt,
        settings=cfg,
        retrieval_index=idx,
        include_provenance=True,
    )
    resp_txt = gw_txt.process("what triggers pager escalation")
    assert resp_txt.blocked is False
    assert resp_txt.provenance is not None
    assert resp_txt.provenance.grade == EpistemicGrade.CITED
    assert resp_txt.provenance.confidence_cap == 1.0
    assert resp_txt.provenance.answer_accepted is True
    assert resp_txt.provenance.critic_supported is True
    assert resp_txt.provenance.cited_chunk_ids == ("ops#0",)

    # Out-of-folder / bundled chunk IDs are rejected as ABSTAINED by the gateway's active index.
    assert gw_md._corpus_index is not None
    assert "diversification#0" not in gw_md._corpus_index
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.types import Answer

    gw_foreign = Gateway(
        lambda q, c: Answer(
            text="Diversification spreads risk [1].",
            citations=[
                {
                    "chunk_id": "diversification#0",
                    "title": "Diversification",
                    "source": "SEC",
                    "url": "https://investor.gov/diversification",
                }
            ],
            supplied_chunk_ids=("diversification#0",),
            critic_supported=True,
        ),
        corpus_index=gw_md._corpus_index,
        include_provenance=True,
    )
    resp_foreign = gw_foreign.process("why diversify")
    assert resp_foreign.provenance is not None
    assert resp_foreign.provenance.grade == EpistemicGrade.ABSTAINED
    assert resp_foreign.provenance.confidence_cap == 0.0
    assert resp_foreign.provenance.answer_accepted is False


def test_build_gateway_accepts_explicit_settings_with_matching_custom_embedder(
    tmp_path: Path,
) -> None:
    folder = _seed_user_corpus(tmp_path / "custom_with_settings")

    class CustomEmbedder:
        embedder_id = "custom-settings-embedder-v1"
        dim = 64

        def embed(self, text: str) -> Vector:
            return HashingEmbedder(dim=64).embed(text)

    custom_emb = CustomEmbedder()
    cfg = _settings(embedder="hashing", pre_hooks=[], post_hooks=[], max_retries=0)
    custom_idx = build_retrieval_index(folder, settings=cfg, embedder=custom_emb)

    client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Production releases run Tuesday through Thursday mornings [1].",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    gw = build_gateway(
        Trace("custom-with-settings"),
        base_client=client,
        settings=cfg,
        embedder=custom_emb,
        retrieval_index=custom_idx,
    )
    resp = gw.process("when do production releases run")
    assert not resp.blocked
    assert "Tuesday through Thursday" in resp.answer.text


def _write_note(folder: Path, text: str, name: str = "n.txt") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")
    return folder


def _new_store(kind: str, tmp_path: Path) -> VectorStore:
    if kind == "memory":
        return InMemoryVectorStore()
    pytest.importorskip("chromadb")
    return ChromaStore(tmp_path / "chroma")


@pytest.mark.parametrize("kind", ["memory", "chroma"])
def test_a_store_with_text_from_another_folder_is_refused(tmp_path: Path, kind: str) -> None:
    store = _new_store(kind, tmp_path)
    first_dir = _write_note(tmp_path / "first", "Zorbium is stored in a vault.")
    first = build_retrieval_index(first_dir, settings=_settings(), store=store)

    same_name = _write_note(tmp_path / "second", "Quell licences are renewed every year.")
    # Contains all of the first folder's text, so only an exact comparison can tell them apart.
    larger = _write_note(tmp_path / "third", "Zorbium is stored in a vault.")
    _write_note(larger, "Zorbium is stored in a cellar.", name="other.txt")
    for other in (same_name, larger, None):  # None is the bundled folder
        with pytest.raises(ValueError, match="store already holds text that does not match"):
            build_retrieval_index(other, settings=_settings(), store=store)

    assert store.count() == 1
    assert [store.get(c.chunk_id) for c in first.chunks] == list(first.chunks)

    # This folder's own text is all there, but so is one more document.
    extra = Chunk("Zorbium is stored in a cellar.", "local", "local:x.txt", "X", "X", "x#0")
    store.upsert([(extra, HashingEmbedder().embed(extra.text))])
    with pytest.raises(ValueError, match="store already holds text that does not match"):
        build_retrieval_index(first_dir, settings=_settings(), store=store)
    with pytest.raises(ValueError, match="no longer holds exactly the text"):
        first.as_retriever()


@pytest.mark.parametrize("kind", ["memory", "chroma"])
def test_the_same_folder_can_be_built_again_into_its_own_store(tmp_path: Path, kind: str) -> None:
    store = _new_store(kind, tmp_path)
    folder = _write_note(tmp_path / "docs", "Zorbium is stored in a vault.")
    _write_note(folder / "sub", "Zorbium \u00e9t\u00e9.\r\n\r\n# Two\n\nQuell.", name="b.md")
    first = build_retrieval_index(folder, settings=_settings(), store=store)
    if kind == "chroma":
        store = _new_store(kind, tmp_path)  # opened again, as in a later run

    second = build_retrieval_index(folder, settings=_settings(), store=store)

    assert second.chunks == first.chunks
    assert store.count() == first.chunk_count
    hits = second.as_retriever().retrieve("How is zorbium stored?", k=1)
    assert hits[0].chunk.text == "Zorbium is stored in a vault."


@pytest.mark.parametrize("kind", ["memory", "chroma"])
def test_an_index_is_refused_after_its_store_was_changed(tmp_path: Path, kind: str) -> None:
    folder = _write_note(tmp_path / "docs", "Zorbium is ours.", name="diversification.md")
    store = _new_store(kind, tmp_path)
    settings = _settings(vector_store=kind, chroma_dir=tmp_path / "chroma")
    index = build_retrieval_index(folder, settings=settings, store=store)
    index.as_retriever()

    def gateway(**kwargs: Any) -> None:
        build_gateway(Trace("s"), base_client=FakeLLMClient([]), settings=settings, **kwargs)

    if kind == "chroma":
        gateway()  # the bundled documents are saved directly in CHROMA_DIR, the same database
    else:
        build_index(CORPUS_DIR, HashingEmbedder(), store=store)

    with pytest.raises(ValueError, match="no longer holds exactly the text"):
        index.as_retriever()
    with pytest.raises(ValueError, match="no longer holds exactly the text"):
        gateway(retrieval_index=index)


def test_an_outdated_saved_index_is_repaired(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    folder = _write_note(tmp_path / "docs", "Zorbium is ours.")
    settings = _settings(vector_store="chroma", chroma_dir=tmp_path / "chroma")
    index = build_retrieval_index(folder, settings=settings)
    [chunk] = index.chunks
    # As if an earlier version had read the same file differently.
    old = [replace(chunk, title="Old title"), replace(chunk, chunk_id="old#0")]
    index.store.upsert([(c, HashingEmbedder().embed(c.text)) for c in old])

    again = build_retrieval_index(folder, settings=settings)

    hits = again.as_retriever().retrieve("zorbium", k=4)
    assert [hit.chunk for hit in hits] == [chunk]


@pytest.mark.parametrize("kind", ["memory", "chroma"])
def test_an_edited_folder_needs_a_new_store(tmp_path: Path, kind: str) -> None:
    store = _new_store(kind, tmp_path)
    folder = _write_note(tmp_path / "docs", "Zorbium is stored in a vault.")
    build_retrieval_index(folder, settings=_settings(), store=store)

    # The saved text cannot be told apart from another folder's text.
    _write_note(folder, "Zorbium moved.")
    with pytest.raises(ValueError, match="another folder or an older version of this one"):
        build_retrieval_index(folder, settings=_settings(), store=store)


def test_a_relative_folder_is_not_confused_after_the_working_directory_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for parent in ("x", "y"):
        _write_note(tmp_path / parent / "my", f"Zorbium belongs to {parent}.")
    monkeypatch.chdir(tmp_path / "x")
    index = build_retrieval_index(Path("my"), settings=_settings())
    monkeypatch.chdir(tmp_path / "y")

    def gateway(corpus_dir: Path) -> object:
        return build_gateway(
            Trace("cwd"),
            base_client=FakeLLMClient([]),
            settings=_settings(),
            corpus_dir=corpus_dir,
            retrieval_index=index,
        )

    with pytest.raises(ValueError, match="corpus_dir does not match"):
        gateway(Path("my"))
    gateway(tmp_path / "x" / "my")  # the folder it was built from still works
    assert index.corpus_dir == (tmp_path / "x" / "my").resolve()


class _UnnamedEmbedder:
    """A user-written embedder that does not say which model it is."""

    dim = 8

    def embed(self, text: str) -> Vector:
        return HashingEmbedder(8).embed(text)


class _ModelNameEmbedder(_UnnamedEmbedder):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


def test_build_gateway_needs_an_embedder_id_to_save_to_chroma(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    folder = _write_note(tmp_path / "docs", "Zorbium is stored in a vault.")
    chroma_dir = tmp_path / "chroma"

    def gateway(embedder: Any, vector_store: str = "chroma") -> None:
        build_gateway(
            Trace("id"),
            base_client=FakeLLMClient([]),
            settings=_settings(vector_store=vector_store, chroma_dir=chroma_dir),
            corpus_dir=folder,
            embedder=embedder,
        )

    with pytest.raises(ValueError, match="requires an explicit non-empty string 'embedder_id'"):
        gateway(_UnnamedEmbedder())
    assert not chroma_dir.exists()
    gateway(_UnnamedEmbedder(), vector_store="memory")  # nothing is saved, so no id is needed

    gateway(_ModelNameEmbedder("one"))
    gateway(_ModelNameEmbedder("two"))
    assert len(list(chroma_dir.glob("folder_*"))) == 2
