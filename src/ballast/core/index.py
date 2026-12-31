"""Reusable warm corpus index: ingest, chunk, and embed once; query many times.

`build_index` loads a corpus directory, computes a deterministic SHA-256 fingerprint over
`(sorted relative posix paths, raw file bytes, chunk settings, embedder identifier)`, chunks and
embeds every document once, and returns an immutable `CorpusIndex`. Callers reuse
`index.as_retriever(...)` (or pass `index=` into `rag.pipeline`) across many queries without
re-reading files or re-embedding documents. When backed by a persistent Chroma store, collections
are isolated by the corpus fingerprint so distinct corpora never bleed into each other.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ballast.core.chunk import Chunk, chunk_document
from ballast.core.config import Settings
from ballast.core.corpus import (
    iter_corpus_paths,
    load_documents_for_paths,
)
from ballast.core.embed import Embedder, Vector, get_embedder
from ballast.core.ingest import CORPUS_DIR
from ballast.core.retrieve import RetrieverLike, build_retriever
from ballast.core.store import ChromaStore, InMemoryVectorStore, VectorStore, get_store


def embedder_identifier(embedder: Embedder) -> str:
    """Return a stable identifier for an embedder without forcing lazy model downloads."""
    for attr in ("embedder_id", "cache_id"):
        explicit = getattr(embedder, attr, None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
    cls = type(embedder)
    qualname = f"{cls.__module__}.{cls.__qualname__}"
    model_name = getattr(embedder, "model_name", None)
    if isinstance(model_name, str) and model_name.strip():
        return f"{qualname}:model={model_name.strip()}"
    return f"{qualname}:dim={embedder.dim}"


def compute_corpus_fingerprint(
    corpus_dir: Path | str,
    paths: Sequence[Path],
    *,
    max_tokens: int,
    overlap_tokens: int,
    embedder_id: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over corpus files, chunking, and embedder."""
    root = Path(corpus_dir).resolve()
    hasher = hashlib.sha256()
    hasher.update(f"chunk:{max_tokens}:{overlap_tokens}\n".encode())
    hasher.update(f"embedder:{embedder_id}\n".encode())
    entries = sorted((p.resolve().relative_to(root).as_posix(), p) for p in paths)
    for rel_posix, path in entries:
        raw = path.read_bytes()
        hasher.update(f"file:{rel_posix}:{len(raw)}\n".encode())
        hasher.update(raw)
        hasher.update(b"\n")
    return hasher.hexdigest()


def collection_name_for_fingerprint(fingerprint: str) -> str:
    """Return a Chroma-safe collection name isolated to a corpus fingerprint."""
    return f"corpus_{fingerprint[:24]}"


def chroma_dir_for_fingerprint(chroma_dir: Path, fingerprint: str) -> Path:
    """Return a dedicated per-fingerprint Chroma database directory.

    Each fingerprint gets its own persistent Chroma database subfolder (rather than sharing
    one database across many collections), avoiding ChromaDB 1.5.9 HNSW segment cache
    eviction errors when many indices coexist alongside the bundled corpus database.
    """
    return chroma_dir / f"index_{fingerprint[:32]}"


def _embed_texts(embedder: Embedder, texts: Sequence[str]) -> list[Vector]:
    if not texts:
        return []
    embed_batch = getattr(embedder, "embed_batch", None)
    if callable(embed_batch):
        matrix = embed_batch(texts)
        return [np.asarray(matrix[i], dtype=np.float64) for i in range(len(texts))]
    return [embedder.embed(t) for t in texts]


@dataclass(frozen=True)
class CorpusIndex:
    """A warm, reusable index over one corpus directory."""

    corpus_dir: Path
    fingerprint: str
    collection_name: str
    embedder_id: str
    doc_count: int
    chunk_count: int
    store: VectorStore
    embedder: Embedder
    chunks: tuple[Chunk, ...]
    bm25_chunks: tuple[tuple[str, str], ...]
    settings: Settings
    max_tokens: int = 256
    overlap_tokens: int = 40

    def as_retriever(
        self,
        settings: Settings | None = None,
        *,
        mode: str | None = None,
        budget_tokens: int | None = None,
        pool: int | None = None,
    ) -> RetrieverLike:
        """Build a retriever over this warm index without re-reading or re-embedding documents."""
        cfg = settings or self.settings
        retrieval_mode = mode or cfg.retrieval
        return build_retriever(
            retrieval_mode,
            self.store,
            self.embedder,
            chunks=self.bm25_chunks,
            budget_tokens=cfg.retrieval_budget_tokens if budget_tokens is None else budget_tokens,
            pool=cfg.retrieval_pool if pool is None else pool,
        )


def build_index(
    corpus_dir: Path | str | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
    strict_frontmatter: bool | None = None,
) -> CorpusIndex:
    """Ingest, chunk, and embed a corpus directory once into a reusable `CorpusIndex`."""
    cfg = settings or Settings()
    root = Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    paths = iter_corpus_paths(root)
    if not paths:
        raise ValueError(f"no corpus documents found under {root}")

    emb = (
        embedder
        if embedder is not None
        else get_embedder(cfg.embedder, model_name=cfg.embed_model, settings=cfg)
    )
    emb_id = embedder_identifier(emb)
    fingerprint = compute_corpus_fingerprint(
        root,
        paths,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        embedder_id=emb_id,
    )
    collection_name = collection_name_for_fingerprint(fingerprint)

    docs = load_documents_for_paths(root, paths, strict_frontmatter=strict_frontmatter)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, max_tokens=max_tokens, overlap_tokens=overlap_tokens))

    if store is not None:
        vec_store = store
    elif cfg.vector_store == "memory":
        vec_store = InMemoryVectorStore()
    elif cfg.vector_store == "chroma":
        vec_store = ChromaStore(chroma_dir_for_fingerprint(cfg.chroma_dir, fingerprint))
    else:
        vec_store = get_store(cfg.vector_store, chroma_dir=cfg.chroma_dir)

    already_populated = (
        store is None
        and cfg.vector_store == "chroma"
        and vec_store.count() == len(chunks)
        and (
            not chunks
            or (
                vec_store.get(chunks[0].chunk_id) is not None
                and vec_store.get(chunks[-1].chunk_id) is not None
            )
        )
    )
    if not already_populated and chunks:
        vectors = _embed_texts(emb, [c.text for c in chunks])
        vec_store.upsert(list(zip(chunks, vectors, strict=True)))

    chunk_tuple = tuple(chunks)
    bm25_pairs = tuple((c.chunk_id, c.text) for c in chunk_tuple)
    return CorpusIndex(
        corpus_dir=root,
        fingerprint=fingerprint,
        collection_name=collection_name,
        embedder_id=emb_id,
        doc_count=len(docs),
        chunk_count=len(chunk_tuple),
        store=vec_store,
        embedder=emb,
        chunks=chunk_tuple,
        bm25_chunks=bm25_pairs,
        settings=cfg,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
