"""Reusable warm retrieval index: ingest, chunk, and embed once; query many times.

`build_retrieval_index` loads a corpus directory, computes a deterministic SHA-256 fingerprint over
`(sorted relative posix paths, raw file bytes, chunk settings, embedder identifier)`, chunks and
embeds every document once, and returns an immutable `RetrievalIndex`. Callers reuse
`retrieval_index.as_retriever(...)` (or pass `retrieval_index=` into `rag.pipeline` / `rag.ask`)
across many queries without re-reading files or re-embedding documents. When backed by a persistent
Chroma store, each fingerprint uses its own subfolder database so distinct corpora never bleed into
each other.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ballast.core.chunk import Chunk, chunk_document
from ballast.core.config import Settings
from ballast.core.corpus import iter_corpus_paths, load_documents_for_paths
from ballast.core.embed import CachedEmbedder, Embedder, Vector, get_embedder
from ballast.core.ingest import CORPUS_DIR
from ballast.core.retrieve import RetrieverLike, build_retriever
from ballast.core.store import ChromaStore, InMemoryVectorStore, VectorStore, get_store


def _unwrap_embedder(embedder: Embedder) -> Any:
    target: Any = embedder
    while isinstance(target, CachedEmbedder):
        target = target._base
    return target


def _explicit_embedder_id(embedder: Embedder) -> str | None:
    """Return an explicit non-empty identifier on `embedder`, unwrapping `CachedEmbedder`."""
    target = _unwrap_embedder(embedder)
    for attr in ("embedder_id", "cache_id"):
        explicit = getattr(target, attr, None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
    model_name = getattr(target, "model_name", None)
    if isinstance(model_name, str) and model_name.strip():
        cls = type(target)
        return f"{cls.__module__}.{cls.__qualname__}:model={model_name.strip()}"
    return None


def require_saved_embedder_id(embedder: Embedder) -> None:
    """Refuse an embedder that does not say which model it is, before its vectors are saved."""
    if _explicit_embedder_id(embedder) is None:
        raise ValueError(
            "saving to Chroma requires an explicit non-empty string 'embedder_id', 'cache_id', or "
            "'model_name' on the embedder so distinct models never share one saved database"
        )


def embedder_identifier(embedder: Embedder) -> str:
    """Return a stable identifier for an embedder without forcing lazy model downloads."""
    explicit = _explicit_embedder_id(embedder)
    if explicit is not None:
        return explicit
    target = _unwrap_embedder(embedder)
    cls = type(target)
    return f"{cls.__module__}.{cls.__qualname__}:dim={target.dim}"


def configured_embedder_id(settings: Settings) -> str:
    """Return the embedder identifier configured by `settings` without loading any model."""
    name = settings.embedder
    if name == "hashing":
        return "hashing:4096"
    if name in ("sentence-transformers", "st"):
        return f"sentence-transformers:{settings.embed_model}"
    raise ValueError(f"unknown embedder {name!r}; use 'sentence-transformers' or 'hashing'")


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


def _holds_exactly(store: VectorStore, chunks: Sequence[Chunk]) -> bool:
    own = {c.chunk_id: c for c in chunks}
    return store.count() == len(own) and all(store.get(cid) == c for cid, c in own.items())


def _require_matching_store(store: VectorStore, chunks: Sequence[Chunk], root: Path) -> None:
    """Refuse a store unless it is empty or holds exactly `chunks`.

    Accepting a store that holds only some of them is not safe: an index built earlier on that
    store would then also answer from the text added here.
    """
    if store.count() == 0 or _holds_exactly(store, chunks):
        return
    raise ValueError(
        f"the given store already holds text that does not match the documents in {root}. It may "
        "come from another folder or an older version of this one, which cannot be told apart. "
        "Pass an empty store, or omit store="
    )


@dataclass(frozen=True)
class RetrievalIndex:
    """A warm, reusable vector + BM25 index over one corpus directory.

    `corpus_dir` is the resolved path, so it stays correct if the working directory changes.
    """

    corpus_dir: Path
    fingerprint: str
    embedder_id: str
    doc_count: int
    chunk_count: int
    store: VectorStore
    embedder: Embedder
    chunks: tuple[Chunk, ...]
    bm25_chunks: tuple[tuple[str, str], ...]
    settings: Settings
    strict_frontmatter: bool = False
    built_from_settings: bool = True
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
        """Build a retriever over this warm index without re-reading or re-embedding documents.

        Raises a `ValueError` if something else changed the store after the index was built.
        """
        if not _holds_exactly(self.store, self.chunks):
            raise ValueError(
                f"the store of this retrieval_index no longer holds exactly the text of "
                f"{self.corpus_dir}. Something else wrote to it. Build the index again, without "
                "store= or with an empty store that nothing else uses"
            )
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


def validate_retrieval_index_match(
    retrieval_index: RetrievalIndex,
    *,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    embedder: Embedder | None = None,
    explicit_settings: Settings | None = None,
    ambient_settings: Settings | None = None,
) -> None:
    """Validate that caller options do not silently conflict with a reused `RetrievalIndex`."""
    if corpus_dir is not None:
        # The saved path is already resolved. Resolving it again could follow a newer link.
        if str(Path(corpus_dir).resolve()) != str(retrieval_index.corpus_dir):
            raise ValueError(
                "corpus_dir does not match the provided retrieval_index; omit corpus_dir or pass "
                "the same directory used to build retrieval_index"
            )
    if strict_frontmatter is not None:
        if bool(strict_frontmatter) != bool(retrieval_index.strict_frontmatter):
            raise ValueError(
                f"strict_frontmatter={strict_frontmatter!r} does not match "
                f"retrieval_index.strict_frontmatter={retrieval_index.strict_frontmatter!r}"
            )
    if embedder is not None:
        actual_id = embedder_identifier(embedder)
        if actual_id != retrieval_index.embedder_id:
            raise ValueError(
                f"embedder {actual_id!r} does not match "
                f"retrieval_index.embedder_id={retrieval_index.embedder_id!r}"
            )
    if explicit_settings is not None:
        expected_id = configured_embedder_id(explicit_settings)
        if expected_id != retrieval_index.embedder_id:
            raise ValueError(
                f"settings embedder {expected_id!r} does not match "
                f"retrieval_index.embedder_id={retrieval_index.embedder_id!r}"
            )
    elif embedder is None and retrieval_index.built_from_settings and ambient_settings is not None:
        ambient_id = configured_embedder_id(ambient_settings)
        if ambient_id != retrieval_index.embedder_id:
            raise ValueError(
                f"ambient settings embedder {ambient_id!r} does not match "
                f"retrieval_index.embedder_id={retrieval_index.embedder_id!r}"
            )


def build_retrieval_index(
    corpus_dir: Path | str | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
    strict_frontmatter: bool = False,
) -> RetrievalIndex:
    """Ingest, chunk, and embed a corpus directory once into a reusable `RetrievalIndex`.

    A given `store` must be empty or already hold exactly this folder's text. Otherwise the build
    raises a `ValueError`, so that two folders never share one store.
    """
    cfg = settings or Settings()
    root = Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    resolved_root = root.resolve()
    paths = iter_corpus_paths(root)
    if not paths:
        raise ValueError(f"no corpus documents found under {root}")

    built_from_settings = embedder is None
    emb = (
        embedder
        if embedder is not None
        else get_embedder(cfg.embedder, model_name=cfg.embed_model, settings=cfg)
    )
    persisting_chroma = (store is None and cfg.vector_store == "chroma") or isinstance(
        store, ChromaStore
    )
    if persisting_chroma:
        require_saved_embedder_id(emb)

    emb_id = embedder_identifier(emb)
    fingerprint = compute_corpus_fingerprint(
        root,
        paths,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        embedder_id=emb_id,
    )

    docs = load_documents_for_paths(root, paths, strict_frontmatter=strict_frontmatter)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, max_tokens=max_tokens, overlap_tokens=overlap_tokens))

    if store is not None:
        _require_matching_store(store, chunks, root)
        vec_store = store
    elif cfg.vector_store == "memory":
        vec_store = InMemoryVectorStore()
    elif cfg.vector_store == "chroma":
        vec_store = ChromaStore(chroma_dir_for_fingerprint(cfg.chroma_dir, fingerprint))
    else:
        vec_store = get_store(cfg.vector_store, chroma_dir=cfg.chroma_dir)

    already_populated = (
        store is None and cfg.vector_store == "chroma" and _holds_exactly(vec_store, chunks)
    )
    if not already_populated and chunks:
        vectors = _embed_texts(emb, [c.text for c in chunks])
        vec_store.upsert(list(zip(chunks, vectors, strict=True)))
        if store is None and isinstance(vec_store, ChromaStore):
            vec_store.keep_only([c.chunk_id for c in chunks])  # drop text an older version saved

    chunk_tuple = tuple(chunks)
    bm25_pairs = tuple((c.chunk_id, c.text) for c in chunk_tuple)
    return RetrievalIndex(
        corpus_dir=resolved_root,
        fingerprint=fingerprint,
        embedder_id=emb_id,
        doc_count=len(docs),
        chunk_count=len(chunk_tuple),
        store=vec_store,
        embedder=emb,
        chunks=chunk_tuple,
        bm25_chunks=bm25_pairs,
        settings=cfg,
        strict_frontmatter=strict_frontmatter,
        built_from_settings=built_from_settings,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
