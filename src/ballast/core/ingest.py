"""Ingestion: load the corpus, chunk it, embed each chunk, and upsert into a vector store.

`build_index` is the reusable core (used by `make ask` to build an index in-process, which is fast
for this corpus) and by the `make ingest` CLI, which reports a chunk count. Upsert is keyed by
chunk_id, so re-running is idempotent.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ballast.core.chunk import Chunk, chunk_document
from ballast.core.config import Settings
from ballast.core.corpus import load_corpus
from ballast.core.embed import Embedder, get_embedder
from ballast.core.store import InMemoryVectorStore, VectorStore, get_store

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = REPO_ROOT / "corpus"


def chunk_corpus(
    corpus_dir: Path | str,
    *,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
    strict_frontmatter: bool = False,
) -> list[Chunk]:
    """Load and chunk the corpus once. Shared by the vector index and the BM25 keyword index."""
    chunks: list[Chunk] = []
    for doc in load_corpus(Path(corpus_dir), strict_frontmatter=strict_frontmatter):
        chunks.extend(chunk_document(doc, max_tokens=max_tokens, overlap_tokens=overlap_tokens))
    return chunks


def upsert_chunks(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    store: VectorStore,
) -> VectorStore:
    """Embed `chunks` (using `embed_batch` when available) and upsert them into `store`."""
    batch_fn = getattr(embedder, "embed_batch", None)
    if chunks and callable(batch_fn):
        vectors = batch_fn([c.text for c in chunks])
        store.upsert([(c, vectors[i]) for i, c in enumerate(chunks)])
    else:
        store.upsert([(c, embedder.embed(c.text)) for c in chunks])
    return store


def build_index(
    corpus_dir: Path | str,
    embedder: Embedder,
    *,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
    store: VectorStore | None = None,
    strict_frontmatter: bool = False,
) -> VectorStore:
    store = store if store is not None else InMemoryVectorStore()
    chunks = chunk_corpus(
        corpus_dir,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        strict_frontmatter=strict_frontmatter,
    )
    return upsert_chunks(chunks, embedder, store)


def main() -> None:
    settings = Settings()
    embedder = get_embedder(settings.embedder, model_name=settings.embed_model, settings=settings)
    store = get_store(settings.vector_store, chroma_dir=settings.chroma_dir)
    build_index(CORPUS_DIR, embedder, store=store)
    print(
        f"ingested {store.count()} chunks from {CORPUS_DIR} "
        f"using {settings.embedder} + {settings.vector_store}"
    )


if __name__ == "__main__":
    main()
