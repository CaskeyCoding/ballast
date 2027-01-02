"""Embeddings behind a small protocol so the backend is swappable.

The default `HashingEmbedder` is a dependency-light term-frequency hashing vectorizer: deterministic
(hashlib, not the salted builtin hash), no model download, and strong enough for retrieval over a
small focused corpus. `SentenceTransformerEmbedder` is the quality upgrade (CORP-4b) and is imported
lazily so torch is only needed if you actually opt in.

`EmbeddingCache` and `CachedEmbedder` provide an opt-in, content-hash + embedder-id keyed local
embedding cache with bounded LRU eviction and atomic disk persistence, strictly separate from LLM
response caching (`core/cache.py`) and provider-side prompt caching (`core/llm.py`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ballast.core.config import Settings

Vector = NDArray[np.float64]

_TOKEN = re.compile(r"[a-z0-9]+")
logger = logging.getLogger(__name__)
_STOPWORDS = frozenset(
    "the a an of to and or in is are be as at by for it its on that this with you your from "
    "can will not but if then than into over more most can may which who whom whose".split()
)


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> Vector: ...


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class HashingEmbedder:
    """Deterministic term-frequency hashing embedder with L2-normalized vectors."""

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim

    @property
    def cache_id(self) -> str:
        return f"hashing:{self.dim}"

    def _bucket(self, token: str) -> int:
        return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim

    def embed(self, text: str) -> Vector:
        vec: Vector = np.zeros(self.dim, dtype=np.float64)
        for token in _tokens(text):
            vec[self._bucket(token)] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_batch(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.vstack([self.embed(t) for t in texts])


class SentenceTransformerEmbedder:
    """Real semantic embeddings via sentence-transformers. torch is imported lazily on first use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    @property
    def cache_id(self) -> str:
        return f"sentence-transformers:{self.model_name}"

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for SentenceTransformerEmbedder; "
                    "install it with: python -m pip install "
                    '"ballast-llm[embeddings] @ git+https://github.com/CaskeyCoding/ballast" '
                    '(or once published: python -m pip install "ballast-llm[embeddings]", '
                    'or from the repository root: python -m pip install -e ".[embeddings]"), '
                    "or set EMBEDDER=hashing to run without it"
                ) from exc

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self._ensure_model().get_sentence_embedding_dimension())

    def embed(self, text: str) -> Vector:
        vec = self._ensure_model().encode([text], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float64)

    def embed_batch(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        mat = self._ensure_model().encode(list(texts), normalize_embeddings=True)
        return np.asarray(mat, dtype=np.float64)


def embedding_cache_key(embedder_id: str, text: str) -> str:
    """Build a content-addressed SHA-256 key from embedder identity and normalized text."""
    normalized = unicodedata.normalize("NFC", text.strip())
    blob = json.dumps(
        {"embedder_id": embedder_id, "text": normalized},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = path.with_name(tmp_name)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class _EmbeddingEntry:
    vector: Vector
    created_at: float


class EmbeddingCache:
    """Thread-safe bounded LRU cache for embedding vectors with atomic disk persistence."""

    def __init__(
        self,
        enabled: bool = True,
        *,
        max_entries: int = 10_000,
        ttl_seconds: float | None = None,
        cache_dir: Path | None = None,
        path: Path | None = None,
        disk_path: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.enabled = enabled
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._store: OrderedDict[str, _EmbeddingEntry] = OrderedDict()
        resolved_path = disk_path if disk_path is not None else path
        if resolved_path is not None:
            self._disk_path: Path | None = resolved_path
        elif cache_dir is not None:
            self._disk_path = cache_dir / "embed_cache.json"
        else:
            self._disk_path = None
        if self.enabled and self._disk_path is not None and self._disk_path.exists():
            self._load_into_store(self._disk_path)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.time,
    ) -> EmbeddingCache:
        """Build a local embedding cache from `Settings` (stored separately from LLM cache)."""
        return cls(
            enabled=settings.cache_enabled,
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
            cache_dir=settings.cache_dir,
            clock=clock,
        )

    def _is_expired(self, entry: _EmbeddingEntry, now: float) -> bool:
        if self.ttl_seconds is None:
            return False
        return (now - entry.created_at) >= self.ttl_seconds

    def _evict_if_needed(self) -> None:
        if self.max_entries <= 0:
            self._store.clear()
            return
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def _load_into_store(self, path: Path) -> None:
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            self._store.clear()
            return
        if not isinstance(raw_data, dict) or raw_data.get("version") != 1:
            self._store.clear()
            return
        now = self._clock()
        try:
            entries = raw_data.get("entries", [])
            if not isinstance(entries, list):
                raise TypeError("entries must be a list")
            for item in entries:
                if not isinstance(item, dict):
                    raise TypeError("invalid embedding cache entry")
                key = str(item["key"])
                created_at = float(item.get("created_at", now))
                raw_vec = item["vector"]
                if not isinstance(raw_vec, list):
                    raise TypeError("embedding vector must be a list")
                vec = np.asarray(raw_vec, dtype=np.float64)
                if vec.ndim != 1:
                    raise ValueError("embedding vector must be 1-D")
                entry = _EmbeddingEntry(vector=vec, created_at=created_at)
                if not self._is_expired(entry, now):
                    self._store[key] = entry
        except (KeyError, TypeError, ValueError):
            self._store.clear()
            return
        self._evict_if_needed()

    def get(self, key: str) -> Vector | None:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if self._is_expired(entry, self._clock()):
                del self._store[key]
                if self._disk_path is not None:
                    self._try_save_locked(self._disk_path)
                return None
            self._store.move_to_end(key)
            return entry.vector.copy()

    def put(self, key: str, vector: Vector) -> None:
        if not self.enabled or self.max_entries <= 0:
            return
        vec = np.asarray(vector, dtype=np.float64).copy()
        with self._lock:
            self._store[key] = _EmbeddingEntry(vector=vec, created_at=self._clock())
            self._store.move_to_end(key)
            self._evict_if_needed()
            if self._disk_path is not None:
                self._try_save_locked(self._disk_path)

    def put_many(self, items: Mapping[str, Vector] | Sequence[tuple[str, Vector]]) -> None:
        """Store multiple embedding vectors and persist to disk at most once."""
        if not self.enabled or self.max_entries <= 0:
            return
        pairs = list(items.items()) if isinstance(items, Mapping) else list(items)
        if not pairs:
            return
        with self._lock:
            now = self._clock()
            for key, vector in pairs:
                vec = np.asarray(vector, dtype=np.float64).copy()
                self._store[key] = _EmbeddingEntry(vector=vec, created_at=now)
                self._store.move_to_end(key)
            self._evict_if_needed()
            if self._disk_path is not None:
                self._try_save_locked(self._disk_path)

    async def aget(self, key: str) -> Vector | None:
        """Async-safe cache lookup."""
        return await asyncio.to_thread(self.get, key)

    async def aput(self, key: str, vector: Vector) -> None:
        """Async-safe cache write."""
        await asyncio.to_thread(self.put, key, vector)

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def _save_locked(self, path: Path) -> None:
        now = self._clock()
        entries = [
            {
                "key": k,
                "created_at": entry.created_at,
                "vector": entry.vector.tolist(),
            }
            for k, entry in self._store.items()
            if not self._is_expired(entry, now)
        ]
        _atomic_write_text(path, json.dumps({"version": 1, "entries": entries}))

    def _try_save_locked(self, path: Path) -> None:
        try:
            self._save_locked(path)
        except OSError as exc:
            logger.warning(
                "could not persist embedding cache to %s (%s); keeping in-memory cache",
                path,
                type(exc).__name__,
            )

    def save(self, path: Path) -> None:
        """Atomically persist cached embedding vectors to disk."""
        with self._lock:
            self._save_locked(path)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        enabled: bool = True,
        max_entries: int = 10_000,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> EmbeddingCache:
        cache = cls(
            enabled=enabled,
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
            clock=clock,
        )
        if enabled and path.exists():
            cache._load_into_store(path)
        return cache


def _embedder_identity(base: Embedder) -> str:
    explicit = getattr(base, "cache_id", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    return f"{type(base).__name__}:{base.dim}"


class CachedEmbedder:
    """An `Embedder` decorator backed by an `EmbeddingCache`."""

    def __init__(
        self,
        base: Embedder,
        cache: EmbeddingCache,
        *,
        embedder_id: str | None = None,
    ) -> None:
        self._base = base
        self._cache = cache
        self.embedder_id = embedder_id or _embedder_identity(base)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def dim(self) -> int:
        return self._base.dim

    def embed(self, text: str) -> Vector:
        key = embedding_cache_key(self.embedder_id, text)
        cached = self._cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            return cached
        with self._lock:
            self.misses += 1
        vec = self._base.embed(text)
        self._cache.put(key, vec)
        return vec

    def embed_batch(self, texts: Sequence[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        results: list[Vector | None] = [None] * len(texts)
        pending_by_key: dict[str, list[int]] = {}
        miss_keys: list[str] = []
        miss_texts: list[str] = []
        for idx, text in enumerate(texts):
            key = embedding_cache_key(self.embedder_id, text)
            cached = self._cache.get(key)
            if cached is not None:
                with self._lock:
                    self.hits += 1
                results[idx] = cached
            elif key in pending_by_key:
                with self._lock:
                    self.hits += 1
                pending_by_key[key].append(idx)
            else:
                pending_by_key[key] = [idx]
                miss_keys.append(key)
                miss_texts.append(text)
        if miss_texts:
            with self._lock:
                self.misses += len(miss_texts)
            batch_fn = getattr(self._base, "embed_batch", None)
            if callable(batch_fn):
                computed = np.asarray(batch_fn(miss_texts), dtype=np.float64)
                vectors = [
                    np.asarray(computed[i], dtype=np.float64) for i in range(len(miss_texts))
                ]
            else:
                vectors = [self._base.embed(t) for t in miss_texts]
            self._cache.put_many(list(zip(miss_keys, vectors, strict=True)))
            for key, vec in zip(miss_keys, vectors, strict=True):
                for idx in pending_by_key[key]:
                    results[idx] = vec.copy()
        return np.vstack([v for v in results if v is not None])

    async def aembed(self, text: str) -> Vector:
        """Async-safe cached embedding."""
        return await asyncio.to_thread(self.embed, text)


def get_embedder(
    name: str = "sentence-transformers",
    *,
    model_name: str = "all-MiniLM-L6-v2",
    cache: EmbeddingCache | None = None,
    settings: Settings | None = None,
) -> Embedder:
    """Factory: pick the embedder backend by name. `hashing` needs no torch."""
    base: Embedder
    if name == "hashing":
        base = HashingEmbedder()
    elif name in ("sentence-transformers", "st"):
        base = SentenceTransformerEmbedder(model_name=model_name)
    else:
        raise ValueError(f"unknown embedder {name!r}; use 'sentence-transformers' or 'hashing'")
    resolved_cache = cache
    if (
        resolved_cache is None
        and settings is not None
        and settings.cache_enabled
        and not isinstance(base, HashingEmbedder)
    ):
        resolved_cache = EmbeddingCache.from_settings(settings)
    if resolved_cache is not None and resolved_cache.enabled:
        return CachedEmbedder(base, resolved_cache)
    return base
