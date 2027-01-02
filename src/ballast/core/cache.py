"""Local runtime LLM response cache: thread-safe, async-safe, bounded LRU + atomic disk store.

This module implements local runtime response caching, strictly separate from provider-side
Anthropic prompt caching (`core/llm.py`) and local embedding caching (`core/embed.py`).

`CachingClient` wraps any `LLMClient`: identical requests (matching provider, model, system,
messages, temperature, max_tokens, and optional structured_schema) return a stored response with
`cached=True` instead of re-billing the API. Unusable replies (refusals, cut-offs, empty text),
errors, and partial interrupted streams are never cached.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ballast.core.llm import (
    DEFAULT_MAX_TOKENS,
    LLMError,
    LLMResponse,
    Message,
    StreamingClient,
)

if TYPE_CHECKING:
    from ballast.core.config import Settings
    from ballast.core.trace import Trace

_FINISHED_STOP_REASONS = frozenset({None, "end_turn", "stop_sequence", "STOP", "completed"})
logger = logging.getLogger(__name__)

ResponseValidator = Callable[[LLMResponse], Any]
_RESPONSE_VALIDATORS: ContextVar[tuple[ResponseValidator, ...]] = ContextVar(
    "ballast_response_validators", default=()
)


@contextmanager
def response_validation(validator: ResponseValidator | None) -> Iterator[None]:
    """Attach a response validator checked before `CachingClient` stores a reply.

    Validators stack when nested; passing `None` temporarily clears active validators within the
    block. Previous validators are always restored in `finally`.
    """
    if validator is None:
        token = _RESPONSE_VALIDATORS.set(())
    else:
        token = _RESPONSE_VALIDATORS.set((*_RESPONSE_VALIDATORS.get(), validator))
    try:
        yield
    finally:
        _RESPONSE_VALIDATORS.reset(token)


def _passes_response_validation(resp: LLMResponse) -> bool:
    for validator in _RESPONSE_VALIDATORS.get():
        try:
            ok = validator(resp)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False
        if ok is False:
            return False
    return True


def is_cacheable_response(resp: LLMResponse) -> bool:
    """Return True only for finished, non-empty, non-refusal responses."""
    if resp.stop_reason == "refusal":
        return False
    if resp.stop_reason not in _FINISHED_STOP_REASONS:
        return False
    return bool(resp.text.strip())


def _normalize_schema(structured_schema: Any) -> Any:
    if structured_schema is None:
        return None
    schema_fn = getattr(structured_schema, "model_json_schema", None)
    if callable(schema_fn):
        return schema_fn()
    if isinstance(structured_schema, dict | list | str | int | float | bool):
        return structured_schema
    return str(structured_schema)


def cache_key(
    *,
    provider: str,
    model: str,
    messages: Sequence[Message],
    system: str | None,
    max_tokens: int,
    temperature: float,
    structured_schema: Any = None,
) -> str:
    """Build a content-addressed SHA-256 key over all semantic completion determinants."""
    payload = {
        "provider": provider,
        "model": model,
        "system": system,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "structured_schema": _normalize_schema(structured_schema),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _key(
    model: str,
    messages: Sequence[Message],
    system: str | None,
    max_tokens: int,
    temperature: float,
    *,
    provider: str = "default",
    structured_schema: Any = None,
) -> str:
    return cache_key(
        provider=provider,
        model=model,
        messages=messages,
        system=system,
        max_tokens=max_tokens,
        temperature=temperature,
        structured_schema=structured_schema,
    )


@dataclass(frozen=True)
class _CacheEntry:
    response: LLMResponse
    created_at: float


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


def _serialize_response(resp: LLMResponse) -> dict[str, Any]:
    return {
        "text": resp.text,
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "stop_reason": resp.stop_reason,
        "cached_input_tokens": resp.cached_input_tokens,
        "cache_write_tokens": resp.cache_write_tokens,
        "cache_creation_input_tokens": resp.cache_creation_input_tokens,
        "cache_read_input_tokens": resp.cache_read_input_tokens,
    }


def _deserialize_response(raw: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        text=str(raw["text"]),
        model=str(raw["model"]),
        input_tokens=int(raw["input_tokens"]),
        output_tokens=int(raw["output_tokens"]),
        stop_reason=raw.get("stop_reason"),
        cached_input_tokens=int(raw.get("cached_input_tokens", 0) or 0),
        cache_write_tokens=int(raw.get("cache_write_tokens", 0) or 0),
        cache_creation_input_tokens=int(raw.get("cache_creation_input_tokens", 0) or 0),
        cache_read_input_tokens=int(raw.get("cache_read_input_tokens", 0) or 0),
        cached=False,
    )


class ResponseCache:
    """Thread-safe bounded LRU completion store with optional TTL and atomic disk persistence."""

    def __init__(
        self,
        enabled: bool = True,
        *,
        max_entries: int = 1024,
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
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        resolved_path = disk_path if disk_path is not None else path
        if resolved_path is not None:
            self._disk_path: Path | None = resolved_path
        elif cache_dir is not None:
            self._disk_path = cache_dir / "llm_cache.json"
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
    ) -> ResponseCache:
        """Build a local runtime LLM response cache from `Settings`."""
        return cls(
            enabled=settings.cache_enabled,
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
            cache_dir=settings.cache_dir,
            clock=clock,
        )

    def _is_expired(self, entry: _CacheEntry, now: float) -> bool:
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
        if not isinstance(raw_data, dict):
            self._store.clear()
            return
        now = self._clock()
        try:
            if raw_data.get("version") == 2:
                entries = raw_data.get("entries", [])
                if not isinstance(entries, list):
                    raise TypeError("entries must be a list")
                for item in entries:
                    if not isinstance(item, dict) or not isinstance(item.get("response"), dict):
                        raise TypeError("invalid cache entry")
                    key = str(item["key"])
                    created_at = float(item.get("created_at", now))
                    resp = _deserialize_response(item["response"])
                    entry = _CacheEntry(response=resp, created_at=created_at)
                    if not self._is_expired(entry, now) and is_cacheable_response(resp):
                        self._store[key] = entry
            else:
                # Backward-compatible v1 format: {key: {text, model, ...}}
                for key, payload in raw_data.items():
                    if not isinstance(payload, dict):
                        raise TypeError("invalid v1 cache payload")
                    resp = _deserialize_response(payload)
                    entry = _CacheEntry(response=resp, created_at=now)
                    if is_cacheable_response(resp):
                        self._store[str(key)] = entry
        except (KeyError, TypeError, ValueError):
            self._store.clear()
            return
        self._evict_if_needed()

    def get(self, key: str) -> LLMResponse | None:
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
            return replace(entry.response, cached=True)

    def put(self, key: str, resp: LLMResponse) -> None:
        if not self.enabled or self.max_entries <= 0:
            return
        if not is_cacheable_response(resp):
            return
        stored = replace(resp, raw=None, cached=False)
        with self._lock:
            self._store[key] = _CacheEntry(response=stored, created_at=self._clock())
            self._store.move_to_end(key)
            self._evict_if_needed()
            if self._disk_path is not None:
                self._try_save_locked(self._disk_path)

    async def aget(self, key: str) -> LLMResponse | None:
        """Async-safe cache lookup."""
        return await asyncio.to_thread(self.get, key)

    async def aput(self, key: str, resp: LLMResponse) -> None:
        """Async-safe cache write."""
        await asyncio.to_thread(self.put, key, resp)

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
                "response": _serialize_response(entry.response),
            }
            for k, entry in self._store.items()
            if not self._is_expired(entry, now)
        ]
        _atomic_write_text(path, json.dumps({"version": 2, "entries": entries}))

    def _try_save_locked(self, path: Path) -> None:
        try:
            self._save_locked(path)
        except OSError as exc:
            logger.warning(
                "could not persist response cache to %s (%s); keeping in-memory cache",
                path,
                type(exc).__name__,
            )

    def save(self, path: Path) -> None:
        """Atomically persist the cache so a later run reuses identical responses."""
        with self._lock:
            self._save_locked(path)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        enabled: bool = True,
        max_entries: int = 1024,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> ResponseCache:
        cache = cls(
            enabled=enabled,
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
            clock=clock,
        )
        if enabled and path.exists():
            cache._load_into_store(path)
        return cache


_KNOWN_PROVIDER_CLASSES: dict[str, str] = {
    "ClaudeClient": "anthropic",
    "OpenAIClient": "openai",
    "GeminiLLMClient": "gemini",
}


def _infer_provider(base: object) -> str:
    direct = getattr(base, "provider", None)
    if isinstance(direct, str) and direct:
        return direct
    direct_name = type(base).__name__
    if direct_name in _KNOWN_PROVIDER_CLASSES:
        return _KNOWN_PROVIDER_CLASSES[direct_name]
    inner = getattr(base, "_base", None)
    if inner is not None:
        nested = getattr(inner, "provider", None)
        if isinstance(nested, str) and nested:
            return nested
        inner_name = type(inner).__name__
        return _KNOWN_PROVIDER_CLASSES.get(inner_name, inner_name)
    return direct_name


class CachingClient:
    """An `LLMClient` decorator that serves identical requests from a `ResponseCache`."""

    @staticmethod
    def _infer_provider(client: object) -> str:
        return _infer_provider(client)

    def __init__(
        self,
        base: object,
        cache: ResponseCache,
        *,
        provider: str | None = None,
        trace: Trace | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._base = base
        self._cache = cache
        self.provider = provider or self._infer_provider(base)
        self._trace = trace
        self._clock = clock
        self._lock = threading.Lock()
        self.misses = 0
        self.hits = 0

    def _target_trace(self) -> Trace | None:
        if self._trace is not None:
            return self._trace
        from ballast.core.trace import MeteredClient

        if isinstance(self._base, MeteredClient):
            return self._base._trace
        return None

    def _record_cache_hit(self, resp: LLMResponse, latency_s: float) -> None:
        target = self._target_trace()
        if target is None:
            return
        from ballast.core.trace import LLMCall

        target.record_call(
            LLMCall(
                model=resp.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=0.0,
                latency_s=latency_s,
                cached_input_tokens=resp.cached_input_tokens,
                cache_write_tokens=resp.cache_write_tokens,
                cache_creation_input_tokens=resp.cache_creation_input_tokens,
                cache_read_input_tokens=resp.cache_read_input_tokens,
                cached=True,
            )
        )

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        structured_schema: Any = None,
    ) -> LLMResponse:
        key = cache_key(
            provider=self.provider,
            model=model,
            messages=messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            structured_schema=structured_schema,
        )
        start = self._clock()
        cached = self._cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            self._record_cache_hit(cached, self._clock() - start)
            return cached
        with self._lock:
            self.misses += 1
        resp: LLMResponse = self._base.complete(  # type: ignore[attr-defined]
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if is_cacheable_response(resp) and _passes_response_validation(resp):
            self._cache.put(key, resp)
        return resp

    async def acomplete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        structured_schema: Any = None,
    ) -> LLMResponse:
        """Async-safe cached completion."""
        return await asyncio.to_thread(
            self.complete,
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            structured_schema=structured_schema,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        structured_schema: Any = None,
    ) -> Generator[str, None, LLMResponse]:
        """Serve cached completions or stream through without ever caching interrupted streams."""
        key = cache_key(
            provider=self.provider,
            model=model,
            messages=messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            structured_schema=structured_schema,
        )
        start = self._clock()
        cached = self._cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            self._record_cache_hit(cached, self._clock() - start)
            if cached.text:
                yield cached.text
            return cached

        if not isinstance(self._base, StreamingClient):
            raise LLMError("base client does not support streaming")
        with self._lock:
            self.misses += 1
        inner = self._base.stream(
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        while True:
            try:
                chunk = next(inner)
            except StopIteration as finished:
                resp: LLMResponse = finished.value
                break
            try:
                yield chunk
            except BaseException as exc:
                # Propagate caller close/interrupt to inner stream; never cache partial streams.
                try:
                    inner.throw(exc)
                except StopIteration:
                    pass
                raise
        if is_cacheable_response(resp) and _passes_response_validation(resp):
            self._cache.put(key, resp)
        return resp
