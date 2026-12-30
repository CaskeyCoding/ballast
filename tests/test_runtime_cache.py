"""Offline tests for local runtime LLM response cache and local embedding cache.

Verifies semantic keying, $0.00 marginal spend on cache hits in CostMeter/Trace, non-caching of
unusable/error/partial replies, bounded LRU + TTL, thread/async safety, and atomic disk persistence
with strict separation between LLM cache (llm_cache.json) and embedding cache (embed_cache.json).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from ballast.core.cache import CachingClient, ResponseCache
from ballast.core.config import Settings
from ballast.core.cost import CostMeter, cost_usd
from ballast.core.embed import (
    CachedEmbedder,
    EmbeddingCache,
    HashingEmbedder,
    get_embedder,
)
from ballast.core.llm import (
    ClaudeClient,
    LLMError,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
)
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import MeteredClient, Trace


class _SchemaA(BaseModel):
    answer: str


class _SchemaB(BaseModel):
    answer: str
    confidence: float


# --- 1. Cache hit returns identical response at $0.00 marginal spend ----------------------------


def test_metered_wrapping_caching_client_bills_zero_marginal_cost_on_hit() -> None:
    model = "claude-sonnet-5-5"
    base = FakeLLMClient(["grounded answer"])
    cache = ResponseCache()
    caching = CachingClient(base, cache, provider="anthropic")
    meter, trace = CostMeter(cap_usd=1.0), Trace("cache-hit-outer-meter")
    client = MeteredClient(caching, meter, trace)
    msgs = [{"role": "user", "content": "What is compounding?"}]

    first = client.complete(msgs, model=model, system="sys")
    spent_after_first = meter.spent_usd
    assert spent_after_first == pytest.approx(
        cost_usd(model, first.input_tokens, first.output_tokens)
    )
    assert spent_after_first > 0.0
    assert first.cached is False

    second = client.complete(msgs, model=model, system="sys")
    assert second == first
    assert second.cached is True
    assert caching.hits == 1 and caching.misses == 1
    assert len(base.calls) == 1
    assert meter.spent_usd == pytest.approx(spent_after_first)
    assert len(trace.calls) == 2
    assert trace.calls[0].cached is False
    assert trace.calls[0].cost_usd == pytest.approx(spent_after_first)
    assert trace.calls[1].cached is True
    assert trace.calls[1].cost_usd == 0.0
    assert trace.calls[1].input_tokens == first.input_tokens
    assert trace.calls[1].output_tokens == first.output_tokens


def test_caching_wrapping_metered_client_records_zero_marginal_cost_hit_on_trace() -> None:
    model = "claude-sonnet-5-5"
    base = FakeLLMClient(["grounded answer"])
    meter, trace = CostMeter(cap_usd=1.0), Trace("cache-hit-inner-meter")
    metered = MeteredClient(base, meter, trace)
    client = CachingClient(metered, ResponseCache(), provider="anthropic")
    msgs = [{"role": "user", "content": "What is diversification?"}]

    first = client.complete(msgs, model=model)
    spent_after_first = meter.spent_usd
    second = client.complete(msgs, model=model)

    assert second == first
    assert second.cached is True
    assert meter.spent_usd == pytest.approx(spent_after_first)
    assert len(trace.calls) == 2
    assert trace.calls[1].cached is True
    assert trace.calls[1].cost_usd == 0.0


# --- 2. Semantic cache key misses ---------------------------------------------------------------


def test_semantic_key_misses_on_provider_model_system_temperature_max_tokens_and_schema() -> None:
    cache = ResponseCache()
    base = FakeLLMClient([f"reply-{i}" for i in range(10)])
    client = CachingClient(base, cache, provider="anthropic")
    msgs = [{"role": "user", "content": "hello"}]

    r_base = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaA,
    )
    # Identical call hits.
    r_hit = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaA,
    )
    assert r_hit.text == r_base.text
    assert client.hits == 1

    # Each semantic determinant change must miss.
    r_model = client.complete(
        msgs,
        model="claude-haiku-4-5-20251001",
        system="sys-a",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaA,
    )
    r_system = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-b",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaA,
    )
    r_temp = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.5,
        max_tokens=100,
        structured_schema=_SchemaA,
    )
    r_max = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.0,
        max_tokens=200,
        structured_schema=_SchemaA,
    )
    r_schema = client.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaB,
    )
    other_provider = CachingClient(base, cache, provider="openai")
    r_provider = other_provider.complete(
        msgs,
        model="claude-sonnet-4-6",
        system="sys-a",
        temperature=0.0,
        max_tokens=100,
        structured_schema=_SchemaA,
    )

    texts = {
        r_base.text,
        r_model.text,
        r_system.text,
        r_temp.text,
        r_max.text,
        r_schema.text,
        r_provider.text,
    }
    assert len(texts) == 7
    assert client.misses == 6
    assert other_provider.misses == 1


# --- 3. Refusals, cutoffs, empty replies, errors, and partial streams NEVER cached --------------


@pytest.mark.parametrize(
    ("text", "stop_reason", "expected_exc"),
    [
        ("I cannot help with that.", "refusal", LLMRefusal),
        ("cut off mid sent", "max_tokens", LLMIncomplete),
        ("   \n", "end_turn", LLMIncomplete),
        ("", None, LLMIncomplete),
    ],
)
def test_refusals_cutoffs_and_empty_replies_are_never_cached(
    text: str, stop_reason: str | None, expected_exc: type[Exception]
) -> None:
    calls = 0

    def _create(**_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(text=text)] if text else [],
            model="claude-sonnet-5-5",
            usage=SimpleNamespace(input_tokens=50, output_tokens=20),
            stop_reason=stop_reason,
        )

    sdk = SimpleNamespace(messages=SimpleNamespace(create=_create))
    claude = ClaudeClient("fake-key", client_factory=lambda _k: sdk, max_retries=0)
    cache = ResponseCache()
    client = CachingClient(claude, cache)
    msgs = [{"role": "user", "content": "test"}]

    for _ in range(2):
        with pytest.raises(expected_exc):
            client.complete(msgs, model="claude-sonnet-5-5")

    assert calls == 2
    assert len(cache) == 0


def test_direct_unusable_response_and_errors_are_never_cached() -> None:
    cache = ResponseCache()
    for bad in (
        LLMResponse("no", "m", 10, 5, stop_reason="refusal"),
        LLMResponse("half", "m", 10, 5, stop_reason="max_tokens"),
        LLMResponse("   ", "m", 10, 5, stop_reason="end_turn"),
    ):
        cache.put("k", bad)
        assert cache.get("k") is None
    assert len(cache) == 0

    class _BoomClient:
        def complete(self, *_args: Any, **_kwargs: Any) -> LLMResponse:
            raise LLMError("boom")

    client = CachingClient(_BoomClient(), cache)
    with pytest.raises(LLMError):
        client.complete([{"role": "user", "content": "q"}], model="m")
    assert len(cache) == 0


def test_partial_interrupted_streams_are_never_cached() -> None:
    model = "claude-sonnet-5-5"
    stream_starts = 0

    class _FailingStream:
        def __init__(self, fail_second: bool) -> None:
            self._fail_second = fail_second
            self.text_stream = self._iter()

        def _iter(self) -> Iterator[str]:
            yield "part1 "
            if self._fail_second:
                raise ConnectionError("reset")
            yield "part2"

        @property
        def current_message_snapshot(self) -> Any:
            return SimpleNamespace(
                content=[],
                model=model,
                usage=SimpleNamespace(input_tokens=10, output_tokens=2),
            )

        def get_final_message(self) -> Any:
            return SimpleNamespace(
                content=[SimpleNamespace(text="part1 part2")],
                model=model,
                usage=SimpleNamespace(input_tokens=10, output_tokens=4),
                stop_reason="end_turn",
            )

    modes = iter([False, True, False])

    @contextmanager
    def _sdk_stream(**_kwargs: Any) -> Iterator[_FailingStream]:
        nonlocal stream_starts
        stream_starts += 1
        yield _FailingStream(next(modes))

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=_sdk_stream))
    claude = ClaudeClient("fake-key", client_factory=lambda _k: sdk)
    cache = ResponseCache()
    client = CachingClient(claude, cache)
    msgs = [{"role": "user", "content": "stream me"}]

    # 1. Early close (GeneratorExit) -> never cached.
    gen1 = client.stream(msgs, model=model)
    assert next(gen1) == "part1 "
    gen1.close()
    assert len(cache) == 0

    # 2. Mid-stream error -> never cached.
    gen2 = client.stream(msgs, model=model)
    assert next(gen2) == "part1 "
    with pytest.raises(LLMError):
        next(gen2)
    assert len(cache) == 0

    # 3. Completed stream -> cached, and 4th stream serves from cache with no new SDK start.
    assert "".join(client.stream(msgs, model=model)) == "part1 part2"
    assert len(cache) == 1
    assert stream_starts == 3

    assert "".join(client.stream(msgs, model=model)) == "part1 part2"
    assert stream_starts == 3
    assert client.hits == 1


# --- 4. Bounded LRU eviction, TTL expiry, thread safety, async safety, disk reopen --------------


def test_response_cache_bounded_lru_and_ttl() -> None:
    now = [100.0]
    cache = ResponseCache(max_entries=2, ttl_seconds=10.0, clock=lambda: now[0])
    r_a = LLMResponse("a", "m", 1, 1, "end_turn")
    r_b = LLMResponse("b", "m", 1, 1, "end_turn")
    r_c = LLMResponse("c", "m", 1, 1, "end_turn")

    cache.put("a", r_a)
    cache.put("b", r_b)
    # Touch "a" so "b" becomes least recently used.
    assert cache.get("a") == r_a
    cache.put("c", r_c)

    assert len(cache) == 2
    assert cache.get("b") is None  # evicted
    assert cache.get("a") == r_a
    assert cache.get("c") == r_c

    # Advance clock past TTL -> both expire.
    now[0] = 111.0
    assert cache.get("a") is None
    assert cache.get("c") is None


def test_response_cache_atomic_disk_persistence_across_reopen(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        cache_enabled=True,
        cache_dir=tmp_path,
        cache_max_entries=16,
    )  # type: ignore[call-arg]
    assert Settings(_env_file=None).cache_enabled is False  # type: ignore[call-arg]

    c1 = CachingClient(FakeLLMClient(["persisted reply"]), ResponseCache.from_settings(settings))
    msgs = [{"role": "user", "content": "persist me"}]
    first = c1.complete(msgs, model="claude-sonnet-5-5")
    assert (tmp_path / "llm_cache.json").is_file()
    assert not list(tmp_path.glob("*.tmp"))

    # Reopen from disk with an empty FakeLLMClient -> must serve from disk without calling base.
    c2 = CachingClient(FakeLLMClient([]), ResponseCache.from_settings(settings))
    second = c2.complete(msgs, model="claude-sonnet-5-5")
    assert second == first
    assert second.cached is True
    assert c2.hits == 1 and c2.misses == 0


def test_thread_and_async_safety_for_response_and_embedding_caches(tmp_path: Path) -> None:
    resp_cache = ResponseCache(cache_dir=tmp_path, max_entries=64)
    base_llm = FakeLLMClient(default="concurrent-ok")
    llm_client = CachingClient(base_llm, resp_cache, provider="fake")

    emb_cache = EmbeddingCache(cache_dir=tmp_path, max_entries=64)
    emb = CachedEmbedder(HashingEmbedder(dim=128), emb_cache)

    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for j in range(5):
                q = f"question-{j}"
                resp = llm_client.complete([{"role": "user", "content": q}], model="m")
                assert resp.text == "concurrent-ok"
                vec = emb.embed(f"doc-{j}")
                assert vec.shape == (128,)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []

    # Async safety via acomplete / aget / aput / aembed.
    async def _run_async() -> None:
        resps = await asyncio.gather(
            *[
                llm_client.acomplete([{"role": "user", "content": f"async-{i % 3}"}], model="m")
                for i in range(9)
            ]
        )
        assert all(r.text == "concurrent-ok" for r in resps)
        vecs = await asyncio.gather(*[emb.aembed(f"async-doc-{i % 3}") for i in range(9)])
        assert all(v.shape == (128,) for v in vecs)
        assert await resp_cache.aget("missing-key") is None
        assert await emb_cache.aget("missing-key") is None

    asyncio.run(_run_async())
    assert (tmp_path / "llm_cache.json").is_file()
    assert (tmp_path / "embed_cache.json").is_file()
    assert not list(tmp_path.glob("*.tmp"))


# --- 5. Local embedding cache: separate store, LRU, TTL, identity, disk reopen ------------------


class _CountingEmbedder:
    def __init__(self, dim: int = 64, cache_id: str = "counting:64") -> None:
        self._inner = HashingEmbedder(dim=dim)
        self.dim = dim
        self.cache_id = cache_id
        self.calls = 0

    def embed(self, text: str) -> Any:
        self.calls += 1
        return self._inner.embed(text)


def test_embedding_cache_reopen_lru_ttl_and_embedder_identity(tmp_path: Path) -> None:
    now = [50.0]
    cache_path = tmp_path / "embed_cache.json"
    c1 = EmbeddingCache(path=cache_path, max_entries=2, ttl_seconds=30.0, clock=lambda: now[0])
    base1 = _CountingEmbedder(dim=64, cache_id="hashing:64")
    emb1 = CachedEmbedder(base1, c1)

    v1 = emb1.embed("  compound interest  ")
    # Normalized whitespace hits cache with zero extra embedder calls.
    v1_again = emb1.embed("compound interest")
    assert np.allclose(v1, v1_again)
    assert base1.calls == 1
    assert emb1.hits == 1 and emb1.misses == 1

    # Populate a second entry, touch first so second is LRU, then add third -> second evicted.
    emb1.embed("diversification")
    assert np.allclose(emb1.embed("compound interest"), v1)
    emb1.embed("expense ratio")
    assert len(c1) == 2

    # Reopen from atomic disk store with a fresh counting embedder -> hits without calling base.
    c2 = EmbeddingCache(path=cache_path, max_entries=2, ttl_seconds=30.0, clock=lambda: now[0])
    base2 = _CountingEmbedder(dim=64, cache_id="hashing:64")
    emb2 = CachedEmbedder(base2, c2)
    v1_reopened = emb2.embed("compound interest")
    assert np.allclose(v1_reopened, v1)
    assert base2.calls == 0
    assert emb2.hits == 1

    # Different embedder identity misses even for the exact same text.
    base_other = _CountingEmbedder(dim=64, cache_id="other-model:64")
    emb_other = CachedEmbedder(base_other, c2)
    emb_other.embed("compound interest")
    assert base_other.calls == 1

    # Advancing clock past TTL expires entries.
    now[0] = 85.0
    c3 = EmbeddingCache(path=cache_path, max_entries=2, ttl_seconds=30.0, clock=lambda: now[0])
    assert len(c3) == 0


def test_get_embedder_wraps_when_cache_enabled_and_stays_raw_when_disabled(
    tmp_path: Path,
) -> None:
    disabled = EmbeddingCache(enabled=False, cache_dir=tmp_path)
    raw = get_embedder("hashing", cache=disabled)
    assert isinstance(raw, HashingEmbedder)

    settings = Settings(_env_file=None, cache_enabled=True, cache_dir=tmp_path)  # type: ignore[call-arg]
    enabled = EmbeddingCache.from_settings(settings)
    wrapped = get_embedder("hashing", cache=enabled)
    assert isinstance(wrapped, CachedEmbedder)
    mat = wrapped.embed_batch(["alpha beta", "gamma delta", "alpha beta"])
    assert mat.shape == (3, 4096)
    assert np.allclose(mat[0], mat[2])
    assert wrapped.misses == 2 and wrapped.hits == 1
