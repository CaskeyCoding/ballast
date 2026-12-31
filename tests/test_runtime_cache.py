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


# --- 6. Multi-provider stop-reason caching, provider separation, and exclusions -----------------


class _StopReasonClient:
    """Minimal LLMClient + StreamingClient stub returning a fixed stop_reason and counting calls."""

    def __init__(
        self,
        *,
        provider: str,
        stop_reason: str | None,
        text: str = "verified answer",
        exc: BaseException | None = None,
        interrupt_stream: bool = False,
    ) -> None:
        self.provider = provider
        self._stop_reason = stop_reason
        self._text = text
        self._exc = exc
        self._interrupt_stream = interrupt_stream
        self.calls = 0

    def complete(
        self,
        messages: Any,
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return LLMResponse(
            text=f"{self._text}-{self.calls}",
            model=model,
            input_tokens=120,
            output_tokens=40,
            stop_reason=self._stop_reason,
        )

    def stream(
        self,
        messages: Any,
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> Any:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        resp = LLMResponse(
            text=f"{self._text}-{self.calls}",
            model=model,
            input_tokens=120,
            output_tokens=40,
            stop_reason=self._stop_reason,
        )
        yield resp.text[:4]
        if self._interrupt_stream:
            raise LLMError("stream interrupted")
        yield resp.text[4:]
        return resp


def _drain_stream(gen: Any) -> tuple[str, LLMResponse]:
    chunks: list[str] = []
    while True:
        try:
            chunks.append(next(gen))
        except StopIteration as done:
            return "".join(chunks), done.value


@pytest.mark.parametrize(
    ("provider", "model", "stop_reason"),
    [
        ("gemini", "gemini-2.5-flash", "STOP"),
        ("openai", "gpt-5.4-mini", "completed"),
        ("anthropic", "claude-sonnet-5-5", None),
        ("anthropic", "claude-sonnet-5-5", "end_turn"),
        ("anthropic", "claude-sonnet-5-5", "stop_sequence"),
    ],
)
def test_finished_stop_reasons_cached_with_zero_marginal_cost(
    provider: str, model: str, stop_reason: str | None
) -> None:
    base = _StopReasonClient(provider=provider, stop_reason=stop_reason)
    cache = ResponseCache()
    caching = CachingClient(base, cache, provider=provider)
    meter, trace = CostMeter(cap_usd=1.0), Trace(f"cache-{provider}")
    client = MeteredClient(caching, meter, trace)
    msgs = [{"role": "user", "content": "Explain rebalancing"}]

    resp1 = client.complete(msgs, model=model, system="be concise")
    spent_after_first = meter.spent_usd
    assert spent_after_first > 0.0
    assert resp1.cached is False
    assert base.calls == 1

    resp2 = client.complete(msgs, model=model, system="be concise")
    assert resp2 == resp1
    assert resp2.cached is True
    assert caching.hits == 1
    assert caching.misses == 1
    assert base.calls == 1
    assert meter.spent_usd == pytest.approx(spent_after_first)
    assert trace.calls[1].cached is True
    assert trace.calls[1].cost_usd == 0.0


def test_gemini_stop_stream_cached_with_zero_second_provider_call() -> None:
    base = _StopReasonClient(provider="gemini", stop_reason="STOP", text="streamed gemini")
    cache = ResponseCache()
    caching = CachingClient(base, cache, provider="gemini")
    meter, trace = CostMeter(cap_usd=1.0), Trace("gemini-stream-cache")
    client = MeteredClient(caching, meter, trace)
    msgs = [{"role": "user", "content": "Explain indexing"}]

    text1, resp1 = _drain_stream(client.stream(msgs, model="gemini-2.5-flash"))
    spent_after_first = meter.spent_usd
    assert text1 == "streamed gemini-1"
    assert resp1.cached is False
    assert base.calls == 1

    text2, resp2 = _drain_stream(client.stream(msgs, model="gemini-2.5-flash"))
    assert text2 == text1
    assert resp2 == resp1
    assert resp2.cached is True
    assert caching.hits == 1
    assert caching.misses == 1
    assert base.calls == 1
    assert meter.spent_usd == pytest.approx(spent_after_first)
    assert trace.calls[1].cached is True
    assert trace.calls[1].cost_usd == 0.0


def test_provider_separation_creates_distinct_entries_with_zero_cross_hits() -> None:
    cache = ResponseCache()
    msgs = [{"role": "user", "content": "Same prompt across providers"}]
    clients = {
        "anthropic": (
            _StopReasonClient(provider="anthropic", stop_reason="end_turn", text="anth"),
            "end_turn",
        ),
        "gemini": (
            _StopReasonClient(provider="gemini", stop_reason="STOP", text="gem"),
            "STOP",
        ),
        "openai": (
            _StopReasonClient(provider="openai", stop_reason="completed", text="oai"),
            "completed",
        ),
    }
    wrapped = {
        name: CachingClient(base, cache, provider=name) for name, (base, _sr) in clients.items()
    }

    first_replies = {
        name: w.complete(msgs, model="shared-model", system="shared-sys", temperature=0.0)
        for name, w in wrapped.items()
    }
    assert len(cache) == 3
    assert len({r.text for r in first_replies.values()}) == 3
    for name, w in wrapped.items():
        assert w.misses == 1 and w.hits == 0
        assert clients[name][0].calls == 1

    # Second call per provider hits its own entry without crossing providers.
    for name, w in wrapped.items():
        second = w.complete(msgs, model="shared-model", system="shared-sys", temperature=0.0)
        assert second == first_replies[name]
        assert second.cached is True
        assert w.hits == 1
        assert clients[name][0].calls == 1


@pytest.mark.parametrize(
    ("provider", "stop_reason"),
    [
        ("anthropic", "max_tokens"),
        ("gemini", "MAX_TOKENS"),
        ("openai", "max_output_tokens"),
        ("anthropic", "model_context_window_exceeded"),
        ("anthropic", "refusal"),
        ("gemini", "SAFETY"),
        ("gemini", "RECITATION"),
        ("gemini", "PROHIBITED_CONTENT"),
        ("gemini", "BLOCKLIST"),
        ("openai", "content_filter"),
    ],
)
def test_incomplete_and_refused_stop_reasons_excluded_across_providers(
    provider: str, stop_reason: str
) -> None:
    base = _StopReasonClient(provider=provider, stop_reason=stop_reason, text="unusable")
    cache = ResponseCache()
    client = CachingClient(base, cache, provider=provider)
    msgs = [{"role": "user", "content": "q"}]

    r1 = client.complete(msgs, model="m")
    r2 = client.complete(msgs, model="m")
    assert r1.text != r2.text
    assert len(cache) == 0
    assert base.calls == 2
    assert client.hits == 0 and client.misses == 2


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("empty_text", {"stop_reason": "STOP", "text": ""}),
        ("whitespace_text", {"stop_reason": "completed", "text": "   \t\n"}),
        ("llm_error", {"stop_reason": "STOP", "exc": LLMError("boom")}),
        ("llm_incomplete", {"stop_reason": "MAX_TOKENS", "exc": LLMIncomplete("cut off")}),
        ("llm_refusal", {"stop_reason": "SAFETY", "exc": LLMRefusal("blocked")}),
    ],
)
def test_empty_text_errors_and_interrupted_streams_remain_excluded(
    label: str, kwargs: dict[str, Any]
) -> None:
    cache = ResponseCache()
    msgs = [{"role": "user", "content": label}]

    if "exc" in kwargs:
        base = _StopReasonClient(provider="gemini", **kwargs)
        client = CachingClient(base, cache, provider="gemini")
        for _ in range(2):
            with pytest.raises(type(kwargs["exc"])):
                client.complete(msgs, model="m")
        assert len(cache) == 0
        assert base.calls == 2
    else:
        # Stub that returns exact empty/whitespace text without call suffix.
        class _BlankClient:
            def __init__(self, text: str, stop_reason: str) -> None:
                self.calls = 0
                self._text = text
                self._stop_reason = stop_reason

            def complete(self, *_args: Any, model: str, **_kw: Any) -> LLMResponse:
                self.calls += 1
                return LLMResponse(self._text, model, 10, 0, self._stop_reason)

        blank = _BlankClient(kwargs["text"], kwargs["stop_reason"])
        client = CachingClient(blank, cache, provider="openai")
        client.complete(msgs, model="m")
        client.complete(msgs, model="m")
        assert len(cache) == 0
        assert blank.calls == 2

    # Interrupted/errored stream is never cached.
    interrupted = _StopReasonClient(
        provider="gemini", stop_reason="STOP", text="half", interrupt_stream=True
    )
    stream_client = CachingClient(interrupted, cache, provider="gemini")
    for _ in range(2):
        gen = stream_client.stream(msgs, model="gemini-2.5-flash")
        assert next(gen) == "half"
        with pytest.raises(LLMError, match="stream interrupted"):
            next(gen)
    assert len(cache) == 0
    assert interrupted.calls == 2


# --- 7. Provider inference and corrupt/disabled disk cache handling -----------------------------


def test_infer_provider_maps_known_client_class_names_without_provider_attr() -> None:
    class OpenAIClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, *_args: Any, model: str, **_kw: Any) -> LLMResponse:
            self.calls += 1
            return LLMResponse(f"oai-{self.calls}", model, 10, 5, "completed")

    class GeminiLLMClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, *_args: Any, model: str, **_kw: Any) -> LLMResponse:
            self.calls += 1
            return LLMResponse(f"gem-{self.calls}", model, 10, 5, "STOP")

    cache = ResponseCache()
    msgs = [{"role": "user", "content": "same prompt"}]

    oai_base = OpenAIClient()
    oai_inferred = CachingClient(oai_base, cache)
    oai_explicit = CachingClient(OpenAIClient(), cache, provider="openai")
    assert oai_inferred.provider == "openai"
    r1 = oai_inferred.complete(msgs, model="gpt-6.2-sol")
    r2 = oai_explicit.complete(msgs, model="gpt-6.2-sol")
    assert r2 == r1 and r2.cached is True
    assert oai_explicit.hits == 1 and oai_base.calls == 1

    gem_base = GeminiLLMClient()
    gem_inferred = CachingClient(gem_base, cache)
    gem_explicit = CachingClient(GeminiLLMClient(), cache, provider="gemini")
    assert gem_inferred.provider == "gemini"
    g1 = gem_inferred.complete(msgs, model="gemini-2.5-flash")
    g2 = gem_explicit.complete(msgs, model="gemini-2.5-flash")
    assert g2 == g1 and g2.cached is True
    assert gem_explicit.hits == 1 and gem_base.calls == 1


def test_disabled_caches_skip_disk_load_on_corrupt_files(tmp_path: Path) -> None:
    corrupt_llm = tmp_path / "llm_cache.json"
    corrupt_emb = tmp_path / "embed_cache.json"
    corrupt_llm.write_text("{not valid json", encoding="utf-8")
    corrupt_emb.write_text("{not valid json", encoding="utf-8")

    # Disabled caches must perform zero disk reads and never fail on corrupt files.
    rc_dir = ResponseCache(cache_dir=tmp_path, enabled=False)
    rc_path = ResponseCache(disk_path=corrupt_llm, enabled=False)
    ec_dir = EmbeddingCache(cache_dir=tmp_path, enabled=False)
    ec_path = EmbeddingCache(disk_path=corrupt_emb, enabled=False)

    assert len(rc_dir) == 0 and len(rc_path) == 0
    assert len(ec_dir) == 0 and len(ec_path) == 0


@pytest.mark.parametrize(
    "bad_payload",
    [
        "{not valid json",
        "[]",
        '{"version": 2, "entries": "not-a-list"}',
        '{"version": 2, "entries": [{"bad": "entry"}]}',
        '{"version": 1, "entries": [{"key": "k", "vector": "not-numbers"}]}',
        '{"legacy_key": "not-a-dict"}',
    ],
)
def test_corrupt_disk_cache_files_load_as_empty_without_crashing(
    tmp_path: Path, bad_payload: str
) -> None:
    llm_file = tmp_path / "llm_cache.json"
    emb_file = tmp_path / "embed_cache.json"
    llm_file.write_text(bad_payload, encoding="utf-8")
    emb_file.write_text(bad_payload, encoding="utf-8")

    # Both constructor auto-load and explicit .load() must recover as empty without raising.
    rc = ResponseCache(cache_dir=tmp_path, enabled=True)
    rc_loaded = ResponseCache.load(llm_file, enabled=True)
    ec = EmbeddingCache(cache_dir=tmp_path, enabled=True)
    ec_loaded = EmbeddingCache.load(emb_file, enabled=True)

    assert len(rc) == 0 and len(rc_loaded) == 0
    assert len(ec) == 0 and len(ec_loaded) == 0

    # Subsequent writes overwrite the corrupt file cleanly.
    rc.put("ok", LLMResponse("recovered", "claude-sonnet-5-5", 10, 5, "end_turn"))
    assert ResponseCache(cache_dir=tmp_path, enabled=True).get("ok") == LLMResponse(
        "recovered", "claude-sonnet-5-5", 10, 5, "end_turn"
    )
    ec.put("ok", np.array([1.0, 0.0], dtype=np.float64))
    reopened_vec = EmbeddingCache(cache_dir=tmp_path, enabled=True).get("ok")
    assert reopened_vec is not None
    assert np.allclose(reopened_vec, np.array([1.0, 0.0], dtype=np.float64))


def test_cache_enabled_wires_runtime_client_and_embedder_factories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ballast.core import providers
    from ballast.core.llm import LLMClient, StreamingClient
    from ballast.core.openai_client import OpenAIClient

    # Default CACHE_ENABLED=false keeps create_client and get_embedder unwrapped.
    default_anth = Settings(_env_file=None, anthropic_api_key="test-ant")  # type: ignore[call-arg]
    assert default_anth.cache_enabled is False
    raw_anth_fake = FakeLLMClient(["first"])
    monkeypatch.setattr(providers, "ClaudeClient", lambda _k, **_kw: raw_anth_fake)
    assert providers.create_client(default_anth) is raw_anth_fake
    assert isinstance(get_embedder("hashing", settings=default_anth), HashingEmbedder)

    # Opt-in CACHE_ENABLED=true wraps create_client in CachingClient and bills $0 on hits.
    cached_anth_settings = Settings(
        _env_file=None,
        anthropic_api_key="test-ant",
        cache_enabled=True,
        cache_dir=tmp_path,
    )  # type: ignore[call-arg]
    cached_client = providers.create_client(cached_anth_settings)
    assert isinstance(cached_client, CachingClient)
    assert isinstance(cached_client, LLMClient)
    assert isinstance(cached_client, StreamingClient)
    assert cached_client.provider == "anthropic"

    meter, trace = CostMeter(cap_usd=1.0), Trace("factory-cache")
    metered = MeteredClient(cached_client, meter, trace)
    msgs = [{"role": "user", "content": "What is compounding?"}]
    r1 = metered.complete(msgs, model="claude-sonnet-5-5")
    spent = meter.spent_usd
    r2 = metered.complete(msgs, model="claude-sonnet-5-5")
    assert r1.cached is False and r2.cached is True
    assert r2 == r1
    assert meter.spent_usd == pytest.approx(spent)
    assert trace.calls[1].cached is True and trace.calls[1].cost_usd == 0.0
    assert (tmp_path / "llm_cache.json").is_file()

    # OpenAI also wraps when cache_enabled=True and stays unwrapped when False.
    default_oai = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="test-oai",
    )  # type: ignore[call-arg]
    assert isinstance(providers.create_client(default_oai), OpenAIClient)

    cached_oai_settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="test-oai",
        cache_enabled=True,
        cache_dir=tmp_path,
    )  # type: ignore[call-arg]
    cached_oai = providers.create_client(cached_oai_settings)
    assert isinstance(cached_oai, CachingClient)
    assert cached_oai.provider == "openai"

    # Hashing embedder skips CachedEmbedder even when settings.cache_enabled is True,
    # while non-hashing embedders wrap in CachedEmbedder.
    assert isinstance(get_embedder("hashing", settings=cached_anth_settings), HashingEmbedder)
    wrapped_st = get_embedder("sentence-transformers", settings=cached_anth_settings)
    assert isinstance(wrapped_st, CachedEmbedder)


# --- 8. OSError-resilient saves, validation gate, eval bypass, batch writes, disabled load -----


@pytest.mark.parametrize("failure_mode", ["file_blocker", "permission_error"])
def test_cache_save_errors_warn_preserve_memory_and_never_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_mode: str,
) -> None:
    import logging
    import os

    if failure_mode == "file_blocker":
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        llm_path = blocker / "llm_cache.json"
        emb_path = blocker / "embed_cache.json"
    else:
        llm_path = tmp_path / "llm_cache.json"
        emb_path = tmp_path / "embed_cache.json"
        monkeypatch.setattr(
            os, "replace", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked"))
        )

    now = [100.0]
    rc = ResponseCache(disk_path=llm_path, ttl_seconds=10.0, clock=lambda: now[0])
    ec = EmbeddingCache(disk_path=emb_path, ttl_seconds=10.0, clock=lambda: now[0])
    secret_reply = "sensitive-reply-text-do-not-log"
    resp = LLMResponse(secret_reply, "claude-sonnet-5-5", 100, 50, "end_turn")
    vec = np.array([1.0, 2.0], dtype=np.float64)

    with caplog.at_level(logging.WARNING):
        rc.put("k1", resp)
        assert rc.get("k1") == resp

        ec.put("e1", vec)
        got_v = ec.get("e1")
        assert got_v is not None and np.allclose(got_v, vec)

        ec.put_many([("e2", vec), ("e3", vec)])
        assert ec.get("e2") is not None and ec.get("e3") is not None

        # Expired-entry get() attempts to persist eviction and must also survive OSError.
        now[0] = 120.0
        assert rc.get("k1") is None
        assert ec.get("e1") is None

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) >= 4
    for msg in warnings:
        assert secret_reply not in msg


@pytest.mark.parametrize("failure_mode", ["file_blocker", "permission_error"])
def test_budget_cap_and_gateway_hold_when_cache_save_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_mode: str,
) -> None:
    import logging
    import os

    from ballast.core.cost import BudgetExceeded
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.types import Answer

    if failure_mode == "file_blocker":
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        cache_path = blocker / "llm_cache.json"
    else:
        cache_path = tmp_path / "llm_cache.json"
        monkeypatch.setattr(
            os, "replace", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked"))
        )

    # claude-sonnet-5-5: $2/MTok input, $10/MTok output.
    # 2,500 in ($0.005) + 1,000 out ($0.010) = $0.015/call -> 7 calls = $0.105 > $0.10.
    class _FixedCostClient:
        provider = "anthropic"

        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self,
            messages: Any,
            *,
            model: str,
            system: str | None = None,
            max_tokens: int = 4096,
            temperature: float = 0.0,
        ) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                text=f"Real grounded reply #{self.calls}",
                model=model,
                input_tokens=2_500,
                output_tokens=1_000,
                stop_reason="end_turn",
            )

    raw = _FixedCostClient()
    cache = ResponseCache(disk_path=cache_path, enabled=True)
    caching = CachingClient(raw, cache, provider="anthropic")
    meter, trace = CostMeter(cap_usd=0.10), Trace("save-error-budget")
    metered = MeteredClient(caching, meter, trace)

    def _handler(question: str, _correction: str | None) -> Answer:
        r = metered.complete([{"role": "user", "content": question}], model="claude-sonnet-5-5")
        return Answer(text=r.text, citations=[])

    gateway = Gateway(_handler, trace=trace)
    answers: list[str] = []
    stopped_by_budget = False

    with caplog.at_level(logging.WARNING):
        for i in range(12):
            try:
                gw_resp = gateway.process(f"Question number {i}?")
                answers.append(gw_resp.answer.text)
            except BudgetExceeded:
                stopped_by_budget = True
                break

    assert stopped_by_budget is True
    assert raw.calls == 7
    assert len(answers) == 7
    assert all(a.startswith("Real grounded reply #") for a in answers)
    assert all("do not have enough information" not in a.lower() for a in answers)
    assert meter.spent_usd == pytest.approx(0.105)
    assert trace.total_cost_usd == pytest.approx(0.105)
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


def test_invalid_guard_and_grader_replies_are_never_cached_and_recover_after_restart(
    tmp_path: Path,
) -> None:
    from ballast.core.cache import response_validation
    from ballast.core.config import ModelRegistry
    from ballast.core.store import Chunk, Retrieved
    from ballast.core.structured import StructuredError
    from ballast.gateway.input.advice import AdviceSolicitationGuard
    from ballast.gateway.output.toxicity import ToxicityGuard
    from ballast.gateway.types import Answer, Request
    from ballast.rag.nodes import grade_documents_node

    disk_path = tmp_path / "llm_cache.json"
    registry = ModelRegistry()

    # 1. AdviceSolicitationGuard: call 1 (+ repair) returns invalid JSON -> StructuredError,
    #    0 entries written to memory or disk; call 2 returns valid JSON -> succeeds & caches;
    #    fresh cache reopened from disk serves call 3 with 0 provider calls.
    bad_then_good = FakeLLMClient(
        [
            "not valid json at all",
            "still not valid json",
            '{"solicitation": false, "reason": "general educational question"}',
        ]
    )
    c1 = ResponseCache(disk_path=disk_path, enabled=True)
    client1 = CachingClient(bad_then_good, c1, provider="anthropic")
    guard1 = AdviceSolicitationGuard(client1, registry)
    req = Request(question="Should I understand how diversification works in my portfolio?")

    with pytest.raises(StructuredError):
        guard1.check(req)
    assert len(c1) == 0
    assert not disk_path.exists()

    ok = guard1.check(req)
    assert ok.action == "allow"
    assert len(c1) == 1
    assert disk_path.is_file()

    # Simulated restart from disk: empty FakeLLMClient proves cached valid verdict is served.
    c2 = ResponseCache(disk_path=disk_path, enabled=True)
    client2 = CachingClient(FakeLLMClient([]), c2, provider="anthropic")
    guard2 = AdviceSolicitationGuard(client2, registry)
    assert guard2.check(req).action == "allow"
    assert client2.hits == 1

    # 2. grade_documents_node and ToxicityGuard also skip caching on invalid JSON.
    disk2 = tmp_path / "llm_cache_other.json"
    c_other = ResponseCache(disk_path=disk2, enabled=True)
    bad_client = CachingClient(
        FakeLLMClient(["{broken", "{broken", "{broken", "{broken"]),
        c_other,
        provider="anthropic",
    )
    doc = Retrieved(
        chunk=Chunk(
            chunk_id="c1",
            title="T",
            source="S",
            url="https://example.com",
            heading_path="H",
            text="Diversification spreads risk.",
        ),
        score=0.9,
    )
    out = grade_documents_node(
        {"question": "What is diversification?", "documents": [doc]},
        client=bad_client,
        registry=registry,
        trace=Trace("bad-grade"),
    )
    assert out.get("failed") is True
    assert len(c_other) == 0

    tox = ToxicityGuard(bad_client, registry)
    with pytest.raises(StructuredError):
        tox.check(Request(question="q"), Answer(text="A substantive answer.", citations=[]))
    assert len(c_other) == 0

    # 3. Stacked response_validation + None reset restore cleanly in finally and work on stream().
    c_stack = ResponseCache(enabled=True)
    stream_base = _StopReasonClient(provider="anthropic", stop_reason="end_turn", text="hello")
    stream_client = CachingClient(stream_base, c_stack, provider="anthropic")
    msgs = [{"role": "user", "content": "stack test"}]

    with response_validation(lambda r: "hello" in r.text):
        with response_validation(lambda _r: False):
            _drain_stream(stream_client.stream(msgs, model="claude-sonnet-5-5"))
            assert len(c_stack) == 0
        # Inner validator restored; outer validator allows caching when None overrides or passes.
        with response_validation(None):
            _drain_stream(stream_client.stream(msgs, model="claude-sonnet-5-5"))
            assert len(c_stack) == 1


def test_eval_runners_ignore_cache_enabled_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from ballast.core import providers
    from ballast.eval import calibration, matrix, run_cli

    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("EVAL_CACHE", "false")
    monkeypatch.setenv("PRE_HOOKS", "[]")
    monkeypatch.setenv("POST_HOOKS", "[]")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    seen_client_settings: list[bool] = []
    seen_embed_settings: list[bool] = []
    fake_llm = FakeLLMClient(default='{"supported": true, "relevant": true, "reason": "ok"}')

    orig_create_client = providers.create_client

    def _spy_create_client(s: Settings) -> Any:
        seen_client_settings.append(s.cache_enabled)
        monkeypatch.setattr(providers, "ClaudeClient", lambda _k, **_kw: fake_llm)
        return orig_create_client(s)

    def _spy_get_embedder(
        name: str = "sentence-transformers", *, model_name: str = "all-MiniLM-L6-v2", **kwargs: Any
    ) -> Any:
        s = kwargs.get("settings")
        seen_embed_settings.append(False if s is None else s.cache_enabled)
        return HashingEmbedder()

    monkeypatch.setattr(providers, "create_client", _spy_create_client)
    monkeypatch.setattr(run_cli, "create_client", _spy_create_client)
    monkeypatch.setattr(matrix, "create_client", _spy_create_client)
    monkeypatch.setattr(run_cli, "get_embedder", _spy_get_embedder)
    monkeypatch.setattr(matrix, "get_embedder", _spy_get_embedder)

    # 1. run_cli
    monkeypatch.setattr(sys, "argv", ["eval", "--limit", "1"])
    monkeypatch.setattr(run_cli, "case_log_path", lambda _sha: tmp_path / "eval.cases.jsonl")
    monkeypatch.setattr(
        run_cli,
        "run_evaluation",
        lambda *_a, **_kw: SimpleNamespace(metrics={}, per_category={}, cases=[], n=1),
    )
    monkeypatch.setattr(run_cli, "write_results", lambda *_: "offline")
    monkeypatch.setattr(run_cli, "save_trace", lambda *_: None)
    run_cli.main()

    # 2. matrix
    monkeypatch.setattr(sys, "argv", ["matrix", "--matrix", "haiku", "--limit", "1"])
    monkeypatch.setattr(matrix, "case_log_path", lambda _sha: tmp_path / "matrix.cases.jsonl")
    monkeypatch.setattr(
        matrix,
        "run_evaluation",
        lambda *_a, **_kw: SimpleNamespace(metrics={}, per_category={}, cases=[]),
    )
    matrix.main()

    # 3. calibration
    monkeypatch.setattr(
        calibration,
        "load_labels",
        lambda: [calibration.LabeledExample(question="q", answer="a", source="s", faithful=True)],
    )
    calibration.main()

    assert seen_client_settings == [False, False, False]
    assert seen_embed_settings == [False, False]
    assert not (tmp_path / "llm_cache.json").exists()
    assert not (tmp_path / "embed_cache.json").exists()


def test_hashing_skipped_and_cold_150_text_batch_writes_disk_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    settings = Settings(_env_file=None, embedder="hashing", cache_enabled=True, cache_dir=tmp_path)  # type: ignore[call-arg]
    assert isinstance(get_embedder("hashing", settings=settings), HashingEmbedder)

    replace_calls = 0
    orig_replace = os.replace

    def _counting_replace(src: Any, dst: Any) -> None:
        nonlocal replace_calls
        replace_calls += 1
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _counting_replace)

    base = _CountingEmbedder(dim=32, cache_id="fake-st:32")
    emb_cache = EmbeddingCache(cache_dir=tmp_path, enabled=True)
    cached = CachedEmbedder(base, emb_cache)
    texts = [f"unique financial education text {i}" for i in range(150)]

    start = time.perf_counter()
    mat = cached.embed_batch(texts)
    elapsed = time.perf_counter() - start

    assert mat.shape == (150, 32)
    assert base.calls == 150
    assert replace_calls == 1
    assert elapsed < 0.5
    assert (tmp_path / "embed_cache.json").is_file()


def test_disabled_load_never_reads_disk_for_response_or_embedding_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_file = tmp_path / "llm_cache.json"
    emb_file = tmp_path / "embed_cache.json"
    llm_file.write_text('{"version": 2, "entries": []}', encoding="utf-8")
    emb_file.write_text('{"version": 1, "entries": []}', encoding="utf-8")

    def _forbid_read(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("disabled cache.load() must not read disk")

    monkeypatch.setattr(Path, "read_text", _forbid_read)
    rc = ResponseCache.load(llm_file, enabled=False)
    ec = EmbeddingCache.load(emb_file, enabled=False)
    assert len(rc) == 0 and len(ec) == 0
