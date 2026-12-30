"""Tests for async Gateway (`aprocess`), concurrent independent hooks, and RAG integration."""

from __future__ import annotations

import asyncio
import time

import pytest

from ballast.core.config import ModelRegistry
from ballast.core.cost import BudgetExceeded
from ballast.core.embed import HashingEmbedder
from ballast.core.ingest import CORPUS_DIR, build_index
from ballast.core.llm import LLMError
from ballast.core.retrieve import Retriever
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.gateway.gateway import Gateway
from ballast.gateway.input.pii import PIIGuard
from ballast.gateway.input.secrets import SecretGuard
from ballast.gateway.types import Answer, HookResult, Request
from ballast.rag.aexec import AsyncRAGHandler, make_async_rag_handler
from ballast.rag.graph import build_rag_graph


def _echo_handler(question: str, correction: str | None = None) -> Answer:
    return Answer(text=f"echo: {question}", citations=[])


class _SlowPreHook:
    def __init__(
        self,
        name: str,
        delay_s: float,
        *,
        block_rule: str | None = None,
        block_reason: str = "",
    ) -> None:
        self.name = name
        self.delay_s = delay_s
        self.block_rule = block_rule
        self.block_reason = block_reason
        self.seen_questions: list[str] = []

    def check(self, request: Request) -> HookResult:
        self.seen_questions.append(request.question)
        time.sleep(self.delay_s)
        if self.block_rule is not None:
            return HookResult.block(self.block_rule, self.block_reason)
        return HookResult.allow()


class _SlowAsyncPreHook:
    def __init__(
        self,
        name: str,
        delay_s: float,
        *,
        block_rule: str | None = None,
        block_reason: str = "",
    ) -> None:
        self.name = name
        self.delay_s = delay_s
        self.block_rule = block_rule
        self.block_reason = block_reason
        self.seen_questions: list[str] = []

    async def acheck(self, request: Request) -> HookResult:
        self.seen_questions.append(request.question)
        await asyncio.sleep(self.delay_s)
        if self.block_rule is not None:
            return HookResult.block(self.block_rule, self.block_reason)
        return HookResult.allow()


class _CoroutineCheckPreHook:
    name = "coro-check"

    def __init__(self, delay_s: float = 0.05) -> None:
        self.delay_s = delay_s
        self.seen_questions: list[str] = []

    async def check(self, request: Request) -> HookResult:
        self.seen_questions.append(request.question)
        await asyncio.sleep(self.delay_s)
        return HookResult.allow()


class _SlowPostHook:
    def __init__(
        self,
        name: str,
        delay_s: float,
        *,
        block_rule: str | None = None,
        block_reason: str = "",
    ) -> None:
        self.name = name
        self.delay_s = delay_s
        self.block_rule = block_rule
        self.block_reason = block_reason

    def check(self, request: Request, answer: Answer) -> HookResult:
        time.sleep(self.delay_s)
        if self.block_rule is not None:
            return HookResult.block(self.block_rule, self.block_reason)
        return HookResult.allow()


class _CustomMutatingHook:
    name = "custom-mutator"
    mutates_input = True

    def check(self, request: Request) -> HookResult:
        return HookResult.modify_request(
            Request(question=request.question.replace("RAW_TOKEN", "[MASKED]")),
            "custom-mutator",
            "masked token",
        )


def test_sync_process_concurrent_hooks_run_in_parallel_after_pii_redact() -> None:
    # Hook 1 sleeps longer (0.16s) than Hook 2 (0.15s) so Hook 2 finishes first.
    hook_a = _SlowPreHook("classifier-a", 0.16)
    hook_b = _SlowPreHook("classifier-b", 0.15)
    gw = Gateway(
        _echo_handler,
        pre_hooks=[PIIGuard(mode="redact"), hook_a, hook_b],
        concurrent_hooks=True,
    )

    t0 = time.perf_counter()
    resp = gw.process("Email alice@example.com about index funds")
    elapsed = time.perf_counter() - t0

    assert resp.blocked is False
    # Concurrent wall clock must be strictly less than sequential 0.30s.
    assert elapsed < 0.29, f"expected concurrent hooks < 0.30s, took {elapsed:.3f}s"
    # PIIGuard("redact") strictly ran before both classifiers.
    assert hook_a.seen_questions == ["Email [REDACTED_EMAIL] about index funds"]
    assert hook_b.seen_questions == ["Email [REDACTED_EMAIL] about index funds"]
    assert "alice@example.com" not in resp.answer.text
    # Audit order strictly matches declared order even when hook_b finishes first.
    assert [e.hook for e in resp.audit] == ["pii", "classifier-a", "classifier-b"]


def test_aprocess_concurrent_hooks_run_in_parallel_and_preserve_declared_order() -> None:
    hook_a = _SlowAsyncPreHook("async-a", 0.16)
    hook_b = _SlowAsyncPreHook("async-b", 0.15)
    gw = Gateway(
        _echo_handler,
        pre_hooks=[PIIGuard(mode="redact"), hook_a, hook_b],
    )

    async def _run() -> tuple[float, list[str], str]:
        t0 = time.perf_counter()
        resp = await gw.aprocess("Contact bob@example.com about bonds")
        elapsed = time.perf_counter() - t0
        return elapsed, [e.hook for e in resp.audit], resp.answer.text

    elapsed, hooks, text = asyncio.run(_run())
    assert elapsed < 0.29, f"expected concurrent aprocess < 0.30s, took {elapsed:.3f}s"
    assert hook_a.seen_questions == ["Contact [REDACTED_EMAIL] about bonds"]
    assert hook_b.seen_questions == ["Contact [REDACTED_EMAIL] about bonds"]
    assert "bob@example.com" not in text
    assert hooks == ["pii", "async-a", "async-b"]


def test_declared_order_determines_primary_block_even_when_second_hook_finishes_first() -> None:
    # Hook 1 takes longer (0.12s) than Hook 2 (0.02s), both block.
    # Primary block reason and audit order MUST still belong to Hook 1 (declared first).
    hook_first = _SlowAsyncPreHook(
        "first-guard", 0.12, block_rule="first-rule", block_reason="first reason"
    )
    hook_second = _SlowAsyncPreHook(
        "second-guard", 0.02, block_rule="second-rule", block_reason="second reason"
    )
    gw = Gateway(_echo_handler, pre_hooks=[hook_first, hook_second])

    resp_async = asyncio.run(gw.aprocess("test input"))
    assert resp_async.blocked is True
    assert [e.hook for e in resp_async.audit] == ["first-guard", "second-guard"]
    assert "first reason" in resp_async.answer.text

    sync_first = _SlowPreHook(
        "first-guard", 0.12, block_rule="first-rule", block_reason="first reason"
    )
    sync_second = _SlowPreHook(
        "second-guard", 0.02, block_rule="second-rule", block_reason="second reason"
    )
    resp_sync = Gateway(_echo_handler, pre_hooks=[sync_first, sync_second]).process(
        "test input", concurrent_hooks=True
    )
    assert resp_sync.blocked is True
    assert [e.hook for e in resp_sync.audit] == ["first-guard", "second-guard"]
    assert "first reason" in resp_sync.answer.text


def test_secrets_guard_short_circuits_before_downstream_classifiers() -> None:
    downstream = _SlowAsyncPreHook("downstream-llm", 0.01)
    gw = Gateway(
        _echo_handler,
        pre_hooks=[SecretGuard(mode="block"), downstream],
    )
    resp = asyncio.run(gw.aprocess("my key is sk-ant-abcdefghijklmnopqrstuvwxyz123"))
    assert resp.blocked is True
    assert downstream.seen_questions == []
    assert [e.hook for e in resp.audit] == ["secrets"]


def test_custom_mutates_input_attribute_runs_before_concurrent_stage() -> None:
    hook_a = _SlowPreHook("a", 0.05)
    hook_b = _SlowPreHook("b", 0.05)
    # Even if placed after hook_a in declaration, mutates_input runs in stage 1 first.
    gw = Gateway(_echo_handler, pre_hooks=[hook_a, _CustomMutatingHook(), hook_b])
    resp = gw.process("value RAW_TOKEN here")
    assert resp.blocked is False
    assert hook_a.seen_questions == ["value [MASKED] here"]
    assert hook_b.seen_questions == ["value [MASKED] here"]


def test_aprocess_supports_mixed_sync_async_hooks_and_async_handlers() -> None:
    sync_hook = _SlowPreHook("sync-pre", 0.05)
    coro_hook = _CoroutineCheckPreHook(0.05)
    post_a = _SlowPostHook("post-a", 0.08)
    post_b = _SlowPostHook("post-b", 0.08)

    async def async_handler(question: str, correction: str | None) -> Answer:
        await asyncio.sleep(0.01)
        return Answer(text=f"async: {question}", citations=[])

    gw = Gateway(
        async_handler,
        pre_hooks=[PIIGuard("redact"), sync_hook, coro_hook],
        post_hooks=[post_a, post_b],
    )
    t0 = time.perf_counter()
    resp = asyncio.run(gw.aprocess("call 415-555-0132 now"))
    elapsed = time.perf_counter() - t0

    assert resp.blocked is False
    assert "415-555-0132" not in resp.answer.text
    assert resp.answer.text == "async: call [REDACTED_PHONE] now"
    assert [e.hook for e in resp.audit] == ["pii", "sync-pre", "coro-check", "post-a", "post-b"]
    assert elapsed < 0.28


def test_async_rag_handler_integrates_with_gateway_aprocess() -> None:
    emb = HashingEmbedder()
    retriever = Retriever(store=build_index(CORPUS_DIR, emb), embedder=emb)
    client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Diversification spreads risk [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    graph = build_rag_graph(retriever, client, ModelRegistry(), Trace("async-gw"))

    gw_cls = Gateway(AsyncRAGHandler(graph), pre_hooks=[PIIGuard("redact")])
    resp1 = asyncio.run(gw_cls.aprocess("what is diversification"))
    assert resp1.blocked is False
    assert "Diversification spreads risk" in resp1.answer.text
    assert resp1.answer.citations

    client2 = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Index funds track a benchmark [1].",
            '{"grounded": true, "relevant": true, "reason": "supported"}',
        ]
    )
    graph2 = build_rag_graph(retriever, client2, ModelRegistry(), Trace("async-fn"))
    gw_fn = Gateway(make_async_rag_handler(graph2))
    resp2 = asyncio.run(gw_fn.aprocess("what is an index fund"))
    assert resp2.blocked is False
    assert "Index funds track a benchmark" in resp2.answer.text


def test_f06_pre_hook_exception_cancels_sibling_and_raises_unwrapped() -> None:
    sibling_cancelled = False
    sibling_done = False

    class _FailingPreHook:
        name = "failing-pre"

        async def acheck(self, request: Request) -> HookResult:
            await asyncio.sleep(0.02)
            raise LLMError("pre classifier boom")

    class _SiblingPreHook:
        name = "sibling-pre"

        async def acheck(self, request: Request) -> HookResult:
            nonlocal sibling_cancelled, sibling_done
            try:
                await asyncio.sleep(5.0)
                return HookResult.allow()
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise
            finally:
                sibling_done = True

    gw = Gateway(_echo_handler, pre_hooks=[_FailingPreHook(), _SiblingPreHook()])

    async def _run() -> None:
        with pytest.raises(LLMError, match="pre classifier boom"):
            await gw.aprocess("hello")
        assert sibling_cancelled is True
        assert sibling_done is True

    asyncio.run(_run())


def test_f06_post_hook_exception_cancels_sibling_and_raises_unwrapped() -> None:
    sibling_cancelled = False
    sibling_done = False

    class _FailingPostHook:
        name = "failing-post"

        async def acheck(self, request: Request, answer: Answer) -> HookResult:
            await asyncio.sleep(0.02)
            raise BudgetExceeded("post budget cap")

    class _SiblingPostHook:
        name = "sibling-post"

        async def acheck(self, request: Request, answer: Answer) -> HookResult:
            nonlocal sibling_cancelled, sibling_done
            try:
                await asyncio.sleep(5.0)
                return HookResult.allow()
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise
            finally:
                sibling_done = True

    gw = Gateway(_echo_handler, post_hooks=[_FailingPostHook(), _SiblingPostHook()])

    async def _run() -> None:
        with pytest.raises(BudgetExceeded, match="post budget cap"):
            await gw.aprocess("hello")
        assert sibling_cancelled is True
        assert sibling_done is True

    asyncio.run(_run())
