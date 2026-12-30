"""The gateway: sync/async execution, staged concurrent hooks, safe streaming, and provenance.

`Gateway` wraps any `question -> Answer` handler (the RAG). Each guardrail is a hook; a hook can
allow, block (short-circuit to a typed fallback), or modify the request/answer. Every decision is
recorded in an audit trail so you can see what was blocked, redacted, or rewritten and which rule.

Pre-hooks and post-hooks run in two deterministic stages:
1. Sequential mutating or fast structural hooks first (e.g., `SizeGuard`, `PIIGuard`,
   `SecretGuard`, `InjectionGuard`, or any hook with `mutates_input = True` / `sequential = True`),
   short-circuiting immediately on block so unredacted PII or secrets never reach downstream LLM
   classifiers.
2. Independent read-only classifier/validator hooks concurrently (`asyncio.gather` in `aprocess`,
   `ThreadPoolExecutor` in `process` when `concurrent_hooks=True`), collecting audit entries and
   choosing the primary block reason strictly in declared hook order.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import re
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Protocol, cast

from ballast.core.epistemic import (
    DEFAULT_CORPUS_DIR,
    CorpusIndex,
    EpistemicEnvelope,
    EpistemicGrade,
    compose_meet_all,
    confidence_cap_for,
    relay_claim,
)
from ballast.core.trace import Trace
from ballast.gateway import fallback
from ballast.gateway.input.injection import InjectionGuard
from ballast.gateway.input.pii import PIIGuard
from ballast.gateway.input.secrets import SecretGuard
from ballast.gateway.limits import SizeGuard
from ballast.gateway.output.schema import SchemaGuard
from ballast.gateway.output.topicality import TopicalityGuard
from ballast.gateway.output.toxicity import ToxicityGuard
from ballast.gateway.policy import PolicyGuard
from ballast.gateway.types import (
    Answer,
    AuditEntry,
    GatewayResponse,
    HookResult,
    Request,
    StreamEvent,
    StreamEventType,
    StreamPhase,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Answer",
    "AsyncHandler",
    "AsyncPostHook",
    "AsyncPreHook",
    "AuditEntry",
    "Gateway",
    "GatewayResponse",
    "Handler",
    "HookResult",
    "PostHook",
    "PreHook",
    "Request",
    "StreamEvent",
    "StreamEventType",
    "StreamPhase",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SEQUENTIAL_PRE_TYPES = (SizeGuard, PIIGuard, SecretGuard, InjectionGuard)
_SEQUENTIAL_POST_TYPES = (SchemaGuard, PolicyGuard)
_TERMINAL_ONLY_POST_TYPES = (SchemaGuard, PolicyGuard, ToxicityGuard, TopicalityGuard)


class PreHook(Protocol):
    name: str

    def check(self, request: Request) -> HookResult: ...


class AsyncPreHook(Protocol):
    name: str

    async def acheck(self, request: Request) -> HookResult: ...


class PostHook(Protocol):
    name: str

    def check(self, request: Request, answer: Answer) -> HookResult: ...


class AsyncPostHook(Protocol):
    name: str

    async def acheck(self, request: Request, answer: Answer) -> HookResult: ...


# handler: (question, correction) -> Answer. correction is None on the first attempt; on an output
# guardrail block the gateway retries once with the failing rule's message (GW-12).
Handler = Callable[[str, str | None], Answer]
AsyncHandler = Callable[[str, str | None], Awaitable[Answer]]


@lru_cache(maxsize=1)
def _default_corpus_index() -> CorpusIndex | None:
    if DEFAULT_CORPUS_DIR.is_dir():
        try:
            return CorpusIndex.from_corpus_dir(DEFAULT_CORPUS_DIR)
        except ValueError:
            return None
    return None


def _is_sequential_pre_hook(hook: Any) -> bool:
    if bool(getattr(hook, "mutates_input", False)) or bool(getattr(hook, "sequential", False)):
        return True
    return isinstance(hook, _SEQUENTIAL_PRE_TYPES)


def _is_sequential_post_hook(hook: Any) -> bool:
    if (
        bool(getattr(hook, "mutates_output", False))
        or bool(getattr(hook, "mutates_answer", False))
        or bool(getattr(hook, "sequential", False))
    ):
        return True
    return isinstance(hook, _SEQUENTIAL_POST_TYPES)


def _has_terminal_only_post_hook(hooks: Sequence[Any]) -> bool:
    """Return True if any post-hook requires the complete terminal answer.

    Full-answer blocking post-hooks (`SchemaGuard`, `PolicyGuard`, `ToxicityGuard`,
    `TopicalityGuard`, any hook declaring `require_citation`/`forbid_patterns` rules, or
    `terminal_only = True`) require buffering the complete draft before releasing deltas.
    """
    for hook in hooks:
        if bool(getattr(hook, "terminal_only", False)):
            return True
        if isinstance(hook, _TERMINAL_ONLY_POST_TYPES):
            return True
        rules = getattr(hook, "_rules", ())
        if any(
            getattr(rule, "type", "") in {"require_citation", "forbid_patterns"} for rule in rules
        ):
            return True
    return False


async def _gather_hook_tasks(
    coros: Sequence[Coroutine[Any, Any, HookResult]],
) -> list[HookResult]:
    """Run concurrent hook coroutines as explicit tasks, cancelling siblings on any failure."""
    tasks: list[asyncio.Task[HookResult]] = [asyncio.create_task(coro) for coro in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _next_sync_stream_item(it: Iterator[Any]) -> tuple[bool, Any]:
    """Advance a sync iterator safely in a worker thread without raising `StopIteration`."""
    try:
        return True, next(it)
    except StopIteration as stop:
        return False, stop.value


def _call_pre_hook_sync(hook: Any, request: Request) -> HookResult:
    check = getattr(hook, "check", None)
    if callable(check) and not inspect.iscoroutinefunction(check):
        res = check(request)
        if inspect.isawaitable(res):
            raise TypeError(
                f"async pre-hook {getattr(hook, 'name', hook)!r} requires Gateway.aprocess/astream"
            )
        return cast(HookResult, res)
    raise TypeError(
        f"async pre-hook {getattr(hook, 'name', hook)!r} requires Gateway.aprocess/astream"
    )


def _call_post_hook_sync(hook: Any, request: Request, answer: Answer) -> HookResult:
    check = getattr(hook, "check", None)
    if callable(check) and not inspect.iscoroutinefunction(check):
        res = check(request, answer)
        if inspect.isawaitable(res):
            raise TypeError(
                f"async post-hook {getattr(hook, 'name', hook)!r} requires Gateway.aprocess/astream"
            )
        return cast(HookResult, res)
    raise TypeError(
        f"async post-hook {getattr(hook, 'name', hook)!r} requires Gateway.aprocess/astream"
    )


async def _call_pre_hook_async(hook: Any, request: Request) -> HookResult:
    acheck = getattr(hook, "acheck", None)
    if callable(acheck):
        res = acheck(request)
        if inspect.isawaitable(res):
            return cast(HookResult, await res)
        return cast(HookResult, res)
    check = hook.check
    if inspect.iscoroutinefunction(check):
        return cast(HookResult, await check(request))
    res = await asyncio.to_thread(check, request)
    if inspect.isawaitable(res):
        return cast(HookResult, await res)
    return cast(HookResult, res)


async def _call_post_hook_async(hook: Any, request: Request, answer: Answer) -> HookResult:
    acheck = getattr(hook, "acheck", None)
    if callable(acheck):
        res = acheck(request, answer)
        if inspect.isawaitable(res):
            return cast(HookResult, await res)
        return cast(HookResult, res)
    check = hook.check
    if inspect.iscoroutinefunction(check):
        return cast(HookResult, await check(request, answer))
    res = await asyncio.to_thread(check, request, answer)
    if inspect.isawaitable(res):
        return cast(HookResult, await res)
    return cast(HookResult, res)


def _is_async_callable(obj: Any) -> bool:
    return inspect.iscoroutinefunction(obj) or (
        not isinstance(obj, type) and inspect.iscoroutinefunction(type(obj).__call__)
    )


def _call_handler_sync(handler: Any, question: str, correction: str | None) -> Answer:
    if _is_async_callable(handler):
        raise TypeError("async handler requires Gateway.aprocess or Gateway.astream")
    result = handler(question, correction)
    if inspect.isawaitable(result):
        raise TypeError("async handler requires Gateway.aprocess or Gateway.astream")
    return cast(Answer, result)


async def _call_handler_async(handler: Any, question: str, correction: str | None) -> Answer:
    arun = getattr(handler, "arun", None)
    if callable(arun):
        res = arun(question, correction)
        if inspect.isawaitable(res):
            return cast(Answer, await res)
        return cast(Answer, res)
    if _is_async_callable(handler):
        return cast(Answer, await handler(question, correction))
    res = await asyncio.to_thread(handler, question, correction)
    if inspect.isawaitable(res):
        return cast(Answer, await res)
    return cast(Answer, res)


def _close_sync_stream(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


async def _close_async_stream(stream: Any) -> None:
    aclose = getattr(stream, "aclose", None)
    if callable(aclose):
        with contextlib.suppress(Exception):
            await aclose()
        return
    _close_sync_stream(stream)


def _chunk_verified_text(text: str, *, chunk_size: int = 80) -> list[str]:
    """Split a verified answer into deterministic text chunks that reassemble identically."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    out: list[str] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.end()
        piece = text[pos:end]
        if piece:
            out.append(piece)
        pos = end
    tail = text[pos:]
    if tail:
        out.append(tail)
    return out


def _pop_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Extract complete sentences (with trailing separators) and leave the incomplete tail."""
    sentences: list[str] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(buffer):
        end = match.end()
        piece = buffer[pos:end]
        if piece:
            sentences.append(piece)
        pos = end
    return sentences, buffer[pos:]


class Gateway:
    def __init__(
        self,
        handler: Any,
        *,
        pre_hooks: Sequence[Any] = (),
        post_hooks: Sequence[Any] = (),
        trace: Trace | None = None,
        concurrent_hooks: bool = True,
        include_provenance: bool = False,
        corpus_index: CorpusIndex | None = None,
        provenance_actor: str = "gateway",
    ) -> None:
        self._handler = handler
        self._pre: list[Any] = list(pre_hooks)
        self._post: list[Any] = list(post_hooks)
        self._trace = trace
        self._concurrent_hooks = concurrent_hooks
        self._include_provenance = include_provenance
        self._corpus_index = corpus_index
        self._provenance_actor = provenance_actor

    def _record_audit(self, audit: list[AuditEntry]) -> None:
        """Copy the audit to the trace, without reasons and without ever failing the request.

        A reason can be free text a model wrote about the question or the answer, and traces are
        saved to disk, so it stays in the audit that the caller receives.
        """
        if self._trace is None:
            return
        hook = ""
        try:
            for entry in audit:
                if entry.action != "retry":  # a retry belongs to the guard that just blocked
                    hook = entry.hook
                self._trace.record_decision(
                    kind=f"gateway.{entry.stage}",
                    outcome=entry.action,
                    rule=entry.rule or entry.hook,
                    hook=hook,
                )
        except Exception:  # noqa: BLE001 - the answer is already decided; keep it
            run_id = getattr(self._trace, "run_id", "unknown")
            logger.warning("could not record gateway decisions for run %s", run_id, exc_info=True)

    def _resolve_provenance(
        self,
        *,
        answer: Answer,
        blocked: bool,
        audit: list[AuditEntry],
        include_provenance: bool | None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None,
        corpus_index: CorpusIndex | None,
        missing_axes: Sequence[str] | None,
        claim_id: str | None,
        actor: str | None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> EpistemicEnvelope | None:
        want = (self._include_provenance if include_provenance is None else include_provenance) or (
            upstream_provenance is not None
        )
        if not want:
            return None

        resolved_actor = actor or self._provenance_actor
        resolved_index = corpus_index if corpus_index is not None else self._corpus_index
        if resolved_index is None:
            resolved_index = _default_corpus_index()

        upstream_list: list[EpistemicEnvelope]
        if upstream_provenance is None:
            upstream_list = []
        elif isinstance(upstream_provenance, EpistemicEnvelope):
            upstream_list = [upstream_provenance]
        else:
            upstream_list = list(upstream_provenance)

        raw_chunk_ids = frozenset(
            cid
            for c in answer.citations
            if isinstance(c, dict)
            for cid in (str(c.get("chunk_id", "")).strip(),)
            if cid
        )
        if resolved_index is not None:
            invalid_local = resolved_index.validate_chunk_ids(raw_chunk_ids)
            valid_local = raw_chunk_ids - invalid_local
        else:
            invalid_local = raw_chunk_ids
            valid_local = frozenset()

        local_missing = frozenset(
            axis.strip() for axis in (missing_axes or ()) if axis and axis.strip()
        )
        text = answer.text.strip()
        is_abstention = blocked or not text or text == fallback.INSUFFICIENT
        statement = text or fallback.INSUFFICIENT

        if is_abstention or (raw_chunk_ids and not valid_local):
            local_grade = EpistemicGrade.ABSTAINED
            local_conf = 0.0
        elif valid_local and not local_missing:
            local_grade = EpistemicGrade.CITED_FACT
            local_conf = confidence_cap_for(local_grade)
        elif valid_local:
            local_grade = EpistemicGrade.BOUNDED_INFERENCE
            local_conf = confidence_cap_for(local_grade)
        else:
            local_grade = EpistemicGrade.HYPOTHESIS
            local_conf = confidence_cap_for(local_grade)

        if proposed_grade is not None:
            if not upstream_list:
                local_grade = EpistemicGrade(min(local_grade, proposed_grade))
            elif is_abstention or (raw_chunk_ids and not valid_local):
                local_grade = EpistemicGrade.ABSTAINED
            elif proposed_grade == EpistemicGrade.CITED_FACT and not valid_local:
                local_grade = EpistemicGrade.HYPOTHESIS
            else:
                local_grade = proposed_grade

        cap = confidence_cap_for(local_grade)
        if proposed_confidence_bound is not None:
            if not upstream_list or local_grade == EpistemicGrade.ABSTAINED:
                local_conf = min(max(0.0, proposed_confidence_bound), cap)
            else:
                local_conf = proposed_confidence_bound
        else:
            local_conf = min(local_conf, cap)

        violations: list[str] = []
        if invalid_local:
            violations.append("invalid_citation")

        if not upstream_list:
            target_id = claim_id or f"{resolved_actor}-hop0"
            lineage_entry = (
                f"hop0:{resolved_actor}:clamped({','.join(violations)})->{target_id}"
                if violations
                else f"hop0:{resolved_actor}:emit->{target_id}"
            )
            if violations:
                audit.append(
                    AuditEntry(
                        "provenance",
                        resolved_actor,
                        "clamp",
                        ",".join(violations),
                        f"rejected invalid citations: {', '.join(sorted(invalid_local))}",
                    )
                )
            return EpistemicEnvelope(
                claim_id=target_id,
                statement=statement,
                grade=local_grade,
                evidence_chunk_ids=valid_local,
                confidence_bound=min(local_conf, confidence_cap_for(local_grade)),
                missing_axes=local_missing,
                hop_depth=0,
                lineage=(lineage_entry,),
            )

        upstream_met = (
            upstream_list[0]
            if len(upstream_list) == 1
            else compose_meet_all(upstream_list, actor=resolved_actor)
        )
        target_id = claim_id or upstream_met.claim_id
        relay = relay_claim(
            upstream_met,
            proposed_statement=statement,
            proposed_grade=local_grade,
            proposed_confidence_bound=local_conf,
            proposed_missing_axes=local_missing,
            new_evidence_chunk_ids=(),
            corpus_index=resolved_index,
            actor=resolved_actor,
            claim_id=target_id,
            strict=False,
        )
        env = relay.envelope

        all_violations = list(dict.fromkeys([*relay.violations, *violations]))
        merged_evidence = env.evidence_chunk_ids | valid_local
        lineage = env.lineage
        if invalid_local and "invalid_citation" not in relay.violations:
            lineage = lineage + (
                f"hop{env.hop_depth}:{resolved_actor}:clamped(invalid_citation)->{env.claim_id}",
            )
        if merged_evidence != env.evidence_chunk_ids or lineage != env.lineage:
            env = EpistemicEnvelope(
                claim_id=env.claim_id,
                statement=env.statement,
                grade=env.grade,
                evidence_chunk_ids=merged_evidence,
                confidence_bound=env.confidence_bound,
                missing_axes=env.missing_axes,
                hop_depth=env.hop_depth,
                lineage=lineage,
            )

        if all_violations:
            audit.append(
                AuditEntry(
                    "provenance",
                    resolved_actor,
                    "clamp",
                    ",".join(all_violations),
                    f"epistemic bounds enforced ({', '.join(all_violations)})",
                )
            )
        return env

    def _run_pre_sync(
        self,
        request: Request,
        audit: list[AuditEntry],
        *,
        concurrent: bool,
    ) -> tuple[Request, HookResult | None]:
        """Run pre-hooks: sequential mutating/structural hooks first, then concurrent read-only."""
        if not concurrent:
            for pre in self._pre:
                result = _call_pre_hook_sync(pre, request)
                audit.append(
                    AuditEntry("input", pre.name, result.action, result.rule, result.reason)
                )
                if result.action == "block":
                    return request, result
                if result.action == "modify" and result.request is not None:
                    request = result.request
            return request, None

        seq_hooks = [h for h in self._pre if _is_sequential_pre_hook(h)]
        par_hooks = [h for h in self._pre if not _is_sequential_pre_hook(h)]

        for pre in seq_hooks:
            result = _call_pre_hook_sync(pre, request)
            audit.append(AuditEntry("input", pre.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return request, result
            if result.action == "modify" and result.request is not None:
                request = result.request

        if not par_hooks:
            return request, None

        if len(par_hooks) == 1:
            hook = par_hooks[0]
            result = _call_pre_hook_sync(hook, request)
            audit.append(AuditEntry("input", hook.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return request, result
            if result.action == "modify" and result.request is not None:
                request = result.request
            return request, None

        req_snapshot = Request(question=request.question, metadata=dict(request.metadata))
        with ThreadPoolExecutor(max_workers=len(par_hooks)) as pool:
            futures = [pool.submit(_call_pre_hook_sync, hook, req_snapshot) for hook in par_hooks]
            results = [fut.result() for fut in futures]

        first_block: HookResult | None = None
        for hook, result in zip(par_hooks, results, strict=True):
            audit.append(AuditEntry("input", hook.name, result.action, result.rule, result.reason))
            if result.action == "block" and first_block is None:
                first_block = result
            elif first_block is None and result.action == "modify" and result.request is not None:
                request = result.request
        return request, first_block

    async def _run_pre_async(
        self,
        request: Request,
        audit: list[AuditEntry],
        *,
        concurrent: bool,
    ) -> tuple[Request, HookResult | None]:
        """Async pre-hooks: sequential mutating/structural hooks first, then `asyncio.gather`."""
        if not concurrent:
            for pre in self._pre:
                result = await _call_pre_hook_async(pre, request)
                audit.append(
                    AuditEntry("input", pre.name, result.action, result.rule, result.reason)
                )
                if result.action == "block":
                    return request, result
                if result.action == "modify" and result.request is not None:
                    request = result.request
            return request, None

        seq_hooks = [h for h in self._pre if _is_sequential_pre_hook(h)]
        par_hooks = [h for h in self._pre if not _is_sequential_pre_hook(h)]

        for pre in seq_hooks:
            result = await _call_pre_hook_async(pre, request)
            audit.append(AuditEntry("input", pre.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return request, result
            if result.action == "modify" and result.request is not None:
                request = result.request

        if not par_hooks:
            return request, None

        if len(par_hooks) == 1:
            hook = par_hooks[0]
            result = await _call_pre_hook_async(hook, request)
            audit.append(AuditEntry("input", hook.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return request, result
            if result.action == "modify" and result.request is not None:
                request = result.request
            return request, None

        req_snapshot = Request(question=request.question, metadata=dict(request.metadata))
        results = await _gather_hook_tasks(
            [_call_pre_hook_async(hook, req_snapshot) for hook in par_hooks]
        )

        first_block: HookResult | None = None
        for hook, result in zip(par_hooks, results, strict=True):
            audit.append(AuditEntry("input", hook.name, result.action, result.rule, result.reason))
            if result.action == "block" and first_block is None:
                first_block = result
            elif first_block is None and result.action == "modify" and result.request is not None:
                request = result.request
        return request, first_block

    def _run_post(
        self,
        request: Request,
        answer: Answer,
        audit: list[AuditEntry],
        *,
        concurrent: bool = True,
    ) -> tuple[Answer, HookResult | None]:
        """Run post-hooks; return the (possibly modified) answer and the first blocking result."""
        if not concurrent:
            for post in self._post:
                result = _call_post_hook_sync(post, request, answer)
                audit.append(
                    AuditEntry("output", post.name, result.action, result.rule, result.reason)
                )
                if result.action == "block":
                    return answer, result
                if result.action == "modify" and result.answer is not None:
                    answer = result.answer
            return answer, None

        seq_hooks = [h for h in self._post if _is_sequential_post_hook(h)]
        par_hooks = [h for h in self._post if not _is_sequential_post_hook(h)]

        for post in seq_hooks:
            result = _call_post_hook_sync(post, request, answer)
            audit.append(AuditEntry("output", post.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if result.action == "modify" and result.answer is not None:
                answer = result.answer

        if not par_hooks:
            return answer, None

        if len(par_hooks) == 1:
            hook = par_hooks[0]
            result = _call_post_hook_sync(hook, request, answer)
            audit.append(AuditEntry("output", hook.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if result.action == "modify" and result.answer is not None:
                answer = result.answer
            return answer, None

        ans_snapshot = Answer(text=answer.text, citations=list(answer.citations))
        with ThreadPoolExecutor(max_workers=len(par_hooks)) as pool:
            futures = [
                pool.submit(_call_post_hook_sync, hook, request, ans_snapshot) for hook in par_hooks
            ]
            results = [fut.result() for fut in futures]

        first_block: HookResult | None = None
        for hook, result in zip(par_hooks, results, strict=True):
            audit.append(AuditEntry("output", hook.name, result.action, result.rule, result.reason))
            if result.action == "block" and first_block is None:
                first_block = result
            elif first_block is None and result.action == "modify" and result.answer is not None:
                answer = result.answer
        return answer, first_block

    async def _run_post_async(
        self,
        request: Request,
        answer: Answer,
        audit: list[AuditEntry],
        *,
        concurrent: bool = True,
    ) -> tuple[Answer, HookResult | None]:
        """Async post-hooks: sequential structural/policy hooks first, then `asyncio.gather`."""
        if not concurrent:
            for post in self._post:
                result = await _call_post_hook_async(post, request, answer)
                audit.append(
                    AuditEntry("output", post.name, result.action, result.rule, result.reason)
                )
                if result.action == "block":
                    return answer, result
                if result.action == "modify" and result.answer is not None:
                    answer = result.answer
            return answer, None

        seq_hooks = [h for h in self._post if _is_sequential_post_hook(h)]
        par_hooks = [h for h in self._post if not _is_sequential_post_hook(h)]

        for post in seq_hooks:
            result = await _call_post_hook_async(post, request, answer)
            audit.append(AuditEntry("output", post.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if result.action == "modify" and result.answer is not None:
                answer = result.answer

        if not par_hooks:
            return answer, None

        if len(par_hooks) == 1:
            hook = par_hooks[0]
            result = await _call_post_hook_async(hook, request, answer)
            audit.append(AuditEntry("output", hook.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if result.action == "modify" and result.answer is not None:
                answer = result.answer
            return answer, None

        ans_snapshot = Answer(text=answer.text, citations=list(answer.citations))
        results = await _gather_hook_tasks(
            [_call_post_hook_async(hook, request, ans_snapshot) for hook in par_hooks]
        )

        first_block: HookResult | None = None
        for hook, result in zip(par_hooks, results, strict=True):
            audit.append(AuditEntry("output", hook.name, result.action, result.rule, result.reason))
            if result.action == "block" and first_block is None:
                first_block = result
            elif first_block is None and result.action == "modify" and result.answer is not None:
                answer = result.answer
        return answer, first_block

    def _finalize_response(
        self,
        *,
        answer: Answer,
        blocked: bool,
        audit: list[AuditEntry],
        include_provenance: bool | None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None,
        corpus_index: CorpusIndex | None,
        missing_axes: Sequence[str] | None,
        claim_id: str | None,
        actor: str | None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> GatewayResponse:
        provenance = self._resolve_provenance(
            answer=answer,
            blocked=blocked,
            audit=audit,
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
        )
        self._record_audit(audit)
        return GatewayResponse(answer=answer, blocked=blocked, audit=audit, provenance=provenance)

    def process(
        self,
        question: str,
        *,
        concurrent_hooks: bool | None = None,
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> GatewayResponse:
        use_concurrent = self._concurrent_hooks if concurrent_hooks is None else concurrent_hooks
        audit: list[AuditEntry] = []
        request = Request(question=question)

        request, pre_blocked = self._run_pre_sync(request, audit, concurrent=use_concurrent)
        if pre_blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_input(pre_blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )

        answer = _call_handler_sync(self._handler, request.question, None)
        answer, blocked = self._run_post(request, answer, audit, concurrent=use_concurrent)

        if blocked is not None:
            # GW-12: one corrected retry before falling back.
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer = _call_handler_sync(self._handler, request.question, correction)
            answer, blocked = self._run_post(request, answer, audit, concurrent=use_concurrent)

        if blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
        return self._finalize_response(
            answer=answer,
            blocked=False,
            audit=audit,
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
        )

    async def aprocess(
        self,
        question: str,
        *,
        concurrent_hooks: bool | None = None,
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> GatewayResponse:
        """Async gateway execution supporting sync and native async hooks and handlers."""
        use_concurrent = self._concurrent_hooks if concurrent_hooks is None else concurrent_hooks
        audit: list[AuditEntry] = []
        request = Request(question=question)

        request, pre_blocked = await self._run_pre_async(request, audit, concurrent=use_concurrent)
        if pre_blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_input(pre_blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )

        answer = await _call_handler_async(self._handler, request.question, None)
        answer, blocked = await self._run_post_async(
            request, answer, audit, concurrent=use_concurrent
        )

        if blocked is not None:
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer = await _call_handler_async(self._handler, request.question, correction)
            answer, blocked = await self._run_post_async(
                request, answer, audit, concurrent=use_concurrent
            )

        if blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
        return self._finalize_response(
            answer=answer,
            blocked=False,
            audit=audit,
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
        )

    def _run_buffered_attempt_sync(
        self,
        question: str,
        correction: str | None,
    ) -> Generator[StreamEvent, None, tuple[Answer, list[str]]]:
        """Execute one sync generation attempt, forwarding only phase events and buffering text."""
        stream_fn = getattr(self._handler, "stream", None)
        if not callable(stream_fn):
            yield StreamEvent(type="phase", phase="generate")
            answer = _call_handler_sync(self._handler, question, correction)
            return answer, []

        raw = stream_fn(question, correction)
        chunks: list[str] = []
        returned_answer: Answer | None = None
        saw_phase = False
        try:
            it = iter(raw)
            while True:
                try:
                    item = next(it)
                except StopIteration as stop:
                    if isinstance(stop.value, Answer):
                        returned_answer = stop.value
                    break
                if isinstance(item, StreamEvent):
                    if item.type == "phase":
                        saw_phase = True
                        yield item
                    elif item.type == "delta" and item.delta:
                        chunks.append(item.delta)
                elif isinstance(item, Answer):
                    returned_answer = item
                elif isinstance(item, str):
                    if not saw_phase:
                        saw_phase = True
                        yield StreamEvent(type="phase", phase="generate")
                    chunks.append(item)
        finally:
            _close_sync_stream(raw)

        if returned_answer is None:
            returned_answer = Answer(text="".join(chunks), citations=[])
        return returned_answer, chunks

    def stream(
        self,
        question: str,
        *,
        concurrent_hooks: bool | None = None,
        incremental_stream: bool = False,
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> Iterator[StreamEvent]:
        """Safe synchronous streaming over the gateway.

        All pre-hooks finish before generation starts. By default (`incremental_stream=False`),
        draft tokens are buffered through critique retries and all post-hooks so zero unsafe or
        uncited delta events are ever emitted on a blocked or retried response. When
        `incremental_stream=True`, full-answer blocking post-hooks (`SchemaGuard`, `PolicyGuard`
        including `require_citation` and `forbid_patterns`, `ToxicityGuard`, `TopicalityGuard`, or
        `terminal_only=True`) automatically fall back to safe buffering so cross-sentence blocks
        emit zero unapproved deltas; sentence-by-sentence streaming is used only when no
        terminal-only post-hook is attached (e.g. sentence-safe redactors or no post-hooks).
        """
        use_concurrent = self._concurrent_hooks if concurrent_hooks is None else concurrent_hooks
        audit: list[AuditEntry] = []
        request = Request(question=question)

        yield StreamEvent(type="phase", phase="input_guards")
        request, pre_blocked = self._run_pre_sync(request, audit, concurrent=use_concurrent)
        if pre_blocked is not None:
            resp = self._finalize_response(
                answer=fallback.blocked_input(pre_blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="blocked", response=resp)
            return

        stream_fn = getattr(self._handler, "stream", None)
        can_incremental = (
            incremental_stream
            and callable(stream_fn)
            and not _has_terminal_only_post_hook(self._post)
        )

        if can_incremental and callable(stream_fn):
            raw = stream_fn(request.question, None)
            buf = ""
            emitted_parts: list[str] = []
            returned_answer: Answer | None = None
            saw_phase = False
            blocked: HookResult | None = None
            try:
                it = iter(raw)
                while True:
                    try:
                        item = next(it)
                    except StopIteration as stop:
                        if isinstance(stop.value, Answer):
                            returned_answer = stop.value
                        break
                    if isinstance(item, StreamEvent):
                        if item.type == "phase":
                            saw_phase = True
                            yield item
                            continue
                        if item.type == "delta":
                            buf += item.delta
                    elif isinstance(item, Answer):
                        returned_answer = item
                        continue
                    elif isinstance(item, str):
                        if not saw_phase:
                            saw_phase = True
                            yield StreamEvent(type="phase", phase="generate")
                        buf += item

                    sentences, buf = _pop_complete_sentences(buf)
                    for sentence in sentences:
                        sent_audit: list[AuditEntry] = []
                        checked, sent_blocked = self._run_post(
                            request,
                            Answer(text=sentence, citations=[]),
                            sent_audit,
                            concurrent=use_concurrent,
                        )
                        if sent_blocked is not None:
                            audit.extend(sent_audit)
                            blocked = sent_blocked
                            break
                        emitted_parts.append(checked.text)
                        yield StreamEvent(type="delta", delta=checked.text)
                    if blocked is not None:
                        break
            finally:
                _close_sync_stream(raw)

            if blocked is not None:
                resp = self._finalize_response(
                    answer=fallback.blocked_output(blocked.reason),
                    blocked=True,
                    audit=audit,
                    include_provenance=include_provenance,
                    upstream_provenance=upstream_provenance,
                    corpus_index=corpus_index,
                    missing_axes=missing_axes,
                    claim_id=claim_id,
                    actor=actor,
                    proposed_grade=proposed_grade,
                    proposed_confidence_bound=proposed_confidence_bound,
                )
                yield StreamEvent(type="blocked", response=resp)
                return

            if buf:
                tail_audit: list[AuditEntry] = []
                checked_tail, tail_blocked = self._run_post(
                    request,
                    Answer(text=buf, citations=[]),
                    tail_audit,
                    concurrent=use_concurrent,
                )
                if tail_blocked is not None:
                    audit.extend(tail_audit)
                    resp = self._finalize_response(
                        answer=fallback.blocked_output(tail_blocked.reason),
                        blocked=True,
                        audit=audit,
                        include_provenance=include_provenance,
                        upstream_provenance=upstream_provenance,
                        corpus_index=corpus_index,
                        missing_axes=missing_axes,
                        claim_id=claim_id,
                        actor=actor,
                        proposed_grade=proposed_grade,
                        proposed_confidence_bound=proposed_confidence_bound,
                    )
                    yield StreamEvent(type="blocked", response=resp)
                    return
                emitted_parts.append(checked_tail.text)
                yield StreamEvent(type="delta", delta=checked_tail.text)

            final_text = "".join(emitted_parts)
            final_citations = returned_answer.citations if returned_answer is not None else []
            answer = Answer(text=final_text, citations=final_citations)
            yield StreamEvent(type="phase", phase="output_guards")
            answer, final_blocked = self._run_post(
                request, answer, audit, concurrent=use_concurrent
            )
            if final_blocked is not None:
                resp = self._finalize_response(
                    answer=fallback.blocked_output(final_blocked.reason),
                    blocked=True,
                    audit=audit,
                    include_provenance=include_provenance,
                    upstream_provenance=upstream_provenance,
                    corpus_index=corpus_index,
                    missing_axes=missing_axes,
                    claim_id=claim_id,
                    actor=actor,
                    proposed_grade=proposed_grade,
                    proposed_confidence_bound=proposed_confidence_bound,
                )
                yield StreamEvent(type="blocked", response=resp)
                return

            resp = self._finalize_response(
                answer=answer,
                blocked=False,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="complete", response=resp)
            return

        # Default safe buffered mode (also mandatory fallback when terminal-only guards are active).
        answer, buffered_chunks = yield from self._run_buffered_attempt_sync(request.question, None)
        yield StreamEvent(type="phase", phase="output_guards")
        answer, blocked = self._run_post(request, answer, audit, concurrent=use_concurrent)

        if blocked is not None:
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer, buffered_chunks = yield from self._run_buffered_attempt_sync(
                request.question, correction
            )
            yield StreamEvent(type="phase", phase="output_guards")
            answer, blocked = self._run_post(request, answer, audit, concurrent=use_concurrent)

        if blocked is not None:
            resp = self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="blocked", response=resp)
            return

        resp = self._finalize_response(
            answer=answer,
            blocked=False,
            audit=audit,
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
        )
        deltas = (
            [c for c in buffered_chunks if c]
            if buffered_chunks and "".join(buffered_chunks) == answer.text
            else _chunk_verified_text(answer.text)
        )
        for delta in deltas:
            yield StreamEvent(type="delta", delta=delta)
        yield StreamEvent(type="complete", response=resp)

    async def _collect_buffered_attempt_async(
        self,
        question: str,
        correction: str | None,
    ) -> AsyncIterator[StreamEvent | tuple[Answer, list[str]]]:
        """Async attempt runner: yields only phase events, then final `(Answer, chunks)` tuple."""
        astream_fn = getattr(self._handler, "astream", None)
        stream_fn = getattr(self._handler, "stream", None)

        if callable(astream_fn):
            raw = astream_fn(question, correction)
            chunks: list[str] = []
            returned_answer: Answer | None = None
            saw_phase = False
            try:
                async for item in raw:
                    if isinstance(item, StreamEvent):
                        if item.type == "phase":
                            saw_phase = True
                            yield item
                        elif item.type == "delta" and item.delta:
                            chunks.append(item.delta)
                    elif isinstance(item, Answer):
                        returned_answer = item
                    elif isinstance(item, str):
                        if not saw_phase:
                            saw_phase = True
                            yield StreamEvent(type="phase", phase="generate")
                        chunks.append(item)
            finally:
                await _close_async_stream(raw)
            if returned_answer is None:
                returned_answer = Answer(text="".join(chunks), citations=[])
            yield (returned_answer, chunks)
            return

        if callable(stream_fn):
            raw_sync = stream_fn(question, correction)
            chunks = []
            returned_answer = None
            saw_phase = False
            try:
                it = iter(raw_sync)
                while True:
                    has_item, item = await asyncio.to_thread(_next_sync_stream_item, it)
                    if not has_item:
                        if isinstance(item, Answer):
                            returned_answer = item
                        break
                    if isinstance(item, StreamEvent):
                        if item.type == "phase":
                            saw_phase = True
                            yield item
                        elif item.type == "delta" and item.delta:
                            chunks.append(item.delta)
                    elif isinstance(item, Answer):
                        returned_answer = item
                    elif isinstance(item, str):
                        if not saw_phase:
                            saw_phase = True
                            yield StreamEvent(type="phase", phase="generate")
                        chunks.append(item)
            finally:
                _close_sync_stream(raw_sync)
            if returned_answer is None:
                returned_answer = Answer(text="".join(chunks), citations=[])
            yield (returned_answer, chunks)
            return

        yield StreamEvent(type="phase", phase="generate")
        answer = await _call_handler_async(self._handler, question, correction)
        yield (answer, [])

    async def astream(
        self,
        question: str,
        *,
        concurrent_hooks: bool | None = None,
        incremental_stream: bool = False,
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Safe asynchronous streaming over the gateway with guaranteed stream cleanup.

        Synchronous `handler.stream` iterators are advanced via `asyncio.to_thread` so blocking
        generators never stall the event loop. As in `Gateway.stream`, full-answer blocking
        post-hooks (`SchemaGuard`, `PolicyGuard`, `ToxicityGuard`, `TopicalityGuard`, or
        `terminal_only=True`) always buffer through post-hooks even when `incremental_stream=True`
        so zero unapproved deltas are emitted on block; sentence-by-sentence streaming runs only
        when no terminal-only post-hook is attached.
        """
        use_concurrent = self._concurrent_hooks if concurrent_hooks is None else concurrent_hooks
        audit: list[AuditEntry] = []
        request = Request(question=question)

        yield StreamEvent(type="phase", phase="input_guards")
        request, pre_blocked = await self._run_pre_async(request, audit, concurrent=use_concurrent)
        if pre_blocked is not None:
            resp = self._finalize_response(
                answer=fallback.blocked_input(pre_blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="blocked", response=resp)
            return

        astream_fn = getattr(self._handler, "astream", None)
        stream_fn = getattr(self._handler, "stream", None)
        can_incremental = (
            incremental_stream
            and (callable(astream_fn) or callable(stream_fn))
            and not _has_terminal_only_post_hook(self._post)
        )

        if can_incremental and (callable(astream_fn) or callable(stream_fn)):
            buf = ""
            emitted_parts: list[str] = []
            returned_answer: Answer | None = None
            saw_phase = False
            blocked: HookResult | None = None

            if callable(astream_fn):
                raw_async = astream_fn(request.question, None)
                try:
                    async for item in raw_async:
                        if isinstance(item, StreamEvent):
                            if item.type == "phase":
                                saw_phase = True
                                yield item
                                continue
                            if item.type == "delta":
                                buf += item.delta
                        elif isinstance(item, Answer):
                            returned_answer = item
                            continue
                        elif isinstance(item, str):
                            if not saw_phase:
                                saw_phase = True
                                yield StreamEvent(type="phase", phase="generate")
                            buf += item

                        sentences, buf = _pop_complete_sentences(buf)
                        for sentence in sentences:
                            sent_audit: list[AuditEntry] = []
                            checked, sent_blocked = await self._run_post_async(
                                request,
                                Answer(text=sentence, citations=[]),
                                sent_audit,
                                concurrent=use_concurrent,
                            )
                            if sent_blocked is not None:
                                audit.extend(sent_audit)
                                blocked = sent_blocked
                                break
                            emitted_parts.append(checked.text)
                            yield StreamEvent(type="delta", delta=checked.text)
                        if blocked is not None:
                            break
                finally:
                    await _close_async_stream(raw_async)
            elif callable(stream_fn):
                raw_sync = stream_fn(request.question, None)
                try:
                    it = iter(raw_sync)
                    while True:
                        has_item, item = await asyncio.to_thread(_next_sync_stream_item, it)
                        if not has_item:
                            if isinstance(item, Answer):
                                returned_answer = item
                            break
                        if isinstance(item, StreamEvent):
                            if item.type == "phase":
                                saw_phase = True
                                yield item
                                continue
                            if item.type == "delta":
                                buf += item.delta
                        elif isinstance(item, Answer):
                            returned_answer = item
                            continue
                        elif isinstance(item, str):
                            if not saw_phase:
                                saw_phase = True
                                yield StreamEvent(type="phase", phase="generate")
                            buf += item

                        sentences, buf = _pop_complete_sentences(buf)
                        for sentence in sentences:
                            sent_audit = []
                            checked, sent_blocked = await self._run_post_async(
                                request,
                                Answer(text=sentence, citations=[]),
                                sent_audit,
                                concurrent=use_concurrent,
                            )
                            if sent_blocked is not None:
                                audit.extend(sent_audit)
                                blocked = sent_blocked
                                break
                            emitted_parts.append(checked.text)
                            yield StreamEvent(type="delta", delta=checked.text)
                        if blocked is not None:
                            break
                finally:
                    _close_sync_stream(raw_sync)

            if blocked is not None:
                resp = self._finalize_response(
                    answer=fallback.blocked_output(blocked.reason),
                    blocked=True,
                    audit=audit,
                    include_provenance=include_provenance,
                    upstream_provenance=upstream_provenance,
                    corpus_index=corpus_index,
                    missing_axes=missing_axes,
                    claim_id=claim_id,
                    actor=actor,
                    proposed_grade=proposed_grade,
                    proposed_confidence_bound=proposed_confidence_bound,
                )
                yield StreamEvent(type="blocked", response=resp)
                return

            if buf:
                tail_audit: list[AuditEntry] = []
                checked_tail, tail_blocked = await self._run_post_async(
                    request,
                    Answer(text=buf, citations=[]),
                    tail_audit,
                    concurrent=use_concurrent,
                )
                if tail_blocked is not None:
                    audit.extend(tail_audit)
                    resp = self._finalize_response(
                        answer=fallback.blocked_output(tail_blocked.reason),
                        blocked=True,
                        audit=audit,
                        include_provenance=include_provenance,
                        upstream_provenance=upstream_provenance,
                        corpus_index=corpus_index,
                        missing_axes=missing_axes,
                        claim_id=claim_id,
                        actor=actor,
                        proposed_grade=proposed_grade,
                        proposed_confidence_bound=proposed_confidence_bound,
                    )
                    yield StreamEvent(type="blocked", response=resp)
                    return
                emitted_parts.append(checked_tail.text)
                yield StreamEvent(type="delta", delta=checked_tail.text)

            final_text = "".join(emitted_parts)
            final_citations = returned_answer.citations if returned_answer is not None else []
            answer = Answer(text=final_text, citations=final_citations)
            yield StreamEvent(type="phase", phase="output_guards")
            answer, final_blocked = await self._run_post_async(
                request, answer, audit, concurrent=use_concurrent
            )
            if final_blocked is not None:
                resp = self._finalize_response(
                    answer=fallback.blocked_output(final_blocked.reason),
                    blocked=True,
                    audit=audit,
                    include_provenance=include_provenance,
                    upstream_provenance=upstream_provenance,
                    corpus_index=corpus_index,
                    missing_axes=missing_axes,
                    claim_id=claim_id,
                    actor=actor,
                    proposed_grade=proposed_grade,
                    proposed_confidence_bound=proposed_confidence_bound,
                )
                yield StreamEvent(type="blocked", response=resp)
                return

            resp = self._finalize_response(
                answer=answer,
                blocked=False,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="complete", response=resp)
            return

        # Default safe buffered async mode.
        answer = Answer(text="", citations=[])
        buffered_chunks: list[str] = []
        attempt1 = self._collect_buffered_attempt_async(request.question, None)
        try:
            async for item in attempt1:
                if isinstance(item, StreamEvent):
                    yield item
                else:
                    answer, buffered_chunks = item
        finally:
            await _close_async_stream(attempt1)

        yield StreamEvent(type="phase", phase="output_guards")
        answer, blocked = await self._run_post_async(
            request, answer, audit, concurrent=use_concurrent
        )

        if blocked is not None:
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            buffered_chunks = []
            attempt2 = self._collect_buffered_attempt_async(request.question, correction)
            try:
                async for item in attempt2:
                    if isinstance(item, StreamEvent):
                        yield item
                    else:
                        answer, buffered_chunks = item
            finally:
                await _close_async_stream(attempt2)
            yield StreamEvent(type="phase", phase="output_guards")
            answer, blocked = await self._run_post_async(
                request, answer, audit, concurrent=use_concurrent
            )

        if blocked is not None:
            resp = self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                audit=audit,
                include_provenance=include_provenance,
                upstream_provenance=upstream_provenance,
                corpus_index=corpus_index,
                missing_axes=missing_axes,
                claim_id=claim_id,
                actor=actor,
                proposed_grade=proposed_grade,
                proposed_confidence_bound=proposed_confidence_bound,
            )
            yield StreamEvent(type="blocked", response=resp)
            return

        resp = self._finalize_response(
            answer=answer,
            blocked=False,
            audit=audit,
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence_bound=proposed_confidence_bound,
        )
        deltas = (
            [c for c in buffered_chunks if c]
            if buffered_chunks and "".join(buffered_chunks) == answer.text
            else _chunk_verified_text(answer.text)
        )
        for delta in deltas:
            yield StreamEvent(type="delta", delta=delta)
        yield StreamEvent(type="complete", response=resp)
