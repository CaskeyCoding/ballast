"""The gateway: run ordered pre-hooks, the handler, then post-hooks, with short-circuit and audit.

`Gateway` wraps any `question -> Answer` handler (the RAG). Each guardrail is a hook; a hook can
allow, block (short-circuit to a typed fallback), or modify the request/answer. Every decision is
recorded in an audit trail so you can see what was blocked, redacted, or rewritten and which rule.

Callers may optionally opt into epistemic provenance (`include_provenance=True` or passing
`upstream_provenance`) to attach a monotone `EpistemicEnvelope` to `GatewayResponse.provenance`.
When not opted in, `Gateway.process()` behaves identically to the sequential baseline with
`provenance=None`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Protocol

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
from ballast.gateway.types import (
    Answer,
    AuditEntry,
    GatewayResponse,
    HookResult,
    Request,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Answer",
    "AuditEntry",
    "Gateway",
    "GatewayResponse",
    "Handler",
    "HookResult",
    "PostHook",
    "PreHook",
    "Request",
]


class PreHook(Protocol):
    name: str

    def check(self, request: Request) -> HookResult: ...


class PostHook(Protocol):
    name: str

    def check(self, request: Request, answer: Answer) -> HookResult: ...


# handler: (question, correction) -> Answer. correction is None on the first attempt; on an output
# guardrail block the gateway retries once with the failing rule's message (GW-12).
Handler = Callable[[str, str | None], Answer]


@lru_cache(maxsize=1)
def _default_corpus_index() -> CorpusIndex | None:
    if DEFAULT_CORPUS_DIR.is_dir():
        try:
            return CorpusIndex.from_corpus_dir(DEFAULT_CORPUS_DIR)
        except ValueError:
            return None
    return None


class Gateway:
    def __init__(
        self,
        handler: Handler,
        *,
        pre_hooks: Sequence[PreHook] = (),
        post_hooks: Sequence[PostHook] = (),
        trace: Trace | None = None,
        include_provenance: bool = False,
        corpus_index: CorpusIndex | None = None,
        provenance_actor: str = "gateway",
    ) -> None:
        self._handler = handler
        self._pre = list(pre_hooks)
        self._post = list(post_hooks)
        self._trace = trace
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

    def _run_post(
        self, request: Request, answer: Answer, audit: list[AuditEntry]
    ) -> tuple[Answer, HookResult | None]:
        """Run post-hooks; return the (possibly modified) answer and the first blocking result."""
        for post in self._post:
            result = post.check(request, answer)
            audit.append(AuditEntry("output", post.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if result.action == "modify" and result.answer is not None:
                answer = result.answer
        return answer, None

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
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[EpistemicEnvelope] | EpistemicEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence_bound: float | None = None,
    ) -> GatewayResponse:
        audit: list[AuditEntry] = []
        request = Request(question=question)

        for pre in self._pre:
            result = pre.check(request)
            audit.append(AuditEntry("input", pre.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return self._finalize_response(
                    answer=fallback.blocked_input(result.reason),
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
            if result.action == "modify" and result.request is not None:
                request = result.request

        answer = self._handler(request.question, None)
        answer, blocked = self._run_post(request, answer, audit)

        if blocked is not None:
            # GW-12: one corrected retry before falling back.
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer = self._handler(request.question, correction)
            answer, blocked = self._run_post(request, answer, audit)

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
