"""The gateway: run ordered pre-hooks, the handler, then post-hooks, with short-circuit and audit.

`Gateway` wraps any `question -> Answer` handler (the RAG). Each guardrail is a hook; a hook can
allow, block (short-circuit to a typed fallback), or modify the request/answer. Every decision is
recorded in an audit trail so you can see what was blocked, redacted, or rewritten and which rule.

Callers may optionally opt into epistemic provenance (`include_provenance=True` or passing
`upstream_provenance`) to attach a monotone `ProvenanceEnvelope` to `GatewayResponse.provenance`.
When not opted in, `Gateway.process()` behaves identically to the sequential baseline with
`provenance=None`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

from ballast.core.epistemic import (
    CorpusIndex,
    EpistemicGrade,
    compose_meet_all,
    confidence_cap_for,
    relay_claim,
)
from ballast.core.trace import Trace
from ballast.gateway import fallback
from ballast.gateway.types import (
    MAX_LINEAGE_STEPS,
    Answer,
    AuditEntry,
    GatewayResponse,
    HookResult,
    ProvenanceEnvelope,
    Request,
    sha256_text,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Answer",
    "AuditEntry",
    "Gateway",
    "GatewayResponse",
    "Handler",
    "HookResult",
    "MAX_LINEAGE_STEPS",
    "PostHook",
    "PreHook",
    "ProvenanceEnvelope",
    "Request",
]

# Matches inline 1-based numeric citation brackets such as [1], [2], [1, 2], or invalid [0]/[-1].
_CITATION_BRACKET_RE = re.compile(r"\[(\s*-?\d+(?:\s*,\s*-?\d+)*\s*)\]")

_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:do\s+not|don't|does\s+not|doesn't)\s+have\s+"
        r"(?:enough|sufficient)\s+(?:information|context|evidence|details?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnot\s+enough\s+(?:information|context|evidence)\b", re.IGNORECASE),
    re.compile(r"\binsufficient\s+(?:information|context|evidence)\b", re.IGNORECASE),
    re.compile(
        r"\bno\s+information\s+in\s+the\s+(?:sources?|documents?|context)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+(?:do\s+not|don't)\s+know\b", re.IGNORECASE),
    re.compile(
        r"\b(?:cannot|can't|can\s+not|unable\s+to)\s+"
        r"(?:answer|say|determine|verify|confirm|tell|state)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the\s+)?(?:provided\s+|available\s+|supplied\s+)?"
        r"(?:sources?|documents?|context|passages?|materials?)"
        r"(?:\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\])?"
        r"\s+(?:do\s+not|don't|does\s+not|doesn't)\s+"
        r"(?:contain|mention|specify|provide|include|address|cover|discuss|state)\b",
        re.IGNORECASE,
    ),
)


class PreHook(Protocol):
    name: str

    def check(self, request: Request) -> HookResult: ...


class PostHook(Protocol):
    name: str

    def check(self, request: Request, answer: Answer) -> HookResult: ...


# handler: (question, correction) -> Answer. correction is None on the first attempt; on an output
# guardrail block the gateway retries once with the failing rule's message (GW-12).
Handler = Callable[[str, str | None], Answer]


def _is_abstention_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped == fallback.INSUFFICIENT:
        return True
    normalized = stripped.replace("\u2019", "'").replace("\u2018", "'")
    normalized = re.sub(r"\s+", " ", normalized)
    return any(pattern.search(normalized) for pattern in _ABSTENTION_PATTERNS)


def _parse_citation_indices(text: str) -> list[int]:
    """Extract all integer citation indices referenced in `[n]` / `[n, m]` markers in order."""
    indices: list[int] = []
    for match in _CITATION_BRACKET_RE.finditer(text):
        for token in match.group(1).split(","):
            indices.append(int(token.strip()))
    return indices


def _compact_lineage(
    entries: Iterable[str], *, already_truncated: bool = False
) -> tuple[tuple[str, ...], bool]:
    """Deduplicate lineage preserving order and bound length to `MAX_LINEAGE_STEPS`."""
    deduped = list(dict.fromkeys(entries))
    if len(deduped) > MAX_LINEAGE_STEPS:
        return tuple(deduped[-MAX_LINEAGE_STEPS:]), True
    return tuple(deduped), already_truncated


def _normalize_upstream_provenance(
    upstream_provenance: Sequence[ProvenanceEnvelope] | ProvenanceEnvelope | None,
) -> list[ProvenanceEnvelope]:
    if upstream_provenance is None:
        return []
    if isinstance(upstream_provenance, ProvenanceEnvelope):
        return [upstream_provenance]
    if isinstance(upstream_provenance, list | tuple):
        out: list[ProvenanceEnvelope] = []
        for item in upstream_provenance:
            if not isinstance(item, ProvenanceEnvelope):
                raise TypeError(
                    "upstream_provenance items must be ProvenanceEnvelope instances, "
                    f"got {type(item).__name__}"
                )
            out.append(item)
        return out
    raise TypeError(
        "upstream_provenance must be a ProvenanceEnvelope or a list/tuple of "
        f"ProvenanceEnvelope instances, got {type(upstream_provenance).__name__}"
    )


def _normalize_missing_axes(missing_axes: Sequence[str] | None) -> frozenset[str] | None:
    if missing_axes is None:
        return None
    if not isinstance(missing_axes, list | tuple | set | frozenset):
        raise TypeError(
            "missing_axes must be a list, tuple, set, or frozenset of str, "
            f"got {type(missing_axes).__name__}"
        )
    cleaned: set[str] = set()
    for axis in missing_axes:
        if not isinstance(axis, str):
            raise TypeError(f"missing_axes items must be str, got {type(axis).__name__}")
        stripped = axis.strip()
        if not stripped:
            raise ValueError("missing_axes items must be non-empty strings")
        cleaned.add(stripped)
    return frozenset(cleaned)


class Gateway:
    """Ordered pre-hook -> handler -> post-hook pipeline with optional epistemic provenance.

    When provenance is enabled, square-bracketed integers (`[1]`, `[1, 2]`) in answer text are
    parsed as 1-based inline source citations against the turn's supplied chunks; non-positive,
    out-of-range, or unverified markers fail closed to `abstained`.
    """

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
        if not isinstance(include_provenance, bool):
            raise TypeError(
                f"include_provenance must be bool, got {type(include_provenance).__name__}"
            )
        if corpus_index is not None and not isinstance(corpus_index, CorpusIndex):
            raise TypeError(
                f"corpus_index must be CorpusIndex or None, got {type(corpus_index).__name__}"
            )
        if not isinstance(provenance_actor, str):
            raise TypeError(f"provenance_actor must be str, got {type(provenance_actor).__name__}")
        if not provenance_actor.strip():
            raise ValueError("provenance_actor must be a non-empty string")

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

    def _validate_provenance_inputs(
        self,
        *,
        include_provenance: bool | None,
        upstream_provenance: Sequence[ProvenanceEnvelope] | ProvenanceEnvelope | None,
        corpus_index: CorpusIndex | None,
        missing_axes: Sequence[str] | None,
        claim_id: str | None,
        actor: str | None,
        proposed_grade: EpistemicGrade | None,
        proposed_confidence: float | None,
    ) -> tuple[
        bool,
        list[ProvenanceEnvelope],
        CorpusIndex | None,
        frozenset[str] | None,
        str | None,
        str,
        EpistemicGrade | None,
        float | None,
    ]:
        """Validate all provenance arguments fail-fast BEFORE any pre-hook or handler executes."""
        if include_provenance is not None and not isinstance(include_provenance, bool):
            raise TypeError(
                f"include_provenance must be bool or None, got {type(include_provenance).__name__}"
            )
        upstream_list = _normalize_upstream_provenance(upstream_provenance)
        if corpus_index is not None and not isinstance(corpus_index, CorpusIndex):
            raise TypeError(
                f"corpus_index must be CorpusIndex or None, got {type(corpus_index).__name__}"
            )
        local_missing = _normalize_missing_axes(missing_axes)

        if claim_id is not None:
            if not isinstance(claim_id, str):
                raise TypeError(f"claim_id must be str or None, got {type(claim_id).__name__}")
            if not claim_id.strip():
                raise ValueError("claim_id must be a non-empty string")

        resolved_actor = self._provenance_actor
        if actor is not None:
            if not isinstance(actor, str):
                raise TypeError(f"actor must be str or None, got {type(actor).__name__}")
            if not actor.strip():
                raise ValueError("actor must be a non-empty string")
            resolved_actor = actor

        if proposed_grade is not None and not isinstance(proposed_grade, EpistemicGrade):
            raise TypeError(
                "proposed_grade must be EpistemicGrade or None, "
                f"got {type(proposed_grade).__name__}"
            )

        validated_conf: float | None = None
        if proposed_confidence is not None:
            if not isinstance(proposed_confidence, int | float) or isinstance(
                proposed_confidence, bool
            ):
                raise TypeError(
                    "proposed_confidence must be a finite int or float, "
                    f"got {type(proposed_confidence).__name__}"
                )
            validated_conf = float(proposed_confidence)
            if not math.isfinite(validated_conf) or validated_conf < 0.0 or validated_conf > 1.0:
                raise ValueError(
                    f"proposed_confidence must be finite and in [0.0, 1.0], got {validated_conf}"
                )

        want = (self._include_provenance if include_provenance is None else include_provenance) or (
            upstream_provenance is not None
        )
        resolved_index = corpus_index if corpus_index is not None else self._corpus_index
        if want and resolved_index is None:
            raise ValueError(
                "include_provenance requires an explicit corpus_index "
                "(or a gateway constructed via build_gateway)"
            )

        return (
            want,
            upstream_list,
            resolved_index,
            local_missing,
            claim_id,
            resolved_actor,
            proposed_grade,
            validated_conf,
        )

    def _resolve_provenance(
        self,
        *,
        answer: Answer,
        blocked: bool,
        modified_by_post: bool,
        audit: list[AuditEntry],
        want: bool,
        upstream_list: list[ProvenanceEnvelope],
        resolved_index: CorpusIndex | None,
        local_missing: frozenset[str] | None,
        claim_id: str | None,
        resolved_actor: str,
        proposed_grade: EpistemicGrade | None,
        proposed_confidence: float | None,
    ) -> ProvenanceEnvelope | None:
        if not want:
            return None
        assert resolved_index is not None  # guaranteed by _validate_provenance_inputs

        shown_text = answer.text.strip()
        statement = shown_text or fallback.INSUFFICIENT
        local_missing_set: frozenset[str] = (
            local_missing if local_missing is not None else frozenset()
        )

        # Determine the ordered 1-based supplied sources for this turn.
        if answer.supplied_chunk_ids is not None:
            supplied_ids = answer.supplied_chunk_ids
        else:
            supplied_ids = tuple(
                str(c.get("chunk_id", "")).strip()
                for c in answer.citations
                if isinstance(c, dict) and str(c.get("chunk_id", "")).strip()
            )

        # If a post-hook altered the shown answer after generation, the prior critic verdict no
        # longer covers the shown text.
        effective_critic: bool | None = None if modified_by_post else answer.critic_supported
        local_violations: list[str] = []
        if modified_by_post:
            local_violations.append("output_modified_by_post_hook")

        # Parse [n] citation markers from the actual shown answer text and verify against the
        # active corpus index.
        marker_indices = _parse_citation_indices(shown_text)
        has_invalid_citation = False
        cited_ordered: list[str] = []
        seen_cited: set[str] = set()
        for idx in marker_indices:
            if idx < 1 or idx > len(supplied_ids):
                has_invalid_citation = True
                continue
            cid = supplied_ids[idx - 1]
            if not cid or cid not in resolved_index:
                has_invalid_citation = True
                continue
            if cid not in seen_cited:
                seen_cited.add(cid)
                cited_ordered.append(cid)

        if has_invalid_citation:
            local_violations.append("invalid_citation")
            cited_tuple: tuple[str, ...] = ()
        else:
            cited_tuple = tuple(cited_ordered)

        is_abstained = (
            blocked
            or answer.abstained
            or effective_critic is False
            or _is_abstention_text(shown_text)
            or has_invalid_citation
            or not cited_tuple
        )

        if is_abstained:
            local_grade = EpistemicGrade.ABSTAINED
            local_conf = 0.0
            local_accepted = False
            cited_tuple = ()
        elif effective_critic is True and not local_missing_set:
            local_grade = EpistemicGrade.CITED_FACT
            local_conf = confidence_cap_for(local_grade)
            local_accepted = not modified_by_post
        else:
            # Without an explicit passing critic verdict (or with unresolved missing axes),
            # never grant CITED_FACT; stop at BOUNDED_INFERENCE (<= 0.79).
            local_grade = EpistemicGrade.BOUNDED_INFERENCE
            local_conf = confidence_cap_for(local_grade)
            local_accepted = not modified_by_post

        if not upstream_list:
            if proposed_grade is not None:
                local_grade = EpistemicGrade(min(local_grade, proposed_grade))
                local_conf = min(local_conf, confidence_cap_for(local_grade))
            if proposed_confidence is not None:
                local_conf = min(local_conf, proposed_confidence, confidence_cap_for(local_grade))
            if local_grade == EpistemicGrade.ABSTAINED:
                local_conf = 0.0
                cited_tuple = ()
            target_id = claim_id or f"{resolved_actor}-hop0"
            if local_violations:
                note = f"hop0:{resolved_actor}:clamped({','.join(local_violations)})->{target_id}"
                audit.append(
                    AuditEntry(
                        "provenance",
                        resolved_actor,
                        "clamp",
                        ",".join(local_violations),
                        "provenance downgraded due to citation or post-hook verification check",
                    )
                )
            else:
                note = f"hop0:{resolved_actor}:emit->{target_id}"
            lineage, truncated = _compact_lineage((note,))
            return ProvenanceEnvelope(
                claim_id=target_id,
                statement=statement,
                grade=local_grade,
                confidence=min(local_conf, confidence_cap_for(local_grade)),
                cited_chunk_ids=cited_tuple,
                missing_axes=local_missing_set,
                hop_depth=0,
                lineage=lineage,
                lineage_truncated=truncated,
                answer_sha256=sha256_text(statement),
                answer_accepted=local_accepted and local_grade != EpistemicGrade.ABSTAINED,
                critic_supported=effective_critic,
            )

        # Compose upstream envelopes through the epistemic semilattice, compacting lineage.
        upstream_truncated = any(u.lineage_truncated for u in upstream_list)
        upstream_epistemic = [u.to_epistemic_envelope() for u in upstream_list]
        upstream_met = (
            upstream_epistemic[0]
            if len(upstream_epistemic) == 1
            else compose_meet_all(upstream_epistemic, actor=resolved_actor)
        )
        target_id = claim_id or upstream_met.claim_id

        # Honest relays (unspecified overrides) stay within both upstream and local bounds.
        # Explicit caller overrides above upstream or local bounds are passed through so
        # laundering checks flag and clamp attempted amplification.
        if is_abstained:
            relay_proposed_grade = EpistemicGrade.ABSTAINED
            relay_proposed_conf = 0.0
        else:
            if proposed_grade is None:
                relay_proposed_grade = EpistemicGrade(min(upstream_met.grade, local_grade))
            else:
                relay_proposed_grade = proposed_grade
                if proposed_grade > local_grade:
                    local_violations.append("grade_amplification")

            if proposed_confidence is None:
                relay_proposed_conf = min(
                    upstream_met.confidence_bound,
                    local_conf,
                    confidence_cap_for(relay_proposed_grade),
                )
            else:
                relay_proposed_conf = proposed_confidence
                if proposed_confidence > local_conf:
                    local_violations.append("confidence_inflation")

        relay = relay_claim(
            upstream_met,
            proposed_statement=statement,
            proposed_grade=relay_proposed_grade,
            proposed_confidence_bound=relay_proposed_conf,
            proposed_missing_axes=local_missing,
            new_evidence_chunk_ids=(),
            corpus_index=resolved_index,
            actor=resolved_actor,
            claim_id=target_id,
            strict=False,
        )
        relayed = relay.envelope

        # Enforce local cap as well (e.g. local abstention or no-critic BOUNDED_INFERENCE cap).
        enforced_grade = EpistemicGrade(min(relayed.grade, local_grade))
        enforced_cap = confidence_cap_for(enforced_grade)
        enforced_conf = min(relayed.confidence_bound, local_conf, enforced_cap)
        if enforced_grade == EpistemicGrade.ABSTAINED:
            enforced_conf = 0.0
            final_cited: tuple[str, ...] = ()
        else:
            # Preserve citation order: cited chunks from this hop, plus valid upstream evidence if
            # this hop carried verified citations.
            merged_cited = list(cited_tuple)
            for cid in sorted(relayed.evidence_chunk_ids):
                if cid not in seen_cited:
                    seen_cited.add(cid)
                    merged_cited.append(cid)
            final_cited = tuple(merged_cited)

        all_violations = list(dict.fromkeys([*relay.violations, *local_violations]))
        statement_changed = relayed.statement != statement
        final_accepted = (
            local_accepted
            and enforced_grade != EpistemicGrade.ABSTAINED
            and not statement_changed
            and not relay.laundering_blocked
            and not local_violations
        )

        raw_lineage = list(relayed.lineage)
        local_only_violations = [v for v in local_violations if v not in relay.violations]
        if local_only_violations:
            raw_lineage.append(
                f"hop{relayed.hop_depth}:{resolved_actor}:"
                f"clamped({','.join(local_only_violations)})->{target_id}"
            )
        lineage, truncated = _compact_lineage(raw_lineage, already_truncated=upstream_truncated)

        if all_violations:
            audit.append(
                AuditEntry(
                    "provenance",
                    resolved_actor,
                    "clamp",
                    ",".join(all_violations),
                    "epistemic bounds enforced across hop",
                )
            )

        return ProvenanceEnvelope(
            claim_id=relayed.claim_id,
            statement=relayed.statement,
            grade=enforced_grade,
            confidence=enforced_conf,
            cited_chunk_ids=final_cited,
            missing_axes=relayed.missing_axes,
            hop_depth=relayed.hop_depth,
            lineage=lineage,
            lineage_truncated=truncated,
            answer_sha256=sha256_text(relayed.statement),
            answer_accepted=final_accepted,
            critic_supported=effective_critic,
        )

    def _run_post(
        self, request: Request, answer: Answer, audit: list[AuditEntry]
    ) -> tuple[Answer, HookResult | None, bool]:
        """Run post-hooks; return (answer, first blocking result, modified_text)."""
        modified_text = False
        for post in self._post:
            result = post.check(request, answer)
            audit.append(AuditEntry("output", post.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result, modified_text
            if result.action == "modify" and result.answer is not None:
                if result.answer.text != answer.text:
                    modified_text = True
                # Preserve pipeline supplied_chunk_ids / abstained if the post-hook rebuilt Answer.
                updated = result.answer
                if updated.supplied_chunk_ids is None and answer.supplied_chunk_ids is not None:
                    updated = Answer(
                        text=updated.text,
                        citations=updated.citations,
                        supplied_chunk_ids=answer.supplied_chunk_ids,
                        critic_supported=None if modified_text else answer.critic_supported,
                        abstained=answer.abstained,
                    )
                answer = updated
        return answer, None, modified_text

    def _finalize_response(
        self,
        *,
        answer: Answer,
        blocked: bool,
        modified_by_post: bool,
        audit: list[AuditEntry],
        want: bool,
        upstream_list: list[ProvenanceEnvelope],
        resolved_index: CorpusIndex | None,
        local_missing: frozenset[str] | None,
        claim_id: str | None,
        resolved_actor: str,
        proposed_grade: EpistemicGrade | None,
        proposed_confidence: float | None,
    ) -> GatewayResponse:
        provenance = self._resolve_provenance(
            answer=answer,
            blocked=blocked,
            modified_by_post=modified_by_post,
            audit=audit,
            want=want,
            upstream_list=upstream_list,
            resolved_index=resolved_index,
            local_missing=local_missing,
            claim_id=claim_id,
            resolved_actor=resolved_actor,
            proposed_grade=proposed_grade,
            proposed_confidence=proposed_confidence,
        )
        self._record_audit(audit)
        return GatewayResponse(answer=answer, blocked=blocked, audit=audit, provenance=provenance)

    def process(
        self,
        question: str,
        *,
        include_provenance: bool | None = None,
        upstream_provenance: Sequence[ProvenanceEnvelope] | ProvenanceEnvelope | None = None,
        corpus_index: CorpusIndex | None = None,
        missing_axes: Sequence[str] | None = None,
        claim_id: str | None = None,
        actor: str | None = None,
        proposed_grade: EpistemicGrade | None = None,
        proposed_confidence: float | None = None,
    ) -> GatewayResponse:
        (
            want,
            upstream_list,
            resolved_index,
            local_missing,
            validated_claim_id,
            resolved_actor,
            validated_grade,
            validated_conf,
        ) = self._validate_provenance_inputs(
            include_provenance=include_provenance,
            upstream_provenance=upstream_provenance,
            corpus_index=corpus_index,
            missing_axes=missing_axes,
            claim_id=claim_id,
            actor=actor,
            proposed_grade=proposed_grade,
            proposed_confidence=proposed_confidence,
        )

        audit: list[AuditEntry] = []
        request = Request(question=question)

        for pre in self._pre:
            result = pre.check(request)
            audit.append(AuditEntry("input", pre.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return self._finalize_response(
                    answer=fallback.blocked_input(result.reason),
                    blocked=True,
                    modified_by_post=False,
                    audit=audit,
                    want=want,
                    upstream_list=upstream_list,
                    resolved_index=resolved_index,
                    local_missing=local_missing,
                    claim_id=validated_claim_id,
                    resolved_actor=resolved_actor,
                    proposed_grade=validated_grade,
                    proposed_confidence=validated_conf,
                )
            if result.action == "modify" and result.request is not None:
                request = result.request

        answer = self._handler(request.question, None)
        answer, blocked, modified_by_post = self._run_post(request, answer, audit)

        if blocked is not None:
            # GW-12: one corrected retry before falling back.
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer = self._handler(request.question, correction)
            answer, blocked, modified_by_post = self._run_post(request, answer, audit)

        if blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                modified_by_post=False,
                audit=audit,
                want=want,
                upstream_list=upstream_list,
                resolved_index=resolved_index,
                local_missing=local_missing,
                claim_id=validated_claim_id,
                resolved_actor=resolved_actor,
                proposed_grade=validated_grade,
                proposed_confidence=validated_conf,
            )
        return self._finalize_response(
            answer=answer,
            blocked=False,
            modified_by_post=modified_by_post,
            audit=audit,
            want=want,
            upstream_list=upstream_list,
            resolved_index=resolved_index,
            local_missing=local_missing,
            claim_id=validated_claim_id,
            resolved_actor=resolved_actor,
            proposed_grade=validated_grade,
            proposed_confidence=validated_conf,
        )
