"""The gateway: run ordered pre-hooks, the handler, then post-hooks, with short-circuit and audit.

`Gateway` wraps any `question -> Answer` handler (the RAG). Each guardrail is a hook; a hook can
allow, block (short-circuit to a typed fallback), or modify the request/answer. Every decision is
recorded in an audit trail so you can see what was blocked, redacted, or rewritten and which rule.

Callers may optionally opt into epistemic provenance (`include_provenance=True` or passing
`provenance_context`) to attach a monotone `ProvenanceEnvelope` to `GatewayResponse.provenance`.
When not opted in, `Gateway.process()` behaves identically to the sequential baseline with
`provenance=None`.

Provenance limits to keep in mind: `confidence_cap` is a fixed limit for each grade (`cited` 1.0,
`bounded_inference` 0.79, `hypothesis` 0.49, `abstained` 0.0), not a measured probability; nobody
checks which cited source supports which individual sentence; a refusal with unusual wording can be
missed; setting `Answer.critic_supported=True` vouches for the answer; and a `cited` answer can
still be wrong.
"""

from __future__ import annotations

import copy
import logging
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
    ProvenanceContext,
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
    "ProvenanceContext",
    "ProvenanceEnvelope",
    "Request",
]

# Non-citation regions stripped before scanning prose for bracketed citation markers.
_FENCED_CODE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\([^)\n]*\)")
_MARKDOWN_REF_DEF_RE = re.compile(r"(?m)^\s*\[[^\]]+\]:\s*\S+[^\n]*$")
_DOUBLE_QUOTED_RE = re.compile(r'"[^"\n]*"')
_CURLY_DOUBLE_QUOTED_RE = re.compile(r"\u201c[^\u201d\n]*\u201d")
_SINGLE_QUOTED_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:'[^\n]*?'(?![A-Za-z0-9])|\u2018[^\u2019\n]*?\u2019)"
)

# Bracketed marker classification on stripped prose.
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_HAS_DIGIT_RE = re.compile(r"\d")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{7,}")
_CLEAN_CITATION_RE = re.compile(r"^\s*-?\d{1,3}(?:\s*,\s*-?\d{1,3})*\s*$")
_MEDIUM_INT_RE = re.compile(r"^\s*\d{4,6}\s*$")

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


def _strip_non_citation_regions(text: str) -> str:
    """Mask code blocks, inline code, markdown links/refs, and quoted spans before marker scan."""
    masked = _FENCED_CODE_RE.sub(" ", text)
    masked = _INLINE_CODE_RE.sub(" ", masked)
    masked = _MARKDOWN_LINK_RE.sub(" ", masked)
    masked = _MARKDOWN_REF_DEF_RE.sub(" ", masked)
    masked = _DOUBLE_QUOTED_RE.sub(" ", masked)
    masked = _CURLY_DOUBLE_QUOTED_RE.sub(" ", masked)
    masked = _SINGLE_QUOTED_RE.sub(" ", masked)
    return masked


def _scan_citation_markers(
    text: str,
    supplied_ids: tuple[str, ...],
    corpus_index: CorpusIndex,
) -> tuple[tuple[str, ...], bool, bool]:
    """Scan prose brackets and return `(cited_chunk_ids, has_invalid_citation, has_unreadable)`.

    - Non-digit brackets (`[sic]`, `[note]`) are ignored.
    - Clean 1-to-3-digit lists (`[1]`, `[1, 2]`, `[0]`, `[9]`) must map to verified supplied chunks;
      out-of-range or unverified indices set `has_invalid_citation=True` (fail closed to abstained).
    - Digit runs longer than 6 digits are never passed to `int()` and set `has_unreadable=True`.
    - 4-to-6-digit integers above the supplied chunk count (`[2008]`) and mixed-digit brackets
      (`[1-9]`, `[1-2]`, `[Source 9]`, `[Source 1]`, `[9; 10]`, `[p. 4]`) set `has_unreadable=True`.
    """
    prose = _strip_non_citation_regions(text)
    has_invalid = False
    has_unreadable = False
    cited_ordered: list[str] = []
    seen_cited: set[str] = set()

    for match in _BRACKET_RE.finditer(prose):
        inner = match.group(1)
        if not _HAS_DIGIT_RE.search(inner):
            continue
        if _LONG_DIGIT_RUN_RE.search(inner):
            has_unreadable = True
            continue
        if _CLEAN_CITATION_RE.match(inner):
            for token in inner.split(","):
                idx = int(token.strip())
                if idx < 1 or idx > len(supplied_ids):
                    has_invalid = True
                    continue
                cid = supplied_ids[idx - 1]
                if not cid or cid not in corpus_index:
                    has_invalid = True
                    continue
                if cid not in seen_cited:
                    seen_cited.add(cid)
                    cited_ordered.append(cid)
            continue
        if _MEDIUM_INT_RE.match(inner):
            idx = int(inner.strip())
            if 1 <= idx <= len(supplied_ids):
                cid = supplied_ids[idx - 1]
                if not cid or cid not in corpus_index:
                    has_invalid = True
                elif cid not in seen_cited:
                    seen_cited.add(cid)
                    cited_ordered.append(cid)
            else:
                has_unreadable = True
            continue
        has_unreadable = True

    if has_invalid:
        return (), True, has_unreadable
    return tuple(cited_ordered), False, has_unreadable


def _snapshot_supplied_ids(answer: Answer) -> tuple[str, ...]:
    if answer.supplied_chunk_ids is not None:
        return answer.supplied_chunk_ids
    return tuple(
        str(c.get("chunk_id", "")).strip()
        for c in answer.citations
        if isinstance(c, dict) and str(c.get("chunk_id", "")).strip()
    )


def _copy_answer_for_hooks(answer: Answer) -> Answer:
    """Return an isolated copy of `answer` so in-place guard edits never corrupt cached objects."""
    try:
        return copy.deepcopy(answer)
    except Exception:  # noqa: BLE001 - fallback for subclasses with non-deepcopyable attributes
        copied = copy.copy(answer)
        if isinstance(getattr(copied, "citations", None), list):
            copied.citations = [dict(c) if isinstance(c, dict) else c for c in copied.citations]
        return copied


def _compact_lineage(
    entries: Iterable[str], *, already_truncated: bool = False
) -> tuple[tuple[str, ...], bool]:
    """Deduplicate lineage preserving order and bound length to `MAX_LINEAGE_STEPS`."""
    deduped = list(dict.fromkeys(entries))
    if len(deduped) > MAX_LINEAGE_STEPS:
        return tuple(deduped[-MAX_LINEAGE_STEPS:]), True
    return tuple(deduped), already_truncated


class Gateway:
    """Ordered pre-hook -> handler -> post-hook pipeline with optional epistemic provenance.

    When provenance is enabled, square-bracketed 1-to-3-digit integers (`[1]`, `[1, 2]`) in prose
    outside code blocks, inline code, links, and quotes are parsed as 1-based inline source
    citations against the turn's supplied chunks; non-positive, out-of-range, or unverified markers
    fail closed to `abstained`, while unreadable digit markers (`[2008]`, `[1-2]`, `[Source 1]`)
    stop at `bounded_inference` (`0.79`).

    `confidence_cap` is a fixed limit for each grade, not a measured probability; nobody checks
    which cited source supports which individual sentence; unusual refusals can be missed; and a
    `cited` answer can still be wrong.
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
        include_provenance: bool,
        provenance_context: ProvenanceContext | None,
    ) -> tuple[
        bool,
        tuple[ProvenanceEnvelope, ...],
        CorpusIndex | None,
        frozenset[str] | None,
        str | None,
        str,
        EpistemicGrade | None,
        float | None,
    ]:
        """Validate all provenance arguments fail-fast BEFORE any pre-hook or handler executes."""
        if not isinstance(include_provenance, bool):
            raise TypeError(
                f"include_provenance must be bool, got {type(include_provenance).__name__}"
            )
        if provenance_context is not None and not isinstance(provenance_context, ProvenanceContext):
            raise TypeError(
                "provenance_context must be ProvenanceContext or None, "
                f"got {type(provenance_context).__name__}"
            )

        ctx = provenance_context
        want = self._include_provenance or include_provenance or (ctx is not None)
        upstream: tuple[ProvenanceEnvelope, ...] = ()
        ctx_index: CorpusIndex | None = None
        local_missing: frozenset[str] | None = None
        claim_id: str | None = None
        resolved_actor = self._provenance_actor
        proposed_grade: EpistemicGrade | None = None
        proposed_conf: float | None = None

        if ctx is not None:
            # ProvenanceContext.__post_init__ normalizes upstream_provenance and missing_axes.
            upstream = tuple(ctx.upstream_provenance)  # type: ignore[arg-type]
            ctx_index = ctx.corpus_index
            local_missing = ctx.missing_axes  # type: ignore[assignment]
            claim_id = ctx.claim_id
            if ctx.actor is not None:
                resolved_actor = ctx.actor
            proposed_grade = ctx.proposed_grade
            proposed_conf = ctx.proposed_confidence_cap

        resolved_index = ctx_index if ctx_index is not None else self._corpus_index
        if want and resolved_index is None:
            raise ValueError(
                "include_provenance requires an explicit corpus_index "
                "(or a gateway constructed via build_gateway)"
            )

        return (
            want,
            upstream,
            resolved_index,
            local_missing,
            claim_id,
            resolved_actor,
            proposed_grade,
            proposed_conf,
        )

    def _resolve_provenance(
        self,
        *,
        answer: Answer,
        blocked: bool,
        modified_by_post: bool,
        pre_hook_supplied_ids: tuple[str, ...],
        pre_hook_critic_supported: bool | None,
        pre_hook_abstained: bool,
        audit: list[AuditEntry],
        want: bool,
        upstream_list: tuple[ProvenanceEnvelope, ...],
        resolved_index: CorpusIndex | None,
        local_missing: frozenset[str] | None,
        claim_id: str | None,
        resolved_actor: str,
        proposed_grade: EpistemicGrade | None,
        proposed_confidence_cap: float | None,
    ) -> ProvenanceEnvelope | None:
        if not want:
            return None
        assert resolved_index is not None  # guaranteed by _validate_provenance_inputs

        shown_text = answer.text.strip()
        statement = shown_text or fallback.INSUFFICIENT
        local_missing_set: frozenset[str] = (
            local_missing if local_missing is not None else frozenset()
        )

        # If a post-hook altered the shown answer (via modify_answer or in-place mutation), the
        # prior critic verdict no longer covers the shown text.
        critic_rejected = (pre_hook_critic_supported is False) and not modified_by_post
        local_critic_supported = (
            (pre_hook_critic_supported is True) and not modified_by_post and not blocked
        )
        local_violations: list[str] = []
        if modified_by_post:
            local_violations.append("output_modified_by_post_hook")

        cited_tuple, has_invalid_citation, has_unreadable_marker = _scan_citation_markers(
            shown_text, pre_hook_supplied_ids, resolved_index
        )
        if has_invalid_citation:
            local_violations.append("invalid_citation")

        has_verified_backing = any(cid in resolved_index for cid in pre_hook_supplied_ids) or bool(
            upstream_list
        )
        is_abstained = (
            blocked
            or pre_hook_abstained
            or critic_rejected
            or _is_abstention_text(shown_text)
            or has_invalid_citation
            or (not cited_tuple and not (has_unreadable_marker and has_verified_backing))
        )

        if is_abstained:
            local_grade = EpistemicGrade.ABSTAINED
            local_conf = 0.0
            local_accepted = False
            local_critic_supported = False
            cited_tuple = ()
        elif local_critic_supported and not local_missing_set and not has_unreadable_marker:
            local_grade = EpistemicGrade.CITED
            local_conf = confidence_cap_for(local_grade)
            local_accepted = not modified_by_post
        else:
            # Without an explicit passing critic verdict, with unresolved missing axes, or when
            # unreadable digit markers appear, never grant CITED; stop at BOUNDED_INFERENCE (0.79).
            local_grade = EpistemicGrade.BOUNDED_INFERENCE
            local_conf = confidence_cap_for(local_grade)
            local_accepted = not modified_by_post

        if not upstream_list:
            if proposed_grade is not None:
                local_grade = EpistemicGrade(min(local_grade, proposed_grade))
                local_conf = min(local_conf, confidence_cap_for(local_grade))
            if proposed_confidence_cap is not None:
                local_conf = min(
                    local_conf, proposed_confidence_cap, confidence_cap_for(local_grade)
                )
            if local_grade == EpistemicGrade.ABSTAINED:
                local_conf = 0.0
                cited_tuple = ()
                local_critic_supported = False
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
                confidence_cap=min(local_conf, confidence_cap_for(local_grade)),
                cited_chunk_ids=cited_tuple,
                inherited_chunk_ids=(),
                missing_axes=local_missing_set,
                hop_depth=0,
                lineage=lineage,
                lineage_truncated=truncated,
                answer_sha256=sha256_text(statement),
                answer_accepted=local_accepted and local_grade != EpistemicGrade.ABSTAINED,
                critic_supported=local_critic_supported,
            )

        # Compose upstream envelopes through the epistemic semilattice, compacting lineage.
        any_upstream_unaccepted = any(not u.answer_accepted for u in upstream_list)
        any_upstream_not_critic = any(not u.critic_supported for u in upstream_list)
        upstream_blocks_cited = any_upstream_unaccepted or any_upstream_not_critic

        upstream_truncated = any(u.lineage_truncated for u in upstream_list)
        upstream_epistemic = [u.to_epistemic_envelope() for u in upstream_list]
        upstream_met = (
            upstream_epistemic[0]
            if len(upstream_epistemic) == 1
            else compose_meet_all(upstream_epistemic, actor=resolved_actor)
        )
        target_id = claim_id or upstream_met.claim_id

        effective_local_grade = (
            EpistemicGrade(min(local_grade, EpistemicGrade.BOUNDED_INFERENCE))
            if upstream_blocks_cited
            else local_grade
        )
        effective_local_conf = min(local_conf, confidence_cap_for(effective_local_grade))
        effective_upstream_grade = (
            EpistemicGrade(min(upstream_met.grade, EpistemicGrade.BOUNDED_INFERENCE))
            if upstream_blocks_cited
            else upstream_met.grade
        )
        effective_upstream_conf = min(
            upstream_met.confidence_bound, confidence_cap_for(effective_upstream_grade)
        )

        # Honest relays (unspecified overrides) stay within both upstream and local bounds.
        # Explicit caller overrides above upstream or local bounds are passed through so
        # laundering checks flag and clamp attempted amplification.
        if is_abstained:
            relay_proposed_grade = EpistemicGrade.ABSTAINED
            relay_proposed_conf = 0.0
        else:
            if proposed_grade is None:
                relay_proposed_grade = EpistemicGrade(
                    min(effective_upstream_grade, effective_local_grade)
                )
            else:
                relay_proposed_grade = proposed_grade
                if proposed_grade > effective_local_grade:
                    local_violations.append("grade_amplification")

            if proposed_confidence_cap is None:
                relay_proposed_conf = min(
                    effective_upstream_conf,
                    effective_local_conf,
                    confidence_cap_for(relay_proposed_grade),
                )
            else:
                relay_proposed_conf = proposed_confidence_cap
                if proposed_confidence_cap > effective_local_conf:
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

        # Enforce both upstream-flag and local caps.
        enforced_grade = EpistemicGrade(min(relayed.grade, effective_local_grade))
        enforced_cap = confidence_cap_for(enforced_grade)
        enforced_conf = min(relayed.confidence_bound, effective_local_conf, enforced_cap)
        if enforced_grade == EpistemicGrade.ABSTAINED:
            enforced_conf = 0.0
            final_cited: tuple[str, ...] = ()
            final_inherited: tuple[str, ...] = ()
        else:
            final_cited = cited_tuple
            inherited_ordered: list[str] = []
            seen_inherited: set[str] = set()
            for up in upstream_list:
                for cid in (*up.cited_chunk_ids, *up.inherited_chunk_ids):
                    if cid in resolved_index and cid not in seen_inherited:
                        seen_inherited.add(cid)
                        inherited_ordered.append(cid)
            final_inherited = tuple(inherited_ordered)

        all_violations = list(dict.fromkeys([*relay.violations, *local_violations]))
        statement_changed = relayed.statement != statement
        final_accepted = (
            local_accepted
            and enforced_grade != EpistemicGrade.ABSTAINED
            and not any_upstream_unaccepted
            and not statement_changed
            and not relay.laundering_blocked
            and not local_violations
        )
        final_critic_supported = (
            local_critic_supported
            and not upstream_blocks_cited
            and enforced_grade != EpistemicGrade.ABSTAINED
            and final_accepted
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
            confidence_cap=enforced_conf,
            cited_chunk_ids=final_cited,
            inherited_chunk_ids=final_inherited,
            missing_axes=relayed.missing_axes,
            hop_depth=relayed.hop_depth,
            lineage=lineage,
            lineage_truncated=truncated,
            answer_sha256=sha256_text(relayed.statement),
            answer_accepted=final_accepted,
            critic_supported=final_critic_supported,
        )

    def _run_post(
        self,
        request: Request,
        answer: Answer,
        audit: list[AuditEntry],
        rejections: set[str] | None = None,
    ) -> tuple[Answer, HookResult | None]:
        """Run post-hooks; return (answer, first blocking result) without rebuilding Answer."""
        for post in self._post:
            result = post.check(request, answer)
            audit.append(AuditEntry("output", post.name, result.action, result.rule, result.reason))
            if result.action == "block":
                return answer, result
            if rejections is not None:
                for seen in (answer, result.answer):
                    if getattr(seen, "critic_supported", None) is False:
                        rejections.add("critic")
                    if getattr(seen, "abstained", False):
                        rejections.add("abstained")
            if result.action == "modify" and result.answer is not None:
                answer = result.answer
        return answer, None

    def _finalize_response(
        self,
        *,
        answer: Answer,
        blocked: bool,
        modified_by_post: bool,
        pre_hook_supplied_ids: tuple[str, ...],
        pre_hook_critic_supported: bool | None,
        pre_hook_abstained: bool,
        audit: list[AuditEntry],
        want: bool,
        upstream_list: tuple[ProvenanceEnvelope, ...],
        resolved_index: CorpusIndex | None,
        local_missing: frozenset[str] | None,
        claim_id: str | None,
        resolved_actor: str,
        proposed_grade: EpistemicGrade | None,
        proposed_confidence_cap: float | None,
    ) -> GatewayResponse:
        provenance = self._resolve_provenance(
            answer=answer,
            blocked=blocked,
            modified_by_post=modified_by_post,
            pre_hook_supplied_ids=pre_hook_supplied_ids,
            pre_hook_critic_supported=pre_hook_critic_supported,
            pre_hook_abstained=pre_hook_abstained,
            audit=audit,
            want=want,
            upstream_list=upstream_list,
            resolved_index=resolved_index,
            local_missing=local_missing,
            claim_id=claim_id,
            resolved_actor=resolved_actor,
            proposed_grade=proposed_grade,
            proposed_confidence_cap=proposed_confidence_cap,
        )
        self._record_audit(audit)
        return GatewayResponse(answer=answer, blocked=blocked, audit=audit, provenance=provenance)

    def process(
        self,
        question: str,
        *,
        include_provenance: bool = False,
        provenance_context: ProvenanceContext | None = None,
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
            provenance_context=provenance_context,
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
                    pre_hook_supplied_ids=(),
                    pre_hook_critic_supported=None,
                    pre_hook_abstained=True,
                    audit=audit,
                    want=want,
                    upstream_list=upstream_list,
                    resolved_index=resolved_index,
                    local_missing=local_missing,
                    claim_id=validated_claim_id,
                    resolved_actor=resolved_actor,
                    proposed_grade=validated_grade,
                    proposed_confidence_cap=validated_conf,
                )
            if result.action == "modify" and result.request is not None:
                request = result.request

        answer = self._handler(request.question, None)
        pre_hook_text: str | None = answer.text if want else None
        pre_hook_supplied_ids = _snapshot_supplied_ids(answer) if want else ()
        pre_hook_critic_supported = answer.critic_supported if want else None
        pre_hook_abstained = answer.abstained if want else False
        if want:
            answer = _copy_answer_for_hooks(answer)
        rejections: set[str] | None = set() if want else None
        answer, blocked = self._run_post(request, answer, audit, rejections)

        if blocked is not None:
            # GW-12: one corrected retry before falling back.
            correction = f"A prior answer was rejected ({blocked.rule}): {blocked.reason}. Fix it."
            audit.append(AuditEntry("output", "auto-retry", "retry", blocked.rule, correction))
            answer = self._handler(request.question, correction)
            pre_hook_text = answer.text if want else None
            pre_hook_supplied_ids = _snapshot_supplied_ids(answer) if want else ()
            pre_hook_critic_supported = answer.critic_supported if want else None
            pre_hook_abstained = answer.abstained if want else False
            if want:
                answer = _copy_answer_for_hooks(answer)
            rejections = set() if want else None
            answer, blocked = self._run_post(request, answer, audit, rejections)

        if blocked is not None:
            return self._finalize_response(
                answer=fallback.blocked_output(blocked.reason),
                blocked=True,
                modified_by_post=False,
                pre_hook_supplied_ids=(),
                pre_hook_critic_supported=None,
                pre_hook_abstained=True,
                audit=audit,
                want=want,
                upstream_list=upstream_list,
                resolved_index=resolved_index,
                local_missing=local_missing,
                claim_id=validated_claim_id,
                resolved_actor=resolved_actor,
                proposed_grade=validated_grade,
                proposed_confidence_cap=validated_conf,
            )

        modified_by_post = want and answer.text != pre_hook_text
        if want:
            if rejections and "critic" in rejections:
                pre_hook_critic_supported = False
            if rejections and "abstained" in rejections:
                pre_hook_abstained = True
        return self._finalize_response(
            answer=answer,
            blocked=False,
            modified_by_post=modified_by_post,
            pre_hook_supplied_ids=pre_hook_supplied_ids,
            pre_hook_critic_supported=pre_hook_critic_supported,
            pre_hook_abstained=pre_hook_abstained,
            audit=audit,
            want=want,
            upstream_list=upstream_list,
            resolved_index=resolved_index,
            local_missing=local_missing,
            claim_id=validated_claim_id,
            resolved_actor=resolved_actor,
            proposed_grade=validated_grade,
            proposed_confidence_cap=validated_conf,
        )
