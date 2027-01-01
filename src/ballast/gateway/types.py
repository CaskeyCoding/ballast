"""Shared gateway contracts: request/answer envelopes, hook results, audit entries, and provenance.

A hook returns a `HookResult` that either allows the message through, blocks it (short-circuiting
to a safe fallback), or modifies it (a redacted request, or a corrected answer). This one small type
lets pre-hooks and post-hooks compose in an ordered pipeline without each knowing about the rest.

`ProvenanceEnvelope` carries opt-in, monotone epistemic provenance across gateway hops. Envelopes
are unsigned in-boundary metadata: callers must only pass `upstream_provenance` produced by trusted
steps inside their own execution boundary. `confidence_cap` is a fixed ceiling for each grade, not
a measured probability; a `cited` answer can still be wrong.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ballast.core.epistemic import (
    CorpusIndex,
    EpistemicEnvelope,
    EpistemicGrade,
    confidence_cap_for,
)

Action = Literal["allow", "block", "modify"]

MAX_LINEAGE_STEPS = 64

_GRADE_FROM_NAME: dict[str, EpistemicGrade] = {
    grade.name.lower(): grade for grade in EpistemicGrade
}


def sha256_text(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of UTF-8 encoded `text`."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_real_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_valid_sha256_hex(value: str) -> bool:
    if len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


@dataclass
class Request:
    question: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Answer:
    """Handler output passed through output guardrails.

    Optional provenance fields (`supplied_chunk_ids`, `critic_supported`, `abstained`) are excluded
    from equality and `repr` so default callers see unchanged `Answer` semantics. Setting
    `critic_supported=True` vouches that a critic checked and supported the answer; custom handlers
    should only set it when a real verification check passed.

    A post-hook withdraws support by returning an answer with `critic_supported=False` or
    `abstained=True`, and later hooks cannot undo it. `critic_supported=None` is not a withdrawal.
    """

    text: str
    citations: list[dict[str, str]] = field(default_factory=list)
    supplied_chunk_ids: tuple[str, ...] | None = field(default=None, repr=False, compare=False)
    critic_supported: bool | None = field(default=None, repr=False, compare=False)
    abstained: bool = field(default=False, repr=False, compare=False)


@dataclass
class HookResult:
    action: Action
    rule: str = ""
    reason: str = ""
    request: Request | None = None  # set when action == modify on a pre-hook
    answer: Answer | None = None  # set when action == modify on a post-hook

    @classmethod
    def allow(cls) -> HookResult:
        return cls(action="allow")

    @classmethod
    def block(cls, rule: str, reason: str) -> HookResult:
        return cls(action="block", rule=rule, reason=reason)

    @classmethod
    def modify_request(cls, request: Request, rule: str, reason: str) -> HookResult:
        return cls(action="modify", rule=rule, reason=reason, request=request)

    @classmethod
    def modify_answer(cls, answer: Answer, rule: str, reason: str) -> HookResult:
        return cls(action="modify", rule=rule, reason=reason, answer=answer)


@dataclass
class AuditEntry:
    stage: str  # "input" | "output" | "provenance"
    hook: str
    action: str
    rule: str = ""
    reason: str = ""


@dataclass(frozen=True)
class ProvenanceEnvelope:
    """Immutable, unsigned in-boundary epistemic provenance envelope for gateway responses.

    `confidence_cap` is a fixed limit for each grade (`cited` 1.0, `bounded_inference` 0.79,
    `hypothesis` 0.49, `abstained` 0.0), not a measured probability. A `cited` answer can still be
    wrong: nobody checks which cited source supports which individual sentence, and a refusal with
    unusual wording can be missed.

    Trust boundary: envelopes are not cryptographically signed. Callers must only supply
    `upstream_provenance` envelopes produced by trusted upstream steps within the same trust
    boundary.
    """

    claim_id: str
    statement: str
    grade: EpistemicGrade
    confidence_cap: float = 0.0
    cited_chunk_ids: tuple[str, ...] = ()
    inherited_chunk_ids: tuple[str, ...] = ()
    missing_axes: frozenset[str] = frozenset()
    hop_depth: int = 0
    lineage: tuple[str, ...] = ()
    lineage_truncated: bool = False
    answer_sha256: str = ""
    answer_accepted: bool = True
    critic_supported: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.claim_id, str):
            raise TypeError(f"claim_id must be str, got {type(self.claim_id).__name__}")
        if not self.claim_id.strip():
            raise ValueError("claim_id must be a non-empty string")

        if not isinstance(self.statement, str):
            raise TypeError(f"statement must be str, got {type(self.statement).__name__}")
        if not self.statement.strip():
            raise ValueError("statement must be a non-empty string")

        if not isinstance(self.grade, EpistemicGrade):
            raise TypeError(f"grade must be EpistemicGrade, got {type(self.grade).__name__}")

        if not _is_real_number(self.confidence_cap):
            raise TypeError(
                f"confidence_cap must be int or float, got {type(self.confidence_cap).__name__}"
            )
        conf = float(self.confidence_cap)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(
                f"confidence_cap must be finite and in [0.0, 1.0], got {self.confidence_cap}"
            )
        cap = confidence_cap_for(self.grade)
        if conf > cap:
            raise ValueError(
                f"confidence_cap {conf} exceeds cap {cap} for grade {self.grade.name.lower()}"
            )
        object.__setattr__(self, "confidence_cap", conf)

        if not isinstance(self.cited_chunk_ids, tuple):
            raise TypeError("cited_chunk_ids must be a tuple[str, ...]")
        for cid in self.cited_chunk_ids:
            if not isinstance(cid, str):
                raise TypeError("cited_chunk_ids elements must be str")
            if not cid.strip():
                raise ValueError("cited_chunk_ids elements must be non-empty strings")

        if not isinstance(self.inherited_chunk_ids, tuple):
            raise TypeError("inherited_chunk_ids must be a tuple[str, ...]")
        for cid in self.inherited_chunk_ids:
            if not isinstance(cid, str):
                raise TypeError("inherited_chunk_ids elements must be str")
            if not cid.strip():
                raise ValueError("inherited_chunk_ids elements must be non-empty strings")

        if not isinstance(self.missing_axes, frozenset):
            raise TypeError("missing_axes must be a frozenset[str]")
        for axis in self.missing_axes:
            if not isinstance(axis, str):
                raise TypeError("missing_axes elements must be str")
            if not axis.strip():
                raise ValueError("missing_axes elements must be non-empty strings")

        if not isinstance(self.hop_depth, int) or isinstance(self.hop_depth, bool):
            raise TypeError(f"hop_depth must be int, got {type(self.hop_depth).__name__}")
        if self.hop_depth < 0:
            raise ValueError(f"hop_depth must be >= 0, got {self.hop_depth}")

        if not isinstance(self.lineage, tuple):
            raise TypeError("lineage must be a tuple[str, ...]")
        for step in self.lineage:
            if not isinstance(step, str):
                raise TypeError("lineage elements must be str")
        if len(self.lineage) > MAX_LINEAGE_STEPS:
            raise ValueError(f"lineage length {len(self.lineage)} exceeds max {MAX_LINEAGE_STEPS}")

        if not isinstance(self.lineage_truncated, bool):
            raise TypeError("lineage_truncated must be bool")

        if not isinstance(self.answer_sha256, str):
            raise TypeError("answer_sha256 must be str")
        if not self.answer_sha256:
            object.__setattr__(self, "answer_sha256", sha256_text(self.statement.strip()))
        elif not _is_valid_sha256_hex(self.answer_sha256):
            raise ValueError("answer_sha256 must be a 64-character lowercase hex digest")

        if not isinstance(self.answer_accepted, bool):
            raise TypeError("answer_accepted must be bool")

        if not isinstance(self.critic_supported, bool):
            raise TypeError(
                f"critic_supported must be bool, got {type(self.critic_supported).__name__}"
            )

        if self.grade == EpistemicGrade.ABSTAINED and self.answer_accepted:
            raise ValueError("abstained envelopes cannot have answer_accepted=True")

        if self.grade == EpistemicGrade.CITED and not self.cited_chunk_ids:
            raise ValueError("cited requires at least one verified cited_chunk_id")

    def matches_output(self, text: str) -> bool:
        """Return True iff `text` matches the accepted verified answer digest."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self.answer_accepted and sha256_text(text.strip()) == self.answer_sha256

    def to_epistemic_envelope(self) -> EpistemicEnvelope:
        """Convert to `ballast.core.epistemic.EpistemicEnvelope` for semilattice composition."""
        all_evidence = frozenset(self.cited_chunk_ids) | frozenset(self.inherited_chunk_ids)
        return EpistemicEnvelope(
            claim_id=self.claim_id,
            statement=self.statement,
            grade=self.grade,
            evidence_chunk_ids=all_evidence,
            confidence_bound=self.confidence_cap,
            missing_axes=self.missing_axes,
            hop_depth=self.hop_depth,
            lineage=self.lineage,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary for cross-step handoff."""
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "grade": self.grade.name.lower(),
            "confidence_cap": self.confidence_cap,
            "cited_chunk_ids": list(self.cited_chunk_ids),
            "inherited_chunk_ids": list(self.inherited_chunk_ids),
            "missing_axes": sorted(self.missing_axes),
            "hop_depth": self.hop_depth,
            "lineage": list(self.lineage),
            "lineage_truncated": self.lineage_truncated,
            "answer_sha256": self.answer_sha256,
            "answer_accepted": self.answer_accepted,
            "critic_supported": self.critic_supported,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProvenanceEnvelope:
        """Deserialize from a JSON-compatible mapping with strict type validation.

        Omitted `critic_supported` defaults fail-closed to `False`. Omitted `answer_accepted`
        defaults to `False` for `abstained` and `True` otherwise.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"data must be a mapping, got {type(data).__name__}")

        grade_raw = data.get("grade")
        if not isinstance(grade_raw, str):
            raise TypeError(f"grade must be a grade name string, got {type(grade_raw).__name__}")
        grade = _GRADE_FROM_NAME.get(grade_raw.strip().lower())
        if grade is None:
            known = ", ".join(sorted(_GRADE_FROM_NAME))
            raise ValueError(f"unknown epistemic grade {grade_raw!r}; expected one of: {known}")

        raw_cited = data.get("cited_chunk_ids", ())
        if not isinstance(raw_cited, list | tuple):
            raise TypeError(
                f"cited_chunk_ids must be a list or tuple of str, got {type(raw_cited).__name__}"
            )
        for item in raw_cited:
            if not isinstance(item, str):
                raise TypeError("cited_chunk_ids elements must be str")

        raw_inherited = data.get("inherited_chunk_ids", ())
        if not isinstance(raw_inherited, list | tuple):
            raise TypeError(
                "inherited_chunk_ids must be a list or tuple of str, "
                f"got {type(raw_inherited).__name__}"
            )
        for item in raw_inherited:
            if not isinstance(item, str):
                raise TypeError("inherited_chunk_ids elements must be str")

        raw_axes = data.get("missing_axes", ())
        if not isinstance(raw_axes, list | tuple | set | frozenset):
            raise TypeError(
                f"missing_axes must be a sequence or set of str, got {type(raw_axes).__name__}"
            )
        for item in raw_axes:
            if not isinstance(item, str):
                raise TypeError("missing_axes elements must be str")

        raw_lineage = data.get("lineage", ())
        if not isinstance(raw_lineage, list | tuple):
            raise TypeError(
                f"lineage must be a list or tuple of str, got {type(raw_lineage).__name__}"
            )
        for item in raw_lineage:
            if not isinstance(item, str):
                raise TypeError("lineage elements must be str")

        default_accepted = grade != EpistemicGrade.ABSTAINED

        return cls(
            claim_id=data.get("claim_id"),  # type: ignore[arg-type]
            statement=data.get("statement"),  # type: ignore[arg-type]
            grade=grade,
            confidence_cap=data.get("confidence_cap", 0.0),
            cited_chunk_ids=tuple(raw_cited),
            inherited_chunk_ids=tuple(raw_inherited),
            missing_axes=frozenset(raw_axes),
            hop_depth=data.get("hop_depth", 0),
            lineage=tuple(raw_lineage),
            lineage_truncated=data.get("lineage_truncated", False),
            answer_sha256=data.get("answer_sha256", ""),
            answer_accepted=data.get("answer_accepted", default_accepted),
            critic_supported=data.get("critic_supported", False),
        )


@dataclass(frozen=True)
class ProvenanceContext:
    """Per-call provenance handoff and override options passed to `Gateway.process()`.

    Trust boundary: `upstream_provenance` envelopes are unsigned in-boundary metadata. Only pass
    envelopes produced by trusted upstream steps within your own execution boundary. Handlers that
    set `Answer.critic_supported=True` vouch that a critic verified the answer.
    """

    upstream_provenance: Sequence[ProvenanceEnvelope] | ProvenanceEnvelope | None = ()
    corpus_index: CorpusIndex | None = None
    missing_axes: Sequence[str] | frozenset[str] | set[str] | None = None
    claim_id: str | None = None
    actor: str | None = None
    proposed_grade: EpistemicGrade | None = None
    proposed_confidence_cap: float | None = None

    def __post_init__(self) -> None:
        raw_up = self.upstream_provenance
        if raw_up is None:
            normalized_up: tuple[ProvenanceEnvelope, ...] = ()
        elif isinstance(raw_up, ProvenanceEnvelope):
            normalized_up = (raw_up,)
        elif isinstance(raw_up, list | tuple):
            for item in raw_up:
                if not isinstance(item, ProvenanceEnvelope):
                    raise TypeError(
                        "upstream_provenance items must be ProvenanceEnvelope instances, "
                        f"got {type(item).__name__}"
                    )
            normalized_up = tuple(raw_up)
        else:
            raise TypeError(
                "upstream_provenance must be a ProvenanceEnvelope or a list/tuple of "
                f"ProvenanceEnvelope instances, got {type(raw_up).__name__}"
            )
        object.__setattr__(self, "upstream_provenance", normalized_up)

        if self.corpus_index is not None and not isinstance(self.corpus_index, CorpusIndex):
            raise TypeError(
                f"corpus_index must be CorpusIndex or None, got {type(self.corpus_index).__name__}"
            )

        raw_axes = self.missing_axes
        if raw_axes is None:
            normalized_axes: frozenset[str] | None = None
        elif isinstance(raw_axes, list | tuple | set | frozenset):
            cleaned: set[str] = set()
            for axis in raw_axes:
                if not isinstance(axis, str):
                    raise TypeError(f"missing_axes items must be str, got {type(axis).__name__}")
                stripped = axis.strip()
                if not stripped:
                    raise ValueError("missing_axes items must be non-empty strings")
                cleaned.add(stripped)
            normalized_axes = frozenset(cleaned)
        else:
            raise TypeError(
                "missing_axes must be a list, tuple, set, or frozenset of str, "
                f"got {type(raw_axes).__name__}"
            )
        object.__setattr__(self, "missing_axes", normalized_axes)

        if self.claim_id is not None:
            if not isinstance(self.claim_id, str):
                raise TypeError(f"claim_id must be str or None, got {type(self.claim_id).__name__}")
            if not self.claim_id.strip():
                raise ValueError("claim_id must be a non-empty string")

        if self.actor is not None:
            if not isinstance(self.actor, str):
                raise TypeError(f"actor must be str or None, got {type(self.actor).__name__}")
            if not self.actor.strip():
                raise ValueError("actor must be a non-empty string")

        if self.proposed_grade is not None and not isinstance(self.proposed_grade, EpistemicGrade):
            raise TypeError(
                "proposed_grade must be EpistemicGrade or None, "
                f"got {type(self.proposed_grade).__name__}"
            )

        if self.proposed_confidence_cap is not None:
            if not _is_real_number(self.proposed_confidence_cap):
                raise TypeError(
                    "proposed_confidence_cap must be a finite int or float, "
                    f"got {type(self.proposed_confidence_cap).__name__}"
                )
            conf = float(self.proposed_confidence_cap)
            if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
                raise ValueError(
                    f"proposed_confidence_cap must be finite and in [0.0, 1.0], got {conf}"
                )
            object.__setattr__(self, "proposed_confidence_cap", conf)


@dataclass
class GatewayResponse:
    answer: Answer
    blocked: bool
    audit: list[AuditEntry] = field(default_factory=list)
    provenance: ProvenanceEnvelope | None = None
