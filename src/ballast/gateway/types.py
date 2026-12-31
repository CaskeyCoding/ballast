"""Shared gateway contracts: request/answer envelopes, hook results, audit entries, and provenance.

A hook returns a `HookResult` that either allows the message through, blocks it (short-circuiting
to a safe fallback), or modifies it (a redacted request, or a corrected answer). This one small type
lets pre-hooks and post-hooks compose in an ordered pipeline without each knowing about the rest.

`ProvenanceEnvelope` carries opt-in, monotone epistemic provenance across gateway hops. Envelopes
are unsigned in-boundary metadata: callers must only pass `upstream_provenance` produced by trusted
steps inside their own execution boundary.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ballast.core.epistemic import (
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
    text: str
    citations: list[dict[str, str]] = field(default_factory=list)
    # Optional pipeline metadata used only when provenance is opted in; excluded from equality/repr
    # so default callers and existing comparisons see unchanged Answer semantics.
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

    Trust boundary: envelopes are not cryptographically signed. Callers must only supply
    `upstream_provenance` envelopes produced by trusted upstream steps within the same trust
    boundary.
    """

    claim_id: str
    statement: str
    grade: EpistemicGrade
    confidence: float = 0.0
    cited_chunk_ids: tuple[str, ...] = ()
    missing_axes: frozenset[str] = frozenset()
    hop_depth: int = 0
    lineage: tuple[str, ...] = ()
    lineage_truncated: bool = False
    answer_sha256: str = ""
    answer_accepted: bool = True
    critic_supported: bool | None = None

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

        if not _is_real_number(self.confidence):
            raise TypeError(
                f"confidence must be int or float, got {type(self.confidence).__name__}"
            )
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(f"confidence must be finite and in [0.0, 1.0], got {self.confidence}")
        cap = confidence_cap_for(self.grade)
        if conf > cap:
            raise ValueError(
                f"confidence {conf} exceeds cap {cap} for grade {self.grade.name.lower()}"
            )
        object.__setattr__(self, "confidence", conf)

        if not isinstance(self.cited_chunk_ids, tuple):
            raise TypeError("cited_chunk_ids must be a tuple[str, ...]")
        for cid in self.cited_chunk_ids:
            if not isinstance(cid, str):
                raise TypeError("cited_chunk_ids elements must be str")
            if not cid.strip():
                raise ValueError("cited_chunk_ids elements must be non-empty strings")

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

        if self.critic_supported is not None and not isinstance(self.critic_supported, bool):
            raise TypeError("critic_supported must be bool or None")

        if self.grade == EpistemicGrade.ABSTAINED and self.answer_accepted:
            raise ValueError("abstained envelopes cannot have answer_accepted=True")

        if self.grade == EpistemicGrade.CITED_FACT and not self.cited_chunk_ids:
            raise ValueError("cited_fact requires at least one verified cited_chunk_id")

    @property
    def accepted(self) -> bool:
        """Alias for `answer_accepted`."""
        return self.answer_accepted

    @property
    def confidence_bound(self) -> float:
        """Alias for `confidence` for interop with `EpistemicEnvelope`."""
        return self.confidence

    @property
    def evidence_chunk_ids(self) -> frozenset[str]:
        """Set projection of `cited_chunk_ids` for semilattice interop."""
        return frozenset(self.cited_chunk_ids)

    def matches_output(self, text: str) -> bool:
        """Return True iff `text` matches the accepted verified answer digest."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self.answer_accepted and sha256_text(text.strip()) == self.answer_sha256

    def to_epistemic_envelope(self) -> EpistemicEnvelope:
        """Convert to `ballast.core.epistemic.EpistemicEnvelope` for semilattice composition."""
        return EpistemicEnvelope(
            claim_id=self.claim_id,
            statement=self.statement,
            grade=self.grade,
            evidence_chunk_ids=frozenset(self.cited_chunk_ids),
            confidence_bound=self.confidence,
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
            "confidence": self.confidence,
            "cited_chunk_ids": list(self.cited_chunk_ids),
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
        """Deserialize from a JSON-compatible mapping with strict type validation."""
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
            confidence=data.get("confidence", 0.0),
            cited_chunk_ids=tuple(raw_cited),
            missing_axes=frozenset(raw_axes),
            hop_depth=data.get("hop_depth", 0),
            lineage=tuple(raw_lineage),
            lineage_truncated=data.get("lineage_truncated", False),
            answer_sha256=data.get("answer_sha256", ""),
            answer_accepted=data.get("answer_accepted", default_accepted),
            critic_supported=data.get("critic_supported", None),
        )


@dataclass
class GatewayResponse:
    answer: Answer
    blocked: bool
    audit: list[AuditEntry] = field(default_factory=list)
    provenance: ProvenanceEnvelope | None = None
