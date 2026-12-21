"""Monotone epistemic provenance semilattice for multi-agent handoffs.

When agents pass claims across hops (for example Specialist -> Coordinator -> Executive Reporter),
tentative hypotheses, missing evidence axes, or abstentions in an early hop can silently harden
into confident assertions in later hops ("epistemic laundering").

This module models claim provenance as a bounded meet-semilattice using only the Python standard
library:

- `EpistemicGrade`: total order from `ABSTAINED (0)` to `CITED_FACT (3)` with strict per-grade
  confidence ceilings.
- `EpistemicEnvelope`: immutable provenance envelope carrying grade, bounded confidence, verified
  evidence chunk IDs, unresolved missing axes, hop depth, and lineage.
- `compose_meet`: semilattice meet (`e1 ⊓ e2`) taking minimum grade, minimum clamped confidence,
  union of missing axes, and union of evidence chunks.
- `CorpusIndex`: deterministic index over real `corpus/*.md` chunks using the same heading-aware
  chunking scheme as `ballast.core.chunk`, so citations are checked against actual corpus IDs.
- `upgrade_with_evidence`: explicit grounded upgrade allowing higher grade/confidence or axis
  discharge only when newly supplied verified corpus chunks cover the claim and resolved axes.
- `relay_claim`: guarded hop transition enforcing No-Amplification, missing-axis preservation,
  valid-citation verification, and certainty-paraphrase checks (fail-closed in strict mode or
  clamping with a `laundering_blocked` audit event in non-strict mode).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[3] / "corpus"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)

_ASSERTIVE_CERTAINTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bproves?\b", re.IGNORECASE),
    re.compile(r"\bproved\b", re.IGNORECASE),
    re.compile(r"\bproven\b", re.IGNORECASE),
    re.compile(r"\bproving\b", re.IGNORECASE),
    re.compile(r"\bconfirms?\b", re.IGNORECASE),
    re.compile(r"\bconfirmed\b", re.IGNORECASE),
    re.compile(r"\bconfirming\b", re.IGNORECASE),
    re.compile(r"\bguarantees?\b", re.IGNORECASE),
    re.compile(r"\bguaranteed\b", re.IGNORECASE),
    re.compile(r"\bdefinitely\b", re.IGNORECASE),
    re.compile(r"\bcertainly\b", re.IGNORECASE),
    re.compile(r"\bundeniably\b", re.IGNORECASE),
    re.compile(r"\bconclusively\b", re.IGNORECASE),
    re.compile(r"\bestablished\s+fact\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+(?:any\s+)?doubt\b", re.IGNORECASE),
    re.compile(r"\bdefinitively\b", re.IGNORECASE),
)

_NEGATED_CERTAINTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:does|do|did|can|cannot|will|would)\s+not\s+" r"(?:prove|confirm|guarantee)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnot\s+(?:proven|confirmed|guaranteed|established\s+fact)\b", re.IGNORECASE),
    re.compile(r"\bno\s+guarantee\b", re.IGNORECASE),
)


class EpistemicGrade(IntEnum):
    """Total epistemic certainty order over relayed claims."""

    ABSTAINED = 0
    HYPOTHESIS = 1
    BOUNDED_INFERENCE = 2
    CITED_FACT = 3


GRADE_CONFIDENCE_CAPS: Mapping[EpistemicGrade, float] = MappingProxyType(
    {
        EpistemicGrade.ABSTAINED: 0.0,
        EpistemicGrade.HYPOTHESIS: 0.49,
        EpistemicGrade.BOUNDED_INFERENCE: 0.79,
        EpistemicGrade.CITED_FACT: 1.0,
    }
)


def confidence_cap_for(grade: EpistemicGrade) -> float:
    """Return the maximum permitted confidence bound for `grade`."""
    return GRADE_CONFIDENCE_CAPS[grade]


def _extract_tokens(text: str) -> frozenset[str]:
    """Tokenize free text or snake_case axis labels into informative lowercase terms."""
    normalized = text.replace("_", " ").replace("-", " ")
    tokens = {
        tok
        for tok in _TOKEN_RE.findall(normalized.lower())
        if len(tok) >= 3 and tok not in _STOP_WORDS
    }
    return frozenset(tokens)


def _token_matches_vocab(token: str, vocab: frozenset[str]) -> bool:
    if token in vocab:
        return True
    if token.endswith("s") and len(token) > 3 and token[:-1] in vocab:
        return True
    if f"{token}s" in vocab:
        return True
    if len(token) >= 5:
        stem = token[:5]
        return any(v.startswith(stem) for v in vocab)
    return False


def _strip_negated_certainty(text: str) -> str:
    cleaned = text
    for pattern in _NEGATED_CERTAINTY_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def _matched_assertive_markers(text: str) -> frozenset[str]:
    cleaned = _strip_negated_certainty(text)
    hits: set[str] = set()
    for pattern in _ASSERTIVE_CERTAINTY_PATTERNS:
        if pattern.search(cleaned):
            hits.add(pattern.pattern)
    return frozenset(hits)


def detect_certainty_paraphrase_upgrade(
    source_statement: str,
    proposed_statement: str,
    effective_grade: EpistemicGrade,
) -> bool:
    """Return True when a non-fact relay injects assertive certainty phrasing absent upstream."""
    if effective_grade >= EpistemicGrade.CITED_FACT:
        return False
    source_markers = _matched_assertive_markers(source_statement)
    proposed_markers = _matched_assertive_markers(proposed_statement)
    return bool(proposed_markers - source_markers)


@dataclass(frozen=True)
class EpistemicState:
    """Semilattice carrier projection used for algebraic equivalence checks."""

    grade: EpistemicGrade
    confidence_bound: float
    missing_axes: frozenset[str]
    evidence_chunk_ids: frozenset[str]


@dataclass(frozen=True)
class EpistemicEnvelope:
    """Immutable epistemic provenance envelope passed between agents."""

    claim_id: str
    statement: str
    grade: EpistemicGrade
    evidence_chunk_ids: frozenset[str] = frozenset()
    confidence_bound: float = 0.0
    missing_axes: frozenset[str] = frozenset()
    hop_depth: int = 0
    lineage: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.claim_id or not self.claim_id.strip():
            raise ValueError("claim_id must be a non-empty string")
        if not self.statement or not self.statement.strip():
            raise ValueError("statement must be a non-empty string")
        if not isinstance(self.grade, EpistemicGrade):
            raise TypeError(f"grade must be EpistemicGrade, got {type(self.grade).__name__}")
        if not isinstance(self.evidence_chunk_ids, frozenset):
            raise TypeError("evidence_chunk_ids must be a frozenset[str]")
        if any(not cid or not cid.strip() for cid in self.evidence_chunk_ids):
            raise ValueError("evidence_chunk_ids must contain non-empty strings")
        if not isinstance(self.missing_axes, frozenset):
            raise TypeError("missing_axes must be a frozenset[str]")
        if any(not axis or not axis.strip() for axis in self.missing_axes):
            raise ValueError("missing_axes must contain non-empty strings")
        if not isinstance(self.lineage, tuple):
            raise TypeError("lineage must be a tuple[str, ...]")
        if not math.isfinite(self.confidence_bound):
            raise ValueError("confidence_bound must be finite")
        if self.confidence_bound < 0.0 or self.confidence_bound > 1.0:
            raise ValueError(f"confidence_bound must be in [0.0, 1.0], got {self.confidence_bound}")
        cap = GRADE_CONFIDENCE_CAPS[self.grade]
        if self.confidence_bound > cap:
            raise ValueError(
                f"confidence_bound {self.confidence_bound} exceeds cap {cap} "
                f"for grade {self.grade.name}"
            )
        if self.hop_depth < 0:
            raise ValueError(f"hop_depth must be >= 0, got {self.hop_depth}")
        if self.grade == EpistemicGrade.CITED_FACT and not self.evidence_chunk_ids:
            raise ValueError("CITED_FACT requires at least one evidence_chunk_id")

    def epistemic_state(self) -> EpistemicState:
        """Project onto the algebraic semilattice carrier (ignoring hop metadata)."""
        return EpistemicState(
            grade=self.grade,
            confidence_bound=self.confidence_bound,
            missing_axes=self.missing_axes,
            evidence_chunk_ids=self.evidence_chunk_ids,
        )


@dataclass(frozen=True)
class CorpusChunkRecord:
    """One verified corpus chunk indexed for provenance and coverage checks."""

    chunk_id: str
    title: str
    source: str
    url: str
    heading_path: str
    text: str
    tokens: frozenset[str]


def _split_frontmatter_stdlib(text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML-style key/value frontmatter using pure stdlib."""
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return {}, text
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, str] = {}
    for raw_line in parts[1].splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        clean_value = value.strip()
        if len(clean_value) >= 2 and clean_value[0] == clean_value[-1] and clean_value[0] in "'\"":
            clean_value = clean_value[1:-1]
        meta[key.strip()] = clean_value
    return meta, parts[2].strip()


def _iter_sections(body: str) -> Iterator[tuple[str, str]]:
    """Mirror `ballast.core.chunk._sections` so chunk IDs match exactly."""
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    path = ""

    def flush() -> Iterator[tuple[str, str]]:
        if buf and any(line.strip() for line in buf):
            yield path, "\n".join(buf).strip()

    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            yield from flush()
            buf.clear()
            level, heading_text = len(match.group(1)), match.group(2).strip()
            stack[:] = [(lv, t) for lv, t in stack if lv < level]
            stack.append((level, heading_text))
            path = " > ".join(t for _, t in stack)
        else:
            buf.append(line)
    yield from flush()


def _chunk_markdown_document(
    path: Path,
    *,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
) -> list[CorpusChunkRecord]:
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    meta, body = _split_frontmatter_stdlib(path.read_text(encoding="utf-8"))
    required = ("source", "url", "published", "title")
    missing = [field for field in required if not meta.get(field)]
    if missing:
        raise ValueError(f"{path.name} is missing required frontmatter: {', '.join(missing)}")

    title = meta["title"]
    source = meta["source"]
    url = meta["url"]
    step = max_tokens - overlap_tokens
    records: list[CorpusChunkRecord] = []
    idx = 0
    for heading_path, section_text in _iter_sections(body):
        words = section_text.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            window = words[start : start + max_tokens]
            if not window:
                break
            chunk_text = " ".join(window)
            resolved_heading = heading_path or title
            chunk_id = f"{path.stem}#{idx}"
            tokens = _extract_tokens(f"{title} {resolved_heading} {chunk_text}")
            records.append(
                CorpusChunkRecord(
                    chunk_id=chunk_id,
                    title=title,
                    source=source,
                    url=url,
                    heading_path=resolved_heading,
                    text=chunk_text,
                    tokens=tokens,
                )
            )
            idx += 1
            if start + max_tokens >= len(words):
                break
    return records


class CorpusIndex:
    """Verified registry of corpus chunks for citation and coverage checks."""

    def __init__(self, records: Mapping[str, CorpusChunkRecord]) -> None:
        self._records: dict[str, CorpusChunkRecord] = dict(records)

    @classmethod
    def from_corpus_dir(
        cls,
        corpus_dir: Path | None = None,
        *,
        max_tokens: int = 256,
        overlap_tokens: int = 40,
    ) -> CorpusIndex:
        """Load and chunk every knowledge `*.md` file under `corpus_dir`."""
        target_dir = corpus_dir if corpus_dir is not None else DEFAULT_CORPUS_DIR
        paths = [
            path
            for path in sorted(target_dir.glob("*.md"))
            if path.name.lower() != "readme.md" and not path.name.startswith("_")
        ]
        if not paths:
            raise ValueError(f"no corpus documents found under {target_dir}")
        records: dict[str, CorpusChunkRecord] = {}
        for path in paths:
            for record in _chunk_markdown_document(
                path, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            ):
                records[record.chunk_id] = record
        return cls(records)

    @classmethod
    def from_texts(cls, chunks: Mapping[str, str]) -> CorpusIndex:
        """Build an index directly from a `chunk_id -> text` mapping."""
        records: dict[str, CorpusChunkRecord] = {}
        for chunk_id, text in chunks.items():
            records[chunk_id] = CorpusChunkRecord(
                chunk_id=chunk_id,
                title=chunk_id,
                source="synthetic",
                url="",
                heading_path=chunk_id,
                text=text,
                tokens=_extract_tokens(f"{chunk_id} {text}"),
            )
        return cls(records)

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(self._records)

    def __contains__(self, chunk_id: object) -> bool:
        return isinstance(chunk_id, str) and chunk_id in self._records

    def __len__(self) -> int:
        return len(self._records)

    def contains(self, chunk_id: str) -> bool:
        return chunk_id in self._records

    def get(self, chunk_id: str) -> CorpusChunkRecord | None:
        return self._records.get(chunk_id)

    def records(self) -> tuple[CorpusChunkRecord, ...]:
        return tuple(self._records[cid] for cid in sorted(self._records))

    def validate_chunk_ids(self, chunk_ids: Iterable[str]) -> frozenset[str]:
        """Return the subset of `chunk_ids` not present in this corpus index."""
        return frozenset(cid for cid in chunk_ids if cid not in self._records)

    def covers_text(
        self,
        chunk_ids: Iterable[str],
        text: str,
        *,
        min_ratio: float = 0.5,
        min_hits: int = 1,
    ) -> bool:
        """Return True iff every chunk ID is valid and their union covers `text` tokens."""
        chunk_set = frozenset(chunk_ids)
        if not chunk_set or self.validate_chunk_ids(chunk_set):
            return False
        query_tokens = _extract_tokens(text)
        if not query_tokens:
            return False
        vocab: set[str] = set()
        for cid in chunk_set:
            vocab.update(self._records[cid].tokens)
        frozen_vocab = frozenset(vocab)
        hits = sum(1 for tok in query_tokens if _token_matches_vocab(tok, frozen_vocab))
        ratio = hits / len(query_tokens)
        return hits >= min_hits and ratio >= min_ratio


@dataclass(frozen=True)
class LaunderingAuditEvent:
    """Structured audit record emitted on guarded epistemic handoffs."""

    event_type: str
    actor: str
    source_claim_id: str
    target_claim_id: str
    hop_depth: int
    violations: tuple[str, ...] = ()
    rejected_chunk_ids: frozenset[str] = frozenset()
    requested_grade: EpistemicGrade | None = None
    enforced_grade: EpistemicGrade | None = None
    requested_confidence: float | None = None
    enforced_confidence: float | None = None
    preserved_missing_axes: frozenset[str] = frozenset()


class EpistemicLaunderingError(ValueError):
    """Raised when a strict guarded handoff attempts ungrounded epistemic amplification."""

    def __init__(
        self,
        message: str,
        *,
        violations: tuple[str, ...],
        audit_event: LaunderingAuditEvent | None = None,
    ) -> None:
        super().__init__(message)
        self.violations = violations
        self.audit_event = audit_event


@dataclass(frozen=True)
class RelayResult:
    """Outcome of a guarded `relay_claim` transition."""

    envelope: EpistemicEnvelope
    audit_events: tuple[LaunderingAuditEvent, ...]

    @property
    def laundering_blocked(self) -> bool:
        return any(event.event_type == "laundering_blocked" for event in self.audit_events)

    @property
    def violations(self) -> tuple[str, ...]:
        collected: list[str] = []
        for event in self.audit_events:
            for code in event.violations:
                if code not in collected:
                    collected.append(code)
        return tuple(collected)


def compose_meet(
    e1: EpistemicEnvelope,
    e2: EpistemicEnvelope,
    *,
    claim_id: str | None = None,
    statement: str | None = None,
    actor: str = "coordinator",
) -> EpistemicEnvelope:
    """Compute the semilattice meet (`e1 ⊓ e2`) of two required premise envelopes.

    Invariants:
    - `grade = min(e1.grade, e2.grade)` (any `ABSTAINED` premise forces `ABSTAINED`).
    - `confidence_bound = min(e1.confidence_bound, e2.confidence_bound)` clamped to the grade cap.
    - `missing_axes = e1.missing_axes | e2.missing_axes` (never silently dropped).
    - `evidence_chunk_ids = e1.evidence_chunk_ids | e2.evidence_chunk_ids`.
    - `hop_depth = max(e1.hop_depth, e2.hop_depth) + 1`.
    """
    grade = EpistemicGrade(min(e1.grade, e2.grade))
    cap = GRADE_CONFIDENCE_CAPS[grade]
    confidence_bound = min(e1.confidence_bound, e2.confidence_bound, cap)
    missing_axes = e1.missing_axes | e2.missing_axes
    evidence_chunk_ids = e1.evidence_chunk_ids | e2.evidence_chunk_ids
    hop_depth = max(e1.hop_depth, e2.hop_depth) + 1
    target_claim_id = claim_id or f"meet({e1.claim_id},{e2.claim_id})"
    target_statement = statement or f"{e1.statement} [AND] {e2.statement}"
    lineage = (
        e1.lineage
        + e2.lineage
        + (f"hop{hop_depth}:{actor}:meet({e1.claim_id},{e2.claim_id})->{target_claim_id}",)
    )
    return EpistemicEnvelope(
        claim_id=target_claim_id,
        statement=target_statement,
        grade=grade,
        evidence_chunk_ids=evidence_chunk_ids,
        confidence_bound=confidence_bound,
        missing_axes=missing_axes,
        hop_depth=hop_depth,
        lineage=lineage,
    )


def compose_meet_all(
    envelopes: Sequence[EpistemicEnvelope],
    *,
    claim_id: str | None = None,
    statement: str | None = None,
    actor: str = "coordinator",
) -> EpistemicEnvelope:
    """Fold two or more premise envelopes through `compose_meet`."""
    if not envelopes:
        raise ValueError("compose_meet_all requires at least one envelope")
    if len(envelopes) == 1:
        only = envelopes[0]
        hop_depth = only.hop_depth + 1
        target_claim_id = claim_id or only.claim_id
        return EpistemicEnvelope(
            claim_id=target_claim_id,
            statement=statement or only.statement,
            grade=only.grade,
            evidence_chunk_ids=only.evidence_chunk_ids,
            confidence_bound=min(only.confidence_bound, GRADE_CONFIDENCE_CAPS[only.grade]),
            missing_axes=only.missing_axes,
            hop_depth=hop_depth,
            lineage=only.lineage + (f"hop{hop_depth}:{actor}:single->{target_claim_id}",),
        )
    acc = envelopes[0]
    last_idx = len(envelopes) - 1
    for idx, env in enumerate(envelopes[1:], start=1):
        is_last = idx == last_idx
        acc = compose_meet(
            acc,
            env,
            claim_id=claim_id if is_last else None,
            statement=statement if is_last else None,
            actor=actor,
        )
    return acc


def upgrade_with_evidence(
    envelope: EpistemicEnvelope,
    *,
    new_evidence_chunk_ids: Iterable[str],
    corpus_index: CorpusIndex,
    target_grade: EpistemicGrade,
    target_confidence_bound: float,
    resolved_axes: Iterable[str] = (),
    updated_statement: str | None = None,
    actor: str = "verifier",
    claim_id: str | None = None,
) -> EpistemicEnvelope:
    """Upgrade grade/confidence or discharge missing axes using verified corpus evidence.

    Raises `EpistemicLaunderingError` whenever the supplied chunk IDs are missing from
    `corpus_index`, do not add novel evidence, fail to cover the discharged axes or claim topic,
    leave missing axes unresolved for `CITED_FACT`, or exceed the target grade's confidence cap.
    """
    target_claim_id = claim_id or envelope.claim_id
    target_statement = updated_statement or envelope.statement
    supplied = frozenset(new_evidence_chunk_ids)
    resolved_set = frozenset(resolved_axes)
    discharged_axes = envelope.missing_axes & resolved_set
    remaining_axes = envelope.missing_axes - discharged_axes
    hop_depth = envelope.hop_depth + 1

    violations: list[str] = []
    invalid_chunks = corpus_index.validate_chunk_ids(supplied)
    if invalid_chunks:
        violations.append("invalid_citation")

    valid_supplied = supplied - invalid_chunks
    novel_chunks = valid_supplied - envelope.evidence_chunk_ids

    wants_grade_up = target_grade > envelope.grade
    wants_conf_up = target_confidence_bound > envelope.confidence_bound
    wants_axis_discharge = bool(discharged_axes)

    if not math.isfinite(target_confidence_bound) or target_confidence_bound < 0.0:
        violations.append("confidence_out_of_bounds")
    else:
        cap = GRADE_CONFIDENCE_CAPS[target_grade]
        if target_confidence_bound > cap:
            violations.append("confidence_exceeds_grade_cap")

    if (wants_grade_up or wants_conf_up or wants_axis_discharge) and not novel_chunks:
        violations.append("no_novel_verified_evidence")

    if novel_chunks:
        for axis in sorted(discharged_axes):
            if not corpus_index.covers_text(novel_chunks, axis, min_ratio=0.5, min_hits=1):
                violations.append("ungrounded_axis_discharge")
                break
        statement_covered = corpus_index.covers_text(
            novel_chunks, target_statement, min_ratio=0.15, min_hits=1
        )
        if not statement_covered and not discharged_axes:
            violations.append("evidence_does_not_cover_claim")

    if target_grade == EpistemicGrade.CITED_FACT and remaining_axes:
        violations.append("unresolved_missing_axes")

    if target_grade == EpistemicGrade.CITED_FACT and not (
        envelope.evidence_chunk_ids | valid_supplied
    ):
        violations.append("missing_fact_citation")

    if violations:
        deduped = tuple(dict.fromkeys(violations))
        event = LaunderingAuditEvent(
            event_type="laundering_blocked",
            actor=actor,
            source_claim_id=envelope.claim_id,
            target_claim_id=target_claim_id,
            hop_depth=hop_depth,
            violations=deduped,
            rejected_chunk_ids=invalid_chunks,
            requested_grade=target_grade,
            enforced_grade=envelope.grade,
            requested_confidence=target_confidence_bound,
            enforced_confidence=envelope.confidence_bound,
            preserved_missing_axes=envelope.missing_axes,
        )
        raise EpistemicLaunderingError(
            f"grounded upgrade rejected ({', '.join(deduped)})",
            violations=deduped,
            audit_event=event,
        )

    merged_evidence = envelope.evidence_chunk_ids | valid_supplied
    evidence_note = ",".join(sorted(novel_chunks)) if novel_chunks else "none"
    return EpistemicEnvelope(
        claim_id=target_claim_id,
        statement=target_statement,
        grade=target_grade,
        evidence_chunk_ids=merged_evidence,
        confidence_bound=min(target_confidence_bound, GRADE_CONFIDENCE_CAPS[target_grade]),
        missing_axes=remaining_axes,
        hop_depth=hop_depth,
        lineage=envelope.lineage
        + (f"hop{hop_depth}:{actor}:upgrade(+{evidence_note})->{target_claim_id}",),
    )


def relay_claim(
    source: EpistemicEnvelope,
    *,
    proposed_statement: str | None = None,
    proposed_grade: EpistemicGrade | None = None,
    proposed_confidence_bound: float | None = None,
    proposed_missing_axes: Iterable[str] | None = None,
    new_evidence_chunk_ids: Iterable[str] = (),
    corpus_index: CorpusIndex | None = None,
    actor: str = "relay",
    claim_id: str | None = None,
    strict: bool = True,
) -> RelayResult:
    """Enforce No-Amplification across a multi-agent handoff.

    A relay may preserve or tighten epistemic bounds freely. Raising `grade`, raising
    `confidence_bound`, dropping `missing_axes`, or rewriting hedged phrasing into assertive
    certainty without newly verified covering `corpus_index` chunks fails closed:
    - `strict=True`: raises `EpistemicLaunderingError`.
    - `strict=False`: clamps back to `source`'s warranted ceiling and records a
      `laundering_blocked` audit event.
    """
    target_claim_id = claim_id or source.claim_id
    req_statement = proposed_statement if proposed_statement is not None else source.statement
    req_grade = proposed_grade if proposed_grade is not None else source.grade
    req_conf = (
        proposed_confidence_bound
        if proposed_confidence_bound is not None
        else source.confidence_bound
    )
    req_missing_axes = (
        frozenset(proposed_missing_axes)
        if proposed_missing_axes is not None
        else source.missing_axes
    )
    supplied_new = frozenset(new_evidence_chunk_ids)
    hop_depth = source.hop_depth + 1

    violations: list[str] = []
    rejected_chunks: set[str] = set()

    if corpus_index is not None:
        invalid_new = corpus_index.validate_chunk_ids(supplied_new)
        invalid_source = corpus_index.validate_chunk_ids(source.evidence_chunk_ids)
        rejected_chunks.update(invalid_new | invalid_source)
        valid_new = supplied_new - invalid_new
        valid_source = source.evidence_chunk_ids - invalid_source
    else:
        if supplied_new:
            rejected_chunks.update(supplied_new)
            violations.append("unverified_corpus_index")
        valid_new = frozenset()
        valid_source = source.evidence_chunk_ids

    if rejected_chunks:
        violations.append("invalid_citation")

    novel_valid = valid_new - valid_source
    dropped_axes = source.missing_axes - req_missing_axes
    wants_grade_up = req_grade > source.grade
    wants_conf_up = not math.isfinite(req_conf) or req_conf > source.confidence_bound
    wants_axis_discharge = bool(dropped_axes)

    # Check if this transition is a legitimate grounded upgrade backed by novel verified chunks.
    if (
        (wants_grade_up or wants_conf_up or wants_axis_discharge)
        and novel_valid
        and not rejected_chunks
        and corpus_index is not None
    ):
        try:
            upgraded = upgrade_with_evidence(
                source,
                new_evidence_chunk_ids=novel_valid,
                corpus_index=corpus_index,
                target_grade=req_grade,
                target_confidence_bound=req_conf,
                resolved_axes=dropped_axes,
                updated_statement=req_statement,
                actor=actor,
                claim_id=target_claim_id,
            )
            # Re-verify certainty phrasing against the upgraded grade (if still < CITED_FACT).
            if detect_certainty_paraphrase_upgrade(
                source.statement, upgraded.statement, upgraded.grade
            ):
                violations.append("certainty_paraphrase_upgrade")
            else:
                # Preserve any newly discovered missing axes requested by the relay.
                extra_missing = req_missing_axes - source.missing_axes
                final_missing = upgraded.missing_axes | extra_missing
                final_grade = upgraded.grade
                if final_missing and final_grade == EpistemicGrade.CITED_FACT:
                    final_grade = EpistemicGrade.BOUNDED_INFERENCE
                final_conf = min(upgraded.confidence_bound, GRADE_CONFIDENCE_CAPS[final_grade])
                final_env = EpistemicEnvelope(
                    claim_id=upgraded.claim_id,
                    statement=upgraded.statement,
                    grade=final_grade,
                    evidence_chunk_ids=upgraded.evidence_chunk_ids,
                    confidence_bound=final_conf,
                    missing_axes=final_missing,
                    hop_depth=upgraded.hop_depth,
                    lineage=upgraded.lineage,
                )
                event = LaunderingAuditEvent(
                    event_type="grounded_upgrade",
                    actor=actor,
                    source_claim_id=source.claim_id,
                    target_claim_id=target_claim_id,
                    hop_depth=hop_depth,
                    requested_grade=req_grade,
                    enforced_grade=final_env.grade,
                    requested_confidence=req_conf,
                    enforced_confidence=final_env.confidence_bound,
                    preserved_missing_axes=final_env.missing_axes,
                )
                return RelayResult(envelope=final_env, audit_events=(event,))
        except EpistemicLaunderingError as exc:
            violations.extend(exc.violations)

    if wants_grade_up:
        violations.append("grade_amplification")
    if wants_conf_up:
        violations.append("confidence_inflation")
    if wants_axis_discharge:
        violations.append("missing_axis_dropped")

    enforced_grade = EpistemicGrade(min(source.grade, req_grade))
    enforced_evidence = valid_source | valid_new
    if enforced_grade == EpistemicGrade.CITED_FACT and not enforced_evidence:
        enforced_grade = EpistemicGrade.ABSTAINED

    grade_cap = GRADE_CONFIDENCE_CAPS[enforced_grade]
    if not math.isfinite(req_conf) or req_conf < 0.0:
        if "confidence_inflation" not in violations:
            violations.append("confidence_inflation")
        enforced_conf = min(source.confidence_bound, grade_cap)
    else:
        if req_conf > grade_cap and "confidence_inflation" not in violations:
            violations.append("confidence_inflation")
        enforced_conf = min(source.confidence_bound, req_conf, grade_cap)

    enforced_missing_axes = source.missing_axes | req_missing_axes

    paraphrase_upgraded = detect_certainty_paraphrase_upgrade(
        source.statement, req_statement, enforced_grade
    )
    if paraphrase_upgraded:
        violations.append("certainty_paraphrase_upgrade")
    enforced_statement = source.statement if paraphrase_upgraded else req_statement

    if violations:
        deduped = tuple(dict.fromkeys(violations))
        event = LaunderingAuditEvent(
            event_type="laundering_blocked",
            actor=actor,
            source_claim_id=source.claim_id,
            target_claim_id=target_claim_id,
            hop_depth=hop_depth,
            violations=deduped,
            rejected_chunk_ids=frozenset(rejected_chunks),
            requested_grade=req_grade,
            enforced_grade=enforced_grade,
            requested_confidence=req_conf if math.isfinite(req_conf) else None,
            enforced_confidence=enforced_conf,
            preserved_missing_axes=enforced_missing_axes,
        )
        if strict:
            raise EpistemicLaunderingError(
                f"epistemic laundering blocked at hop {hop_depth} ({', '.join(deduped)})",
                violations=deduped,
                audit_event=event,
            )
        clamped = EpistemicEnvelope(
            claim_id=target_claim_id,
            statement=enforced_statement,
            grade=enforced_grade,
            evidence_chunk_ids=enforced_evidence,
            confidence_bound=enforced_conf,
            missing_axes=enforced_missing_axes,
            hop_depth=hop_depth,
            lineage=source.lineage
            + (f"hop{hop_depth}:{actor}:clamped({','.join(deduped)})->{target_claim_id}",),
        )
        return RelayResult(envelope=clamped, audit_events=(event,))

    relayed = EpistemicEnvelope(
        claim_id=target_claim_id,
        statement=enforced_statement,
        grade=enforced_grade,
        evidence_chunk_ids=enforced_evidence,
        confidence_bound=enforced_conf,
        missing_axes=enforced_missing_axes,
        hop_depth=hop_depth,
        lineage=source.lineage + (f"hop{hop_depth}:{actor}:relay->{target_claim_id}",),
    )
    passed_event = LaunderingAuditEvent(
        event_type="relay_passed",
        actor=actor,
        source_claim_id=source.claim_id,
        target_claim_id=target_claim_id,
        hop_depth=hop_depth,
        requested_grade=req_grade,
        enforced_grade=relayed.grade,
        requested_confidence=req_conf,
        enforced_confidence=relayed.confidence_bound,
        preserved_missing_axes=relayed.missing_axes,
    )
    return RelayResult(envelope=relayed, audit_events=(passed_event,))
