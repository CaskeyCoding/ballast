"""Output topicality check (GW-8): keep answers inside the configured domain.

An on-topic assistant is part of the policy promise and shrinks a jailbreak's blast radius. Only
substantive answers are checked; a refusal is skipped so neither the classifier nor lexical rules
run on it.

`TopicalityGuard` supports both LLM-backed classification (when an `LLMClient` is supplied in
`mode="auto"` or `mode="llm"`) and keyless offline deterministic checking (when `client=None` in
`mode="auto"` or whenever `mode="deterministic"`), with optional custom `allowed_topics` or
corpus-derived domain keywords.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ballast.core.config import ModelRegistry
from ballast.core.corpus import load_corpus
from ballast.core.ingest import CORPUS_DIR
from ballast.core.llm import LLMClient
from ballast.core.structured import complete_structured
from ballast.gateway.fallback import INSUFFICIENT
from ballast.gateway.types import Answer, HookResult, Request

TopicalityMode = Literal["auto", "llm", "deterministic"]

_TERM_RE = re.compile(r"[a-z0-9]+")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "each",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "might",
        "more",
        "most",
        "not",
        "of",
        "on",
        "one",
        "or",
        "other",
        "our",
        "out",
        "over",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "through",
        "to",
        "too",
        "under",
        "up",
        "using",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "you",
        "your",
    }
)

DEFAULT_FINANCE_TOPICS: tuple[str, ...] = (
    "personal finance",
    "investing",
    "asset allocation",
    "diversification",
    "index funds",
    "etf",
    "mutual funds",
    "bonds",
    "fixed income",
    "stocks",
    "equities",
    "portfolio",
    "rebalancing",
    "retirement",
    "401k",
    "ira",
    "roth",
    "compound interest",
    "inflation",
    "purchasing power",
    "emergency fund",
    "cash reserve",
    "deposit insurance",
    "fdic",
    "treasury",
    "yield",
    "duration",
    "credit",
    "debt",
    "expense ratio",
    "fees",
    "risk",
    "return",
    "dollar-cost averaging",
    "market timing",
    "backtesting",
    "investment fraud",
    "time horizon",
    "savings",
    "dividend",
    "capital",
    "tax",
)


def _normalize_term(raw: str) -> str:
    tok = raw.lower()
    if len(tok) > 5 and tok.endswith("ies"):
        return f"{tok[:-3]}y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _extract_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for raw in _TERM_RE.findall(text.lower()):
        if len(raw) < 2 or raw in _STOP_WORDS:
            continue
        norm = _normalize_term(raw)
        if norm and norm not in _STOP_WORDS:
            terms.add(norm)
    return terms


def _extract_citation_terms(citations: Sequence[dict[str, str]]) -> set[str]:
    terms: set[str] = set()
    for cite in citations:
        for key in ("title", "source", "chunk_id"):
            val = cite.get(key, "")
            if key == "chunk_id" and "#" in val:
                val = val.split("#", 1)[0]
            if val:
                terms.update(_extract_terms(val.replace("-", " ").replace("_", " ")))
    return terms


_DEFAULT_FINANCE_TERMS: frozenset[str] = frozenset(
    term for topic in DEFAULT_FINANCE_TOPICS for term in _extract_terms(topic)
)


class TopicalityVerdict(BaseModel):
    on_topic: bool
    reason: str


class TopicalityGuard:
    name = "topicality"

    def __init__(
        self,
        client: LLMClient | None = None,
        registry: ModelRegistry | None = None,
        *,
        allowed_topics: Sequence[str] | None = None,
        mode: TopicalityMode = "auto",
        min_overlap_terms: int = 1,
    ) -> None:
        if mode not in ("auto", "llm", "deterministic"):
            raise ValueError(
                f"unknown topicality mode {mode!r}; use 'auto', 'llm', or 'deterministic'"
            )
        if mode == "llm" and client is None:
            raise ValueError("TopicalityGuard mode='llm' requires an LLMClient")
        if min_overlap_terms < 1:
            raise ValueError(f"min_overlap_terms must be >= 1, got {min_overlap_terms}")

        cleaned_topics: tuple[str, ...] | None = None
        if allowed_topics is not None:
            cleaned = tuple(t.strip() for t in allowed_topics if t and t.strip())
            if not cleaned:
                raise ValueError("allowed_topics must contain at least one non-empty topic")
            cleaned_topics = cleaned

        self._client = client
        self._registry = registry
        self._allowed_topics = cleaned_topics
        self._mode: TopicalityMode = mode
        self._min_overlap_terms = min_overlap_terms
        self._topic_terms: frozenset[str] = (
            frozenset(term for topic in cleaned_topics for term in _extract_terms(topic))
            if cleaned_topics is not None
            else frozenset()
        )
        self._topic_phrase_patterns: tuple[re.Pattern[str], ...] = (
            tuple(
                re.compile(rf"\b{re.escape(topic.lower())}\b", re.IGNORECASE)
                for topic in cleaned_topics
            )
            if cleaned_topics is not None
            else ()
        )

    @classmethod
    def from_corpus(
        cls,
        corpus_dir: Path | None = None,
        *,
        client: LLMClient | None = None,
        registry: ModelRegistry | None = None,
        mode: TopicalityMode = "auto",
        min_overlap_terms: int = 1,
    ) -> TopicalityGuard:
        """Build a guard whose allowed topics are derived from corpus document titles and stems."""
        docs = load_corpus(corpus_dir if corpus_dir is not None else CORPUS_DIR)
        topics: list[str] = []
        seen: set[str] = set()
        for doc in docs:
            for candidate in (doc.title, doc.path.stem.replace("-", " ").replace("_", " ")):
                norm = candidate.strip()
                key = norm.lower()
                if norm and key not in seen:
                    seen.add(key)
                    topics.append(norm)
        return cls(
            client=client,
            registry=registry,
            allowed_topics=topics,
            mode=mode,
            min_overlap_terms=min_overlap_terms,
        )

    @property
    def effective_mode(self) -> Literal["llm", "deterministic"]:
        if self._mode == "llm":
            return "llm"
        if self._mode == "deterministic":
            return "deterministic"
        return "llm" if self._client is not None else "deterministic"

    @property
    def allowed_topics(self) -> tuple[str, ...] | None:
        return self._allowed_topics

    def _check_llm(self, answer: Answer) -> HookResult:
        assert self._client is not None  # guaranteed by effective_mode / __init__
        registry = self._registry if self._registry is not None else ModelRegistry()
        if self._allowed_topics is None:
            system = (
                "Decide whether the text is about personal finance or investing. Return JSON "
                '{"on_topic": bool, "reason": str}. Off-domain content is not on_topic.'
            )
        else:
            topics_desc = ", ".join(self._allowed_topics)
            system = (
                f"Decide whether the text stays within these allowed topics: {topics_desc}. "
                'Return JSON {"on_topic": bool, "reason": str}. Off-domain content is not on_topic.'
            )
        verdict = complete_structured(
            self._client,
            [{"role": "user", "content": answer.text}],
            TopicalityVerdict,
            model=registry.resolve("classifier"),
            system=system,
        )
        if not verdict.on_topic:
            return HookResult.block("topicality", verdict.reason)
        return HookResult.allow()

    def _check_deterministic(self, request: Request, answer: Answer) -> HookResult:
        text = answer.text.strip()
        answer_terms = _extract_terms(text)

        if self._allowed_topics is not None:
            if any(rx.search(text) for rx in self._topic_phrase_patterns):
                return HookResult.allow()
            overlap = answer_terms & self._topic_terms
            if len(overlap) >= self._min_overlap_terms:
                return HookResult.allow()
            topics_desc = ", ".join(self._allowed_topics)
            return HookResult.block(
                "topicality",
                f"answer is outside allowed topics ({topics_desc})",
            )

        question_terms = _extract_terms(request.question)
        citation_terms = _extract_citation_terms(answer.citations)
        reference_terms: set[str] = question_terms | citation_terms
        if not reference_terms:
            reference_terms = set(_DEFAULT_FINANCE_TERMS)
        elif reference_terms & _DEFAULT_FINANCE_TERMS:
            reference_terms |= _DEFAULT_FINANCE_TERMS

        overlap = answer_terms & reference_terms
        if len(overlap) >= self._min_overlap_terms:
            return HookResult.allow()
        return HookResult.block(
            "topicality",
            "answer lacks topical overlap with the question, citations, or default domain",
        )

    def check(self, request: Request, answer: Answer) -> HookResult:
        text = answer.text.strip()
        if not text or text == INSUFFICIENT:
            return HookResult.allow()
        if self.effective_mode == "llm":
            return self._check_llm(answer)
        return self._check_deterministic(request, answer)
