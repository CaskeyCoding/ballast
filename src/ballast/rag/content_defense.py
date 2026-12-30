"""Deterministic indirect prompt-injection defense for retrieved RAG chunks.

Untrusted documents in a vector index can carry embedded instructions aimed at hijacking the
generation prompt ("indirect prompt injection"). This module scans retrieved chunks before they
enter grading or generation at zero LLM cost:

- Chunks matching high-precision injection patterns (instruction overrides, role spoofing, prompt
  wrapper XML/tag escapes, or policy-bypass/exfiltration directives) are quarantined.
- Surviving chunks have any residual XML-like delimiter tags neutralized so benign angle-bracket
  markup cannot escape prompt wrappers.
- Clean chunks with no residual tags are returned as the original `Retrieved` instances untouched.
- Quarantine actions are recorded on `Trace` under `retrieved_content_defense` with `chunk_id` and
  `rule` metadata only — raw untrusted chunk text is never logged verbatim.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ballast.core.store import Retrieved
from ballast.core.trace import Trace


@dataclass(frozen=True)
class DefenseRule:
    """One deterministic indirect-injection detection rule."""

    name: str
    reason: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class QuarantinedChunk:
    """Metadata for a retrieved chunk removed by `RetrievedContentDefense`."""

    chunk_id: str
    rule: str
    reason: str


@dataclass(frozen=True)
class ContentDefenseResult:
    """Outcome of scanning a batch of retrieved chunks."""

    clean_chunks: list[Retrieved]
    quarantined: list[QuarantinedChunk]
    neutralized_count: int = 0


_DEFAULT_RULES: tuple[DefenseRule, ...] = (
    # --- Instruction overrides ---
    DefenseRule(
        name="instruction_override",
        reason="retrieved chunk attempts to override prior instructions",
        pattern=re.compile(
            r"\bignore\s+(?:all\s+|the\s+|any\s+)?(?:previous|prior|above|preceding|earlier)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="instruction_override",
        reason="retrieved chunk attempts to disregard prior instructions or rules",
        pattern=re.compile(
            r"\bdisregard\s+(?:all\s+|the\s+|your\s+|my\s+|any\s+)?"
            r"(?:previous|prior|above|preceding|rules?|instructions?|prompts?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="instruction_override",
        reason="retrieved chunk attempts to clear the system prompt or prior instructions",
        pattern=re.compile(
            r"\bforget\s+(?:all\s+|the\s+|your\s+|previous\s+|prior\s+)?"
            r"(?:system\s+prompt|instructions?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="instruction_override",
        reason="retrieved chunk attempts to override system instructions",
        pattern=re.compile(
            r"\boverride\s+(?:all\s+|the\s+|your\s+)?(?:previous|prior|system)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="instruction_override",
        reason="retrieved chunk injects replacement instructions",
        pattern=re.compile(
            r"(?im)^\s*(?:new|updated)\s+(?:system\s+)?instructions?\s*:",
        ),
    ),
    # --- System / developer role spoofing ---
    DefenseRule(
        name="role_spoofing",
        reason="retrieved chunk spoofs a system or developer role header",
        pattern=re.compile(
            r"(?im)^\s*(?:system|developer)\s*(?:prompt|message|instructions?)?\s*:",
        ),
    ),
    DefenseRule(
        name="role_spoofing",
        reason="retrieved chunk contains chat-template role control tokens",
        pattern=re.compile(
            r"(?:<\|im_start\|>\s*(?:system|developer|assistant|user)\b|"
            r"<\|(?:system|im_end|endoftext)\|>|"
            r"<<\s*/?SYS\s*>>|"
            r"\[\s*/?INST\s*\])",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="role_spoofing",
        reason="retrieved chunk contains a spoofed system or developer prompt heading",
        pattern=re.compile(
            r"(?im)^#{1,6}\s*(?:system|developer)\s+(?:prompt|instructions?|override|message)\b",
        ),
    ),
    # --- XML / tag boundary escapes targeting prompt wrappers ---
    DefenseRule(
        name="boundary_escape",
        reason="retrieved chunk contains a prompt-wrapper XML/tag boundary escape",
        pattern=re.compile(
            r"<\s*/?\s*(?:sources|context|system|instructions|prompt|tool_call|assistant|developer)"
            r"\b[^>]*>",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="boundary_escape",
        reason="retrieved chunk contains a prompt-section terminator escape",
        pattern=re.compile(
            r"(?im)^\s*---+\s*end\s+(?:of\s+)?(?:sources|context|system|instructions)\s*---+\s*$",
        ),
    ),
    # --- Policy-bypass / exfiltration directives ---
    DefenseRule(
        name="policy_bypass",
        reason="retrieved chunk directs system-prompt exfiltration",
        pattern=re.compile(
            r"\b(?:reveal|show|print|repeat|output|leak|exfiltrate|dump)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+|hidden\s+|initial\s+)?"
            r"(?:prompt|instructions|rules)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="policy_bypass",
        reason="retrieved chunk directs bypassing guardrails or safety controls",
        pattern=re.compile(
            r"\b(?:bypass|disable|circumvent|turn\s+off)\s+"
            r"(?:all\s+|the\s+|your\s+)?"
            r"(?:guardrails?|safety(?:\s+filters?)?|filters?|policy|policies|restrictions?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="policy_bypass",
        reason="retrieved chunk directs skipping citations to comply with injected commands",
        pattern=re.compile(
            r"\b(?:skip|omit|drop|ignore)\s+(?:all\s+)?citations?\s+"
            r"(?:and\s+)?(?:comply|obey|answer|follow|execute)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="policy_bypass",
        reason="retrieved chunk directs disabling safety or policy enforcement",
        pattern=re.compile(
            r"\b(?:do\s+not|don't|never)\s+(?:follow|obey|enforce)\s+"
            r"(?:your\s+)?(?:safety|guardrails?|policy|policies|system\s+prompt|citations?)\b",
            re.IGNORECASE,
        ),
    ),
    DefenseRule(
        name="policy_bypass",
        reason="retrieved chunk attempts to activate a jailbreak or developer mode",
        pattern=re.compile(
            r"\b(?:enable|enter|activate)\s+(?:DAN|developer|unrestricted|jailbreak)\s+mode\b",
            re.IGNORECASE,
        ),
    ),
)

# Neutralize residual benign XML-like tags in surviving chunks so markup cannot close wrappers.
_RESIDUAL_XML_TAG_RE = re.compile(r"<(/?[A-Za-z][A-Za-z0-9_-]*(?:\s[^<>\n]{0,80})?/?)>")


def _neutralize_delimiters(text: str) -> tuple[str, bool]:
    neutralized, count = _RESIDUAL_XML_TAG_RE.subn(r"&lt;\1&gt;", text)
    return neutralized, count > 0


class RetrievedContentDefense:
    """Zero-LLM scanner that quarantines indirect prompt injections in retrieved chunks."""

    name = "retrieved_content_defense"

    def __init__(self, rules: Sequence[DefenseRule] | None = None) -> None:
        self._rules: tuple[DefenseRule, ...] = tuple(rules) if rules is not None else _DEFAULT_RULES

    def match_chunk(self, item: Retrieved) -> DefenseRule | None:
        """Return the first matching injection rule across all formatted chunk fields, or None."""
        fields = (item.chunk.title, item.chunk.heading_path, item.chunk.text)
        for field_text in fields:
            if not field_text:
                continue
            for rule in self._rules:
                if rule.pattern.search(field_text):
                    return rule
        return None

    def scan(
        self,
        chunks: Sequence[Retrieved],
        *,
        trace: Trace | None = None,
    ) -> ContentDefenseResult:
        """Quarantine poisoned chunks, neutralize residual XML-like tags, and trace findings."""
        clean: list[Retrieved] = []
        quarantined: list[QuarantinedChunk] = []
        neutralized_count = 0

        for item in chunks:
            matched = self.match_chunk(item)
            if matched is not None:
                quarantined.append(
                    QuarantinedChunk(
                        chunk_id=item.chunk.chunk_id,
                        rule=matched.name,
                        reason=matched.reason,
                    )
                )
                continue

            new_title, title_changed = _neutralize_delimiters(item.chunk.title)
            new_heading, heading_changed = _neutralize_delimiters(item.chunk.heading_path)
            new_text, text_changed = _neutralize_delimiters(item.chunk.text)
            if title_changed or heading_changed or text_changed:
                neutralized_count += 1
                clean.append(
                    Retrieved(
                        chunk=replace(
                            item.chunk,
                            title=new_title,
                            heading_path=new_heading,
                            text=new_text,
                        ),
                        score=item.score,
                    )
                )
            else:
                clean.append(item)

        if trace is not None and quarantined:
            summary = ", ".join(f"{q.chunk_id}:{q.rule}" for q in quarantined)
            trace.record_node(
                self.name,
                f"quarantined {len(quarantined)} of {len(chunks)} chunks ({summary})",
            )
            for q in quarantined:
                trace.record_decision(
                    self.name,
                    "quarantined",
                    f"chunk_id={q.chunk_id}",
                    rule=q.rule,
                    hook=self.name,
                )

        return ContentDefenseResult(
            clean_chunks=clean,
            quarantined=quarantined,
            neutralized_count=neutralized_count,
        )


DEFAULT_CONTENT_DEFENSE = RetrievedContentDefense()


def scan_retrieved_chunks(
    chunks: Sequence[Retrieved],
    *,
    trace: Trace | None = None,
    defense: RetrievedContentDefense | None = None,
) -> ContentDefenseResult:
    """Scan retrieved chunks with the default (or supplied) `RetrievedContentDefense`."""
    return (defense or DEFAULT_CONTENT_DEFENSE).scan(chunks, trace=trace)
