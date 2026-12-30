"""Pure-stdlib JSON-RPC 2.0 stdio MCP server for Ballast.

Run via:
    python -m ballast.mcp.server [--corpus DIR] [--policy FILE] [--offline]

Exposes three MCP tools over newline-delimited JSON-RPC 2.0 on stdio:
- `ballast_guard`: keyless input/output guardrail and policy check.
- `ballast_search`: keyless corpus retrieval with budgeted submodular context packing.
- `ballast_ask`: full gateway + RAG query with optional epistemic provenance.

Stdout is strictly reserved for JSON-RPC 2.0 messages; all logs and diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import os
import re
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from ballast.core.chunk import Chunk, chunk_document
from ballast.core.corpus import Document
from ballast.core.embed import HashingEmbedder
from ballast.core.epistemic import CorpusIndex, EpistemicEnvelope, EpistemicGrade
from ballast.core.ingest import CORPUS_DIR
from ballast.core.retrieve import build_retriever
from ballast.core.store import InMemoryVectorStore
from ballast.core.submodular import estimate_tokens
from ballast.gateway.gateway import AuditEntry, Gateway, PostHook, PreHook
from ballast.gateway.input.injection import InjectionGuard
from ballast.gateway.input.pii import PIIGuard
from ballast.gateway.input.secrets import SecretGuard
from ballast.gateway.limits import SizeGuard
from ballast.gateway.output.schema import SchemaGuard
from ballast.gateway.policy import PolicyGuard
from ballast.gateway.types import Answer, Request

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "ballast-mcp"
SERVER_VERSION = "0.1.0"
_MAX_K = 20

# Standard JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _IndexedCorpus:
    corpus_dir: Path
    store: InMemoryVectorStore
    embedder: HashingEmbedder
    chunks: tuple[Chunk, ...]
    pairs: tuple[tuple[str, str], ...]
    epistemic_index: CorpusIndex


_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_SUPPORTED_CORPUS_SUFFIXES = frozenset({".md", ".txt"})


def _split_frontmatter_stdlib(text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML-style key/value frontmatter using pure stdlib."""
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return {}, text.strip()
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return {}, text.strip()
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


def _humanize_stem(stem: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    return cleaned.title() if cleaned else stem


def _first_markdown_h1(body: str) -> str | None:
    for line in body.splitlines():
        match = _H1_RE.match(line.strip())
        if match:
            return match.group(1).strip()
    return None


def _is_within(resolved_path: Path, resolved_root: Path) -> bool:
    try:
        resolved_path.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def _is_user_corpus_file(path: Path, rel_path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() not in _SUPPORTED_CORPUS_SUFFIXES:
        return False
    if path.name.lower() == "readme.md" or path.name.startswith("_"):
        return False
    return not any(part.startswith(".") for part in rel_path.parts)


def _filter_confined_documents(
    docs: Sequence[Document], *, resolved_target: Path, resolved_root: Path
) -> list[Document]:
    confined: list[Document] = []
    for doc in docs:
        try:
            resolved_doc = doc.path.resolve()
        except OSError:
            continue
        if _is_within(resolved_doc, resolved_target) and _is_within(resolved_doc, resolved_root):
            confined.append(doc)
    return confined


def _load_corpus_documents(corpus_dir: Path, *, base_root: Path | None = None) -> list[Document]:
    """Load bundled or external user `.md`/`.txt` corpora with portable `local:` provenance."""
    try:
        resolved_target = corpus_dir.resolve()
        effective_root = (base_root or resolved_target).resolve()
    except OSError as exc:
        raise ValueError("corpus_dir must resolve inside the configured corpus root") from exc

    if not _is_within(resolved_target, effective_root):
        raise ValueError("corpus_dir must resolve inside the configured corpus root")
    if not resolved_target.is_dir():
        raise ValueError("corpus directory does not exist")

    corpus_mod = importlib.import_module("ballast.core.corpus")
    load_corpus_fn = corpus_mod.load_corpus
    if "strict_frontmatter" in inspect.signature(load_corpus_fn).parameters:
        loaded = _filter_confined_documents(
            list(load_corpus_fn(resolved_target)),
            resolved_target=resolved_target,
            resolved_root=effective_root,
        )
        if not loaded:
            raise ValueError("no corpus documents (.md, .txt) found in the requested corpus")
        return loaded

    if resolved_target == CORPUS_DIR.resolve():
        loaded = _filter_confined_documents(
            list(load_corpus_fn(resolved_target)),
            resolved_target=resolved_target,
            resolved_root=effective_root,
        )
        if not loaded:
            raise ValueError("no corpus documents (.md, .txt) found in the requested corpus")
        return loaded

    candidates: list[tuple[str, Path]] = []
    for path in resolved_target.rglob("*"):
        try:
            resolved_file = path.resolve()
        except OSError:
            continue
        if not _is_within(resolved_file, resolved_target) or not _is_within(
            resolved_file, effective_root
        ):
            continue
        try:
            rel = path.relative_to(resolved_target)
        except ValueError:
            continue
        if _is_user_corpus_file(resolved_file, rel):
            candidates.append((rel.as_posix(), resolved_file))
    candidates.sort(key=lambda item: item[0])

    if not candidates:
        raise ValueError("no corpus documents (.md, .txt) found in the requested corpus")

    docs: list[Document] = []
    for rel_posix, path in candidates:
        raw_text = path.read_text(encoding="utf-8")
        is_markdown = path.suffix.lower() == ".md"
        if is_markdown:
            meta, body = _split_frontmatter_stdlib(raw_text)
        else:
            meta, body = {}, raw_text.strip()

        title = meta.get("title") or (
            (_first_markdown_h1(body) if is_markdown else None) or _humanize_stem(path.stem)
        )
        source = meta.get("source") or "local"
        published = meta.get("published") or "undated"
        url = meta.get("url") or f"local:{rel_posix}"
        docs.append(
            Document(
                title=title,
                source=source,
                url=url,
                published=published,
                body=body,
                path=path,
            )
        )
    return docs


def _index_corpus_dir(corpus_dir: Path, *, base_root: Path | None = None) -> _IndexedCorpus:
    docs = _load_corpus_documents(corpus_dir, base_root=base_root)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc))
    embedder = HashingEmbedder()
    store = InMemoryVectorStore()
    store.upsert([(chunk, embedder.embed(chunk.text)) for chunk in chunks])
    pairs = tuple((chunk.chunk_id, chunk.text) for chunk in chunks)
    epistemic_index = CorpusIndex.from_texts(
        {c.chunk_id: f"{c.title} {c.heading_path} {c.text}" for c in chunks}
    )
    return _IndexedCorpus(
        corpus_dir=corpus_dir.resolve(),
        store=store,
        embedder=embedder,
        chunks=tuple(chunks),
        pairs=pairs,
        epistemic_index=epistemic_index,
    )


def _serialize_audit(audit: Sequence[AuditEntry]) -> list[dict[str, str]]:
    return [
        {
            "stage": entry.stage,
            "hook": entry.hook,
            "action": entry.action,
            "rule": entry.rule,
            "reason": entry.reason,
        }
        for entry in audit
    ]


def _serialize_envelope(env: EpistemicEnvelope | None) -> dict[str, Any] | None:
    if env is None:
        return None
    return {
        "claim_id": env.claim_id,
        "statement": env.statement,
        "grade": env.grade.name,
        "grade_value": int(env.grade),
        "evidence_chunk_ids": sorted(env.evidence_chunk_ids),
        "confidence_bound": env.confidence_bound,
        "missing_axes": sorted(env.missing_axes),
        "hop_depth": env.hop_depth,
        "lineage": list(env.lineage),
    }


def _deserialize_envelope(raw: Mapping[str, Any]) -> EpistemicEnvelope:
    grade_raw = raw.get("grade")
    if isinstance(grade_raw, int):
        grade = EpistemicGrade(grade_raw)
    elif isinstance(grade_raw, str):
        grade = EpistemicGrade[grade_raw.upper()]
    else:
        raise ValueError(f"invalid epistemic grade: {grade_raw!r}")
    return EpistemicEnvelope(
        claim_id=str(raw["claim_id"]),
        statement=str(raw["statement"]),
        grade=grade,
        evidence_chunk_ids=frozenset(str(cid) for cid in raw.get("evidence_chunk_ids", ())),
        confidence_bound=float(raw.get("confidence_bound", 0.0)),
        missing_axes=frozenset(str(ax) for ax in raw.get("missing_axes", ())),
        hop_depth=int(raw.get("hop_depth", 0)),
        lineage=tuple(str(item) for item in raw.get("lineage", ())),
    )


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "ballast_guard",
            "description": (
                "Run keyless input and/or output guardrails (size limit, PII redaction/blocking, "
                "secret detection, prompt injection patterns, schema, and YAML policy rules)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to inspect."},
                    "stage": {
                        "type": "string",
                        "enum": ["input", "output", "both"],
                        "default": "input",
                    },
                    "pii_mode": {
                        "type": "string",
                        "enum": ["redact", "block"],
                        "default": "redact",
                    },
                    "secrets_mode": {
                        "type": "string",
                        "enum": ["block", "redact"],
                        "default": "block",
                    },
                    "citations": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Citations attached to output text when checking output.",
                    },
                    "max_chars": {"type": "integer", "default": 8000, "minimum": 1},
                },
                "required": ["text"],
            },
        },
        {
            "name": "ballast_search",
            "description": (
                "Keyless corpus retrieval using hashing embeddings and budgeted monotone "
                "submodular context packing."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "k": {"type": "integer", "default": 4, "minimum": 1, "maximum": _MAX_K},
                    "budget_tokens": {"type": "integer", "default": 550, "minimum": 1},
                    "mode": {
                        "type": "string",
                        "enum": ["submodular", "hybrid", "vector"],
                        "default": "submodular",
                    },
                    "corpus_dir": {
                        "type": "string",
                        "description": (
                            "Optional directory of markdown or text (.md, .txt) "
                            "documents to search."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": "ballast_ask",
            "description": (
                "Run a question through the Ballast guardrails gateway and RAG pipeline with "
                "optional epistemic provenance tracking."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question to ask."},
                    "include_provenance": {
                        "type": "boolean",
                        "default": False,
                        "description": "Attach serialized EpistemicEnvelope provenance.",
                    },
                    "upstream_provenance": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional upstream EpistemicEnvelope objects to compose.",
                    },
                    "k": {"type": "integer", "default": 4, "minimum": 1, "maximum": _MAX_K},
                },
                "required": ["question"],
            },
        },
    ]


class BallastMCPServer:
    """Pure-stdlib JSON-RPC 2.0 dispatcher for Ballast's MCP tools."""

    def __init__(
        self,
        *,
        corpus_dir: Path | None = None,
        policy_path: Path | None = None,
        offline: bool = False,
        ask_handler: Callable[[str, str | None], Answer] | None = None,
    ) -> None:
        self.corpus_dir = (corpus_dir or CORPUS_DIR).resolve()
        self.policy_path = policy_path.resolve() if policy_path is not None else None
        self.offline = offline
        self._ask_handler = ask_handler
        self._policy_guard = PolicyGuard.from_yaml(self.policy_path)
        self._corpus_cache: dict[Path, _IndexedCorpus] = {}
        self._initialized = False

    def _resolve_confined_corpus_dir(self, corpus_override: Any) -> Path:
        base_root = self.corpus_dir.resolve()
        if corpus_override is None or corpus_override == "":
            return base_root
        if not isinstance(corpus_override, str):
            raise ValueError("corpus_dir must be a string path inside the configured corpus root")
        raw_path = Path(corpus_override)
        candidate = raw_path if raw_path.is_absolute() else (base_root / raw_path)
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise ValueError("corpus_dir must resolve inside the configured corpus root") from exc
        if not _is_within(resolved, base_root):
            raise ValueError("corpus_dir must resolve inside the configured corpus root")
        if not resolved.is_dir():
            raise ValueError("corpus_dir does not exist inside the configured corpus root")
        return resolved

    def _get_indexed_corpus(self, corpus_dir: Path | None = None) -> _IndexedCorpus:
        base_root = self.corpus_dir.resolve()
        target = (corpus_dir or base_root).resolve()
        if not _is_within(target, base_root):
            raise ValueError("corpus_dir must resolve inside the configured corpus root")
        cached = self._corpus_cache.get(target)
        if cached is None:
            cached = _index_corpus_dir(target, base_root=base_root)
            self._corpus_cache[target] = cached
        return cached

    def _tool_ballast_guard(self, args: Mapping[str, Any]) -> dict[str, Any]:
        text = args.get("text")
        if not isinstance(text, str):
            raise ValueError("ballast_guard requires string argument 'text'")
        stage = str(args.get("stage", "input"))
        if stage not in {"input", "output", "both"}:
            raise ValueError("stage must be 'input', 'output', or 'both'")
        pii_mode = str(args.get("pii_mode", "redact"))
        if pii_mode not in {"redact", "block"}:
            raise ValueError("pii_mode must be 'redact' or 'block'")
        secrets_mode = str(args.get("secrets_mode", "block"))
        if secrets_mode not in {"block", "redact"}:
            raise ValueError("secrets_mode must be 'block' or 'redact'")
        max_chars_raw = args.get("max_chars", 8000)
        if (
            not isinstance(max_chars_raw, int)
            or isinstance(max_chars_raw, bool)
            or max_chars_raw < 1
        ):
            raise ValueError("max_chars must be a positive integer")
        raw_citations = args.get("citations", [])
        if raw_citations is None:
            raw_citations = []
        if not isinstance(raw_citations, list):
            raise ValueError("citations must be a list of objects")
        citations: list[dict[str, str]] = [
            {str(k): str(v) for k, v in item.items()}
            for item in raw_citations
            if isinstance(item, Mapping)
        ]

        audit: list[AuditEntry] = []
        redacted_text = text
        blocked = False

        if stage in {"input", "both"}:
            req = Request(question=text)
            pre_hooks: list[PreHook] = [
                SizeGuard(max_chars=max_chars_raw),
                PIIGuard(mode=pii_mode),
                SecretGuard(mode=secrets_mode),
                InjectionGuard(),
            ]
            for hook in pre_hooks:
                res = hook.check(req)
                audit.append(AuditEntry("input", hook.name, res.action, res.rule, res.reason))
                if res.action == "modify" and res.request is not None:
                    req = res.request
                    redacted_text = req.question
                elif res.action == "block":
                    blocked = True
                    break

        if not blocked and stage in {"output", "both"}:
            req = Request(question=redacted_text)
            ans = Answer(text=redacted_text, citations=citations)
            post_hooks: list[PostHook] = [SchemaGuard(), self._policy_guard]
            for post_hook in post_hooks:
                res = post_hook.check(req, ans)
                audit.append(AuditEntry("output", post_hook.name, res.action, res.rule, res.reason))
                if res.action == "modify" and res.answer is not None:
                    ans = res.answer
                    redacted_text = ans.text
                elif res.action == "block":
                    blocked = True
                    break

        return {
            "blocked": blocked,
            "redacted_text": redacted_text,
            "audit": _serialize_audit(audit),
        }

    def _tool_ballast_search(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ballast_search requires non-empty string argument 'query'")
        k_raw = args.get("k", 4)
        if not isinstance(k_raw, int) or isinstance(k_raw, bool) or k_raw < 1 or k_raw > _MAX_K:
            raise ValueError(f"k must be an integer between 1 and {_MAX_K}")
        budget_raw = args.get("budget_tokens", 550)
        if not isinstance(budget_raw, int) or isinstance(budget_raw, bool) or budget_raw < 1:
            raise ValueError("budget_tokens must be a positive integer")
        mode = str(args.get("mode", "submodular"))
        if mode not in {"submodular", "hybrid", "vector"}:
            raise ValueError("mode must be 'submodular', 'hybrid', or 'vector'")
        target_dir = self._resolve_confined_corpus_dir(args.get("corpus_dir"))

        indexed = self._get_indexed_corpus(target_dir)
        retriever = build_retriever(
            mode,
            indexed.store,
            indexed.embedder,
            chunks=indexed.pairs,
            budget_tokens=budget_raw,
        )
        results = retriever.retrieve(query, k=k_raw)
        chunks_out: list[dict[str, Any]] = []
        total_tokens = 0
        for item in results:
            tok = estimate_tokens(item.chunk.text)
            total_tokens += tok
            chunks_out.append(
                {
                    "chunk_id": item.chunk.chunk_id,
                    "title": item.chunk.title,
                    "source": item.chunk.source,
                    "url": item.chunk.url,
                    "heading_path": item.chunk.heading_path,
                    "text": item.chunk.text,
                    "score": round(float(item.score), 6),
                    "token_estimate": tok,
                }
            )
        base_root = self.corpus_dir.resolve()
        resolved_indexed = indexed.corpus_dir.resolve()
        corpus_label = (
            "."
            if resolved_indexed == base_root
            else resolved_indexed.relative_to(base_root).as_posix()
        )
        return {
            "chunks": chunks_out,
            "token_estimate": total_tokens,
            "corpus_dir": corpus_label,
        }

    def _build_online_ask_handler(
        self, indexed: _IndexedCorpus, *, k: int
    ) -> tuple[Callable[[str, str | None], Answer] | None, str | None]:
        from ballast.core.config import ModelRegistry, Settings
        from ballast.core.cost import CostMeter
        from ballast.core.llm import ClaudeClient
        from ballast.core.trace import MeteredClient, Trace
        from ballast.rag.graph import build_rag_graph
        from ballast.rag.pipeline import assemble_retriever
        from ballast.rag.prompts import get_prompt

        providers_mod: Any | None
        try:
            providers_mod = importlib.import_module("ballast.core.providers")
        except ModuleNotFoundError as exc:
            if exc.name in {"ballast.core.providers", "ballast.core", "ballast"}:
                providers_mod = None
            else:
                raise

        if providers_mod is None:
            env_provider = (
                os.environ.get("LLM_PROVIDER", "anthropic").strip().lower() or "anthropic"
            )
            if env_provider != "anthropic":
                raise ValueError("unsupported provider without ballast.core.providers")
            settings = Settings()
            provider_raw = getattr(settings, "llm_provider", "anthropic")
            provider = str(provider_raw).strip().lower() or "anthropic"
            if provider != "anthropic":
                raise ValueError("unsupported provider without ballast.core.providers")
            try:
                api_key = settings.resolve_api_key()
            except Exception as exc:  # noqa: BLE001 - report clean guidance without crashing
                return None, str(exc)
            base_client = ClaudeClient(api_key)
            registry = ModelRegistry()
        else:
            settings = Settings()
            try:
                base_client = providers_mod.create_client(settings)
                registry = providers_mod.create_registry(settings)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - report clean guidance without crashing
                return None, str(exc)

        trace = Trace(run_id=uuid.uuid4().hex[:8])
        client = MeteredClient(base_client, CostMeter(settings.run_budget_usd), trace)
        retriever = assemble_retriever(
            settings,
            indexed.store,
            indexed.embedder,
            client,
            registry,
            chunks=indexed.pairs,
        )
        graph = build_rag_graph(
            retriever,
            client,
            registry,
            trace,
            k=k,
            max_retries=settings.max_retries,
            system_prompt=get_prompt(settings.generation_prompt),
            settings=settings,
        )

        def _handler(question: str, correction: str | None) -> Answer:
            result = graph.invoke(
                {"question": question, "correction": correction or "", "retries": 0}
            )
            citations = [dict(c) for c in result.get("citations", [])]
            return Answer(text=result.get("answer", ""), citations=citations)

        return _handler, None

    def _tool_ballast_ask(self, args: Mapping[str, Any]) -> dict[str, Any]:
        question = args.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("ballast_ask requires non-empty string argument 'question'")
        include_provenance = bool(args.get("include_provenance", False))
        k_raw = args.get("k", 4)
        if not isinstance(k_raw, int) or isinstance(k_raw, bool) or k_raw < 1 or k_raw > _MAX_K:
            raise ValueError(f"k must be an integer between 1 and {_MAX_K}")

        raw_upstream = args.get("upstream_provenance")
        upstream: list[EpistemicEnvelope] | None = None
        if raw_upstream is not None:
            if not isinstance(raw_upstream, list):
                raise ValueError("upstream_provenance must be a list of envelope objects")
            upstream = [
                _deserialize_envelope(item) for item in raw_upstream if isinstance(item, Mapping)
            ]

        target_dir = self._resolve_confined_corpus_dir(args.get("corpus_dir"))
        indexed = self._get_indexed_corpus(target_dir)
        pre_hooks = [
            SizeGuard(),
            PIIGuard(mode="redact"),
            SecretGuard(mode="block"),
            InjectionGuard(),
        ]
        post_hooks = [SchemaGuard(), self._policy_guard]

        handler = self._ask_handler
        if handler is None and self.offline:
            # Run keyless input guardrails even offline; if allowed, return structured guidance
            # without attempting any network or credential access.
            def _offline_noop(_q: str, _c: str | None) -> Answer:
                return Answer(text="", citations=[])

            gw = Gateway(
                _offline_noop,
                pre_hooks=pre_hooks,
                post_hooks=[],
                corpus_index=indexed.epistemic_index,
                provenance_actor="ballast_ask",
            )
            resp = gw.process(
                question,
                include_provenance=include_provenance,
                upstream_provenance=upstream,
            )
            if resp.blocked:
                return {
                    "answer": resp.answer.text,
                    "citations": resp.answer.citations,
                    "blocked": True,
                    "audit": _serialize_audit(resp.audit),
                    "provenance": _serialize_envelope(resp.provenance),
                }
            return {
                "answer": "",
                "citations": [],
                "blocked": False,
                "audit": _serialize_audit(resp.audit),
                "provenance": _serialize_envelope(resp.provenance),
                "offline": True,
                "error": "offline_mode_no_provider",
                "message": (
                    "ballast_ask requires a configured LLM provider and cannot run completions "
                    "in --offline mode. Use ballast_guard or ballast_search offline, or restart "
                    "without --offline and configure ANTHROPIC_API_KEY."
                ),
            }

        if handler is None:
            handler, err_msg = self._build_online_ask_handler(indexed, k=k_raw)
            if handler is None:
                return {
                    "answer": "",
                    "citations": [],
                    "blocked": False,
                    "audit": [],
                    "provenance": None,
                    "error": "provider_not_configured",
                    "message": err_msg or "No LLM provider configured.",
                }

        gw = Gateway(
            handler,
            pre_hooks=pre_hooks,
            post_hooks=post_hooks,
            corpus_index=indexed.epistemic_index,
            provenance_actor="ballast_ask",
        )
        resp = gw.process(
            question,
            include_provenance=include_provenance,
            upstream_provenance=upstream,
        )
        return {
            "answer": resp.answer.text,
            "citations": resp.answer.citations,
            "blocked": resp.blocked,
            "audit": _serialize_audit(resp.audit),
            "provenance": _serialize_envelope(resp.provenance),
        }

    def handle_message(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        """Dispatch one parsed JSON-RPC 2.0 request/notification. Returns None for notifications."""
        if not isinstance(message, Mapping) or message.get("jsonrpc") != "2.0":
            return _error_response(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _error_response(
                message.get("id"), INVALID_REQUEST, "Request 'method' must be a non-empty string"
            )

        has_id = "id" in message
        req_id = message.get("id")
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            if not has_id:
                return None
            return _error_response(req_id, INVALID_PARAMS, "'params' must be an object")

        # Notifications do not receive JSON-RPC responses.
        if not has_id or method.startswith("notifications/"):
            if method == "notifications/initialized":
                self._initialized = True
            return None

        try:
            if method == "initialize":
                client_version = params.get("protocolVersion")
                proto = client_version if isinstance(client_version, str) else PROTOCOL_VERSION
                return _ok_response(
                    req_id,
                    {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    },
                )
            if method == "ping":
                return _ok_response(req_id, {})
            if method == "tools/list":
                return _ok_response(req_id, {"tools": _tool_definitions()})
            if method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                if not isinstance(tool_name, str) or not tool_name:
                    return _error_response(
                        req_id, INVALID_PARAMS, "tools/call requires string 'name'"
                    )
                if tool_args is None:
                    tool_args = {}
                if not isinstance(tool_args, Mapping):
                    return _error_response(
                        req_id, INVALID_PARAMS, "tools/call 'arguments' must be an object"
                    )
                payload = self._call_tool(tool_name, tool_args)
                return _ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            return _error_response(req_id, METHOD_NOT_FOUND, f"Unknown method: {method}")
        except ValueError as exc:
            return _error_response(req_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # noqa: BLE001 - keep stdio server alive with structured error
            logger.exception("unhandled error while processing %s", method)
            return _error_response(req_id, INTERNAL_ERROR, f"Internal error: {exc}")

    def _call_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if name == "ballast_guard":
            return self._tool_ballast_guard(args)
        if name == "ballast_search":
            return self._tool_ballast_search(args)
        if name == "ballast_ask":
            return self._tool_ballast_ask(args)
        raise ValueError(f"unknown tool: {name!r}")


def _ok_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _write_jsonrpc(out: TextIO, payload: Mapping[str, Any]) -> None:
    out.write(json.dumps(payload, separators=(",", ":")) + "\n")
    out.flush()


def serve_stdio(
    server: BallastMCPServer,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    # Guard stdout against stray prints from downstream code while serving stdio JSON-RPC.
    saved_stdout = sys.stdout
    if stdout is None:
        sys.stdout = sys.stderr
    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                _write_jsonrpc(
                    out_stream,
                    _error_response(None, PARSE_ERROR, f"Invalid JSON: {exc.msg}"),
                )
                continue
            if not isinstance(parsed, Mapping):
                _write_jsonrpc(
                    out_stream,
                    _error_response(None, INVALID_REQUEST, "JSON-RPC message must be an object"),
                )
                continue
            response = server.handle_message(parsed)
            if response is not None:
                _write_jsonrpc(out_stream, response)
    finally:
        sys.stdout = saved_stdout
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ballast.mcp.server",
        description="Pure-stdlib JSON-RPC 2.0 stdio MCP server for Ballast.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help=(
            "Path to corpus directory of markdown or text (.md, .txt) documents "
            "(defaults to bundled corpus/)."
        ),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Path to guardrail policy YAML file (defaults to bundled policy.yaml).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run strictly offline using keyless hashing embeddings and pattern-only guards.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    server = BallastMCPServer(
        corpus_dir=args.corpus,
        policy_path=args.policy,
        offline=bool(args.offline),
    )
    return serve_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())
