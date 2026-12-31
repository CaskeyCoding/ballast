"""Unified `ballast` command-line interface.

Provides one entry point across Ballast's offline and live workflows:

- `ballast --version`
- `ballast ask "<question>"`
- `ballast guard "<text>"`
- `ballast ingest`
- `ballast mcp`
- `ballast eval ...`
- `ballast guardrail-report ...`

Heavy runtime subsystems (`ballast.rag`, `ballast.eval`, `ballast.obs`) and optional sibling
features (`Settings.offline`, `ballast.core.index`, `Gateway.stream`, `include_provenance`,
multi-provider factories, and `ballast.mcp.server`) are imported lazily so `ballast --version` and
`ballast guard` stay fast and standalone on `main`.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

from ballast import __version__

if TYPE_CHECKING:
    from ballast.core.config import ModelRegistry, Settings
    from ballast.core.epistemic import EpistemicEnvelope
    from ballast.core.llm import LLMClient
    from ballast.core.trace import Trace
    from ballast.gateway.compose import HookContext
    from ballast.gateway.gateway import AuditEntry, Gateway, GatewayResponse, PostHook
    from ballast.gateway.policy import PolicyGuard


def _offline_pre_hooks() -> list[str]:
    """Return deterministic, keyless input hook names supported by the active registry."""
    from ballast.gateway.compose import PRE_HOOKS

    size_hook = "size" if "size" in PRE_HOOKS else "limits"
    candidates = (size_hook, "pii", "secrets", "injection")
    return [name for name in candidates if name in PRE_HOOKS]


def _allowed_provider_choices(annotation: Any) -> tuple[str, ...] | None:
    if get_origin(annotation) is Literal:
        choices = tuple(str(arg).lower() for arg in get_args(annotation) if isinstance(arg, str))
        return choices or None
    return None


def _apply_provider(settings: Settings, provider: str | None) -> Settings:
    if provider is None:
        return settings
    normalized = provider.strip().lower()
    if not normalized:
        raise ValueError("--provider must be a non-empty provider name")
    fields = type(settings).model_fields
    for field_name in ("llm_provider", "provider"):
        if field_name in fields:
            choices = _allowed_provider_choices(fields[field_name].annotation)
            if choices is not None and normalized not in choices:
                known = ", ".join(choices)
                raise ValueError(
                    f"provider {provider!r} is not configured in this build; "
                    f"supported providers: {known}"
                )
            return settings.model_copy(update={field_name: normalized})
    if normalized in {"anthropic", "claude"}:
        return settings
    raise ValueError(
        f"provider {provider!r} is not configured in this build; "
        "only 'anthropic' is available until optional provider support is installed"
    )


def _build_settings(*, offline: bool = False, provider: str | None = None) -> Settings:
    """Build runtime Settings, delegating to `Settings.offline(...)` when available."""
    from ballast.core.config import Settings

    if offline:
        offline_factory = getattr(Settings, "offline", None)
        if callable(offline_factory):
            sig = inspect.signature(offline_factory)
            kwargs: dict[str, Any] = {}
            if provider is not None and "provider" in sig.parameters:
                kwargs["provider"] = provider
            settings = offline_factory(**kwargs)
            if not isinstance(settings, Settings):
                raise TypeError("Settings.offline() must return a Settings instance")
            return _apply_provider(settings, provider)
        base = Settings(embedder="hashing", pre_hooks=_offline_pre_hooks())
        return _apply_provider(base, provider)
    return _apply_provider(Settings(), provider)


def _provider_factory_modules(provider_name: str | None) -> tuple[str, ...]:
    if provider_name == "gemini":
        return ("ballast.core.llm", "ballast.core.providers")
    return ("ballast.core.providers", "ballast.core.llm")


def _build_live_client(settings: Settings, *, provider: str | None = None) -> LLMClient:
    """Build a live LLM client, bridging provider factories (`#30`, `#35`) when present."""
    from ballast.core.llm import ClaudeClient, LLMClient

    active_provider = (
        provider.strip().lower()
        if provider is not None
        else str(getattr(settings, "llm_provider", "anthropic")).strip().lower()
    )
    for mod_name in _provider_factory_modules(active_provider):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        for factory_name in (
            "create_client",
            "build_llm_client",
            "get_llm_client",
            "create_llm_client",
        ):
            factory = getattr(mod, factory_name, None)
            if callable(factory):
                sig = inspect.signature(factory)
                kwargs: dict[str, Any] = {}
                if "settings" in sig.parameters:
                    kwargs["settings"] = settings
                if provider is not None and "provider" in sig.parameters:
                    kwargs["provider"] = provider
                client = factory(**kwargs) if kwargs else factory(settings)
                if isinstance(client, LLMClient):
                    return client
    if active_provider not in {"anthropic", "claude"}:
        raise ValueError(
            f"provider {active_provider!r} is not configured in this build; "
            "only 'anthropic' is available until optional provider support is installed"
        )
    claude_kwargs: dict[str, Any] = {}
    claude_sig = inspect.signature(ClaudeClient.__init__)
    if "prompt_caching" in claude_sig.parameters and hasattr(settings, "prompt_caching"):
        claude_kwargs["prompt_caching"] = bool(getattr(settings, "prompt_caching", False))
    return ClaudeClient(settings.resolve_api_key(), **claude_kwargs)


def _build_model_registry(settings: Settings) -> ModelRegistry:
    """Build a ModelRegistry, bridging provider-specific `create_registry` when present."""
    from ballast.core.config import ModelRegistry

    active_provider = str(getattr(settings, "llm_provider", "anthropic")).strip().lower()
    for mod_name in _provider_factory_modules(active_provider):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        factory = getattr(mod, "create_registry", None)
        if callable(factory):
            registry = factory(settings)
            if isinstance(registry, ModelRegistry):
                return registry
    return ModelRegistry()


def _resolve_corpus_dir(explicit: Path | None, *, required: bool = True) -> Path | None:
    from ballast.core.ingest import CORPUS_DIR

    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"corpus directory not found: {explicit}")
        return explicit
    if CORPUS_DIR.is_dir():
        return CORPUS_DIR
    cwd_corpus = Path.cwd() / "corpus"
    if cwd_corpus.is_dir():
        return cwd_corpus
    if required:
        raise FileNotFoundError(
            "corpus directory not found; pass --corpus <dir> or run from a Ballast checkout "
            "containing corpus/"
        )
    return None


def _audit_to_dicts(audit: Sequence[AuditEntry]) -> list[dict[str, str]]:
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


def _envelope_to_dict(envelope: EpistemicEnvelope) -> dict[str, Any]:
    return {
        "claim_id": envelope.claim_id,
        "statement": envelope.statement,
        "grade": envelope.grade.name,
        "grade_value": int(envelope.grade),
        "evidence_chunk_ids": sorted(envelope.evidence_chunk_ids),
        "confidence_bound": envelope.confidence_bound,
        "missing_axes": sorted(envelope.missing_axes),
        "hop_depth": envelope.hop_depth,
        "lineage": list(envelope.lineage),
    }


def _build_fallback_provenance(
    response: GatewayResponse,
    *,
    offline: bool,
    run_id: str,
) -> dict[str, Any]:
    from ballast.core.epistemic import EpistemicEnvelope, EpistemicGrade

    existing = getattr(response, "provenance", None)
    if isinstance(existing, EpistemicEnvelope):
        return _envelope_to_dict(existing)

    chunk_ids = frozenset(
        str(c["chunk_id"])
        for c in response.answer.citations
        if isinstance(c, dict) and c.get("chunk_id")
    )
    if offline or response.blocked or not chunk_ids:
        grade = EpistemicGrade.ABSTAINED
        confidence = 0.0
        evidence: frozenset[str] = frozenset()
    else:
        grade = EpistemicGrade.CITED_FACT
        confidence = 1.0
        evidence = chunk_ids

    statement = response.answer.text.strip() or "No answer generated."
    missing_axes = (
        frozenset({"live_llm_provider"}) if offline and not response.blocked else frozenset()
    )
    envelope = EpistemicEnvelope(
        claim_id=f"ballast-ask-{run_id}",
        statement=statement,
        grade=grade,
        evidence_chunk_ids=evidence,
        confidence_bound=confidence,
        missing_axes=missing_axes,
        hop_depth=0,
        lineage=(f"hop0:ballast-cli:emit->ballast-ask-{run_id}",),
    )
    return _envelope_to_dict(envelope)


def _policy_post_hook(policy_path: Path, *, allow_uncited: bool = False) -> PolicyGuard:
    from ballast.gateway.policy import PolicyGuard, load_rules

    if not policy_path.is_file():
        raise FileNotFoundError(f"policy file not found: {policy_path}")
    rules = load_rules(policy_path)
    if allow_uncited:
        rules = [rule for rule in rules if rule.type != "require_citation"]
    return PolicyGuard(rules)


def _compose_post_hooks(
    settings: Settings,
    ctx: HookContext,
    *,
    policy_path: Path | None = None,
) -> list[PostHook]:
    from ballast.gateway.compose import POST_HOOKS, compose_post

    if policy_path is None:
        return compose_post(settings.post_hooks, ctx)
    sig = inspect.signature(compose_post)
    if "policy_path" in sig.parameters:
        compose_any: Any = compose_post
        result: list[PostHook] = compose_any(settings.post_hooks, ctx, policy_path=policy_path)
        return result
    hooks: list[PostHook] = []
    for name in settings.post_hooks:
        if name == "policy":
            hooks.append(_policy_post_hook(policy_path))
        elif name in POST_HOOKS:
            hooks.append(POST_HOOKS[name](ctx))
        else:
            raise ValueError(f"unknown post-hook {name!r}; known: {', '.join(sorted(POST_HOOKS))}")
    return hooks


def _ingest_corpus(corpus_dir: Path, settings: Settings) -> dict[str, Any]:
    """Ingest a corpus directory, bridging `ballast.core.index` when installed."""
    from ballast.core.embed import get_embedder
    from ballast.core.ingest import build_index as ingest_build_index
    from ballast.core.store import get_store

    embedder = get_embedder(settings.embedder, model_name=settings.embed_model)
    store = get_store(settings.vector_store, chroma_dir=settings.chroma_dir)
    try:
        index_mod = importlib.import_module("ballast.core.index")
    except ModuleNotFoundError:
        index_mod = None

    index_builder = getattr(index_mod, "build_index", None) if index_mod is not None else None
    if callable(index_builder):
        index_obj = index_builder(
            corpus_dir,
            settings=settings,
            embedder=embedder,
            store=store,
        )
        payload: dict[str, Any] = {
            "corpus_dir": str(corpus_dir),
            "chunks": int(getattr(index_obj, "chunk_count", store.count())),
            "embedder": settings.embedder,
            "vector_store": settings.vector_store,
        }
        for attr, key in (
            ("doc_count", "docs"),
            ("fingerprint", "fingerprint"),
            ("collection_name", "collection_name"),
        ):
            value = getattr(index_obj, attr, None)
            if value is not None:
                payload[key] = value
        return payload

    ingest_build_index(corpus_dir, embedder, store=store)
    return {
        "corpus_dir": str(corpus_dir),
        "chunks": store.count(),
        "embedder": settings.embedder,
        "vector_store": settings.vector_store,
    }


def _invoke_gateway(
    gateway: Gateway,
    question: str,
    *,
    include_provenance: bool,
    stream: bool,
    emit_delta: Callable[[str], None] | None = None,
) -> tuple[GatewayResponse, list[str]]:
    from ballast.gateway.gateway import GatewayResponse

    deltas: list[str] = []
    stream_fn = getattr(gateway, "stream", None)
    if stream and callable(stream_fn):
        sig = inspect.signature(stream_fn)
        kwargs: dict[str, Any] = {}
        if include_provenance and "include_provenance" in sig.parameters:
            kwargs["include_provenance"] = True
        terminal: GatewayResponse | None = None
        for event in stream_fn(question, **kwargs):
            kind = getattr(event, "kind", None) or getattr(event, "type", None)
            if kind == "delta":
                delta_text = str(getattr(event, "text", "") or getattr(event, "delta", ""))
                if delta_text:
                    deltas.append(delta_text)
                    if emit_delta is not None:
                        emit_delta(delta_text)
            response = getattr(event, "response", None)
            if isinstance(response, GatewayResponse):
                terminal = response
        if terminal is not None:
            return terminal, deltas

    process_sig = inspect.signature(gateway.process)
    if include_provenance and "include_provenance" in process_sig.parameters:
        process_any: Any = gateway.process
        response = process_any(question, include_provenance=True)
    else:
        response = gateway.process(question)

    if stream and not response.blocked and response.answer.text:
        deltas.append(response.answer.text)
        if emit_delta is not None:
            emit_delta(response.answer.text)
    return response, deltas


def _load_corpus_chunks(
    corpus_dir: Path,
    settings: Settings,
    *,
    embedder: Any,
    store: Any,
) -> list[tuple[str, str]]:
    """Index `corpus_dir` into `store` and return `(chunk_id, text)` pairs.

    Bridges `ballast.core.index.build_index` (`bm25_chunks`) when installed so `.txt` user docs
    are included alongside `.md` docs; falls back to `ballast.core.ingest` standalone.
    """
    from ballast.core.ingest import build_index as ingest_build_index
    from ballast.core.ingest import chunk_corpus

    try:
        index_mod = importlib.import_module("ballast.core.index")
    except ModuleNotFoundError:
        index_mod = None

    index_builder = getattr(index_mod, "build_index", None) if index_mod is not None else None
    if callable(index_builder):
        index_obj = index_builder(
            corpus_dir,
            settings=settings,
            embedder=embedder,
            store=store,
        )
        bm25_chunks = getattr(index_obj, "bm25_chunks", None)
        if bm25_chunks is not None:
            return [(str(cid), str(txt)) for cid, txt in bm25_chunks]
        return [(c.chunk_id, c.text) for c in chunk_corpus(corpus_dir)]

    ingest_build_index(corpus_dir, embedder, store=store)
    return [(c.chunk_id, c.text) for c in chunk_corpus(corpus_dir)]


def _build_provenance_corpus_index(pairs: Sequence[tuple[str, str]]) -> Any | None:
    """Build a provenance `CorpusIndex` from `(chunk_id, text)` pairs when supported."""
    chunk_map = dict(pairs)
    for mod_name in ("ballast.provenance", "ballast.core.epistemic"):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        corpus_index_cls = getattr(mod, "CorpusIndex", None)
        from_texts = getattr(corpus_index_cls, "from_texts", None)
        if callable(from_texts):
            return from_texts(chunk_map)
    return None


def _gateway_provenance_kwargs(
    gateway_cls: type[Any],
    *,
    pairs: Sequence[tuple[str, str]],
    include_provenance: bool,
) -> dict[str, Any]:
    """Return optional provenance kwargs accepted by `gateway_cls.__init__`."""
    sig = inspect.signature(gateway_cls)
    kwargs: dict[str, Any] = {}
    if "corpus_index" in sig.parameters and pairs:
        prov_index = _build_provenance_corpus_index(pairs)
        if prov_index is not None:
            kwargs["corpus_index"] = prov_index
    if "include_provenance" in sig.parameters:
        kwargs["include_provenance"] = include_provenance
    return kwargs


def _build_live_ask_gateway(
    trace: Trace,
    settings: Settings,
    *,
    base_client: LLMClient,
    corpus_dir: Path,
    policy_path: Path | None,
    include_provenance: bool,
) -> Gateway:
    from ballast.core.cost import CostMeter
    from ballast.core.embed import get_embedder
    from ballast.core.ingest import CORPUS_DIR
    from ballast.core.store import get_store
    from ballast.core.trace import MeteredClient
    from ballast.gateway.compose import HookContext, compose_pre
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.types import Answer
    from ballast.rag.ask import build_gateway
    from ballast.rag.pipeline import build_pipeline

    sig = inspect.signature(build_gateway)
    kwargs: dict[str, Any] = {"base_client": base_client, "settings": settings}
    can_delegate = True
    if corpus_dir != CORPUS_DIR:
        if "corpus_dir" in sig.parameters:
            kwargs["corpus_dir"] = corpus_dir
        else:
            can_delegate = False
    if policy_path is not None:
        if "policy_path" in sig.parameters:
            kwargs["policy_path"] = policy_path
        else:
            can_delegate = False
    if include_provenance:
        if "include_provenance" in sig.parameters:
            kwargs["include_provenance"] = True
        elif "corpus_index" in inspect.signature(Gateway).parameters:
            can_delegate = False

    if can_delegate:
        return build_gateway(trace, **kwargs)

    client = MeteredClient(base_client, CostMeter(settings.run_budget_usd), trace)
    embedder = get_embedder(settings.embedder, model_name=settings.embed_model)
    store = get_store(settings.vector_store, chroma_dir=settings.chroma_dir)
    pairs = _load_corpus_chunks(corpus_dir, settings, embedder=embedder, store=store)
    registry = _build_model_registry(settings)
    graph = build_pipeline(
        settings, client, registry, trace, store=store, embedder=embedder, chunks=pairs
    )

    def handler(question: str, correction: str | None) -> Answer:
        result = graph.invoke({"question": question, "correction": correction or "", "retries": 0})
        return Answer(text=result["answer"], citations=result.get("citations", []))

    ctx = HookContext(client, registry, settings)
    gw_kwargs = _gateway_provenance_kwargs(
        Gateway,
        pairs=pairs,
        include_provenance=include_provenance,
    )
    gateway_ctor: Any = Gateway
    gateway: Gateway = gateway_ctor(
        handler,
        pre_hooks=compose_pre(settings.pre_hooks, ctx),
        post_hooks=_compose_post_hooks(settings, ctx, policy_path=policy_path),
        trace=trace,
        **gw_kwargs,
    )
    return gateway


def _cmd_guard(args: argparse.Namespace) -> int:
    from ballast.core.config import ModelRegistry
    from ballast.core.testing import FakeLLMClient
    from ballast.core.trace import Trace
    from ballast.gateway.compose import HookContext, compose_pre
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.input.pii import PIIGuard
    from ballast.gateway.types import Answer

    try:
        settings = _build_settings(offline=True)
        policy_hooks: list[PostHook] = []
        if args.policy is not None:
            policy_hooks.append(_policy_post_hook(args.policy, allow_uncited=True))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    trace = Trace(run_id=uuid.uuid4().hex[:8])
    ctx = HookContext(FakeLLMClient(default=""), ModelRegistry(), settings)
    pre_hooks = compose_pre(settings.pre_hooks, ctx)
    for hook in pre_hooks:
        if isinstance(hook, PIIGuard):
            hook.mode = "redact"
    seen_text: list[str] = []

    def handler(question: str, _correction: str | None) -> Answer:
        seen_text.append(question)
        return Answer(text=question)

    gateway = Gateway(
        handler,
        pre_hooks=pre_hooks,
        post_hooks=policy_hooks,
        trace=trace,
    )
    response = gateway.process(args.text)
    redacted = "" if response.blocked else (seen_text[-1] if seen_text else response.answer.text)
    audit = _audit_to_dicts(response.audit)

    if args.as_json:
        payload: dict[str, Any] = {
            "blocked": response.blocked,
            "redacted": redacted,
            "audit": audit,
        }
        if response.blocked:
            payload["fallback"] = response.answer.text
        print(json.dumps(payload, indent=2))
        return 0

    print(f"blocked: {response.blocked}")
    if response.blocked:
        print(f"fallback: {response.answer.text}")
    else:
        print(f"redacted: {redacted}")
    print("audit:")
    for entry in response.audit:
        flag = "BLOCK" if entry.action == "block" else entry.action.upper()
        detail = f" ({entry.rule}: {entry.reason})" if entry.rule else ""
        print(f"  - [{entry.stage}] {entry.hook}: {flag}{detail}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        settings = _build_settings(offline=args.offline)
        corpus_dir = _resolve_corpus_dir(args.corpus, required=True)
        assert corpus_dir is not None
        summary = _ingest_corpus(corpus_dir, settings)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary["offline"] = bool(args.offline)
    if args.as_json:
        print(json.dumps(summary, indent=2))
        return 0

    print(
        f"ingested {summary['chunks']} chunks from {summary['corpus_dir']} "
        f"using {summary['embedder']} + {summary['vector_store']}"
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from ballast.core.config import ModelRegistry
    from ballast.core.embed import get_embedder
    from ballast.core.store import get_store
    from ballast.core.testing import FakeLLMClient
    from ballast.core.trace import Trace
    from ballast.gateway.compose import HookContext, compose_pre
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.types import Answer
    from ballast.obs.store import save_trace

    try:
        settings = _build_settings(offline=args.offline, provider=args.provider)
        if args.policy is not None and not args.policy.is_file():
            raise FileNotFoundError(f"policy file not found: {args.policy}")
        corpus_dir = _resolve_corpus_dir(args.corpus, required=not args.offline)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    trace = Trace(run_id=uuid.uuid4().hex[:8])

    if args.offline:
        ctx = HookContext(FakeLLMClient(default=""), ModelRegistry(), settings)
        post_hooks: list[PostHook] = []
        if args.policy is not None:
            try:
                post_hooks.append(_policy_post_hook(args.policy, allow_uncited=True))
            except (FileNotFoundError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1

        offline_embedder: Any = None
        offline_store: Any = None
        offline_pairs: list[tuple[str, str]] = []
        if corpus_dir is not None:
            offline_embedder = get_embedder(settings.embedder, model_name=settings.embed_model)
            offline_store = get_store("memory", chroma_dir=settings.chroma_dir)
            offline_pairs = _load_corpus_chunks(
                corpus_dir,
                settings,
                embedder=offline_embedder,
                store=offline_store,
            )

        def offline_handler(question: str, _correction: str | None) -> Answer:
            citations: list[dict[str, str]] = []
            if offline_store is not None and offline_embedder is not None:
                for hit in offline_store.search(offline_embedder.embed(question), k=3):
                    chunk = hit.chunk
                    citations.append(
                        {
                            "title": chunk.title,
                            "source": chunk.source,
                            "url": chunk.url,
                            "chunk_id": chunk.chunk_id,
                        }
                    )
            return Answer(
                text=(
                    "Offline mode: no LLM provider was called. "
                    "Input guardrails and local retrieval ran without API keys."
                ),
                citations=citations,
            )

        gw_kwargs = _gateway_provenance_kwargs(
            Gateway,
            pairs=offline_pairs,
            include_provenance=args.provenance,
        )
        gateway_ctor: Any = Gateway
        gateway: Gateway = gateway_ctor(
            offline_handler,
            pre_hooks=compose_pre(settings.pre_hooks, ctx),
            post_hooks=post_hooks,
            trace=trace,
            **gw_kwargs,
        )
    else:
        assert corpus_dir is not None
        try:
            base_client = _build_live_client(settings, provider=args.provider)
            gateway = _build_live_ask_gateway(
                trace,
                settings,
                base_client=base_client,
                corpus_dir=corpus_dir,
                policy_path=args.policy,
                include_provenance=args.provenance,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    stream_chunks_printed = False

    def emit_delta(chunk: str) -> None:
        nonlocal stream_chunks_printed
        if not args.as_json:
            print(chunk, end="", flush=True)
            stream_chunks_printed = True

    response, deltas = _invoke_gateway(
        gateway,
        args.question,
        include_provenance=args.provenance,
        stream=args.stream,
        emit_delta=emit_delta if args.stream else None,
    )
    if stream_chunks_printed:
        print()

    if not args.offline:
        try:
            save_trace(trace)
        except OSError:
            pass

    provenance: dict[str, Any] | None = None
    if args.provenance:
        provenance = _build_fallback_provenance(
            response,
            offline=args.offline,
            run_id=trace.run_id,
        )

    if args.as_json:
        payload: dict[str, Any] = {
            "question": args.question,
            "answer": response.answer.text,
            "citations": response.answer.citations,
            "blocked": response.blocked,
            "offline": bool(args.offline),
            "audit": _audit_to_dicts(response.audit),
            "totals": {
                "cost_usd": trace.total_cost_usd,
                "tokens": trace.total_tokens,
                "latency_s": trace.total_latency_s,
            },
        }
        if args.stream:
            payload["stream_deltas"] = deltas
        if provenance is not None:
            payload["provenance"] = provenance
        if args.show_trace:
            payload["trace"] = trace.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    print(f"\nQ: {args.question}\n")
    print("Guardrails:")
    for entry in response.audit:
        flag = "BLOCK" if entry.action == "block" else entry.action.upper()
        detail = f" ({entry.rule}: {entry.reason})" if entry.rule else ""
        print(f"  - [{entry.stage}] {entry.hook}: {flag}{detail}")

    if not stream_chunks_printed:
        print("\nAnswer:\n" + response.answer.text)

    if response.answer.citations:
        print("\nSources:")
        seen: set[str] = set()
        for c in response.answer.citations:
            chunk_id = c.get("chunk_id", "")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            print(f"  - {c.get('title', chunk_id)} ({c.get('url', '')})")

    if provenance is not None:
        print("\nProvenance:\n" + json.dumps(provenance, indent=2))

    print(
        f"\n[blocked={response.blocked} · offline={args.offline} · "
        f"cost ${trace.total_cost_usd:.5f} · {trace.total_tokens} tokens · "
        f"{trace.total_latency_s:.2f}s]"
    )
    if args.show_trace:
        print("\nTrace:\n" + json.dumps(trace.to_dict(), indent=2))
    return 0


def _invoke_module_main(
    module_name: str,
    *,
    prog: str,
    forwarded_argv: Sequence[str],
    missing_message: str,
) -> int:
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing_root = exc.name or ""
        if missing_root == module_name or module_name.startswith(f"{missing_root}."):
            print(f"error: {missing_message}", file=sys.stderr)
            return 1
        raise

    entry = getattr(mod, "main", None)
    if not callable(entry):
        print(f"error: module {module_name!r} does not define a callable main()", file=sys.stderr)
        return 1

    argv_list = list(forwarded_argv)
    sig = inspect.signature(entry)
    positional_params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
    ]

    old_argv = sys.argv
    try:
        if positional_params:
            result = entry(argv_list)
        else:
            sys.argv = [prog, *argv_list]
            result = entry()
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc.code), file=sys.stderr)
        return 1
    finally:
        sys.argv = old_argv

    return result if isinstance(result, int) else 0


def _cmd_mcp(args: argparse.Namespace, extra: Sequence[str]) -> int:
    forwarded: list[str] = []
    if args.corpus is not None:
        forwarded.extend(["--corpus", str(args.corpus)])
    if args.policy is not None:
        forwarded.extend(["--policy", str(args.policy)])
    if args.offline:
        forwarded.append("--offline")
    forwarded.extend(extra)
    return _invoke_module_main(
        "ballast.mcp.server",
        prog="ballast mcp",
        forwarded_argv=forwarded,
        missing_message=(
            "ballast.mcp.server is not available in this installation. "
            "Install a build that includes MCP server support to run `ballast mcp`."
        ),
    )


def _cmd_eval(remainder: Sequence[str]) -> int:
    return _invoke_module_main(
        "ballast.eval.run_cli",
        prog="ballast eval",
        forwarded_argv=remainder,
        missing_message="ballast.eval.run_cli is not available in this installation.",
    )


def _cmd_guardrail_report(remainder: Sequence[str]) -> int:
    return _invoke_module_main(
        "ballast.obs.guardrail_analytics",
        prog="ballast guardrail-report",
        forwarded_argv=remainder,
        missing_message="ballast.obs.guardrail_analytics is not available in this installation.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ballast",
        description="Unified CLI for Ballast RAG, guardrails gateway, MCP server, and eval tools.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ballast {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    ask_p = sub.add_parser("ask", help="Ask the gateway-wrapped RAG pipeline a question.")
    ask_p.add_argument("question", help="The question to ask.")
    ask_p.add_argument(
        "--offline",
        action="store_true",
        help="Run keyless offline guardrails and hashing retrieval without LLM API calls.",
    )
    ask_p.add_argument("--corpus", type=Path, default=None, help="Path to a corpus directory.")
    ask_p.add_argument("--policy", type=Path, default=None, help="Path to a policy YAML file.")
    ask_p.add_argument("--provider", default=None, help="LLM provider name (e.g. anthropic).")
    ask_p.add_argument(
        "--provenance",
        action="store_true",
        help="Include epistemic provenance metadata in the response.",
    )
    ask_p.add_argument(
        "--stream",
        action="store_true",
        help="Stream verified output deltas when supported.",
    )
    ask_p.add_argument("--show-trace", action="store_true", help="Include the full run trace.")
    ask_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    guard_p = sub.add_parser("guard", help="Run offline input/policy guardrails on text.")
    guard_p.add_argument("text", help="Input text to evaluate.")
    guard_p.add_argument("--policy", type=Path, default=None, help="Path to a policy YAML file.")
    guard_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    ingest_p = sub.add_parser("ingest", help="Chunk, embed, and index a corpus directory.")
    ingest_p.add_argument("--corpus", type=Path, default=None, help="Path to a corpus directory.")
    ingest_p.add_argument(
        "--offline",
        action="store_true",
        help="Use offline hashing embeddings with no model downloads or API keys.",
    )
    ingest_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    mcp_p = sub.add_parser("mcp", help="Run the Ballast stdio MCP server.")
    mcp_p.add_argument("--corpus", type=Path, default=None, help="Path to a corpus directory.")
    mcp_p.add_argument("--policy", type=Path, default=None, help="Path to a policy YAML file.")
    mcp_p.add_argument(
        "--offline",
        action="store_true",
        help="Run MCP tools in keyless offline mode.",
    )

    eval_p = sub.add_parser(
        "eval",
        add_help=False,
        help="Delegate to `ballast.eval.run_cli`.",
    )
    eval_p.add_argument("args", nargs=argparse.REMAINDER)

    report_p = sub.add_parser(
        "guardrail-report",
        add_help=False,
        help="Delegate to `ballast.obs.guardrail_analytics`.",
    )
    report_p.add_argument("args", nargs=argparse.REMAINDER)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        parser.print_help()
        return 0

    # Delegate pass-through subcommands directly so flags like `--help` reach their target parser.
    if raw_argv[0] == "eval":
        return _cmd_eval(raw_argv[1:])
    if raw_argv[0] == "guardrail-report":
        return _cmd_guardrail_report(raw_argv[1:])

    if raw_argv[0] == "mcp":
        args, extra = parser.parse_known_args(raw_argv)
        return _cmd_mcp(args, extra)

    args = parser.parse_args(raw_argv)
    if args.command == "ask":
        return _cmd_ask(args)
    if args.command == "guard":
        return _cmd_guard(args)
    if args.command == "ingest":
        return _cmd_ingest(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
