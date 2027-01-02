"""Unified `ballast` command-line interface.

Provides one entry point across Ballast's offline and live workflows:

- `ballast --version`
- `ballast ask "<question>"`
- `ballast guard "<text>"`
- `ballast ingest`
- `ballast eval ...`
- `ballast guardrail-report ...`

Heavy runtime subsystems (`ballast.rag`, `ballast.eval`, `ballast.obs`) are imported lazily so
`ballast --version` and `ballast guard` stay fast and keyless.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

from ballast import __version__

if TYPE_CHECKING:
    from ballast.core.config import Settings
    from ballast.core.index import RetrievalIndex
    from ballast.core.llm import LLMClient
    from ballast.gateway.gateway import AuditEntry, GatewayResponse, PostHook
    from ballast.gateway.policy import PolicyGuard

_SECRET_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_ACCESS_KEY_ID",
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")


def _scrub_cli_text(text: str, settings: Settings | None = None) -> str:
    """Redact configured secrets, bearer tokens, and known credential/PII patterns."""
    from ballast.core.redact import redact

    if not text:
        return text

    secrets: set[str] = set()
    if settings is not None:
        attr_names = {
            "anthropic_api_key",
            "openai_api_key",
            *(name for name in type(settings).model_fields if name.endswith("_api_key")),
        }
        for attr in attr_names:
            val = getattr(settings, attr, None)
            if isinstance(val, str) and val.strip():
                secrets.add(val)
                secrets.add(val.strip())

    for env_var in _SECRET_ENV_VARS:
        val = os.environ.get(env_var)
        if val and val.strip():
            secrets.add(val)
            secrets.add(val.strip())

    cleaned = text
    for secret in sorted(secrets, key=len, reverse=True):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")

    cleaned = _BEARER_TOKEN_RE.sub("Bearer [REDACTED_SECRET]", cleaned)
    return redact(cleaned)


def _fail_cli(exc: BaseException | str, settings: Settings | None = None) -> int:
    """Print a scrubbed CLI error line to stderr and return exit code 1."""
    message = _scrub_cli_text(str(exc), settings=settings)
    print(f"error: {message}", file=sys.stderr)
    return 1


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
    field_info = type(settings).model_fields.get("llm_provider")
    choices = (
        _allowed_provider_choices(field_info.annotation)
        if field_info is not None
        else ("anthropic", "openai")
    )
    if choices is not None and normalized not in choices:
        known = ", ".join(choices)
        raise ValueError(f"unsupported llm_provider {provider!r}; supported providers: {known}")
    return settings.model_copy(update={"llm_provider": normalized})


def _build_settings(*, offline: bool = False, provider: str | None = None) -> Settings:
    """Build runtime `Settings`, using `Settings.offline()` for keyless offline runs."""
    from ballast.core.config import Settings

    base = Settings.offline() if offline else Settings()
    return _apply_provider(base, provider)


def _build_live_client(settings: Settings) -> LLMClient:
    """Build the configured live LLM client through `ballast.core.providers`."""
    from ballast.core.providers import create_client

    return create_client(settings)


def _resolve_corpus_dir(explicit: Path | None, *, required: bool = True) -> Path | None:
    from ballast.core.ingest import CORPUS_DIR

    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"corpus directory not found: {explicit}")
        return explicit
    if CORPUS_DIR.is_dir():
        return CORPUS_DIR
    if required:
        raise FileNotFoundError(
            "bundled corpus directory not found; pass --corpus <dir> with your documents"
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


def _build_offline_provenance(
    response: GatewayResponse,
    *,
    run_id: str,
) -> dict[str, Any]:
    from ballast.core.epistemic import EpistemicGrade
    from ballast.gateway.types import ProvenanceEnvelope

    statement = response.answer.text.strip() or "No answer generated."
    missing_axes = frozenset({"live_llm_provider"}) if not response.blocked else frozenset()
    action = "blocked" if response.blocked else "offline_abstain"
    envelope = ProvenanceEnvelope(
        claim_id=f"ballast-ask-{run_id}",
        statement=statement,
        grade=EpistemicGrade.ABSTAINED,
        confidence_cap=0.0,
        cited_chunk_ids=(),
        inherited_chunk_ids=(),
        missing_axes=missing_axes,
        hop_depth=0,
        lineage=(f"hop0:ballast-cli:{action}->ballast-ask-{run_id}",),
        answer_accepted=False,
        critic_supported=False,
    )
    return envelope.to_dict()


def _policy_post_hook(policy_path: Path, *, allow_uncited: bool = False) -> PolicyGuard:
    from ballast.gateway.policy import PolicyGuard, load_rules

    rules = load_rules(policy_path)
    if allow_uncited:
        rules = [rule for rule in rules if rule.type != "require_citation"]
    return PolicyGuard(rules)


def _cmd_guard(args: argparse.Namespace) -> int:
    from ballast.core.config import ModelRegistry
    from ballast.core.testing import FakeLLMClient
    from ballast.core.trace import Trace
    from ballast.gateway.compose import HookContext, compose_pre
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.input.pii import PIIGuard
    from ballast.gateway.types import Answer

    settings: Settings | None = None
    try:
        settings = _build_settings(offline=True)
        policy_hooks: list[PostHook] = []
        if args.policy is not None:
            policy_hooks.append(_policy_post_hook(args.policy, allow_uncited=True))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc, settings=settings)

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
    from ballast.core.index import build_retrieval_index

    settings: Settings | None = None
    try:
        settings = _build_settings(offline=args.offline)
        corpus_dir = _resolve_corpus_dir(args.corpus, required=True)
        assert corpus_dir is not None
        index_obj = build_retrieval_index(corpus_dir, settings=settings)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc, settings=settings)

    summary: dict[str, Any] = {
        "corpus_dir": str(index_obj.corpus_dir),
        "docs": index_obj.doc_count,
        "chunks": index_obj.chunk_count,
        "fingerprint": index_obj.fingerprint,
        "embedder": settings.embedder,
        "vector_store": settings.vector_store,
        "offline": bool(args.offline),
    }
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
    from ballast.core.index import build_retrieval_index
    from ballast.core.store import InMemoryVectorStore
    from ballast.core.testing import FakeLLMClient
    from ballast.core.trace import Trace
    from ballast.gateway.compose import HookContext, compose_pre
    from ballast.gateway.fallback import INSUFFICIENT
    from ballast.gateway.gateway import Gateway
    from ballast.gateway.policy import load_rules
    from ballast.gateway.types import Answer
    from ballast.obs.store import save_trace

    settings: Settings | None = None
    try:
        settings = _build_settings(offline=args.offline, provider=args.provider)
        corpus_dir = _resolve_corpus_dir(args.corpus, required=not args.offline)
        if args.policy is not None:
            load_rules(args.policy)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc, settings=settings)

    trace = Trace(run_id=uuid.uuid4().hex[:8])

    if args.offline:
        ctx = HookContext(FakeLLMClient(default=""), ModelRegistry(), settings)
        post_hooks: list[PostHook] = []
        if args.policy is not None:
            try:
                post_hooks.append(_policy_post_hook(args.policy, allow_uncited=True))
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                return _fail_cli(exc, settings=settings)

        offline_index: RetrievalIndex | None = None
        if corpus_dir is not None:
            try:
                offline_index = build_retrieval_index(
                    corpus_dir,
                    settings=settings,
                    store=InMemoryVectorStore(),
                )
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                return _fail_cli(exc, settings=settings)
            if args.corpus is not None and offline_index.chunk_count == 0:
                return _fail_cli(
                    f"no corpus chunks produced under {args.corpus}",
                    settings=settings,
                )

        def offline_handler(question: str, _correction: str | None) -> Answer:
            citations: list[dict[str, str]] = []
            if offline_index is not None:
                hits = offline_index.store.search(offline_index.embedder.embed(question), k=3)
                for hit in hits:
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

        gateway = Gateway(
            offline_handler,
            pre_hooks=compose_pre(settings.pre_hooks, ctx),
            post_hooks=post_hooks,
            trace=trace,
            include_provenance=False,
        )
        response = gateway.process(args.question)
    else:
        from ballast.rag.ask import build_gateway

        try:
            base_client = _build_live_client(settings)
            gateway = build_gateway(
                trace,
                base_client=base_client,
                settings=settings,
                corpus_dir=args.corpus,
                policy_path=args.policy,
                include_provenance=args.provenance,
            )
            response = gateway.process(args.question, include_provenance=args.provenance)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return _fail_cli(exc, settings=settings)

        try:
            save_trace(trace)
        except OSError:
            pass

        if response.answer.text.strip() == INSUFFICIENT:
            node_errors = [
                f"{d.outcome}: {d.reason}" for d in trace.decisions if d.kind == "node_error"
            ]
            if node_errors:
                return _fail_cli(
                    RuntimeError(f"a model call failed ({'; '.join(node_errors)})"),
                    settings=settings,
                )

    provenance: dict[str, Any] | None = None
    if args.provenance:
        if args.offline:
            provenance = _build_offline_provenance(response, run_id=trace.run_id)
        elif response.provenance is not None:
            provenance = response.provenance.to_dict()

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
            return _fail_cli(missing_message)
        return _fail_cli(exc)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc)

    entry = getattr(mod, "main", None)
    if not callable(entry):
        return _fail_cli(f"module {module_name!r} does not define a callable main()")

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
        return _fail_cli(str(exc.code))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc)
    finally:
        sys.argv = old_argv

    return result if isinstance(result, int) else 0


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
        description="Unified CLI for Ballast RAG, guardrails gateway, and eval tools.",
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
    ask_p.add_argument(
        "--provider",
        default=None,
        help="LLM provider name ('anthropic' or 'openai').",
    )
    ask_p.add_argument(
        "--provenance",
        action="store_true",
        help="Include epistemic provenance metadata in the response.",
    )
    ask_p.add_argument("--show-trace", action="store_true", help="Include the full run trace.")
    ask_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    guard_p = sub.add_parser("guard", help="Run offline input/policy guardrails on text.")
    guard_p.add_argument("text", help="Input text to evaluate.")
    guard_p.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Path to a policy YAML file (checks input text against content rules, "
            "excluding require_citation which applies to ballast ask answers)."
        ),
    )
    guard_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    ingest_p = sub.add_parser("ingest", help="Chunk, embed, and index a corpus directory.")
    ingest_p.add_argument("--corpus", type=Path, default=None, help="Path to a corpus directory.")
    ingest_p.add_argument(
        "--offline",
        action="store_true",
        help="Use offline hashing embeddings with no model downloads or API keys.",
    )
    ingest_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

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

    try:
        # Delegate pass-through subcommands directly so flags like `--help` reach their parser.
        if raw_argv[0] == "eval":
            return _cmd_eval(raw_argv[1:])
        if raw_argv[0] == "guardrail-report":
            return _cmd_guardrail_report(raw_argv[1:])

        args = parser.parse_args(raw_argv)
        if args.command == "ask":
            return _cmd_ask(args)
        if args.command == "guard":
            return _cmd_guard(args)
        if args.command == "ingest":
            return _cmd_ingest(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
