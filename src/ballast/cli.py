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


def _reconfigure_stdio() -> None:
    """Ensure piped/redirected output replaces unencodable characters instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="backslashreplace")
            except (OSError, ValueError):
                pass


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


def _policy_post_hook(
    policy_path: Path,
    *,
    allow_uncited: bool = False,
    require_effective_rules: bool = False,
) -> PolicyGuard:
    from ballast.gateway.policy import PolicyGuard, load_rules

    rules = load_rules(policy_path)
    if not rules:
        raise ValueError(
            f"policy file ({policy_path}) defines no rules; CLI --policy requires at least one rule"
        )
    if allow_uncited:
        rules = [rule for rule in rules if rule.type != "require_citation"]
        if require_effective_rules and not rules:
            raise ValueError(
                f"policy file ({policy_path}) contains only require_citation rules, which do not "
                "apply to ballast guard; add a content rule or use ballast ask"
            )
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
            policy_hooks.append(
                _policy_post_hook(
                    args.policy,
                    allow_uncited=True,
                    require_effective_rules=True,
                )
            )
        if args.text == "-":
            if sys.stdin is None:
                raise ValueError("standard input is not available for 'ballast guard -'")
            reconfigure = getattr(sys.stdin, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(encoding="utf-8-sig", errors="strict")
            try:
                input_text = sys.stdin.read()
            except UnicodeDecodeError as exc:
                raise ValueError(
                    "piped standard input for 'ballast guard -' must be valid UTF-8"
                ) from exc
        else:
            input_text = args.text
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
    response = gateway.process(input_text)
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
        if args.offline:
            offline = True
            settings = _build_settings(offline=True)
        else:
            initial_settings = _build_settings(offline=False)
            offline = bool(initial_settings.offline_mode)
            settings = _build_settings(offline=True) if offline else initial_settings
        corpus_dir = _resolve_corpus_dir(args.corpus, required=True)
        assert corpus_dir is not None
        index_obj = build_retrieval_index(corpus_dir, settings=settings)
        if index_obj.chunk_count == 0:
            raise ValueError(f"no corpus chunks produced under {corpus_dir}")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc, settings=settings)

    summary: dict[str, Any] = {
        "corpus_dir": str(index_obj.corpus_dir),
        "docs": index_obj.doc_count,
        "chunks": index_obj.chunk_count,
        "fingerprint": index_obj.fingerprint,
        "embedder": settings.embedder,
        "vector_store": settings.vector_store,
        "offline": offline,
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
    offline = bool(args.offline)
    try:
        if args.offline:
            offline = True
            settings = _build_settings(offline=True, provider=args.provider)
            policy_hook_enabled = "policy" in settings.post_hooks
        else:
            initial_settings = _build_settings(offline=False, provider=args.provider)
            offline = bool(initial_settings.offline_mode)
            settings = (
                _build_settings(offline=True, provider=args.provider)
                if offline
                else initial_settings
            )
            policy_hook_enabled = (
                "policy" in initial_settings.post_hooks and "policy" in settings.post_hooks
            )
        corpus_dir = _resolve_corpus_dir(args.corpus, required=not offline)
        if args.policy is not None:
            if not policy_hook_enabled:
                raise ValueError(
                    "--policy cannot be enforced because 'policy' is not enabled in post_hooks"
                )
            rules = load_rules(args.policy)
            if not rules:
                raise ValueError(
                    f"policy file ({args.policy}) defines no rules; "
                    "CLI --policy requires at least one rule"
                )
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        return _fail_cli(exc, settings=settings)

    trace = Trace(run_id=uuid.uuid4().hex[:8])

    if offline:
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
        except OSError as exc:
            detail = _scrub_cli_text(str(exc), settings=settings)
            print(f"warning: could not save run trace ({detail})", file=sys.stderr)

        node_errors = [
            f"{d.outcome}: {d.reason}" for d in trace.decisions if d.kind == "node_error"
        ]
        if node_errors and (response.blocked or response.answer.text.strip() == INSUFFICIENT):
            return _fail_cli(
                RuntimeError(f"a model call failed ({'; '.join(node_errors)})"),
                settings=settings,
            )

    provenance: dict[str, Any] | None = None
    if args.provenance:
        if offline:
            provenance = _build_offline_provenance(response, run_id=trace.run_id)
        elif response.provenance is not None:
            provenance = response.provenance.to_dict()

    if args.as_json:
        payload: dict[str, Any] = {
            "question": args.question,
            "answer": response.answer.text,
            "citations": response.answer.citations,
            "blocked": response.blocked,
            "offline": offline,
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
        heading = "Nearest documents:" if offline else "Sources:"
        print(f"\n{heading}")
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
        f"\n[blocked={response.blocked} · offline={offline} · "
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
    if "-h" not in remainder and "--help" not in remainder:
        if "--offline" in remainder:
            return _fail_cli(
                "ballast eval requires a live LLM provider and cannot run in offline mode "
                "(omit --offline and unset OFFLINE / OFFLINE_MODE)"
            )
        try:
            from ballast.core.config import Settings

            if Settings().offline_mode:
                return _fail_cli(
                    "ballast eval requires a live LLM provider and cannot run when OFFLINE=true "
                    "(unset OFFLINE / OFFLINE_MODE)"
                )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return _fail_cli(exc)

        from ballast.core.ingest import CORPUS_DIR
        from ballast.eval.schema import GOLDEN_PATH

        if not GOLDEN_PATH.is_file() or not CORPUS_DIR.is_dir():
            return _fail_cli(
                "ballast eval requires a repository clone containing eval/golden.jsonl and "
                "corpus/ (it cannot run from a package install alone)"
            )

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

    ask_p = sub.add_parser(
        "ask",
        help=(
            "Ask the gateway-wrapped RAG pipeline a question "
            "(a blocked message exits 0; inspect 'blocked' in --json output)."
        ),
    )
    ask_p.add_argument("question", help="The question to ask.")
    ask_p.add_argument(
        "--offline",
        action="store_true",
        help="Run keyless offline guardrails and hashing retrieval without LLM API calls.",
    )
    ask_p.add_argument("--corpus", type=Path, default=None, help="Path to a corpus directory.")
    ask_p.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Path to a policy YAML file (replaces all default policy rules; "
            "requires at least one rule)."
        ),
    )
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

    guard_p = sub.add_parser(
        "guard",
        help=(
            "Run offline PII, secret, and prompt-injection checks on text "
            "(add --policy for your own content rules; a blocked message exits 0, "
            "so scripts should read 'blocked' from --json)."
        ),
    )
    guard_p.add_argument(
        "text",
        help=(
            "Input text to evaluate, or '-' to read UTF-8 text "
            "(with or without a BOM) from standard input."
        ),
    )
    guard_p.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Path to a policy YAML file (checks input text against content rules, "
            "excluding require_citation; requires at least one content rule)."
        ),
    )
    guard_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")

    ingest_p = sub.add_parser(
        "ingest",
        help=(
            "Check that a document folder loads, chunks, and indexes cleanly "
            "(does not pre-build ballast ask's store)."
        ),
    )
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
        help=(
            "Delegate to `ballast.eval.run_cli` "
            "(requires a repository clone and a live provider)."
        ),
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
    _reconfigure_stdio()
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
