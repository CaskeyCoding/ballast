"""`make eval` / `python -m ballast.eval.run_cli`: the real eval run over the golden set.

Wires the live gateway + RAG as the per-question process, judges faithfulness with a cheap model,
writes a results file, appends the metrics ledger, and prints a summary. Credentials are resolved
env-first (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`); AWS Secrets Manager is queried only when
`ANTHROPIC_SECRET_ID` or `OPENAI_SECRET_ID` is explicitly set (or with `CREDENTIAL_SOURCE=aws_only`
in an isolated paid runner). `--limit N`, `--only ids` and `--category cat` run a subset (cheaper
and faster for a quick check); subset runs write a results file but do NOT touch the committed
ledger, since their metrics are not comparable to a full-set baseline. The cache and budget guard
keep cost bounded.

`BALLAST_EVAL_CORPUS_DIR` optionally selects a corpus root, and `BALLAST_EVAL_STRICT_FRONTMATTER`
accepts `1`/`true`/`yes` or `0`/`false`/`no` (case-insensitive); empty or unset strict mode uses
`resolve_strict_frontmatter` (`False` default), matching the loader and index defaults.
`BALLAST_EVAL_POLICY_PATH` optionally selects a custom policy YAML file for the gateway policy
hook; empty or unset uses the bundled default policy. The same resolved corpus root, resolved
strict mode, and policy path feed indexing, chunking, gateway policy hooks, behavior fingerprints,
and ledger run metadata. Invalid override values fail before settings or client construction.

Model identifiers are validated before any index, store, embedder, or model client construction,
so local paths or key-like strings are rejected before any paid work starts. Each evaluation run
indexes into its own fresh temporary index directory (removed afterwards) and never reads or
writes the persisted `chroma_dir` database. The results summary file is written once before judge
calibration and matches the printed metric values; the ledger row additionally records calibration
judge agreement. If inputs change during a non-subset run or judge calibration fails, the results
file is kept, no ledger row is written, and the command exits with status 1.

Each case is appended to `eval/results/*.cases.jsonl` as it finishes. A model, guardrail or judge
failure is recorded as a failed case and the run continues; the command then exits nonzero.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

from ballast.core.cache import CachingClient, ResponseCache
from ballast.core.config import Settings
from ballast.core.corpus import resolve_strict_frontmatter
from ballast.core.cost import CostMeter
from ballast.core.embed import get_embedder
from ballast.core.ingest import CORPUS_DIR, build_index, chunk_corpus
from ballast.core.llm import LLMClient, LLMError
from ballast.core.providers import create_client, create_registry
from ballast.core.store import get_store
from ballast.core.trace import MeteredClient, Trace
from ballast.eval.fingerprint import (
    EVAL_CORPUS_DIR_ENV,
    EVAL_POLICY_PATH_ENV,
    EVAL_STRICT_FRONTMATTER_ENV,
    run_metadata,
    validate_model_identifier_value,
)
from ballast.eval.ledger import append_entry, git_sha
from ballast.eval.metrics.faithfulness import faithfulness_score
from ballast.eval.metrics.relevancy import relevancy_score
from ballast.eval.runner import (
    CaseResult,
    ProcessOutput,
    append_case,
    case_log_path,
    run_evaluation,
    traced_output,
    warn_if_unsaved,
    write_results,
)
from ballast.eval.schema import GOLDEN_PATH, load_golden
from ballast.gateway.compose import HookContext, compose_post, compose_pre
from ballast.gateway.gateway import Gateway
from ballast.gateway.policy import load_rules
from ballast.gateway.types import Answer
from ballast.obs.store import save_trace
from ballast.rag.pipeline import build_pipeline


def resolve_eval_corpus_options(
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
) -> tuple[Path, bool]:
    corpus_root = Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    return corpus_root, resolve_strict_frontmatter(corpus_root, strict_frontmatter)


def eval_corpus_from_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, bool | None]:
    env = os.environ if environ is None else environ
    raw_corpus = env.get(EVAL_CORPUS_DIR_ENV, "").strip()
    corpus_root = Path(raw_corpus) if raw_corpus else CORPUS_DIR
    raw_strict = env.get(EVAL_STRICT_FRONTMATTER_ENV, "").strip().lower()
    if not raw_strict:
        strict = None
    elif raw_strict in {"1", "true", "yes"}:
        strict = True
    elif raw_strict in {"0", "false", "no"}:
        strict = False
    else:
        raise ValueError(
            f"{EVAL_STRICT_FRONTMATTER_ENV} must be empty, one of 1/true/yes, or one of 0/false/no"
        )
    return corpus_root, strict


def resolve_eval_policy_options(policy_path: Path | str | None = None) -> Path | None:
    if policy_path is None:
        return None
    target = Path(policy_path).resolve()
    load_rules(target)
    return target


def eval_policy_from_env(environ: Mapping[str, str] | None = None) -> Path | None:
    env = os.environ if environ is None else environ
    raw_policy = env.get(EVAL_POLICY_PATH_ENV, "").strip()
    return Path(raw_policy) if raw_policy else None


def validate_run_model_inputs(settings: Settings) -> None:
    """Validate model identifier formats and active model registry before any index/model call."""
    validate_model_identifier_value(settings.embed_model, "embed_model")
    if settings.openai_model is not None:
        validate_model_identifier_value(settings.openai_model, "openai_model")
    registry = create_registry(settings)
    for model_id in registry.models.values():
        validate_model_identifier_value(model_id, "models")


def _reconfigure_stdio() -> None:
    """Replace unencodable console characters instead of crashing on piped stdout/stderr."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="backslashreplace")
            except (OSError, ValueError):
                pass


def main() -> None:
    _reconfigure_stdio()
    parser = argparse.ArgumentParser(description="Run the eval suite over the golden set.")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N records")
    parser.add_argument("--only", default=None, help="comma-separated golden ids (subset run)")
    parser.add_argument("--category", default=None, help="run only records in this category")
    args = parser.parse_args()

    corpus_option, strict_option = eval_corpus_from_env()
    corpus_dir, strict = resolve_eval_corpus_options(corpus_option, strict_option)
    policy_path = resolve_eval_policy_options(eval_policy_from_env())

    initial_settings = Settings()
    if initial_settings.offline_mode:
        print(
            "error: ballast eval requires a live LLM provider and cannot run when OFFLINE=true "
            "(unset OFFLINE / OFFLINE_MODE)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not GOLDEN_PATH.is_file() or not corpus_dir.is_dir():
        print(
            "error: ballast eval requires a repository clone containing eval/golden.jsonl and "
            "a corpus directory (it cannot run from a package install alone)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    settings = initial_settings.model_copy(update={"cache_enabled": False})
    try:
        validate_run_model_inputs(settings)
        registry = create_registry(settings)
    except (ValueError, LLMError):
        print("eval run rejected before indexing or model calls: invalid model configuration")
        raise SystemExit(1) from None

    start_metadata = run_metadata(
        settings,
        registry,
        corpus_dir=corpus_dir,
        strict_frontmatter=strict,
        policy_path=policy_path,
    )
    start_fp = str(start_metadata["behavior_fingerprint"])

    eval_index_dir = Path(tempfile.mkdtemp(prefix="ballast-eval-index-"))
    try:
        embedder = get_embedder(
            settings.embedder, model_name=settings.embed_model, settings=settings
        )
        store = get_store(settings.vector_store, chroma_dir=eval_index_dir)
        build_index(corpus_dir, embedder, store=store, strict_frontmatter=strict)
        pairs = [(c.chunk_id, c.text) for c in chunk_corpus(corpus_dir, strict_frontmatter=strict)]
        raw = create_client(settings)
        cache = ResponseCache.load(settings.eval_cache_path) if settings.eval_cache else None
        base: LLMClient = CachingClient(raw, cache) if cache else raw
        judge_client = MeteredClient(base, CostMeter(settings.run_budget_usd * 100), Trace("judge"))

        from ballast.eval.calibration import agreement, load_labels
        from ballast.eval.metrics.citation_accuracy import citation_accuracy_score

        ctx = HookContext(base, registry, settings, policy_path=policy_path)
        pre = compose_pre(settings.pre_hooks, ctx)
        post = compose_post(settings.post_hooks, ctx)

        def answer(question: str, trace: Trace) -> Answer:
            client = MeteredClient(base, CostMeter(settings.run_budget_usd), trace)
            graph = build_pipeline(
                settings, client, registry, trace, store=store, embedder=embedder, chunks=pairs
            )

            def handler(q: str, correction: str | None) -> Answer:
                result = graph.invoke({"question": q, "correction": correction or "", "retries": 0})
                return Answer(text=result["answer"], citations=result.get("citations", []))

            resp = Gateway(handler, pre_hooks=pre, post_hooks=post, trace=trace).process(question)
            return resp.answer

        def process(question: str) -> ProcessOutput:
            trace = Trace(run_id=uuid.uuid4().hex[:8])
            try:
                return traced_output(trace, lambda: answer(question, trace))
            finally:
                with warn_if_unsaved("trace"):
                    save_trace(trace)

        def judge_faithful(q: str, a: str, sources: Sequence[str]) -> float:
            return faithfulness_score(judge_client, q, a, sources, registry=registry)

        def judge_relevant(q: str, a: str) -> float:
            return relevancy_score(judge_client, q, a, registry=registry)

        def judge_citations(a: str, sources: Sequence[str]) -> tuple[float, float]:
            score = citation_accuracy_score(judge_client, a, sources, registry=registry)
            return score.support_precision, score.support_recall

        records = load_golden()
        total = len(records)
        if args.category:
            records = [r for r in records if r.category == args.category]
        if args.only:
            wanted = {s.strip() for s in args.only.split(",") if s.strip()}
            unknown = wanted - {r.id for r in records}
            if unknown:
                parser.error(f"unknown golden ids: {sorted(unknown)}")
            records = [r for r in records if r.id in wanted]
        if args.limit:
            records = records[: args.limit]
        if not records:
            parser.error("no golden records selected")
        subset = len(records) < total

        sha = git_sha()
        log = case_log_path(sha)

        def save_case(case: CaseResult) -> None:
            with warn_if_unsaved("case result"):
                append_case(log, case)
            if cache is not None:
                with warn_if_unsaved("response cache"):
                    cache.save(settings.eval_cache_path)

        print(f"running eval over {len(records)} records...")
        print(f"saving each case to {log}")
        result = run_evaluation(
            records,
            process=process,
            judge_faithful=judge_faithful,
            store=store,
            judge_relevant=judge_relevant,
            judge_citations=judge_citations,
            on_case=save_case,
        )

        path = write_results(result, sha)
        ledger_metrics = dict(result.metrics)
        if not subset:
            try:
                ledger_metrics["judge_agreement"] = agreement(load_labels(), judge_faithful)
            except Exception as exc:  # noqa: BLE001 - calibration failure must block the ledger write
                print(
                    f"judge calibration failed ({type(exc).__name__}); "
                    f"results saved to {path}; ledger NOT updated"
                )
                print(f"results: {path}")
                raise SystemExit(1) from None

        inputs_changed = False
        if subset:
            # A partial run's metrics are not comparable to a full-set baseline; keep it out of
            # the committed ledger so the gate never regresses against an apples-to-oranges entry.
            print(f"\nsubset run ({len(records)}/{total} records): ledger NOT updated")
        else:
            end_metadata = run_metadata(
                settings,
                registry,
                cached_replies=base.hits if isinstance(base, CachingClient) else None,
                corpus_dir=corpus_dir,
                strict_frontmatter=strict,
                policy_path=policy_path,
            )
            end_fp = str(end_metadata["behavior_fingerprint"])
            if start_fp != end_fp:
                inputs_changed = True
                print(
                    f"behavior fingerprint changed during run (start {start_fp[:12]} != "
                    f"end {end_fp[:12]}); results saved to {path} but ledger row NOT written"
                )
            else:
                append_entry(
                    ledger_metrics,
                    sha=sha,
                    intervals=result.intervals,
                    n=result.n,
                    metadata=end_metadata,
                )

        print(f"\nresults: {path}")
        print(f"per-category: {result.per_category}")
        print("metrics:")
        for k, v in result.metrics.items():
            print(f"  {k}: {v:.4f}")

        failed = [c for c in result.cases if c.failed]
        if failed:
            print(
                f"\n{len(failed)} of {result.n} case(s) FAILED to run; this is not a valid result:"
            )
            for c in failed:
                print(f"  {c.id}: {c.error}")
            raise SystemExit(1)
        if inputs_changed:
            raise SystemExit(1)
    finally:
        shutil.rmtree(eval_index_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
