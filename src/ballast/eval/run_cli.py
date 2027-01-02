"""`make eval` / `python -m ballast.eval.run_cli`: the real eval run over the golden set.

Wires the live gateway + RAG as the per-question process, judges faithfulness with a cheap model,
writes a results file, appends the metrics ledger, and prints a summary. Credentials are resolved
env-first (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`); AWS Secrets Manager is queried only when
`ANTHROPIC_SECRET_ID` or `OPENAI_SECRET_ID` is explicitly set (or with `CREDENTIAL_SOURCE=aws_only`
in an isolated paid runner). `--limit N`, `--only ids` and `--category cat` run a subset (cheaper
and faster for a quick check); subset runs write a results file but do NOT touch the committed
ledger, since their metrics are not comparable to a full-set baseline. The cache and budget guard
keep cost bounded.

Each case is appended to `eval/results/*.cases.jsonl` as it finishes. A model, guardrail or judge
failure is recorded as a failed case and the run continues; the command then exits nonzero.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Sequence

from ballast.core.cache import CachingClient, ResponseCache
from ballast.core.config import Settings
from ballast.core.cost import CostMeter
from ballast.core.embed import get_embedder
from ballast.core.ingest import CORPUS_DIR, build_index, chunk_corpus
from ballast.core.llm import LLMClient
from ballast.core.providers import create_client, create_registry
from ballast.core.store import get_store
from ballast.core.trace import MeteredClient, Trace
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
from ballast.gateway.types import Answer
from ballast.obs.store import save_trace
from ballast.rag.pipeline import build_pipeline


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

    initial_settings = Settings()
    if initial_settings.offline_mode:
        print(
            "error: ballast eval requires a live LLM provider and cannot run when OFFLINE=true "
            "(unset OFFLINE / OFFLINE_MODE)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not GOLDEN_PATH.is_file() or not CORPUS_DIR.is_dir():
        print(
            "error: ballast eval requires a repository clone containing eval/golden.jsonl and "
            "corpus/ (it cannot run from a package install alone)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    settings = initial_settings.model_copy(update={"cache_enabled": False})
    registry = create_registry(settings)
    embedder = get_embedder(settings.embedder, model_name=settings.embed_model, settings=settings)
    store = get_store(settings.vector_store, chroma_dir=settings.chroma_dir)
    build_index(CORPUS_DIR, embedder, store=store)
    pairs = [(c.chunk_id, c.text) for c in chunk_corpus(CORPUS_DIR)]
    raw = create_client(settings)
    cache = ResponseCache.load(settings.eval_cache_path) if settings.eval_cache else None
    base: LLMClient = CachingClient(raw, cache) if cache else raw
    judge_client = MeteredClient(base, CostMeter(settings.run_budget_usd * 100), Trace("judge"))

    ctx = HookContext(base, registry, settings)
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
                cache.save(settings.eval_cache_path)  # a re-run reuses the replies already paid for

    print(f"running eval over {len(records)} records...")
    print(f"saving each case to {log}")
    result = run_evaluation(
        records,
        process=process,
        judge_faithful=judge_faithful,
        store=store,
        judge_relevant=judge_relevant,
        on_case=save_case,
    )

    path = write_results(result, sha)
    if subset:
        # A partial run's metrics are not comparable to a full-set baseline; keep it out of
        # the committed ledger so the gate never regresses against an apples-to-oranges entry.
        print(f"\nsubset run ({len(records)}/{total} records): ledger NOT updated")
    else:
        append_entry(result.metrics, sha=sha, intervals=result.intervals, n=result.n)

    print(f"\nresults: {path}")
    print(f"per-category: {result.per_category}")
    print("metrics:")
    for k, v in result.metrics.items():
        print(f"  {k}: {v:.4f}")

    failed = [c for c in result.cases if c.failed]
    if failed:
        print(f"\n{len(failed)} of {result.n} case(s) FAILED to run; this is not a valid result:")
        for c in failed:
            print(f"  {c.id}: {c.error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
