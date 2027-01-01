"""`make ask` / `python -m ballast.rag.ask "question"`: the full stack, gateway + RAG.

Wires the selected provider through MeteredClient with env-first credentials (`ANTHROPIC_API_KEY`
or `OPENAI_API_KEY`; AWS Secrets Manager is queried only when `ANTHROPIC_SECRET_ID` or
`OPENAI_SECRET_ID` is explicitly set), an in-process corpus index, the self-healing RAG graph,
and the guardrails gateway. Prints the guardrail audit, the cited answer, and cost.
`--show-trace` dumps the RAG run trace.
"""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ballast.core.config import Settings
from ballast.core.cost import BudgetExceeded, CostMeter
from ballast.core.embed import get_embedder
from ballast.core.epistemic import CorpusIndex
from ballast.core.ingest import CORPUS_DIR, build_index, chunk_corpus
from ballast.core.llm import LLMClient, LLMError
from ballast.core.providers import create_client, create_registry
from ballast.core.store import ChromaStore, get_corpus_store
from ballast.core.trace import MeteredClient, Trace
from ballast.gateway.compose import HookContext, compose_post, compose_pre
from ballast.gateway.fallback import INSUFFICIENT
from ballast.gateway.gateway import Gateway
from ballast.gateway.types import Answer
from ballast.obs.store import save_trace
from ballast.rag.pipeline import build_pipeline


def answer_from_rag_result(result: Mapping[str, Any]) -> Answer:
    """Build a Gateway `Answer` carrying supplied source IDs and critic verdict from RAG state."""
    docs = result.get("documents", [])
    supplied = tuple(d.chunk.chunk_id for d in docs)
    grounded = result.get("grounded")
    relevant = result.get("relevant")
    failed = bool(result.get("failed", False))
    answer_text = str(result.get("answer", ""))
    critic_supported = bool(grounded is True and relevant is True and not failed)
    abstained = failed or answer_text.strip() == INSUFFICIENT or not critic_supported
    return Answer(
        text=answer_text,
        citations=list(result.get("citations", [])),
        supplied_chunk_ids=supplied,
        critic_supported=critic_supported,
        abstained=abstained,
    )


def build_gateway(
    trace: Trace,
    *,
    base_client: LLMClient | None = None,
    settings: Settings | None = None,
    corpus_dir: Path = CORPUS_DIR,
    include_provenance: bool = False,
) -> Gateway:
    settings = settings or Settings()
    registry = create_registry(settings)
    base = base_client if base_client is not None else create_client(settings)
    client = MeteredClient(base, CostMeter(settings.run_budget_usd), trace)
    embedder = get_embedder(settings.embedder, model_name=settings.embed_model, settings=settings)
    store = get_corpus_store(
        settings.vector_store,
        chroma_dir=settings.chroma_dir,
        corpus_dir=corpus_dir,
        embedder=embedder,
        # Compared as text, because Windows paths compare equal when only the letter case differs.
        bundled=str(corpus_dir.resolve()) == str(CORPUS_DIR.resolve()),
    )
    build_index(corpus_dir, embedder, store=store)
    loaded_chunks = chunk_corpus(corpus_dir)
    pairs = [(c.chunk_id, c.text) for c in loaded_chunks]
    if isinstance(store, ChromaStore):  # a saved database may hold edited or deleted documents
        store.keep_only([chunk_id for chunk_id, _ in pairs])
    active_corpus_index = CorpusIndex.from_texts({c.chunk_id: c.text for c in loaded_chunks})
    graph = build_pipeline(
        settings, client, registry, trace, store=store, embedder=embedder, chunks=pairs
    )

    def handler(question: str, correction: str | None) -> Answer:
        result = graph.invoke({"question": question, "correction": correction or "", "retries": 0})
        return answer_from_rag_result(result)

    ctx = HookContext(client, registry, settings)
    return Gateway(
        handler,
        pre_hooks=compose_pre(settings.pre_hooks, ctx),
        post_hooks=compose_post(settings.post_hooks, ctx),
        trace=trace,
        include_provenance=include_provenance,
        corpus_index=active_corpus_index,
    )


def run(question: str, *, show_trace: bool = False) -> bool:
    """Answer one question. Returns False when a model call failed, so there is no real answer."""
    trace = Trace(run_id=uuid.uuid4().hex[:8])
    gateway = build_gateway(trace)

    print(f"\nQ: {question}\n")
    try:
        response = gateway.process(question)
    except (LLMError, BudgetExceeded) as exc:
        print(f"No answer: a model call failed ({exc})")
        return False
    finally:
        save_trace(trace)

    print("Guardrails:")
    for entry in response.audit:
        flag = "BLOCK" if entry.action == "block" else entry.action.upper()
        detail = f" ({entry.rule}: {entry.reason})" if entry.rule else ""
        print(f"  - [{entry.stage}] {entry.hook}: {flag}{detail}")

    # The pipeline answers a failed call with the same words as an honest "not enough information".
    failures = [f"{d.outcome}: {d.reason}" for d in trace.decisions if d.kind == "node_error"]
    failed = bool(failures) and response.answer.text == INSUFFICIENT
    if failed:
        print("\nNo answer: a model call failed (" + "; ".join(failures) + ")")
    else:
        print("\nAnswer:\n" + response.answer.text)
    if response.answer.citations:
        print("\nSources:")
        seen = set()
        for c in response.answer.citations:
            if c["chunk_id"] in seen:
                continue
            seen.add(c["chunk_id"])
            print(f"  - {c['title']} ({c['url']})")
    print(
        f"\n[blocked={response.blocked} · cost ${trace.total_cost_usd:.5f} · "
        f"{trace.total_tokens} tokens · {trace.total_latency_s:.2f}s]"
    )
    if show_trace:
        print("\nTrace:\n" + json.dumps(trace.to_dict(), indent=2))
    return not failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the gateway-wrapped RAG pipeline a question.")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--show-trace", action="store_true", help="print the full run trace")
    args = parser.parse_args()
    if not run(args.question, show_trace=args.show_trace):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
