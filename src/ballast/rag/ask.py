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
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ballast.core.config import ModelRegistry, Settings
from ballast.core.cost import BudgetExceeded, CostMeter
from ballast.core.embed import Embedder, get_embedder
from ballast.core.epistemic import CorpusIndex
from ballast.core.index import (
    RetrievalIndex,
    build_retrieval_index,
    embedder_identifier,
    require_saved_embedder_id,
    validate_retrieval_index_match,
)
from ballast.core.ingest import CORPUS_DIR, chunk_corpus, upsert_chunks
from ballast.core.llm import LLMClient, LLMError
from ballast.core.providers import create_client, create_registry
from ballast.core.store import ChromaStore, InMemoryVectorStore, get_corpus_store
from ballast.core.testing import FakeLLMClient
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
    corpus_dir: Path | None = None,
    retrieval_index: RetrievalIndex | None = None,
    embedder: Embedder | None = None,
    policy_path: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    include_provenance: bool = False,
) -> Gateway:
    explicit_settings = settings
    settings = settings or Settings()
    registry = create_registry(settings)
    base = base_client if base_client is not None else create_client(settings)
    client = MeteredClient(base, CostMeter(settings.run_budget_usd), trace)
    if retrieval_index is not None:
        validate_retrieval_index_match(
            retrieval_index,
            corpus_dir=corpus_dir,
            strict_frontmatter=strict_frontmatter,
            embedder=embedder,
            explicit_settings=explicit_settings if embedder is None else None,
            ambient_settings=settings,
        )
        pipeline_embedder = (
            embedder
            if embedder is not None
            else (
                retrieval_index.embedder
                if explicit_settings is None and not retrieval_index.built_from_settings
                else None
            )
        )
        active_corpus_index = CorpusIndex.from_texts(dict(retrieval_index.bm25_chunks))
        graph = build_pipeline(
            settings,
            client,
            registry,
            trace,
            embedder=pipeline_embedder,
            retrieval_index=retrieval_index,
            corpus_dir=corpus_dir,
            strict_frontmatter=strict_frontmatter,
        )
    else:
        effective_dir = CORPUS_DIR if corpus_dir is None else corpus_dir
        effective_strict = False if strict_frontmatter is None else strict_frontmatter
        resolved_embedder = (
            embedder
            if embedder is not None
            else get_embedder(settings.embedder, model_name=settings.embed_model, settings=settings)
        )
        saves_to_chroma = settings.vector_store == "chroma"
        if saves_to_chroma:
            require_saved_embedder_id(resolved_embedder)
        store = get_corpus_store(
            settings.vector_store,
            chroma_dir=settings.chroma_dir,
            corpus_dir=effective_dir,
            embedder=resolved_embedder,
            embedder_id=embedder_identifier(resolved_embedder) if saves_to_chroma else None,
            # Compared as text because Windows paths compare equal when only letter case differs.
            bundled=str(effective_dir.resolve()) == str(CORPUS_DIR.resolve()),
        )
        chunks = chunk_corpus(effective_dir, strict_frontmatter=effective_strict)
        upsert_chunks(chunks, resolved_embedder, store)
        pairs = [(c.chunk_id, c.text) for c in chunks]
        if isinstance(store, ChromaStore):  # a saved database may hold edited or deleted documents
            store.keep_only([chunk_id for chunk_id, _ in pairs])
        active_corpus_index = CorpusIndex.from_texts(dict(pairs))
        graph = build_pipeline(
            settings,
            client,
            registry,
            trace,
            store=store,
            embedder=resolved_embedder,
            chunks=pairs,
        )

    def handler(question: str, correction: str | None) -> Answer:
        result = graph.invoke({"question": question, "correction": correction or "", "retries": 0})
        return answer_from_rag_result(result)

    ctx = HookContext(client, registry, settings, policy_path=policy_path)
    return Gateway(
        handler,
        pre_hooks=compose_pre(settings.pre_hooks, ctx),
        post_hooks=compose_post(settings.post_hooks, ctx),
        trace=trace,
        include_provenance=include_provenance,
        corpus_index=active_corpus_index,
    )


def _reconfigure_stdio() -> None:
    """Replace unencodable console characters instead of crashing on piped stdout/stderr."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="backslashreplace")
            except (OSError, ValueError):
                pass


def _run_offline(question: str, *, show_trace: bool = False) -> bool:
    """Keyless offline path for `OFFLINE=true python -m ballast.rag.ask`."""
    offline_settings = Settings.offline()
    trace = Trace(run_id=uuid.uuid4().hex[:8])
    ctx = HookContext(FakeLLMClient(default=""), ModelRegistry(), offline_settings)

    offline_index: RetrievalIndex | None = None
    if CORPUS_DIR.is_dir():
        offline_index = build_retrieval_index(
            CORPUS_DIR,
            settings=offline_settings,
            store=InMemoryVectorStore(),
        )

    def offline_handler(q: str, _correction: str | None) -> Answer:
        citations: list[dict[str, str]] = []
        if offline_index is not None:
            hits = offline_index.store.search(offline_index.embedder.embed(q), k=3)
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
        pre_hooks=compose_pre(offline_settings.pre_hooks, ctx),
        post_hooks=[],
        trace=trace,
        include_provenance=False,
    )
    print(f"\nQ: {question}\n")
    response = gateway.process(question)

    print("Guardrails:")
    for entry in response.audit:
        flag = "BLOCK" if entry.action == "block" else entry.action.upper()
        detail = f" ({entry.rule}: {entry.reason})" if entry.rule else ""
        print(f"  - [{entry.stage}] {entry.hook}: {flag}{detail}")

    print("\nAnswer:\n" + response.answer.text)
    if response.answer.citations:
        print("\nNearest documents:")
        seen: set[str] = set()
        for c in response.answer.citations:
            if c["chunk_id"] in seen:
                continue
            seen.add(c["chunk_id"])
            print(f"  - {c['title']} ({c['url']})")
    print(
        f"\n[blocked={response.blocked} · offline=True · cost ${trace.total_cost_usd:.5f} · "
        f"{trace.total_tokens} tokens · {trace.total_latency_s:.2f}s]"
    )
    if show_trace:
        print("\nTrace:\n" + json.dumps(trace.to_dict(), indent=2))
    return True


def run(question: str, *, show_trace: bool = False) -> bool:
    """Answer one question. Returns False when a model call failed, so there is no real answer."""
    if Settings().offline_mode:
        return _run_offline(question, show_trace=show_trace)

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
    failed = bool(failures) and (response.blocked or response.answer.text.strip() == INSUFFICIENT)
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
    _reconfigure_stdio()
    parser = argparse.ArgumentParser(description="Ask the gateway-wrapped RAG pipeline a question.")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--show-trace", action="store_true", help="print the full run trace")
    args = parser.parse_args()
    if not run(args.question, show_trace=args.show_trace):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
