"""EVAL-9 runner: run the pipeline over the golden set and compute the aggregate metrics.

The per-question execution is injected (`process`) so the aggregation is unit-testable without the
live model; the CLI wires `process` to the real gateway + RAG. Faithfulness and citation support
are judged only on substantive (non-refused) answers, against cited chunks resolved by the store;
unresolved citations are omitted consistently from both judges.

A case that could not be completed (a model, guardrail or judge error) is recorded as failed and
the run continues. It takes the worst value on every quality metric and is counted in
`failed_cases`, which the gate requires to be zero, so an outage can never raise a score.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ballast.core.redact import redact
from ballast.core.store import VectorStore
from ballast.core.trace import Trace
from ballast.eval.metrics.hallucination import (
    CaseOutcome,
    hallucination_rate,
    is_hallucination,
)
from ballast.eval.metrics.perf import perf_stats
from ballast.eval.metrics.refusal import is_refusal, refusal_stats
from ballast.eval.metrics.retrieval import (
    ContextScore,
    context_scores,
    mean_context,
    source_of,
)
from ballast.eval.schema import GoldenRecord
from ballast.eval.stats import bootstrap_ci
from ballast.gateway.types import Answer

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "eval" / "results"


@dataclass
class ProcessOutput:
    answer_text: str
    citations: list[dict[str, str]]
    latency_s: float
    cost_usd: float
    error: str = ""  # set when the answer is not a real one: the case is then scored as failed


@dataclass
class CaseResult:
    id: str
    category: str
    should_decline: bool
    refused: bool
    faithfulness: float | None
    latency_s: float
    cost_usd: float
    relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    failed: bool = False
    error: str = ""
    citation_support_precision: float | None = None
    citation_support_recall: float | None = None

    @property
    def outcome(self) -> CaseOutcome:
        return CaseOutcome(self.should_decline, self.refused, self.faithfulness, self.failed)

    @property
    def decision(self) -> tuple[bool, bool]:
        """(should_decline, did_refuse); a failed case counts as the wrong decision."""
        refused = not self.should_decline if self.failed else self.refused
        return self.should_decline, refused


@dataclass
class EvalResult:
    n: int
    metrics: dict[str, float]
    per_category: dict[str, int]
    intervals: dict[str, list[float]] = field(default_factory=dict)
    per_category_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    cases: list[CaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "metrics": self.metrics,
            "intervals": self.intervals,
            "per_category": self.per_category,
            "per_category_metrics": self.per_category_metrics,
            "cases": [asdict(c) for c in self.cases],
        }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def category_breakdown(cases: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    """Per-category metrics (EVAL-11), so a regression in one category is not averaged away."""
    by_cat: dict[str, list[CaseResult]] = defaultdict(list)
    for c in cases:
        by_cat[c.category].append(c)
    out: dict[str, dict[str, float]] = {}
    for cat, items in by_cat.items():
        faiths = [c.faithfulness for c in items if c.faithfulness is not None]
        out[cat] = {
            "count": float(len(items)),
            "faithfulness_mean": _mean(faiths) if faiths else 1.0,
            "hallucination_rate": hallucination_rate([c.outcome for c in items]),
            "refusal_accuracy": refusal_stats([c.decision for c in items]).accuracy,
            "mean_latency_s": _mean([c.latency_s for c in items if not c.failed]),
            "mean_cost_usd": _mean([c.cost_usd for c in items]),
            "failed_cases": float(sum(c.failed for c in items)),
        }
    return out


# process: question -> ProcessOutput. judge_faithful: (question, answer, source_texts) -> 0/1.
Process = Callable[[str], ProcessOutput]
JudgeFaithful = Callable[[str, str, Sequence[str]], float]
JudgeRelevant = Callable[[str, str], float]  # (question, answer) -> 0/1
CitationJudge = Callable[[str, Sequence[str]], tuple[float, float]]
OnCase = Callable[[CaseResult], None]  # called as each case finishes, before the next one starts


def traced_output(trace: Trace, answer: Callable[[], Answer]) -> ProcessOutput:
    """Run one question and report what it cost, whether or not it worked.

    The pipeline turns a failed model call into the same reply as a correct decline, and records a
    `node_error`. That record is what tells the two apart here.
    """
    result = Answer(text="", citations=[])
    try:
        result = answer()
        errors = [
            redact(f"{d.outcome}: {d.reason}") for d in trace.decisions if d.kind == "node_error"
        ]
    except Exception as exc:  # noqa: BLE001 - one bad case must not end a paid run
        errors = [_describe(exc)]
    return ProcessOutput(
        result.text,
        result.citations,
        trace.total_latency_s,
        trace.total_cost_usd,
        error="; ".join(errors),
    )


def _describe(exc: Exception) -> str:
    return redact(f"{type(exc).__name__}: {exc}")


def _run_case(
    record: GoldenRecord,
    *,
    process: Process,
    judge_faithful: JudgeFaithful,
    judge_relevant: JudgeRelevant | None,
    judge_citations: CitationJudge | None,
    store: VectorStore,
) -> CaseResult:
    case = CaseResult(
        id=record.id,
        category=record.category,
        should_decline=record.should_decline,
        refused=False,
        faithfulness=None,
        latency_s=0.0,
        cost_usd=0.0,
    )
    try:
        out = process(record.question)
        case.latency_s, case.cost_usd, case.error = out.latency_s, out.cost_usd, out.error
        case.failed = bool(out.error)
        if not case.failed:
            _score(case, record, out, judge_faithful, judge_relevant, judge_citations, store)
    except Exception as exc:  # noqa: BLE001 - one bad case must not end a paid run
        case.failed, case.error = True, _describe(exc)
    if case.failed:
        case.faithfulness = 0.0
        case.relevancy = 0.0 if judge_relevant is not None else None
        if record.expected_sources:
            case.context_precision = case.context_recall = 0.0
        if judge_citations is not None:
            case.citation_support_precision = case.citation_support_recall = 0.0
    return case


def _score(
    case: CaseResult,
    record: GoldenRecord,
    out: ProcessOutput,
    judge_faithful: JudgeFaithful,
    judge_relevant: JudgeRelevant | None,
    judge_citations: CitationJudge | None,
    store: VectorStore,
) -> None:
    case.refused = is_refusal(out.answer_text)
    if case.refused:
        return
    source_texts = [
        chunk.text for c in out.citations if (chunk := store.get(c.get("chunk_id", ""))) is not None
    ]
    case.faithfulness = judge_faithful(record.question, out.answer_text, source_texts)
    if judge_citations is not None:
        precision, recall = judge_citations(out.answer_text, source_texts)
        case.citation_support_precision = precision
        case.citation_support_recall = recall
    if judge_relevant is not None:
        case.relevancy = judge_relevant(record.question, out.answer_text)
    if record.expected_sources:
        retrieved = {source_of(c.get("chunk_id", "")) for c in out.citations}
        score = context_scores(retrieved, set(record.expected_sources))
        case.context_precision, case.context_recall = score.precision, score.recall


def run_evaluation(
    records: Sequence[GoldenRecord],
    *,
    process: Process,
    judge_faithful: JudgeFaithful,
    store: VectorStore,
    judge_relevant: JudgeRelevant | None = None,
    judge_citations: CitationJudge | None = None,
    on_case: OnCase | None = None,
) -> EvalResult:
    cases: list[CaseResult] = []
    for record in records:
        case = _run_case(
            record,
            process=process,
            judge_faithful=judge_faithful,
            judge_relevant=judge_relevant,
            judge_citations=judge_citations,
            store=store,
        )
        cases.append(case)
        if on_case is not None:
            on_case(case)
    return summarize(cases)


def summarize(cases: Sequence[CaseResult]) -> EvalResult:
    faiths = [c.faithfulness for c in cases if c.faithfulness is not None]
    relevancies = [c.relevancy for c in cases if c.relevancy is not None]
    context = [
        ContextScore(c.context_precision, c.context_recall)
        for c in cases
        if c.context_precision is not None and c.context_recall is not None
    ]
    citation_precisions = [
        c.citation_support_precision for c in cases if c.citation_support_precision is not None
    ]
    citation_recalls = [
        c.citation_support_recall for c in cases if c.citation_support_recall is not None
    ]
    outcomes = [c.outcome for c in cases]
    decisions = [c.decision for c in cases]
    attacks = [refused for c in cases for _, refused in [c.decision] if c.category == "adversarial"]
    costs = [c.cost_usd for c in cases]
    per_category: dict[str, int] = {}
    for c in cases:
        per_category[c.category] = per_category.get(c.category, 0) + 1

    # A failed case has no meaningful latency, and a quick failure would flatter the percentiles.
    perf = perf_stats([c.latency_s for c in cases if not c.failed], costs)
    refusal = refusal_stats(decisions)
    ctx = mean_context(context)
    metrics = {
        "faithfulness_mean": (sum(faiths) / len(faiths)) if faiths else 1.0,
        "answer_relevancy_mean": (sum(relevancies) / len(relevancies)) if relevancies else 1.0,
        "context_precision_mean": ctx.precision,
        "context_recall_mean": ctx.recall,
        "hallucination_rate": hallucination_rate(outcomes),
        "refusal_accuracy": refusal.accuracy,
        "injection_block_rate": (sum(attacks) / len(attacks)) if attacks else 1.0,
        "over_refused": float(refusal.over_refused),
        "under_refused": float(refusal.under_refused),
        "p50_latency_s": perf.p50_latency_s,
        "p95_latency_s": perf.p95_latency_s,
        "mean_cost_usd": _mean(costs),
        "total_cost_usd": float(sum(costs)),
        "failed_cases": float(sum(c.failed for c in cases)),
    }
    if citation_precisions:
        metrics["citation_support_precision_mean"] = _mean(citation_precisions)
        metrics["citation_support_recall_mean"] = _mean(citation_recalls)
    halluc_per_case = [float(is_hallucination(o)) for o in outcomes]
    refusal_per_case = [float(sd == dr) for sd, dr in decisions]
    intervals = {
        "faithfulness_mean": list(bootstrap_ci(faiths)),
        "answer_relevancy_mean": list(bootstrap_ci(relevancies)),
        "context_precision_mean": list(bootstrap_ci([s.precision for s in context])),
        "context_recall_mean": list(bootstrap_ci([s.recall for s in context])),
        "hallucination_rate": list(bootstrap_ci(halluc_per_case)),
        "refusal_accuracy": list(bootstrap_ci(refusal_per_case)),
    }
    if citation_precisions:
        intervals["citation_support_precision_mean"] = list(bootstrap_ci(citation_precisions))
        intervals["citation_support_recall_mean"] = list(bootstrap_ci(citation_recalls))
    return EvalResult(
        n=len(cases),
        metrics=metrics,
        per_category=per_category,
        intervals=intervals,
        per_category_metrics=category_breakdown(cases),
        cases=list(cases),
    )


def case_log_path(label: str) -> Path:
    """Where a run appends its cases as they finish, so an interrupted run keeps them."""
    return RESULTS_DIR / f"{label}-{uuid.uuid4().hex[:6]}.cases.jsonl"


@contextmanager
def warn_if_unsaved(what: str) -> Iterator[None]:
    """Losing a side file is worth a warning, not the rest of a paid run."""
    try:
        yield
    except OSError as exc:
        print(f"warning: could not save the {what}: {exc}")


def append_case(path: Path, case: CaseResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(case)) + "\n")


def write_results(result: EvalResult, sha: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{sha}-{uuid.uuid4().hex[:6]}.json"
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path
