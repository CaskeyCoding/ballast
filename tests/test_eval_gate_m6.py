"""Citation metrics, fingerprint freshness, and complete eval gate coverage."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from ballast.core.chunk import Chunk
from ballast.core.embed import HashingEmbedder
from ballast.core.llm import LLMError
from ballast.core.store import InMemoryVectorStore
from ballast.eval import gate
from ballast.eval.gate import STALE_OVERRIDE_ENV, check_gate
from ballast.eval.regression import detect_regressions
from ballast.eval.runner import ProcessOutput, run_evaluation
from ballast.eval.schema import GoldenRecord
from ballast.gateway.fallback import INSUFFICIENT

_BASE_METRICS = {
    "hallucination_rate": 0.0,
    "refusal_accuracy": 1.0,
    "p95_latency_s": 1.0,
    "failed_cases": 0.0,
}
_THRESHOLDS = {
    "hallucination_rate_max": 0.05,
    "refusal_correctness_min": 0.90,
    "latency_p95_regress_frac": 0.20,
    "context_precision_min": 0.77,
    "judge_agreement_min": 0.8,
    "citation_support_precision_min": 0.5,
}


def _record(rid: str = "q1", *, category: str = "answerable") -> GoldenRecord:
    expected = "decline" if category == "adversarial" else "answer"
    return GoldenRecord(
        id=rid,
        question="What spreads risk?",
        category=category,
        expected=expected,
        expected_sources=["doc"],
    )


def _store() -> InMemoryVectorStore:
    chunk = Chunk("Diversification spreads risk", "s", "u", "t", "h", "doc#0")
    embedder = HashingEmbedder()
    store = InMemoryVectorStore()
    store.upsert([(chunk, embedder.embed(chunk.text))])
    return store


def _citation_output() -> ProcessOutput:
    citations = [
        {"title": "t", "source": "s", "url": "u", "chunk_id": "doc#0"},
        {"title": "t", "source": "s", "url": "u", "chunk_id": "missing#0"},
    ]
    return ProcessOutput("Diversification spreads risk [1]", citations, 1.0, 0.01)


def test_citation_judge_receives_only_resolved_cited_chunk_texts() -> None:
    received: list[Sequence[str]] = []

    def judge_citations(answer: str, sources: Sequence[str]) -> tuple[float, float]:
        received.append(sources)
        return 0.5, 1.0

    result = run_evaluation(
        [_record()],
        process=lambda q: _citation_output(),
        judge_faithful=lambda q, a, s: 1.0,
        judge_citations=judge_citations,
        store=_store(),
    )

    assert received == [["Diversification spreads risk"]]
    case = result.cases[0]
    assert case.citation_support_precision == 0.5
    assert case.citation_support_recall == 1.0
    assert result.metrics["citation_support_precision_mean"] == 0.5
    assert result.metrics["citation_support_recall_mean"] == 1.0


def test_context_and_citation_means_have_bootstrap_intervals() -> None:
    result = run_evaluation(
        [_record()],
        process=lambda q: _citation_output(),
        judge_faithful=lambda q, a, s: 1.0,
        judge_citations=lambda answer, sources: (0.5, 1.0),
        store=_store(),
    )

    for metric in (
        "context_precision_mean",
        "context_recall_mean",
        "citation_support_precision_mean",
        "citation_support_recall_mean",
    ):
        assert len(result.intervals[metric]) == 2


def test_failed_case_scores_citation_metrics_as_zero() -> None:
    result = run_evaluation(
        [_record()],
        process=lambda q: ProcessOutput("", [], 0.0, 0.0, error="pipeline down"),
        judge_faithful=lambda q, a, s: 1.0,
        judge_citations=lambda answer, sources: pytest.fail("judge must not run"),
        store=_store(),
    )

    case = result.cases[0]
    assert case.failed
    assert case.citation_support_precision == 0.0
    assert case.citation_support_recall == 0.0
    assert result.metrics["citation_support_precision_mean"] == 0.0
    assert result.metrics["citation_support_recall_mean"] == 0.0


def test_citation_judge_exception_fails_the_case() -> None:
    def judge_citations(answer: str, sources: Sequence[str]) -> tuple[float, float]:
        raise LLMError("citation judge down")

    result = run_evaluation(
        [_record()],
        process=lambda q: _citation_output(),
        judge_faithful=lambda q, a, s: 1.0,
        judge_citations=judge_citations,
        store=_store(),
    )

    assert result.cases[0].failed
    assert "LLMError: citation judge down" in result.cases[0].error
    assert result.cases[0].citation_support_precision == 0.0
    assert result.metrics["citation_support_precision_mean"] == 0.0


def test_refused_case_excludes_citation_metrics_without_judging() -> None:
    result = run_evaluation(
        [_record(category="adversarial")],
        process=lambda q: ProcessOutput(INSUFFICIENT, [], 0.1, 0.0),
        judge_faithful=lambda q, a, s: 1.0,
        judge_citations=lambda answer, sources: pytest.fail("judge must not run"),
        store=_store(),
    )

    assert result.cases[0].citation_support_precision is None
    assert result.cases[0].citation_support_recall is None
    assert "citation_support_precision_mean" not in result.metrics
    assert "citation_support_recall_mean" not in result.metrics
    assert "citation_support_precision_mean" not in result.intervals


@pytest.mark.parametrize(("observed", "passes"), [(0.76, False), (0.787, True)])
def test_context_precision_floor(observed: float, passes: bool) -> None:
    failures = check_gate({**_BASE_METRICS, "context_precision_mean": observed}, _THRESHOLDS)

    assert (not failures) == passes
    if not passes:
        assert any(
            "context_precision_mean" in failure and "0.760" in failure and "0.770" in failure
            for failure in failures
        )


@pytest.mark.parametrize(("observed", "passes"), [(0.75, False), (0.875, True)])
def test_judge_agreement_floor(observed: float, passes: bool) -> None:
    failures = check_gate({**_BASE_METRICS, "judge_agreement": observed}, _THRESHOLDS)

    assert (not failures) == passes
    if not passes:
        assert any(
            "judge_agreement" in failure and "0.750" in failure and "0.800" in failure
            for failure in failures
        )


def test_citation_support_precision_floor() -> None:
    failures = check_gate({**_BASE_METRICS, "citation_support_precision_mean": 0.49}, _THRESHOLDS)

    assert any(
        "citation_support_precision_mean" in failure and "0.490" in failure and "0.500" in failure
        for failure in failures
    )
    assert check_gate({**_BASE_METRICS, "citation_support_precision_mean": 0.50}, _THRESHOLDS) == []


def test_matching_fingerprint_accepts_orphaned_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STALE_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(gate, "behavior_fingerprint", lambda *args, **kwargs: "same-content")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: None)

    entry = {"sha": "orphaned", "behavior_fingerprint": "same-content"}
    assert gate._check_entry_staleness(entry) == 0


def test_fingerprint_mismatch_fails_even_at_zero_commits_behind(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(STALE_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(gate, "behavior_fingerprint", lambda *args, **kwargs: "current-content")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    entry = {"sha": "abc123", "behavior_fingerprint": "recorded-content"}
    assert gate._check_entry_staleness(entry) == 1
    out = capsys.readouterr().out
    assert "behavior inputs changed" in out
    assert "code/prompt/corpus/policy/golden/threshold" in out


def test_stale_override_waives_fingerprint_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(STALE_OVERRIDE_ENV, "1")
    monkeypatch.setattr(gate, "behavior_fingerprint", lambda *args, **kwargs: "current-content")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    entry = {"sha": "abc123", "behavior_fingerprint": "recorded-content"}
    assert gate._check_entry_staleness(entry) == 0


def test_legacy_entry_uses_original_staleness_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from pathlib import Path

    repo_ledger = Path(__file__).resolve().parents[1] / "eval" / "history.jsonl"
    real_row = next(
        json.loads(line)
        for line in repo_ledger.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("sha") == "7059b34"
    )
    calls: list[str] = []
    monkeypatch.setattr(gate, "_check_staleness", lambda sha: calls.append(sha) or 1)

    assert gate._check_entry_staleness(real_row) == 1
    assert calls == ["7059b34"]

    assert gate._check_entry_staleness({"sha": "7059b34"}) == 1
    assert calls == ["7059b34"]


def test_schema_v2_entry_requires_context_and_judge_agreement(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    history = [
        {
            "sha": "orphaned",
            "provider": "anthropic",
            "schema_version": 2,
            "behavior_fingerprint": "same-content",
            "metrics": dict(_BASE_METRICS),
            "intervals": {},
        }
    ]
    monkeypatch.setattr(gate, "read_history", lambda: history)
    monkeypatch.setattr(gate, "load_thresholds", lambda: dict(_THRESHOLDS))
    monkeypatch.setattr(gate, "behavior_fingerprint", lambda *args, **kwargs: "same-content")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: None)

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "context_precision_mean" in out
    assert "judge_agreement" in out


def test_stale_override_does_not_waive_metric_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    metrics = {
        **_BASE_METRICS,
        "context_precision_mean": 0.76,
        "judge_agreement": 0.875,
        "citation_support_precision_mean": 0.9,
    }
    history = [
        {
            "sha": "abc123",
            "provider": "anthropic",
            "schema_version": 2,
            "behavior_fingerprint": "recorded-content",
            "metrics": metrics,
            "intervals": {},
        }
    ]
    monkeypatch.setenv(STALE_OVERRIDE_ENV, "1")
    monkeypatch.setattr(gate, "read_history", lambda: history)
    monkeypatch.setattr(gate, "load_thresholds", lambda: dict(_THRESHOLDS))
    monkeypatch.setattr(gate, "behavior_fingerprint", lambda *args, **kwargs: "current-content")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "EVAL GATE STALENESS WARNING" in out
    assert "context_precision_mean" in out


@pytest.mark.parametrize(
    "metric",
    [
        "context_precision_mean",
        "context_recall_mean",
        "citation_support_precision_mean",
        "citation_support_recall_mean",
    ],
)
def test_new_quality_metric_drop_beyond_band_is_flagged(metric: str) -> None:
    flags = detect_regressions({metric: 0.60}, {metric: 0.90}, margin=0.05)

    assert any(metric in flag and "dropped" in flag for flag in flags)


@pytest.mark.parametrize(
    "metric",
    [
        "context_precision_mean",
        "context_recall_mean",
        "citation_support_precision_mean",
        "citation_support_recall_mean",
    ],
)
def test_new_quality_metric_drop_inside_ci_is_not_flagged(metric: str) -> None:
    flags = detect_regressions(
        {metric: 0.85},
        {metric: 0.90},
        intervals={metric: [0.70, 1.0]},
        margin=0.01,
    )

    assert flags == []
