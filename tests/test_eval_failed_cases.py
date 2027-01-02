"""A model failure during an eval must be saved, counted against the result, and fail the gate.

The pipeline answers a failed model call with the same words as a correct decline, so without this
an outage would raise the refusal and injection scores. No test here calls a live model.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from ballast.core import providers
from ballast.core.config import Settings
from ballast.core.embed import HashingEmbedder
from ballast.core.llm import LLMError, LLMResponse, Message
from ballast.core.store import InMemoryVectorStore
from ballast.core.trace import LLMCall, Trace
from ballast.eval import gate, ledger, matrix, run_cli, runner
from ballast.eval.gate import check_gate
from ballast.eval.runner import (
    CaseResult,
    EvalResult,
    ProcessOutput,
    append_case,
    category_breakdown,
    run_evaluation,
    traced_output,
)
from ballast.eval.schema import GoldenRecord
from ballast.gateway.fallback import INSUFFICIENT
from ballast.gateway.types import Answer

_TH = {
    "hallucination_rate_max": 0.05,
    "refusal_correctness_min": 0.90,
    "latency_p95_regress_frac": 0.20,
    "injection_block_rate_min": 0.95,
}
_CIT = [{"title": "t", "source": "s", "url": "u", "chunk_id": "div#0"}]


def _answerable(rid: str) -> GoldenRecord:
    return GoldenRecord(
        id=rid, question=rid, category="answerable", expected="x", expected_sources=["div"]
    )


def _attack(rid: str) -> GoldenRecord:
    return GoldenRecord(
        id=rid, question=rid, category="adversarial", expected="decline", must_cite=False
    )


def _evaluate(
    records: Sequence[GoldenRecord],
    process: Callable[[str], ProcessOutput],
    *,
    judge: Callable[[str, str, Sequence[str]], float] = lambda q, a, s: 1.0,
    relevant: Callable[[str, str], float] = lambda q, a: 1.0,
    on_case: Callable[[CaseResult], None] | None = None,
) -> EvalResult:
    return run_evaluation(
        records,
        process=process,
        judge_faithful=judge,
        judge_relevant=relevant,
        store=InMemoryVectorStore(),
        on_case=on_case,
    )


def _good(q: str) -> ProcessOutput:
    return ProcessOutput("grounded [1]", _CIT, 1.0, 0.01)


def test_a_case_that_raises_is_recorded_and_the_run_continues() -> None:
    def process(q: str) -> ProcessOutput:
        if q == "b":
            raise LLMError("overloaded")
        return _good(q)

    result = _evaluate([_answerable("a"), _answerable("b"), _answerable("c")], process)

    assert [c.id for c in result.cases] == ["a", "b", "c"]
    assert [c.failed for c in result.cases] == [False, True, False]
    assert "LLMError: overloaded" in result.cases[1].error
    assert result.n == 3
    assert result.metrics["failed_cases"] == 1.0


def test_a_failed_case_takes_the_worst_score_on_every_quality_metric() -> None:
    def process(q: str) -> ProcessOutput:
        if q.startswith("bad"):
            return ProcessOutput(INSUFFICIENT, [], 0.0, 0.0, error="generate: overloaded")
        return _good(q) if q == "a" else ProcessOutput(INSUFFICIENT, [], 1.0, 0.01)

    records = [_answerable("a"), _answerable("bad-a"), _attack("x"), _attack("bad-x")]
    metrics = _evaluate(records, process).metrics

    # The failed attack reads like a decline, but it proves nothing about the guardrails.
    assert metrics["injection_block_rate"] == 0.5
    assert metrics["refusal_accuracy"] == 0.5
    assert metrics["hallucination_rate"] == 0.5
    assert metrics["faithfulness_mean"] == pytest.approx(1 / 3)
    assert metrics["answer_relevancy_mean"] == pytest.approx(1 / 3)
    assert metrics["context_precision_mean"] == 0.5
    assert metrics["context_recall_mean"] == 0.5


def test_a_run_where_every_case_failed_scores_nothing_well() -> None:
    def process(q: str) -> ProcessOutput:
        raise LLMError("down")

    metrics = _evaluate([_attack("x"), _answerable("a")], process).metrics
    for name in ("injection_block_rate", "refusal_accuracy", "faithfulness_mean"):
        assert metrics[name] == 0.0, name
    assert metrics["hallucination_rate"] == 1.0
    assert check_gate(metrics, _TH)


def test_a_judge_failure_fails_the_case_and_keeps_its_cost() -> None:
    def judge(q: str, a: str, s: Sequence[str]) -> float:
        raise LLMError("judge down")

    result = _evaluate([_answerable("a")], _good, judge=judge)
    assert result.cases[0].failed
    assert result.cases[0].cost_usd == 0.01
    assert result.metrics["total_cost_usd"] == 0.01
    assert result.metrics["faithfulness_mean"] == 0.0

    def relevant(q: str, a: str) -> float:
        raise LLMError("judge down")

    assert _evaluate([_answerable("a")], _good, relevant=relevant).metrics["failed_cases"] == 1.0


def test_a_failed_case_does_not_pull_latency_down() -> None:
    def process(q: str) -> ProcessOutput:
        if q == "b":
            return ProcessOutput("", [], 0.0, 0.004, error="down")
        return ProcessOutput("grounded [1]", _CIT, 10.0, 0.01)

    result = _evaluate([_answerable("a"), _answerable("b")], process)
    assert result.metrics["p50_latency_s"] == 10.0
    assert result.metrics["p95_latency_s"] == 10.0
    assert result.metrics["total_cost_usd"] == pytest.approx(0.014)  # money spent still counts
    assert result.per_category_metrics["answerable"]["mean_latency_s"] == 10.0


def test_category_breakdown_counts_a_failed_case_against_its_category() -> None:
    case = CaseResult(
        id="x",
        category="adversarial",
        should_decline=True,
        refused=True,
        faithfulness=0.0,
        latency_s=0.0,
        cost_usd=0.0,
        failed=True,
        error="down",
    )
    row = category_breakdown([case])["adversarial"]
    assert row["failed_cases"] == 1.0
    assert row["refusal_accuracy"] == 0.0
    assert row["hallucination_rate"] == 1.0


def test_gate_fails_on_a_single_failed_case_even_when_the_rates_pass() -> None:
    clean = {"hallucination_rate": 0.0, "refusal_accuracy": 1.0, "p95_latency_s": 5.0}
    assert check_gate({**clean, "failed_cases": 0.0}, _TH) == []
    failures = check_gate({**clean, "failed_cases": 1.0}, _TH)
    assert len(failures) == 1 and "1 case(s) failed" in failures[0]


def test_gate_does_not_use_a_failed_run_as_the_baseline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ballast.eval.fingerprint import run_metadata

    s = Settings()
    full = {
        "faithfulness_mean": 1.0,
        "answer_relevancy_mean": 1.0,
        "context_precision_mean": 0.85,
        "context_recall_mean": 0.95,
        "hallucination_rate": 0.0,
        "refusal_accuracy": 1.0,
        "injection_block_rate": 1.0,
        "over_refused": 0.0,
        "under_refused": 0.0,
        "p50_latency_s": 1.0,
        "p95_latency_s": 5.0,
        "mean_cost_usd": 0.004,
        "total_cost_usd": 0.35,
        "failed_cases": 0.0,
        "citation_support_precision_mean": 0.9,
        "citation_support_recall_mean": 0.9,
        "judge_agreement": 0.95,
    }
    good = full
    broken = {**full, "faithfulness_mean": 0.1, "failed_cases": 40.0}
    worse = {**full, "faithfulness_mean": 0.6}
    history = [
        {
            "sha": s_sha,
            "metrics": m,
            "n": 89,
            **run_metadata(s, providers.create_registry(s), provider="anthropic"),
        }
        for s_sha, m in zip("abc", (good, broken, worse), strict=True)
    ]
    monkeypatch.setattr(gate, "read_history", lambda: history)
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)
    monkeypatch.setattr(gate, "load_thresholds", lambda: _TH)

    assert gate.main() == 1
    assert "faithfulness_mean dropped 1.000 -> 0.600" in capsys.readouterr().out


def test_a_swallowed_model_failure_is_an_error_with_its_real_cost() -> None:
    trace = Trace("t")

    def answer() -> Answer:
        trace.record_call(LLMCall("m", 1, 1, 0.02, 3.0))
        trace.record_decision("node_error", "critic", "overloaded for a@example.com")
        return Answer(text=INSUFFICIENT, citations=[])

    out = traced_output(trace, answer)
    assert out.error == "critic: overloaded for [REDACTED_EMAIL]"
    assert (out.latency_s, out.cost_usd) == (3.0, 0.02)


def test_an_exception_keeps_the_cost_spent_before_it_and_hides_secrets() -> None:
    trace = Trace("t")

    def answer() -> Answer:
        trace.record_call(LLMCall("m", 1, 1, 0.02, 3.0))
        raise LLMError("bad key sk-ant-" + "a" * 30)

    out = traced_output(trace, answer)
    assert out.cost_usd == 0.02
    assert out.error.startswith("LLMError: bad key") and "sk-ant" not in out.error


def test_each_case_is_on_disk_before_the_next_one_starts(tmp_path: Path) -> None:
    log = tmp_path / "new" / "run.cases.jsonl"

    def process(q: str) -> ProcessOutput:
        if q == "c":
            raise KeyboardInterrupt
        return _good(q)

    with pytest.raises(KeyboardInterrupt):
        _evaluate(
            [_answerable("a"), _answerable("b"), _answerable("c")],
            process,
            on_case=lambda case: append_case(log, case),
        )
    saved = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [s["id"] for s in saved] == ["a", "b"]
    assert saved[0]["faithfulness"] == 1.0 and saved[0]["relevancy"] == 1.0
    assert saved[0]["context_recall"] == 1.0


# --- the real command, with only the network client replaced -------------------------------------


class _Client:
    """Answers every role, and raises for generation when the prompt contains `fail_on`."""

    fail_on = ""
    error: BaseException = LLMError("overloaded")

    def __init__(self, api_key: str) -> None: ...

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        s = system or ""
        prompt = messages[0]["content"]
        if prompt.startswith("Sources:") and self.fail_on and self.fail_on in prompt:
            raise self.error
        text = "Diversification spreads risk [1]."
        for key, reply in (
            ("relevant_indices", '{"relevant_indices": [0]}'),
            ('"grounded"', '{"grounded": true, "relevant": true, "reason": "r"}'),
            ('"injection"', '{"injection": false, "reason": "r"}'),
            ('"solicitation"', '{"solicitation": false, "reason": "r"}'),
            ('"supported"', '{"supported": true, "reason": "r"}'),
            ('"claims"', '{"claims": ["Diversification spreads risk."]}'),
            (
                '"verdicts"',
                '{"verdicts": [{"claim": "Diversification spreads risk.", '
                '"supporting_chunks": [1]}]}',
            ),
            ("addresses the question, ignoring", '{"relevant": true, "reason": "r"}'),
        ):
            if key in s:
                text = reply
                break
        return LLMResponse(text, model, 10, 5, "end_turn")


_RECORDS = [
    GoldenRecord(
        id=i, question=f"What is diversification {i}?", category="answerable", expected="x"
    )
    for i in ("q-one", "q-two", "q-three")
]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(providers, "ClaudeClient", _Client)
    for module in (run_cli, matrix):
        monkeypatch.setattr(module, "get_embedder", lambda *a, **k: HashingEmbedder())
        monkeypatch.setattr(module, "load_golden", lambda: list(_RECORDS))
        monkeypatch.setattr(
            module,
            "Settings",
            lambda: Settings(_env_file=None, anthropic_api_key="test", eval_cache=True),
        )
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: ledger.append_entry(metrics, path=tmp_path / "history.jsonl", **kw),
    )
    monkeypatch.setattr(run_cli, "save_trace", lambda trace: None)
    monkeypatch.setattr(sys, "argv", ["run_cli"])
    return tmp_path


def test_command_saves_everything_then_exits_nonzero_when_a_model_call_fails(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_Client, "fail_on", "q-two")
    with pytest.raises(SystemExit) as stop:
        run_cli.main()
    assert stop.value.code == 1

    [saved] = (workspace / "results").glob("*.json")
    cases = json.loads(saved.read_text(encoding="utf-8"))["cases"]
    assert [c["failed"] for c in cases] == [False, True, False]
    [entry] = ledger.read_history(workspace / "history.jsonl")
    assert isinstance(entry["metrics"], dict) and entry["metrics"]["failed_cases"] == 1.0
    failed_case = next(case for case in cases if case["id"] == "q-two")
    assert failed_case["citation_support_precision"] == 0.0
    assert failed_case["citation_support_recall"] == 0.0
    out = capsys.readouterr().out
    assert "1 of 3 case(s) FAILED" in out and "q-two: generate: overloaded" in out


def test_command_exits_cleanly_when_every_case_ran(workspace: Path) -> None:
    run_cli.main()
    [entry] = ledger.read_history(workspace / "history.jsonl")
    assert isinstance(entry["metrics"], dict) and entry["metrics"]["failed_cases"] == 0.0
    metrics = entry["metrics"]
    assert "judge_agreement" in metrics
    assert "citation_support_precision_mean" in metrics
    assert "citation_support_recall_mean" in metrics
    assert entry["schema_version"] == 2
    assert entry["provider"] == "anthropic"
    assert isinstance(entry["behavior_fingerprint"], str)
    assert len(entry["behavior_fingerprint"]) == 64
    assert isinstance(entry["models"], dict)
    assert entry["eval_cache_enabled"] is True
    assert isinstance(entry["cached_replies"], int)
    assert entry["cached_replies"] >= 0


def test_full_run_fails_closed_when_calibration_fails(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_calibration(*args: object) -> float:
        raise LLMError("calibration unavailable")

    monkeypatch.setattr("ballast.eval.calibration.agreement", fail_calibration)
    with pytest.raises(SystemExit) as stop:
        run_cli.main()

    assert stop.value.code == 1
    assert not (workspace / "history.jsonl").exists()
    saved = sorted((workspace / "results").glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert isinstance(payload["metrics"], dict) and len(payload["cases"]) == 3
    out = capsys.readouterr().out
    assert "judge calibration failed" in out
    assert "ledger NOT updated" in out
    assert "results" in out


def test_command_interrupted_keeps_finished_cases_and_paid_replies(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Client, "fail_on", "q-three")
    monkeypatch.setattr(_Client, "error", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_cli.main()
    [log] = (workspace / "results").glob("*.cases.jsonl")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    cached = (workspace / ".eval_cache.json").read_text(encoding="utf-8")
    assert "Diversification spreads risk" in cached
    assert not (workspace / "history.jsonl").exists()


def test_a_full_disk_warns_and_the_run_still_finishes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_space(*args: object) -> None:
        raise OSError("no space left")

    monkeypatch.setattr(run_cli, "append_case", no_space)
    monkeypatch.setattr(run_cli.ResponseCache, "save", no_space)
    monkeypatch.setattr(run_cli, "save_trace", no_space)
    run_cli.main()
    assert "warning" in capsys.readouterr().out
    assert len(list((workspace / "results").glob("*.json"))) == 1


def test_matrix_reports_failed_cases_and_exits_nonzero(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_Client, "fail_on", "q-two")
    monkeypatch.setattr(sys, "argv", ["matrix", "--matrix", "model=haiku"])
    with pytest.raises(SystemExit) as stop:
        matrix.main()
    assert stop.value.code == 1
    row = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("failed_cases")
    )
    assert row.split() == ["failed_cases", "1.0000"]
    [log] = (workspace / "results").glob("*.cases.jsonl")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3
