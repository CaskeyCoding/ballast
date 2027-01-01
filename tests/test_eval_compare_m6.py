"""Offline tests for strict same-case comparison and frozen paired statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ballast.eval.compare import (
    compare_case_results,
    load_case_file,
    main,
    paired_seed,
    rnd,
)
from ballast.eval.runner import CaseResult

REPO_ROOT = Path(__file__).resolve().parents[1]


def _case(
    case_id: str,
    *,
    faithfulness: float | None = 0.8,
    context_precision: float | None = 0.7,
    latency_s: float = 1.0,
    cost_usd: float = 0.002,
    citations: bool = False,
    failed: bool = False,
    error: str = "",
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": case_id,
        "category": "answerable",
        "should_decline": False,
        "refused": False,
        "faithfulness": faithfulness,
        "relevancy": 1.0,
        "context_precision": context_precision,
        "context_recall": 1.0,
        "latency_s": latency_s,
        "cost_usd": cost_usd,
        "failed": failed,
        "error": error,
    }
    if citations:
        case["citation_support_precision"] = 0.9
        case["citation_support_recall"] = 0.8
    return case


def _runner_case(case_id: str) -> CaseResult:
    return CaseResult(
        id=case_id,
        category="answerable",
        should_decline=False,
        refused=False,
        faithfulness=0.8,
        latency_s=1.0,
        cost_usd=0.002,
        relevancy=1.0,
        context_precision=0.7,
        context_recall=1.0,
    )


def _write_cases(path: Path, cases: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return path


def test_same_case_metrics_deltas_and_full_sample_rules() -> None:
    baseline = [
        _runner_case("q1"),
        _case("q2", faithfulness=None, context_precision=0.8, latency_s=2.0),
        _case("q3", faithfulness=0.9, context_precision=0.9, latency_s=3.0, citations=True),
    ]
    candidate = [
        _case("q1", faithfulness=0.85, context_precision=0.75, latency_s=0.5, citations=True),
        _case("q2", faithfulness=0.9, context_precision=0.85, latency_s=1.5),
        _case("q3", faithfulness=0.95, context_precision=0.95, latency_s=2.5, citations=True),
    ]
    result = compare_case_results(baseline, candidate)
    assert result["comparison_valid_for_same_case_claim"] is True
    assert result["identical_unique_case_ids"] is True
    assert result["matched_case_count"] == 3
    assert result["subset_matched"] is False

    deltas = {delta["metric"]: delta for delta in result["deltas"]}
    faithfulness = deltas["faithfulness_mean"]
    assert faithfulness["paired_delta_ci95"] is None
    assert faithfulness["paired_sample_n"] is None
    assert faithfulness["paired_observation_count"] == 2
    assert faithfulness["wins"] + faithfulness["losses"] + faithfulness["ties"] == 2

    context = deltas["context_precision_mean"]
    assert context["delta"] == rnd(context["candidate"] - context["baseline"])
    assert context["paired_delta_ci95"] == [0.05, 0.05]
    assert context["paired_sample_n"] == 3
    assert context["paired_observation_count"] == 3
    assert context["wins"] == 3
    assert context["losses"] == 0
    assert context["ties"] == 0

    for metric in ("latency_p50_ms", "latency_p95_ms"):
        assert deltas[metric]["unit"] == "ms"
        assert deltas[metric]["paired_delta_ci95"] is None
        assert deltas[metric]["paired_sample_n"] is None
    for metric in ("over_refused", "under_refused", "failed_cases"):
        assert deltas[metric]["unit"] == "count"
    assert deltas["citation_support_precision_mean"]["unit"] == "ratio_0_1"
    assert set(result["baseline"]["units"]) == set(result["baseline"]["metrics"])
    for delta in result["deltas"]:
        assert delta["wins"] + delta["losses"] + delta["ties"] == delta["paired_observation_count"]


def test_missing_citation_fields_do_not_fabricate_metrics() -> None:
    result = compare_case_results([_case("q1")], [_case("q1")])
    assert "citation_support_precision_mean" not in result["baseline"]["metrics"]
    assert "citation_support_precision_mean" not in result["baseline"]["units"]
    assert "citation_support_recall_mean" not in result["candidate"]["metrics"]


def test_strict_mismatch_refusal_and_explicit_subset(tmp_path: Path) -> None:
    baseline = [_case("q1"), _case("q2")]
    candidate = [_case("q2"), _case("q3")]
    with pytest.raises(ValueError, match="strict same-case comparison refused"):
        compare_case_results(baseline, candidate)

    subset = compare_case_results(baseline, candidate, allow_subset_match=True)
    assert subset["subset_matched"] is True
    assert subset["only_in_baseline_ids"] == ["q1"]
    assert subset["only_in_candidate_ids"] == ["q3"]
    assert subset["comparison_valid_for_same_case_claim"] is False
    assert all(delta["paired_delta_ci95"] is None for delta in subset["deltas"])
    assert all(delta["paired_sample_n"] is None for delta in subset["deltas"])

    base_path = _write_cases(tmp_path / "base.json", baseline)
    cand_path = _write_cases(tmp_path / "candidate.json", candidate)
    refused_out = tmp_path / "refused.json"
    assert main([str(base_path), str(cand_path), "--out", str(refused_out)]) == 2
    assert not refused_out.exists()
    allowed_out = tmp_path / "allowed.json"
    assert (
        main(
            [
                str(base_path),
                str(cand_path),
                "--allow-subset-match",
                "--out",
                str(allowed_out),
            ]
        )
        == 0
    )
    written = json.loads(allowed_out.read_text(encoding="utf-8"))
    assert written["subset_matched"] is True
    assert all(delta["paired_delta_ci95"] is None for delta in written["deltas"])


def test_duplicate_and_empty_inputs_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate baseline case IDs: q1"):
        compare_case_results([_case("q1"), _case("q1")], [_case("q1")])
    with pytest.raises(ValueError, match="duplicate candidate case IDs: q1"):
        compare_case_results([_case("q1")], [_case("q1"), _case("q1")])
    with pytest.raises(ValueError, match="baseline case set is empty"):
        compare_case_results([], [_case("q1")])
    with pytest.raises(ValueError, match="candidate case set is empty"):
        compare_case_results([_case("q1")], [])

    duplicate = _write_cases(tmp_path / "duplicate.json", [_case("q1"), _case("q1")])
    valid = _write_cases(tmp_path / "valid.json", [_case("q1")])
    assert main([str(duplicate), str(valid)]) == 2
    empty = _write_cases(tmp_path / "empty.json", [])
    assert main([str(empty), str(valid)]) == 2


def test_jsonl_and_error_text_sanitization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_error = "provider API failed at C:\\Users\\private\\secret with stack text"
    baseline = [_case("q1", failed=True, faithfulness=0.0, error=secret_error)]
    candidate = [_case("q1", failed=True, faithfulness=0.0, error=secret_error)]
    jsonl = tmp_path / "base.cases.jsonl"
    jsonl.write_text("\n".join(json.dumps(case) for case in baseline) + "\n", encoding="utf-8")
    wrapped = _write_cases(tmp_path / "candidate.json", candidate)
    assert load_case_file(jsonl) == baseline
    assert load_case_file(wrapped) == candidate

    out = tmp_path / "comparison.json"
    assert main([str(jsonl), str(wrapped), "--json", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    serialized = out.read_text(encoding="utf-8")
    for text in (printed, serialized):
        assert "secret" not in text
        assert "C:\\Users" not in text
        assert "stack text" not in text
    payload = json.loads(serialized)
    assert payload["per_case"]["baseline"][0]["failed"] is True
    assert payload["per_case"]["baseline"][0]["error_kind"] == "provider_error"


def test_cli_output_matches_library(tmp_path: Path) -> None:
    baseline = [_case("q1"), _case("q2", latency_s=2.0)]
    candidate = [_case("q1", faithfulness=0.9), _case("q2", latency_s=1.0)]
    base_path = _write_cases(tmp_path / "base.json", baseline)
    cand_path = _write_cases(tmp_path / "candidate.json", candidate)
    out = tmp_path / "comparison.json"
    assert main([str(base_path), str(cand_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == compare_case_results(baseline, candidate)


def test_frozen_sample_per_case_comparison_matches_reference_deltas() -> None:
    sample = json.loads(
        (REPO_ROOT / "docs/schemas/guide-export.sample.json").read_text(encoding="utf-8")
    )
    base = sample["runs"][0]
    candidate = sample["runs"][1]
    result = compare_case_results(
        base["per_case"],
        candidate["per_case"],
        seed_namespace=(base["run_id"], candidate["run_id"]),
    )
    actual = {delta["metric"]: delta for delta in result["deltas"]}
    for expected in sample["comparisons"][0]["deltas"]:
        delta = actual[expected["metric"]]
        for key in (
            "baseline",
            "candidate",
            "delta",
            "unit",
            "direction",
            "baseline_ci95",
            "candidate_ci95",
            "paired_delta_ci95",
            "paired_sample_n",
        ):
            assert delta[key] == expected[key], (expected["metric"], key)
    assert result["comparison_valid_for_same_case_claim"] is True


def test_paired_seed_uses_run_namespace() -> None:
    assert paired_seed("base", "candidate", "faithfulness_mean") != paired_seed(
        "other", "candidate", "faithfulness_mean"
    )
