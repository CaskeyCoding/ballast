"""OBS-4: gateway rule counts, latency semantics, persisted reports and standalone HTML."""

from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from pathlib import Path

import pytest

from ballast.core.trace import LLMCall, Trace
from ballast.obs.guardrail_analytics import aggregate_guardrails, render_html, trend, write_report
from ballast.obs.store import save_trace


def _runs() -> list[Trace]:
    first = Trace(run_id="run-a")
    for outcome in ("block", "block", "allow"):
        first.record_decision("gateway.input", outcome, rule="pii")
    first.record_decision("gateway.input", "allow", rule="injection")
    first.record_call(LLMCall("test", 0, 0, 0.0, 2.0))
    second = Trace(run_id="run-b")
    second.record_decision("gateway.input", "block", rule="injection")
    second.record_call(LLMCall("test", 0, 0, 0.0, 5.0))
    return [first, second]


def test_per_rule_counts_and_run_latency() -> None:
    stats = aggregate_guardrails([trace.to_dict() for trace in _runs()])
    assert [row.rule for row in stats] == ["pii", "injection"]
    pii, injection = stats
    assert (pii.blocks, pii.evaluations) == (2, 3)
    assert pii.block_rate == pytest.approx(2 / 3)
    assert (injection.blocks, injection.evaluations) == (1, 2)
    assert injection.block_rate == pytest.approx(0.5)
    assert injection.mean_latency_s_when_blocked == 5.0
    assert injection.mean_latency_s_overall == 3.5
    assert injection.latency_impact_s == 1.5
    assert pii.latency_impact_s == 0.0


def test_distinct_run_patterns_and_trend_order() -> None:
    first, second = (trace.to_dict() for trace in _runs())
    assert {row.rule: row.blocks for row in aggregate_guardrails([first])} == {
        "pii": 2,
        "injection": 0,
    }
    assert {row.rule: row.blocks for row in aggregate_guardrails([second])} == {"injection": 1}
    assert trend([second, first]) == [
        {"run_id": "run-a", "blocks": 2, "evaluations": 4, "block_rate": 0.5},
        {"run_id": "run-b", "blocks": 1, "evaluations": 1, "block_rate": 1.0},
    ]
    first["timestamp"] = "2026-10-13T12:00:00Z"
    second["timestamp"] = "2026-10-13T11:00:00Z"
    assert [row["run_id"] for row in trend([first, second])] == ["run-b", "run-a"]


def test_aliases_and_only_gateway_decisions_count() -> None:
    trace = Trace(run_id="aliases")
    for outcome in ("block", "blocked", "modify", "modified", "redacted", "retry", "allow"):
        trace.record_decision("gateway.output", outcome, rule="pii")
    trace.record_decision("critic", "block", rule="not-a-guardrail")
    trace.record_decision("gatewayish", "block", rule="not-a-guardrail")
    stats = aggregate_guardrails([trace.to_dict()])
    assert len(stats) == 1
    row = stats[0]
    assert (row.rule, row.evaluations, row.blocks, row.modifications, row.retries) == (
        "pii",
        7,
        2,
        3,
        1,
    )
    assert row.block_rate == pytest.approx(2 / 7)
    assert trend([trace.to_dict()])[0]["evaluations"] == 7


def test_latency_counts_each_run_once_per_rule() -> None:
    first, second = _runs()
    first.record_decision("gateway.input", "allow", rule="injection")
    first.record_decision("gateway.input", "allow", rule="injection")
    second.record_decision("gateway.input", "block", rule="injection")
    by_rule = {row.rule: row for row in aggregate_guardrails([first.to_dict(), second.to_dict()])}
    assert by_rule["injection"].mean_latency_s_overall == 3.5
    assert by_rule["injection"].mean_latency_s_when_blocked == 5.0


@pytest.mark.parametrize("latency", [None, float("nan"), float("inf"), -1.0, "unknown", True])
def test_missing_or_invalid_latency_stays_missing(latency: object) -> None:
    trace = Trace(run_id="missing")
    trace.record_decision("gateway.input", "block", rule="pii")
    data = trace.to_dict()
    data["totals"]["latency_s"] = latency
    row = aggregate_guardrails([data])[0]
    assert row.mean_latency_s_when_blocked is None
    assert row.mean_latency_s_overall is None
    assert row.latency_impact_s is None


def test_unblocked_rule_has_no_blocked_latency_sample() -> None:
    trace = Trace(run_id="allow")
    trace.record_decision("gateway.input", "allow", rule="pii")
    row = aggregate_guardrails([trace.to_dict()])[0]
    assert row.mean_latency_s_overall == 0.0  # A recorded zero is a real sample.
    assert row.mean_latency_s_when_blocked is None
    assert row.latency_impact_s is None
    assert row.block_rate == 0.0
    assert row.evaluations == 1


def test_empty_decisions_never_create_zero_evaluation_rules() -> None:
    trace = Trace(run_id="legacy")
    trace.record_decision("critic", "pass")
    assert aggregate_guardrails([]) == []
    assert aggregate_guardrails([trace.to_dict()]) == []
    assert trend([trace.to_dict()]) == [
        {"run_id": "legacy", "blocks": 0, "evaluations": 0, "block_rate": None}
    ]


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.tags: list[str] = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)


def test_html_parses_contains_rule_text_and_escapes_untrusted_names() -> None:
    first, second = _runs()
    first.record_decision("gateway.input", "allow", rule='<script>alert("rule")</script>')
    traces = [first.to_dict(), second.to_dict()]
    page = render_html(aggregate_guardrails(traces), trend(traces))
    parser = _TextParser()
    parser.feed(page)
    parser.close()
    text = "".join(parser.text)
    assert "pii" in text and "injection" in text
    assert '<script>alert("rule")</script>' in text
    assert "script" not in parser.tags and "link" not in parser.tags
    assert parser.tags.count("table") == 2
    assert "style" in parser.tags


def test_write_report_roundtrips_saved_runs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    for index, trace in enumerate(_runs()):
        path = save_trace(trace, runs_dir=runs_dir)
        # Deliberately reverse filename order to verify persisted chronology uses file metadata.
        os.utime(path, (200 - index * 100, 200 - index * 100))
    out_json, out_html = tmp_path / "report.json", tmp_path / "html" / "report.html"
    write_report(runs_dir, out_json, out_html)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["runs"] == 2
    assert [row["rule"] for row in report["rules"]] == ["pii", "injection"]
    assert report["rules"][0]["blocks"] == 2
    assert report["rules"][0]["block_rate"] == pytest.approx(2 / 3)
    assert report["rules"][1]["latency_impact_s"] == 1.5
    assert [row["run_id"] for row in report["trend"]] == ["run-b", "run-a"]
    assert "decision.rule" in report["methodology"]
    assert "modification time" in report["run_order"]
    page = out_html.read_text(encoding="utf-8")
    assert "pii" in page and "injection" in page
    parser = HTMLParser()
    parser.feed(page)
    parser.close()


@pytest.mark.parametrize("create_directory", [False, True])
def test_write_report_empty_directory(tmp_path: Path, create_directory: bool) -> None:
    runs_dir = tmp_path / "runs"
    if create_directory:
        runs_dir.mkdir()
    out_json, out_html = tmp_path / "report.json", tmp_path / "report.html"
    write_report(runs_dir, out_json, out_html)
    assert json.loads(out_json.read_text(encoding="utf-8")) == {
        "rules": [],
        "runs": 0,
        "note": "no runs found",
    }
    assert "no runs found" in out_html.read_text(encoding="utf-8")


def test_legacy_runs_report_no_gateway_decisions_without_fake_rules(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    for name in ("old-a", "old-b"):
        trace = Trace(run_id=name)
        trace.record_decision("critic", "pass")
        save_trace(trace, runs_dir=runs_dir)
    out_json, out_html = tmp_path / "report.json", tmp_path / "report.html"
    write_report(runs_dir, out_json, out_html)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["rules"] == []
    assert report["runs"] == 2
    assert report["note"] == "no gateway decisions found in 2 runs"
    assert all(row["block_rate"] is None for row in report["trend"])
    assert report["note"] in out_html.read_text(encoding="utf-8")
