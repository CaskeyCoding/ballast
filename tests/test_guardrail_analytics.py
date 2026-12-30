"""OBS-4: gateway rule counts, latency semantics, persisted reports and standalone HTML."""

from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from pathlib import Path

import pytest

from ballast.core.trace import LLMCall, Trace
from ballast.gateway.gateway import Gateway, PostHook
from ballast.gateway.output.schema import SchemaGuard
from ballast.gateway.policy import PolicyGuard
from ballast.gateway.types import Answer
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
        6,  # the retry is counted, but it is not a check
        2,
        3,
        1,
    )
    assert row.block_rate == pytest.approx(2 / 6)
    assert trend([trace.to_dict()])[0]["evaluations"] == 6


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


_CITED = Answer("Risk falls.", [dict.fromkeys(("title", "source", "url", "chunk_id"), "x")])
_UNCITED = Answer("Risk falls.")


def _gateway_run(run_id: str, answers: list[Answer], hook: PostHook, latency: float) -> Trace:
    """One request through the real gateway; the handler returns `answers` in order."""
    trace = Trace(run_id=run_id)
    trace.record_call(LLMCall("test", 0, 0, 0.0, latency))
    remaining = iter(answers)
    Gateway(lambda _q, _c: next(remaining), post_hooks=[hook], trace=trace).process("q")
    return trace


def test_policy_passes_and_blocks_share_one_rule_and_retries_are_not_checks() -> None:
    policy = PolicyGuard.from_yaml()
    traces = [_gateway_run(f"ok-{i}", [_CITED], policy, 1.0) for i in range(8)]
    traces += [_gateway_run(f"bad-{i}", [_UNCITED, _UNCITED], policy, 6.0) for i in range(2)]
    data = [trace.to_dict() for trace in traces]

    (row,) = aggregate_guardrails(data)
    assert row.rule == "policy"
    assert row.blocks_by_rule == {"policy:always-cite-sources": 4}
    # Each failing request is checked twice: the first answer, then the corrected one.
    assert (row.evaluations, row.blocks, row.retries) == (12, 4, 2)
    assert row.block_rate == pytest.approx(4 / 12)
    assert (row.runs, row.runs_blocked) == (10, 2)
    assert row.run_block_rate == pytest.approx(0.2)
    assert row.latency_impact_s == pytest.approx(6.0 - 2.0)
    by_run = {run["run_id"]: run for run in trend(data)}
    assert (by_run["bad-0"]["blocks"], by_run["bad-0"]["evaluations"]) == (2, 2)
    assert by_run["bad-0"]["block_rate"] == 1.0


def test_a_guard_that_blocks_every_check_reports_a_full_block_rate() -> None:
    malformed = Answer("text", [{"title": "no other keys"}])
    data = _gateway_run("schema", [malformed, malformed], SchemaGuard(), 1.0).to_dict()
    (row,) = aggregate_guardrails([data])
    assert (row.rule, row.evaluations, row.blocks, row.retries) == ("schema", 2, 2, 1)
    assert row.block_rate == row.run_block_rate == 1.0


def test_decisions_without_a_guard_name_fall_back_to_the_rule_prefix() -> None:
    trace = Trace(run_id="older")
    trace.record_decision("gateway.output", "allow", rule="policy")
    trace.record_decision("gateway.output", "block", rule="policy:always-cite-sources")
    (row,) = aggregate_guardrails([trace.to_dict()])
    assert (row.rule, row.evaluations, row.blocks) == ("policy", 2, 1)


_SKIPPED_FILES = {
    "not-json": b"{",
    "not-utf8": b"\xff\xfe{",
    "list": b"[]",
    "number": b"3",
    "null": b"null",
    "no-run-id": b'{"decisions": []}',
    "bad-run-id": b'{"run_id": 7}',
}
_PII_BLOCK = b'{"kind": "gateway.input", "rule": "pii", "outcome": "block"}'
_USED_FILES = {
    "decisions-null": b'{"run_id": "x", "decisions": null}',
    "decisions-number": b'{"run_id": "x", "decisions": 3}',
    "decisions-mixed": b'{"run_id": "x", "decisions": [null, "y", {"kind": 1}]}',
    "outcome-list": b'{"run_id": "x", "decisions": [{"kind": "gateway.input", "outcome": ["a"]}]}',
    "totals-null": b'{"run_id": "x", "decisions": [' + _PII_BLOCK + b'], "totals": null}',
}


@pytest.mark.parametrize("name", [*_SKIPPED_FILES, *_USED_FILES])
def test_malformed_files_never_crash_the_report_or_hide_good_runs(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    for trace in _runs():
        save_trace(trace, runs_dir=runs_dir)
    (runs_dir / "x.json").write_bytes({**_SKIPPED_FILES, **_USED_FILES}[name])
    out_json, out_html = tmp_path / "report.json", tmp_path / "report.html"
    write_report(runs_dir, out_json, out_html)

    report = json.loads(out_json.read_text(encoding="utf-8"))
    skipped = name in _SKIPPED_FILES
    assert report["runs"] == len(report["trend"]) == (2 if skipped else 3)
    assert report["skipped_files"] == int(skipped)
    assert ("skipped 1 unusable file" in capsys.readouterr().out) is skipped
    rows = {row["rule"]: row for row in report["rules"]}
    assert rows["injection"]["evaluations"] == 2
    assert rows["pii"]["blocks"] == (3 if name == "totals-null" else 2)
