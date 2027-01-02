"""OBS-4: per-rule gateway outcomes and run latency from locally persisted traces."""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from ballast.obs.store import default_runs_dir
from ballast.obs.usage import load_runs

_BLOCKS = {"block", "blocked"}
_MODIFICATIONS = {"modify", "modified", "redacted"}
_METHOD = (
    "Only decisions with kind starting with gateway. are included. Rows are grouped by the guard "
    "that decided (decision.hook), so its passes and blocks share one row; blocks_by_rule splits "
    "the blocks by decision.rule. Decisions with no guard name use the rule up to the first colon. "
    "Block rate is blocks divided by checks. A retry is not a check, but checking the corrected "
    "answer is, so a request that fails twice counts as two checks and two blocks. Run block rate "
    "is the share of runs with at least one block. Latency is totals.latency_s, "
    "counted once per run evaluating each rule, and once per blocked run for the blocked mean. "
    "Latency impact is blocked mean minus overall mean, not causal hook overhead. "
    "Missing latency is not zero. A run with no evaluations has a null block rate."
)
_ORDER = (
    "Saved runs are ordered by trace file modification time, then run_id. "
    "Traces persist no timestamp and UUID run IDs do not encode chronology; copying or touching "
    "files can change this order. In-memory traces without timestamps are ordered by run_id."
)


@dataclass(frozen=True)
class RuleStats:
    rule: str
    evaluations: int
    blocks: int
    blocks_by_rule: dict[str, int]
    modifications: int
    retries: int
    block_rate: float
    runs: int
    runs_blocked: int
    run_block_rate: float
    mean_latency_s_when_blocked: float | None
    mean_latency_s_overall: float | None
    latency_impact_s: float | None
    note: str | None = None


@dataclass(frozen=True)
class _Outcome:
    guard: str
    rule: str
    action: str


def _usable(traces: Sequence[Any]) -> list[dict[str, Any]]:
    """Keep saved runs; other JSON (a list, no run_id) cannot be reported on."""
    return [t for t in traces if isinstance(t, dict) and isinstance(t.get("run_id"), str)]


def _gateway_outcomes(trace: dict[str, Any]) -> list[_Outcome]:
    decisions = trace.get("decisions")
    outcomes = []
    for decision in decisions if isinstance(decisions, list) else []:
        if isinstance(decision, dict) and str(decision.get("kind", "")).startswith("gateway."):
            rule = str(decision.get("rule", ""))
            guard = str(decision.get("hook") or rule.partition(":")[0])
            outcomes.append(_Outcome(guard, rule, str(decision.get("outcome", ""))))
    return outcomes


def _latency(trace: dict[str, Any]) -> float | None:
    totals = trace.get("totals")
    value = totals.get("latency_s") if isinstance(totals, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    latency = float(value)
    return latency if math.isfinite(latency) and latency >= 0 else None


def aggregate_guardrails(traces: list[dict[str, Any]]) -> list[RuleStats]:
    """Aggregate checks by guard; repeated decisions do not reweight run latency."""
    outcomes: dict[str, list[_Outcome]] = defaultdict(list)
    runs: Counter[str] = Counter()
    runs_blocked: Counter[str] = Counter()
    overall_latencies: dict[str, list[float]] = defaultdict(list)
    blocked_latencies: dict[str, list[float]] = defaultdict(list)
    for trace in _usable(traces):
        run_outcomes: dict[str, list[_Outcome]] = defaultdict(list)
        for outcome in _gateway_outcomes(trace):
            run_outcomes[outcome.guard].append(outcome)
        latency = _latency(trace)
        for rule, decided in run_outcomes.items():
            outcomes[rule].extend(decided)
            blocked_run = any(outcome.action in _BLOCKS for outcome in decided)
            runs[rule] += 1
            runs_blocked[rule] += blocked_run
            if latency is not None:
                overall_latencies[rule].append(latency)
                if blocked_run:
                    blocked_latencies[rule].append(latency)

    stats = []
    for rule, decided in outcomes.items():
        actions = [outcome.action for outcome in decided]
        retries = actions.count("retry")
        evaluations = len(actions) - retries
        blocks_by_rule = Counter(o.rule for o in decided if o.action in _BLOCKS)
        blocks = blocks_by_rule.total()
        overall = fmean(overall_latencies[rule]) if overall_latencies[rule] else None
        blocked = fmean(blocked_latencies[rule]) if blocked_latencies[rule] else None
        stats.append(
            RuleStats(
                rule=rule,
                evaluations=evaluations,
                blocks=blocks,
                blocks_by_rule=dict(sorted(blocks_by_rule.items())),
                modifications=sum(action in _MODIFICATIONS for action in actions),
                retries=retries,
                block_rate=blocks / evaluations if evaluations else 0.0,
                runs=runs[rule],
                runs_blocked=runs_blocked[rule],
                run_block_rate=runs_blocked[rule] / runs[rule],
                mean_latency_s_when_blocked=blocked,
                mean_latency_s_overall=overall,
                latency_impact_s=blocked - overall
                if blocked is not None and overall is not None
                else None,
                note=None if evaluations else "no evaluations; block_rate defaults to 0.0",
            )
        )
    return sorted(stats, key=lambda row: (-row.blocks, row.rule))


def trend(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order by supplied ISO timestamp, or run ID when no timestamp is available."""
    rows = []
    for trace in sorted(
        _usable(traces), key=lambda row: (str(row.get("timestamp", row["run_id"])), row["run_id"])
    ):
        checks = [outcome for outcome in _gateway_outcomes(trace) if outcome.action != "retry"]
        evaluations = len(checks)
        blocks = sum(outcome.action in _BLOCKS for outcome in checks)
        rows.append(
            {
                "run_id": trace["run_id"],
                "blocks": blocks,
                "evaluations": evaluations,
                "block_rate": blocks / evaluations if evaluations else None,
            }
        )
    return rows


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _note(stats: list[RuleStats], runs: int) -> str | None:
    if not runs:
        return "no runs found"
    if not stats:
        return f"no gateway decisions found in {runs} runs"
    return None


def render_html(stats: list[RuleStats], trend_rows: list[dict[str, Any]]) -> str:
    """Render standalone tables with escaped text and explicit missing-value labels."""
    rule_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row.rule)}</td><td>{row.evaluations}</td><td>{row.blocks}</td>"
        f"<td>{html.escape(', '.join(f'{k}: {v}' for k, v in row.blocks_by_rule.items()))}</td>"
        f"<td>{row.modifications}</td><td>{row.retries}</td><td>{_number(row.block_rate)}</td>"
        f"<td>{_number(row.run_block_rate)}</td>"
        f"<td>{_number(row.mean_latency_s_when_blocked)}</td>"
        f"<td>{_number(row.mean_latency_s_overall)}</td><td>{_number(row.latency_impact_s)}</td>"
        f"<td>{html.escape(row.note or '')}</td></tr>"
        for row in stats
    )
    run_rows = "".join(
        f"<tr><td>{html.escape(str(row['run_id']))}</td><td>{row['blocks']}</td>"
        f"<td>{row['evaluations']}</td><td>{_number(row['block_rate'])}</td></tr>"
        for row in trend_rows
    )
    note = _note(stats, len(trend_rows)) or f"{len(trend_rows)} runs"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Ballast guardrail analytics</title><style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;color:#0f172a;background:#fff}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0}"
        "th,td{padding:.6rem;text-align:left;border-bottom:1px solid #cbd5e1}"
        "th{background:#f1f5f9}p{max-width:85ch;line-height:1.5}.table{overflow-x:auto}"
        "</style></head><body><h1>Ballast guardrail analytics</h1>"
        f"<p>{html.escape(note)}</p><p>{html.escape(_METHOD)}</p><p>{html.escape(_ORDER)}</p>"
        "<h2>Per rule</h2><div class='table'><table><thead><tr><th>Rule</th>"
        "<th>Checks</th><th>Total blocks</th><th>Blocks by rule</th><th>Modifications</th>"
        "<th>Retries</th><th>Block rate (checks)</th><th>Block rate (runs)</th>"
        "<th>Mean latency when blocked (s)</th><th>Overall mean latency (s)</th>"
        "<th>Latency impact (s)</th><th>Note</th></tr></thead>"
        f"<tbody>{rule_rows}</tbody></table></div><h2>Per run trend</h2>"
        "<div class='table'><table><thead><tr><th>Run ID</th><th>Blocks</th>"
        "<th>Checks</th><th>Block rate</th></tr></thead>"
        f"<tbody>{run_rows}</tbody></table></div></body></html>"
    )


def write_report(runs_dir: Path, out_json: Path, out_html: Path) -> None:
    traces = _usable(load_runs(runs_dir))
    stats = aggregate_guardrails(traces)
    trend_rows = trend(traces)
    # UUID run IDs have no time component. Use the store's file metadata as a proxy.
    saved_times = {path.stem: path.stat().st_mtime_ns for path in runs_dir.glob("*.json")}
    skipped = len(saved_times) - len(traces)
    trend_rows.sort(key=lambda row: (saved_times.get(row["run_id"], 0), row["run_id"]))
    report: dict[str, Any] = {
        "rules": [asdict(row) for row in stats],
        "runs": len(traces),
        "skipped_files": skipped,
        "trend": trend_rows,
        "methodology": _METHOD,
        "run_order": _ORDER,
    }
    note = _note(stats, len(traces))
    if note is not None:
        report["note"] = note
    if not traces:
        report = {"rules": [], "runs": 0, "note": "no runs found"}
        if skipped:
            report["skipped_files"] = skipped
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    out_html.write_text(render_html(stats, trend_rows), encoding="utf-8")
    print(f"wrote {out_json} and {out_html} ({len(traces)} runs, {len(stats)} rules)")
    if note is not None:
        print(note)
    if skipped:
        print(f"skipped {skipped} unusable file{'s' if skipped > 1 else ''} in {runs_dir}")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("obs/guardrail_report.json"))
    parser.add_argument("--out-html", type=Path, default=Path("obs/dashboard_guardrails.html"))
    args = parser.parse_args()
    runs_dir = default_runs_dir() if args.runs is None else args.runs
    write_report(runs_dir, args.out_json, args.out_html)


if __name__ == "__main__":
    main()
