"""Provider-scoped eval baselines with real ledger and fingerprint round trips."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from ballast.core.config import ModelRegistry, Settings
from ballast.core.providers import create_registry
from ballast.eval import gate
from ballast.eval.fingerprint import run_metadata
from ballast.eval.ledger import append_entry, read_history

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAD_SHORT = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=REPO_ROOT,
    capture_output=True,
    text=True,
    check=True,
).stdout.strip()
PROVIDER_ENV = "BALLAST_EVAL_GATE_PROVIDER"
PR46_MERGE = "b1c38aae55806a354bb2795bfe495434be9b7a31"
MISSING = object()

_THRESHOLDS = {
    "hallucination_rate_max": 0.05,
    "refusal_correctness_min": 0.90,
    "latency_p95_regress_frac": 0.20,
    "injection_block_rate_min": 0.95,
    "context_precision_min": 0.77,
    "judge_agreement_min": 0.80,
    "citation_support_precision_min": 0.50,
}


@pytest.fixture(autouse=True)
def _clear_gate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        gate.STALE_OVERRIDE_ENV,
        PROVIDER_ENV,
        gate.MAX_BEHIND_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def _metrics(**overrides: object) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "hallucination_rate": 0.0,
        "refusal_accuracy": 1.0,
        "injection_block_rate": 1.0,
        "faithfulness_mean": 0.90,
        "answer_relevancy_mean": 0.90,
        "context_precision_mean": 0.82,
        "context_recall_mean": 0.90,
        "judge_agreement": 0.90,
        "citation_support_precision_mean": 0.90,
        "citation_support_recall_mean": 0.90,
        "p95_latency_s": 1.0,
        "mean_cost_usd": 0.01,
        "failed_cases": 0.0,
        "over_refused": 0.0,
        "under_refused": 0.0,
        "p50_latency_s": 1.0,
        "total_cost_usd": 0.5,
    }
    metrics.update(overrides)
    return metrics


def _settings_for_provider(provider: object) -> Settings:
    ambient = Settings()
    target = (
        provider.strip().lower()
        if isinstance(provider, str) and provider.strip()
        else ambient.llm_provider
    )
    if ambient.llm_provider != target:
        return ambient.model_copy(update={"llm_provider": target})
    return ambient


def _metadata(provider: object = "anthropic") -> dict[str, Any]:
    s = _settings_for_provider(provider)
    target = str(s.llm_provider)
    registry = create_registry(s) if target in {"anthropic", "openai"} else ModelRegistry()
    metadata = run_metadata(
        s,
        registry,
        provider=provider if isinstance(provider, str) and provider else None,
    )
    if provider is MISSING:
        del metadata["provider"]
    else:
        metadata["provider"] = provider
    return metadata


def _ledger_path(tmp_path: Path) -> Path:
    path = tmp_path / "history.jsonl"
    assert path.is_relative_to(tmp_path)
    return path


def _append_row(
    tmp_path: Path,
    metrics: object,
    *,
    metadata: dict[str, object] | None = None,
    n: object = 89,
    intervals: object = None,
    sha: str = HEAD_SHORT,
    timestamp: str = "2026-12-30T00:00:00+00:00",
) -> dict[str, object]:
    path = _ledger_path(tmp_path)
    return append_entry(
        cast(Any, metrics),
        path=path,
        sha=sha,
        timestamp=timestamp,
        intervals=cast(Any, intervals),
        n=cast(Any, n),
        metadata=metadata,
    )


def _append_v2(
    tmp_path: Path,
    provider: object = "anthropic",
    *,
    metrics: object = None,
    n: object = 89,
    intervals: object = None,
    sha: str = HEAD_SHORT,
    timestamp: str = "2026-12-30T00:00:00+00:00",
    fingerprint: str | None = None,
    metadata_changes: dict[str, object] | None = None,
) -> dict[str, object]:
    metadata = _metadata(provider)
    if fingerprint is not None:
        metadata["behavior_fingerprint"] = fingerprint
    if metadata_changes:
        metadata.update(metadata_changes)
    return _append_row(
        tmp_path,
        _metrics() if metrics is None else metrics,
        metadata=metadata,
        n=n,
        intervals=intervals,
        sha=sha,
        timestamp=timestamp,
    )


def _append_legacy(
    tmp_path: Path,
    *,
    provider: object = MISSING,
    metrics: object = None,
    n: object = 89,
    sha: str,
) -> dict[str, object]:
    metadata = None if provider is MISSING else {"provider": provider}
    return _append_row(
        tmp_path,
        _metrics() if metrics is None else metrics,
        metadata=metadata,
        n=n,
        sha=sha,
    )


def _wire_real_history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = _ledger_path(tmp_path)
    monkeypatch.setattr(gate, "read_history", lambda: read_history(path))
    return path


def _real_legacy_row(short_sha: str) -> dict[str, Any]:
    raw = (REPO_ROOT / "eval" / "history.jsonl").read_text(encoding="utf-8")
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("sha") == short_sha:
                return row
    raise AssertionError(f"historical row not found for short sha {short_sha}")


@pytest.mark.parametrize("sha", ["7059b34", "f9a27d8", "5550495", "a14a51c"])
def test_documented_legacy_rows_attribute_to_claude(sha: str) -> None:
    row = _real_legacy_row(sha)
    provider, reason = gate.attribute_entry_provider(row)

    assert provider == "anthropic"
    assert "documented historical Claude row attribution" in reason


def test_provenance_map_cites_public_snapshot_and_pr46() -> None:
    provenance = gate.KNOWN_LEGACY_ROW_SHA256

    assert len(provenance) == 4
    assert all(
        isinstance(key, str) and len(key) == 64 and isinstance(val, str) and val
        for key, val in provenance.items()
    )
    joined = "\n".join(provenance.values())
    assert "c4229e8" in joined
    assert "ClaudeClient" in joined
    assert "PR #46" in joined
    assert "default Claude" in joined


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [("openai", "openai"), ("gemini", "gemini"), ("anthropic", "anthropic"), ("OpenAI", "openai")],
)
def test_explicit_v2_provider_is_normalized(recorded: str, expected: str) -> None:
    entry = {"schema_version": 2, "behavior_fingerprint": "fp", "provider": recorded}

    provider, reason = gate.attribute_entry_provider(entry)

    assert provider == expected
    assert reason == "explicit provider metadata"


def test_explicit_provider_on_legacy_row_wins_over_fallback() -> None:
    provider, reason = gate.attribute_entry_provider(
        {"sha": "legacy-unmapped", "provider": "openai", "metrics": {}}
    )

    assert provider == "openai"
    assert reason == "explicit provider metadata"


@pytest.mark.parametrize(
    "entry",
    [
        {"sha": "legacy-unmapped", "metrics": {}},
        {"sha": "7059b34", "schema_version": 2, "behavior_fingerprint": "fp"},
        {"sha": "7059b34", "metrics": {}},
        {"sha": "a14a51c", "metrics": {}},
        {"sha": "7059b34" + "a" * 33, "metrics": {}},
        {"sha": "a14a51c8a81e9054178b82c93e09746303292b4e", "metrics": {}},
    ],
)
def test_absent_provider_uses_explicit_default_fallback(entry: dict[str, object]) -> None:
    """Only exact hash-matched historical rows get default fallback when provider is absent."""
    provider, reason = gate.attribute_entry_provider(entry)
    assert provider is None
    assert "missing provider metadata" in reason

    for short_sha in ("7059b34", "f9a27d8", "5550495", "a14a51c"):
        real_provider, real_reason = gate.attribute_entry_provider(_real_legacy_row(short_sha))
        assert real_provider == "anthropic"
        assert "documented historical Claude row attribution" in real_reason


@pytest.mark.parametrize(
    "recorded",
    [None, 123, True, ["openai"], {}, "", "   ", "bad provider!", "openai/evil"],
)
def test_malformed_provider_is_never_attributed(recorded: object) -> None:
    provider, reason = gate.attribute_entry_provider(
        {"sha": "bad-provider", "provider": recorded, "metrics": {}}
    )

    assert provider is None
    assert "malformed" in reason


def test_v2_predicate_matches_schema_and_fingerprint_rules() -> None:
    assert gate.is_v2_entry({"schema_version": 2})
    assert gate.is_v2_entry({"behavior_fingerprint": "fp"})
    assert not gate.is_v2_entry({"schema_version": "2"})
    assert not gate.is_v2_entry({"schema_version": True})


def test_requested_provider_precedence_and_normalization() -> None:
    assert gate.resolve_requested_provider(None, {}) == ("anthropic", "default")
    assert gate.resolve_requested_provider(None, {PROVIDER_ENV: " OpenAI "}) == (
        "openai",
        "env BALLAST_EVAL_GATE_PROVIDER",
    )
    assert gate.resolve_requested_provider(" Gemini ", {PROVIDER_ENV: "openai"}) == (
        "gemini",
        "cli --provider",
    )


def test_mixed_provider_sequence_uses_only_matching_rows_and_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    for provider, context_precision in (
        ("anthropic", 0.80),
        ("openai", 0.80),
        ("gemini", 0.80),
        ("anthropic", 0.82),
        ("openai", 0.86),
        ("gemini", 0.84),
        ("openai", 0.75),
    ):
        _append_v2(
            tmp_path,
            provider,
            metrics=_metrics(context_precision_mean=context_precision),
        )

    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "selected latest result for provider anthropic" in out
    assert "ledger index 3 of 7" in out

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "ledger index 6 of 7" in out
    assert "context_precision_mean 0.750 below context_precision_min 0.770" in out
    assert "context_precision_mean dropped 0.860 -> 0.750" in out

    assert gate.main(["--provider", "gemini"]) == 0
    out = capsys.readouterr().out
    assert "ledger index 5 of 7" in out

    monkeypatch.setenv(PROVIDER_ENV, "openai")
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "source: env BALLAST_EVAL_GATE_PROVIDER" in out
    assert "ledger index 6 of 7" in out

    assert gate.main(["--provider", "gemini"]) == 0
    out = capsys.readouterr().out
    assert "source: cli --provider" in out
    assert "ledger index 5 of 7" in out

    monkeypatch.delenv(PROVIDER_ENV)
    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "source: default" in out
    assert "ledger index 3 of 7" in out


def test_newer_other_provider_never_replaces_default_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", metrics=_metrics(context_precision_mean=0.85))
    _append_v2(tmp_path, "openai", metrics=_metrics(context_precision_mean=0.70))

    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "ledger index 0 of 2" in out
    assert "context_precision_mean 0.700" not in out

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "ledger index 1 of 2" in out
    assert "context_precision_mean 0.700 below context_precision_min 0.770" in out


def test_failed_current_run_is_not_concealed_by_green_or_other_provider_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", metrics=_metrics(context_precision_mean=0.85))
    _append_v2(tmp_path, "anthropic", metrics=_metrics(failed_cases=2.0))
    _append_v2(tmp_path, "openai", metrics=_metrics(context_precision_mean=0.84))

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "ledger index 1 of 3" in out
    assert "2 case(s) failed to run" in out


def test_provider_baseline_skips_failed_intermediate_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "openai", metrics=_metrics(faithfulness_mean=1.0))
    _append_v2(
        tmp_path,
        "openai",
        metrics=_metrics(faithfulness_mean=0.1, context_precision_mean=0.5, failed_cases=5.0),
    )
    _append_v2(tmp_path, "openai", metrics=_metrics(faithfulness_mean=0.6))

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "ledger index 2 of 3" in out
    assert "faithfulness_mean dropped 1.000 -> 0.600" in out
    assert "case(s) failed" not in out


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_no_matching_provider_result_is_an_explicit_failure(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")

    assert gate.main(["--provider", provider]) == 1
    out = capsys.readouterr().out
    assert f"no matching ledger result found for requested provider '{provider}'" in out
    assert "eval gate PASSED" not in out


def test_empty_ledger_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    path.write_bytes(b"")

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "no matching ledger result found for requested provider 'anthropic'" in out
    assert "ledger empty or unreadable" in out
    assert "no history yet, skipping" not in out
    assert "Traceback" not in out and "eval gate PASSED" not in out


@pytest.mark.parametrize(
    ("argv", "environment"),
    [(["--provider", "bad provider!"], None), ([], "???")],
)
def test_invalid_requested_provider_fails_cleanly(
    argv: list[str],
    environment: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if environment is not None:
        monkeypatch.setenv(PROVIDER_ENV, environment)

    assert gate.main(argv) == 1
    assert "invalid requested provider" in capsys.readouterr().out


def test_first_provider_run_enforces_freshness_and_absolute_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", metrics=_metrics(context_precision_mean=0.95))
    _append_v2(tmp_path, "anthropic", metrics=_metrics(context_precision_mean=0.96))
    _append_v2(tmp_path, "openai", metrics=_metrics(context_precision_mean=0.80))

    assert gate.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "no preceding complete comparable run for provider openai" in out
    assert "behavior fingerprint matches current checkout" in out
    assert "eval gate PASSED" in out


def test_first_provider_run_still_enforces_absolute_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")
    _append_v2(tmp_path, "openai", metrics=_metrics(context_precision_mean=0.76))

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "no preceding complete comparable run for provider openai" in out
    assert "context_precision_mean 0.760 below context_precision_min 0.770" in out


def test_first_provider_run_still_requires_v2_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")
    metrics = _metrics()
    del metrics["judge_agreement"]
    _append_v2(tmp_path, "openai", metrics=metrics)

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "no preceding complete comparable run for provider openai" in out
    assert "schema v2 eval entry is missing required metric judge_agreement" in out


def test_first_provider_run_still_enforces_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")
    _append_v2(tmp_path, "openai", fingerprint="0" * 64)

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "no preceding complete comparable run for provider openai" in out
    assert "EVAL GATE STALENESS WARNING" in out
    assert "EVAL GATE FAILED: metrics pass but the ledger entry is stale" in out
    assert "  - " not in out


@pytest.mark.parametrize("recorded", [None, 123, True, "", "   ", "bad provider!"])
def test_malformed_provider_round_trip_is_skipped_and_fails_closed(
    recorded: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, recorded)
    [entry] = read_history(path)

    provider, reason = gate.attribute_entry_provider(entry)
    assert provider is None
    assert "malformed" in reason
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "malformed provider metadata" in out
    assert "no matching ledger result found for requested provider 'anthropic'" in out


def test_malformed_rows_after_valid_claude_row_never_hijack_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Changed behavior: malformed later rows now fail the gate instead of being skipped."""
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")
    for recorded in (None, 123, True, "", "bad provider!"):
        _append_v2(tmp_path, recorded)

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "ledger index 0 of 6" in out
    assert "refusing to skip 5 later ledger row(s)" in out
    assert "unreadable provider attribution" in out
    assert "malformed provider metadata" in out
    assert "unattributable malformed rows skipped" not in out
    assert "eval gate PASSED" not in out

    assert gate.main(["--provider", "openai"]) == 1
    assert "no matching ledger result" in capsys.readouterr().out


def test_v2_missing_provider_round_trip_uses_only_default_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Changed behavior: non-historical v2 rows missing provider are unreadable, never defaulted."""
    path = _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, MISSING)
    [entry] = read_history(path)
    assert "provider" not in entry

    provider, reason = gate.attribute_entry_provider(entry)
    assert provider is None
    assert "missing provider metadata" in reason
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "missing provider metadata" in out
    assert "no matching ledger result found for requested provider 'anthropic'" in out

    assert gate.main(["--provider", "openai"]) == 1
    assert "no matching ledger result" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"context_precision_mean": "high"}, "context_precision_mean must be a finite number"),
        ({"hallucination_rate": None}, "hallucination_rate missing or non-numeric in metrics"),
        ({"hallucination_rate": "x"}, "hallucination_rate missing or non-numeric in metrics"),
        ({"refusal_accuracy": True}, "refusal_accuracy missing or non-numeric in metrics"),
    ],
)
def test_malformed_selected_metrics_fail_without_raising(
    override: dict[str, object],
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", metrics=_metrics(**override))

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "EVAL GATE FAILED" in out
    assert expected in out


def test_non_object_metrics_fail_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", metrics=["not", "an", "object"])

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "metrics missing or not an object" in out


@pytest.mark.parametrize("recorded_n", [True, "89", -1, 0])
def test_malformed_n_fails_without_raising(
    recorded_n: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", n=recorded_n)

    assert gate.main() == 1
    assert "n must be a positive integer" in capsys.readouterr().out


@pytest.mark.parametrize("schema_version", ["2", True])
def test_malformed_schema_version_fails_without_raising(
    schema_version: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(
        tmp_path,
        "anthropic",
        metadata_changes={"schema_version": schema_version},
    )

    assert gate.main() == 1
    assert "schema_version metadata must be an integer" in capsys.readouterr().out


def test_malformed_intervals_fail_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", intervals="not-an-object")

    assert gate.main() == 1
    assert "intervals metadata must be an object" in capsys.readouterr().out


def _historical_ledger_bytes() -> bytes:
    current = (REPO_ROOT / "eval" / "history.jsonl").read_bytes()
    if b'"sha": "a14a51c"' in current:
        return current
    completed = subprocess.run(
        ["git", "show", f"{PR46_MERGE}:eval/history.jsonl"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    return completed.stdout


def _historical_first_four_bytes() -> bytes:
    lines = [line for line in _historical_ledger_bytes().splitlines() if line.strip()]
    return b"\n".join(lines[:4]) + b"\n"


def test_historical_legacy_ledger_preserves_claude_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    path.write_bytes(_historical_first_four_bytes())
    rows = read_history(path)
    assert len(rows[:4]) == 4 and len(rows) == 4
    assert [row["sha"] for row in rows[:4]] == ["7059b34", "f9a27d8", "5550495", "a14a51c"]
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 1)

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "selected latest result for provider anthropic: sha a14a51c" in out
    assert "documented historical Claude row attribution" in out
    assert "context_precision_mean 0.764 below context_precision_min 0.770" in out
    assert "context_precision_mean dropped 0.853 -> 0.764" in out
    assert "schema v2 eval entry is missing required metric judge_agreement" not in out

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "no matching ledger result found for requested provider 'openai'" in out


def test_historical_ledger_plus_fifth_v2_row_keeps_legacy_and_gate_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base_four = _historical_first_four_bytes()
    good_fifth_metrics = _metrics(
        faithfulness_mean=1.0,
        answer_relevancy_mean=1.0,
        context_precision_mean=0.85,
        context_recall_mean=0.97,
        hallucination_rate=0.0,
        refusal_accuracy=1.0,
        p95_latency_s=5.0,
        mean_cost_usd=0.003,
    )
    meta = _metadata("anthropic")
    extra = json.dumps(
        {
            **meta,
            "sha": "b7b7b7b",
            "timestamp": "2027-01-02T00:00:00+00:00",
            "metrics": good_fifth_metrics,
            "intervals": {},
            "n": 89,
        }
    ).encode("utf-8")
    five_bytes = base_four + extra + b"\n"

    # Even if the live helper source ever grew a fifth line, the fixed slice stays four rows.
    monkeypatch.setattr(sys.modules[__name__], "_historical_ledger_bytes", lambda: five_bytes)
    assert _historical_first_four_bytes() == base_four
    fixed_path = tmp_path / "fixed-four.jsonl"
    fixed_path.write_bytes(_historical_first_four_bytes())
    assert len(read_history(fixed_path)) == 4

    monkeypatch.setattr(gate, "read_history", lambda: read_history(tmp_path / "five.jsonl"))
    live_five = tmp_path / "five.jsonl"
    live_five.write_bytes(five_bytes)
    assert len(read_history(live_five)) == 5
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "selected latest result for provider anthropic: sha b7b7b7b" in out
    assert "ledger index 4 of 5" in out
    assert "eval gate PASSED" in out

    # Gate still enforces thresholds on an appended fifth row when it breaches a floor.
    bad_fifth = dict(
        json.loads(live_five.read_text(encoding="utf-8").splitlines()[-1]),
        metrics=_metrics(context_precision_mean=0.70, p95_latency_s=5.0, mean_cost_usd=0.003),
    )
    live_five.write_text(
        "\n".join(live_five.read_text(encoding="utf-8").splitlines()[:4])
        + "\n"
        + json.dumps(bad_fifth)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "context_precision_mean 0.700 below context_precision_min 0.770" in out


def test_unknown_legacy_row_never_enters_openai_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_legacy(
        tmp_path,
        sha="legacy-unmapped",
        metrics=_metrics(context_precision_mean=0.10),
    )
    _append_v2(tmp_path, "openai", metrics=_metrics(context_precision_mean=0.85))
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    assert gate.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "ledger index 1 of 2" in out
    assert "no preceding complete comparable run for provider openai" in out

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "selected latest result for provider anthropic: sha legacy-unmapped" not in out
    assert "missing provider metadata" in out
    assert "no matching ledger result found for requested provider 'anthropic'" in out


def test_unknown_legacy_row_with_explicit_openai_provider_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(
        tmp_path,
        "openai",
        sha="legacy-unmapped",
        metrics=_metrics(context_precision_mean=0.85),
    )
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 0)

    assert gate.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "selected latest result for provider openai: sha legacy-unmapped" in out
    assert "explicit provider metadata" in out


def test_workload_change_drops_latency_until_matching_provider_workload_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "openai", n=89, metrics=_metrics(p95_latency_s=5.0))
    _append_v2(tmp_path, "openai", n=100, metrics=_metrics(p95_latency_s=50.0))

    assert gate.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "latency/cost baseline skipped" in out
    assert "p95 latency" not in out

    _append_v2(tmp_path, "openai", n=100, metrics=_metrics(p95_latency_s=61.0))

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "p95 latency 61.00s regressed beyond 60.00s" in out


@pytest.mark.parametrize("recorded_n", [True, "89", 0, -1])
def test_baseline_rejects_malformed_latest_workload_count(recorded_n: object) -> None:
    latest = {"n": recorded_n, "metrics": {}}
    previous = {"n": 1, "metrics": {"p95_latency_s": 5.0, "faithfulness_mean": 0.9}}

    prev, note = gate.baseline_for_comparison(
        cast(dict[str, object], latest), cast(dict[str, object], previous)
    )

    assert prev == {"faithfulness_mean": 0.9}
    assert note is not None and "latency/cost baseline skipped" in note


def test_real_appends_are_append_only_and_leave_repo_ledger_unchanged(tmp_path: Path) -> None:
    repo_ledger = REPO_ROOT / "eval" / "history.jsonl"
    before_repo = repo_ledger.read_bytes()
    path = _ledger_path(tmp_path)
    snapshots = []
    for provider in ("anthropic", "openai", "gemini"):
        _append_v2(tmp_path, provider)
        snapshots.append(path.read_bytes())

    assert snapshots[1].startswith(snapshots[0])
    assert snapshots[2].startswith(snapshots[1])
    assert [len(snapshot.splitlines()) for snapshot in snapshots] == [1, 2, 3]
    assert repo_ledger.read_bytes() == before_repo


def test_latest_selection_uses_ledger_order_not_timestamp_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "openai", timestamp="2026-12-31T00:00:00+00:00")
    _append_v2(tmp_path, "openai", timestamp="2026-01-01T00:00:00+00:00")

    assert gate.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "ledger index 1 of 2" in out


def test_non_object_ledger_rows_are_reported_and_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    path.write_text('["not", "an", "object"]\n', encoding="utf-8", newline="\n")
    _append_v2(tmp_path, "anthropic")

    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "entry is not an object" in out
    assert "ledger index 1 of 2" in out


def test_check_gate_rejects_non_object_metrics() -> None:
    assert gate.check_gate(cast(Any, None), _THRESHOLDS) == ["metrics missing or not an object"]
    assert gate.check_gate(cast(Any, []), _THRESHOLDS) == ["metrics missing or not an object"]


@pytest.mark.parametrize("failed_cases", [None, "2", True, float("nan"), float("inf")])
def test_check_gate_rejects_non_numeric_failed_cases(failed_cases: object) -> None:
    failures = gate.check_gate(_metrics(failed_cases=failed_cases), _THRESHOLDS)

    assert failures == ["failed_cases must be a finite number"]


def test_check_gate_rejects_negative_failed_cases() -> None:
    assert gate.check_gate(_metrics(failed_cases=-1), _THRESHOLDS) == ["failed_cases must be >= 0"]


@pytest.mark.parametrize("metric", ["hallucination_rate", "refusal_accuracy"])
@pytest.mark.parametrize("value", [None, "1", True, float("nan")])
def test_check_gate_rejects_missing_or_non_numeric_required_metrics(
    metric: str, value: object
) -> None:
    failures = gate.check_gate(_metrics(**{metric: value}), _THRESHOLDS)

    assert f"{metric} missing or non-numeric in metrics" in failures


@pytest.mark.parametrize(
    "metric",
    [
        "injection_block_rate",
        "context_precision_mean",
        "judge_agreement",
        "citation_support_precision_mean",
    ],
)
def test_check_gate_rejects_non_numeric_optional_metrics(metric: str) -> None:
    failures = gate.check_gate(_metrics(**{metric: "high"}), _THRESHOLDS)

    assert f"{metric} must be a finite number when present" in failures


def test_check_gate_skips_malformed_latency_values_without_raising() -> None:
    failures = gate.check_gate(
        _metrics(p95_latency_s="fast"),
        _THRESHOLDS,
        previous=cast(dict[str, float], {"p95_latency_s": "slow"}),
    )

    assert failures == []
    assert gate.check_gate(_metrics(), _THRESHOLDS, previous={"p95_latency_s": 2.0}) == []


@pytest.mark.parametrize(
    "bad_interval",
    [
        "bad",
        [0.1],
        [0.1, None],
        ["x", "y"],
        [0.0, 0.1, 0.2],
        [True, 0.2],
        [float("nan"), 0.2],
        None,
    ],
)
@pytest.mark.parametrize("allow_stale", [False, True])
def test_nested_malformed_intervals_fail_cleanly_without_override_bypass(
    bad_interval: object,
    allow_stale: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "openai", metrics=_metrics(faithfulness_mean=1.0))
    mixed: dict[str, object] = {"p95_latency_s": [0.9, 1.1], "faithfulness_mean": bad_interval}
    _append_v2(
        tmp_path,
        "openai",
        metrics=_metrics(faithfulness_mean=0.6),
        intervals=mixed,
    )
    if allow_stale:
        monkeypatch.setenv(gate.STALE_OVERRIDE_ENV, "1")

    assert gate.main(["--provider", "openai"]) == 1
    out = capsys.readouterr().out
    assert "intervals metadata" in out
    assert "Traceback" not in out
    assert "eval gate PASSED" not in out


def test_malformed_interval_for_untracked_metric_still_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic", intervals={"untracked_metric": [0.1, 0.2, 0.3]})

    assert gate.main() == 1
    assert "intervals metadata" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["missing", "none", "empty", "blank", "int"])
@pytest.mark.parametrize("allow_stale", [False, True])
def test_schema_v2_requires_nonempty_string_behavior_fingerprint(
    mode: str,
    allow_stale: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _wire_real_history(monkeypatch, tmp_path)
    metadata = _metadata("anthropic")
    metadata["schema_version"] = 2
    if mode == "missing":
        metadata.pop("behavior_fingerprint", None)
    elif mode == "none":
        metadata["behavior_fingerprint"] = None
    elif mode == "empty":
        metadata["behavior_fingerprint"] = ""
    elif mode == "blank":
        metadata["behavior_fingerprint"] = "   "
    else:
        metadata["behavior_fingerprint"] = 12345
    _append_row(tmp_path, _metrics(), metadata=metadata)
    if allow_stale:
        monkeypatch.setenv(gate.STALE_OVERRIDE_ENV, "1")

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "behavior_fingerprint must be a non-empty string" in out
    assert "eval gate PASSED" not in out


def test_legacy_entry_without_behavior_fingerprint_still_uses_legacy_staleness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    real_row = _real_legacy_row("7059b34")
    path.write_text(json.dumps(real_row) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(gate, "commits_behind", lambda sha: 1)

    assert gate.main() == 0
    out = capsys.readouterr().out
    assert "behavior_fingerprint must be a non-empty string" not in out
    assert "eval gate PASSED" in out

    # A synthetic row borrowing the same historical short SHA is non-historical and fails.
    for bad_sha in ("7059b34", HEAD_SHORT):
        path.write_text(
            json.dumps({"sha": bad_sha, "metrics": _metrics(), "provider": "anthropic"}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        assert gate.main() == 1
        out = capsys.readouterr().out
        assert "schema_version" in out and "behavior_fingerprint" in out
        assert "eval gate PASSED" not in out


def test_truncated_jsonl_ledger_fails_with_explicit_unreadable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _wire_real_history(monkeypatch, tmp_path)
    _append_v2(tmp_path, "anthropic")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"sha": "truncated"\n')

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "no matching ledger result" in out
    assert "ledger empty or unreadable" in out
    assert "eval gate PASSED" not in out


def test_unreadable_ledger_oserror_fails_with_explicit_unreadable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _raise_oserror() -> list[dict[str, object]]:
        raise OSError("simulated unreadable ledger")

    monkeypatch.setattr(gate, "read_history", _raise_oserror)

    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "no matching ledger result" in out
    assert "ledger empty or unreadable" in out
