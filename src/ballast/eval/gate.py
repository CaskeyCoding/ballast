"""EVAL-13 local CI gate: thresholds -> exit code. Project 3's "block the merge", run locally.

Contributor checks run on GitHub Actions on pull requests, while `make local-ci` runs this gate
locally as the maintainer gate. It fails the build when the hallucination rate exceeds its ceiling,
refusal correctness drops below its floor, or p95 latency regresses beyond the allowed fraction
versus the previous comparable run. Any case that failed to
run also fails it, and a run with failed cases is never the baseline for a later one.

The current result and its baseline are scoped to the requested provider in ledger order. Explicit
provider metadata wins. Only the four documented historical rows (identified by exact canonical
whole-row SHA-256 hash) use the anthropic fallback when provider is absent; malformed or missing
provider on any other row is unreadable and never assigned to a provider. Later rows after the
selected row with unreadable provider attribution fail the gate rather than being skipped. A
different provider cannot supply the current result or baseline. An empty ledger or a ledger
without the requested provider fails closed with an explicit diagnostic.

The gate also refuses to ride a stale or mismatched result. Only the four hash-matched historical
rows get legacy commit-window freshness (HEAD or within BALLAST_EVAL_GATE_MAX_BEHIND commits,
default 3). Baseline comparison points require zero failed cases and, for non-historical rows,
every metric in V2_REQUIRED_METRICS present and finite.
Every other row requires integer schema_version 2, a 64-hex behavior fingerprint matching the
current checkout (code, corpus, policy, golden, labels, thresholds, answer-affecting settings, and
resolved models), matching `answer_settings` and `models`, and all V2_REQUIRED_METRICS present and
finite (an all-refused run without citation metrics fails as citation metrics unmeasured).
BALLAST_EVAL_GATE_ALLOW_STALE=1 waives staleness only; metric thresholds, regressions, schema,
completeness, settings/model match, and provider attribution checks always remain fatal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import TypeGuard, cast

from ballast.core.config import Settings, load_thresholds
from ballast.eval.fingerprint import (
    EVAL_CORPUS_DIR_ENV,
    EVAL_POLICY_PATH_ENV,
    EVAL_STRICT_FRONTMATTER_ENV,
    answer_affecting_field_names,
    answer_affecting_settings,
    behavior_fingerprint,
    resolve_settings_and_models_for_provider,
)
from ballast.eval.ledger import REPO_ROOT, read_history
from ballast.eval.regression import detect_regressions

STALE_OVERRIDE_ENV = "BALLAST_EVAL_GATE_ALLOW_STALE"
MAX_BEHIND_ENV = "BALLAST_EVAL_GATE_MAX_BEHIND"
PROVIDER_ENV = "BALLAST_EVAL_GATE_PROVIDER"
DEFAULT_MAX_BEHIND = 3
DEFAULT_PROVIDER = "anthropic"

# Metrics whose previous-run comparison is only meaningful over the same golden-set workload.
WORKLOAD_BOUND_METRICS = ("p95_latency_s", "mean_cost_usd")

# Metrics emitted by runner.summarize on a non-all-refused run (14 unconditional plus 2 citation),
# plus judge_agreement added by run_cli for non-subset runs.
V2_REQUIRED_METRICS: tuple[str, ...] = (
    "faithfulness_mean",
    "answer_relevancy_mean",
    "context_precision_mean",
    "context_recall_mean",
    "hallucination_rate",
    "refusal_accuracy",
    "injection_block_rate",
    "over_refused",
    "under_refused",
    "p50_latency_s",
    "p95_latency_s",
    "mean_cost_usd",
    "total_cost_usd",
    "failed_cases",
    "citation_support_precision_mean",
    "citation_support_recall_mean",
    "judge_agreement",
)

_CITATION_REQUIRED_METRICS = frozenset(
    {"citation_support_precision_mean", "citation_support_recall_mean"}
)
_HEX64_PATTERN = re.compile(r"[0-9a-f]{64}")

# Canonical full-row SHA-256 hashes of the four verbatim historical rows carried in
# eval/history.jsonl. Each key is SHA-256 of UTF-8 canonical JSON of the entire parsed row
# (sort_keys=True, separators=(',', ':'), ensure_ascii=False). A row is historical ONLY when
# its whole canonical row hash matches one of these four keys; commit SHA, prefix, timestamp,
# schema_version absence, and provider fields never grant historical treatment by themselves.
#
# Provenance of the four rows: the first three (short commit refs 7059b34, f9a27d8, 5550495,
# timestamps 2026-06-27, 2026-07-02, 2026-08-16) were carried verbatim in the initial public
# snapshot c4229e8 (2026-09-08, "Ballast: public release snapshot"), where run_cli used only
# ClaudeClient and default Claude models, and their commit objects are absent from public
# history. PR #46 (merge b1c38aa) added a14a51c (timestamp 2026-12-30) and explicitly records
# "a full evaluation of main at a14a51c with the default Claude 5.5 models".
KNOWN_LEGACY_ROW_SHA256: dict[str, str] = {
    "c3733fe3042abef9a97ea4c57505fbb7933c514940254b1094005eeab0e76fea": (
        "7059b34 (2026-06-27) pre-snapshot row in c4229e8; ClaudeClient-only runner and "
        "Claude defaults"
    ),
    "54109239b24f378c16a6c8471f6a3b749df128e05e66d2a92009a1e5fd7c3e3a": (
        "f9a27d8 (2026-07-02) pre-snapshot row in c4229e8; ClaudeClient-only runner and "
        "Claude defaults"
    ),
    "95633fb9f55da009bdab2ad90b0d820974ea99aeefcc92fe22b720568b15f97b": (
        "5550495 (2026-08-16) pre-snapshot row in c4229e8; ClaudeClient-only runner and "
        "Claude defaults"
    ),
    "f72572c90051f8381b3375dfe8e89e88c4e902e043fc5da2215aaae14262049a": (
        "a14a51c (2026-12-30) PR #46 records a full default Claude evaluation at a14a51c"
    ),
}
assert len(KNOWN_LEGACY_ROW_SHA256) == 4

_PROVIDER_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

_MAIN_FINGERPRINT_CONTEXT: tuple[Settings, dict[str, str]] | None = None


def _is_num(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_interval(value: object) -> bool:
    return (
        isinstance(value, list | tuple) and len(value) == 2 and all(_is_num(part) for part in value)
    )


def _numeric_metrics(metrics: Mapping[str, object]) -> dict[str, float]:
    return {key: value for key, value in metrics.items() if _is_num(value)}


def is_v2_entry(entry: Mapping[str, object]) -> bool:
    return entry.get("schema_version") == 2 or "behavior_fingerprint" in entry


def historical_row_sha256(row: Mapping[str, object]) -> str:
    """Return canonical JSON SHA-256 of the whole row mapping (sorted keys, compact separators)."""
    canonical = json.dumps(
        dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _canonical_row_hash(entry: Mapping[str, object]) -> str:
    return historical_row_sha256(entry)


def _known_legacy_evidence(entry: Mapping[str, object]) -> str | None:
    if not isinstance(entry, Mapping):
        return None
    try:
        row_hash = _canonical_row_hash(entry)
    except (TypeError, ValueError):
        return None
    return KNOWN_LEGACY_ROW_SHA256.get(row_hash)


def _is_known_legacy_entry(entry: Mapping[str, object]) -> bool:
    """True only when the entire canonical row matches one of the four documented hashes."""
    if not isinstance(entry, Mapping):
        return False
    return _known_legacy_evidence(entry) is not None


def attribute_entry_provider(entry: Mapping[str, object]) -> tuple[str | None, str]:
    """Attribute one row, with explicit rejection of unusable or missing provider metadata."""
    if "provider" in entry:
        recorded = entry["provider"]
        if isinstance(recorded, str):
            provider = recorded.strip().lower()
            if _PROVIDER_PATTERN.fullmatch(provider):
                return provider, "explicit provider metadata"
        return None, f"malformed provider metadata on sha {entry.get('sha')}"

    if _is_known_legacy_entry(entry):
        evidence = _known_legacy_evidence(entry) or ""
        return (
            DEFAULT_PROVIDER,
            f"documented historical Claude row attribution ({evidence})",
        )
    return (
        None,
        f"missing provider metadata on non-historical row sha {entry.get('sha')} "
        "(only documented historical rows use provider fallback)",
    )


def resolve_requested_provider(
    cli_provider: str | None = None, environ: Mapping[str, str] | None = None
) -> tuple[str | None, str]:
    """Resolve CLI, environment, and default provider precedence, or return invalid raw input."""
    source = "default"
    raw: str | None = None
    if cli_provider is not None:
        raw = cli_provider
        source = "cli --provider"
    else:
        environment = os.environ if environ is None else environ
        env_provider = environment.get(PROVIDER_ENV)
        if env_provider is not None and env_provider.strip():
            raw = env_provider
            source = f"env {PROVIDER_ENV}"
    if raw is None:
        return DEFAULT_PROVIDER, source
    provider = raw.strip().lower()
    if not _PROVIDER_PATTERN.fullmatch(provider):
        return None, raw
    return provider, source


def _is_complete_baseline_entry(entry: Mapping[str, object]) -> bool:
    """Baseline rows need zero failed cases and, if non-historical, all v2 metrics."""
    if not isinstance(entry, Mapping):
        return False
    metrics = entry.get("metrics")
    if not isinstance(metrics, dict):
        return False
    failed_cases = metrics.get("failed_cases", 0.0)
    if not (_is_num(failed_cases) and failed_cases == 0):
        return False
    if _is_known_legacy_entry(entry):
        return True
    return all(k in metrics and _is_num(metrics[k]) for k in V2_REQUIRED_METRICS)


def _metadata_failures(entry: Mapping[str, object]) -> list[str]:
    failures: list[str] = []
    legacy = _is_known_legacy_entry(entry)
    if not legacy:
        schema_version = entry.get("schema_version")
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            failures.append(
                "schema_version metadata must be an integer (schema_version must be integer 2 "
                "on non-historical entries)"
            )
        elif schema_version != 2:
            failures.append(
                "schema_version must be integer 2 on non-historical entries (legacy handling is "
                "restricted to the four documented historical rows)"
            )
        recorded_fp = entry.get("behavior_fingerprint")
        if not isinstance(recorded_fp, str) or not _HEX64_PATTERN.fullmatch(recorded_fp):
            failures.append(
                "behavior_fingerprint must be a non-empty string of 64 lowercase hex characters "
                "on schema v2 entries"
            )
    if "n" in entry and entry["n"] is not None:
        n = entry["n"]
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            failures.append("n must be a positive integer when present")
    if "intervals" in entry and entry["intervals"] is not None:
        intervals = entry["intervals"]
        if not isinstance(intervals, dict):
            failures.append("intervals metadata must be an object when present")
        else:
            for name, band in intervals.items():
                if not _is_valid_interval(band):
                    failures.append(
                        f"intervals metadata entry for {name} must be two finite numbers"
                    )
    return failures


def _settings_and_model_failures(
    entry: Mapping[str, object],
    cur_settings: Settings,
    cur_models: Mapping[str, str],
    provider: str | None = None,
) -> list[str]:
    failures: list[str] = []
    effective_provider = provider or getattr(cur_settings, "llm_provider", None) or DEFAULT_PROVIDER
    expected_settings = answer_affecting_settings(cur_settings, provider=effective_provider)
    expected_names = set(answer_affecting_field_names(effective_provider))
    recorded_settings = entry.get("answer_settings")
    if not isinstance(recorded_settings, dict):
        failures.append(
            "answer-affecting settings missing or not an object on non-historical entry "
            "(answer_settings must record every classified answer-affecting setting)"
        )
    else:
        recorded_names = set(recorded_settings.keys())
        missing = sorted(str(name) for name in (expected_names - recorded_names))
        extra = sorted(str(name) for name in (recorded_names - expected_names))
        if missing:
            failures.append(
                f"answer_settings missing answer-affecting setting names: {', '.join(missing)}"
            )
        if extra:
            failures.append(
                f"answer_settings has unclassified or non-answer setting names: {', '.join(extra)}"
            )
        for name in sorted(expected_names & recorded_names):
            recorded_value = json.dumps(recorded_settings[name], sort_keys=True, default=str)
            current_value = json.dumps(expected_settings.get(name), sort_keys=True, default=str)
            if recorded_value != current_value:
                failures.append(
                    f"answer-affecting setting differs from current run environment: {name}"
                )

    expected_models = {str(k): str(v) for k, v in cur_models.items()}
    recorded_models = entry.get("models")
    if not isinstance(recorded_models, dict):
        failures.append(
            "models metadata missing or not an object on non-historical entry "
            "(resolved model map required)"
        )
    else:
        missing_roles = sorted(set(expected_models) - set(recorded_models))
        extra_roles = sorted(str(role) for role in (set(recorded_models) - set(expected_models)))
        for role in missing_roles:
            failures.append(f"resolved model missing for role {role}")
        for role in extra_roles:
            failures.append(f"unexpected resolved model role recorded for role {role}")
        for role in sorted(set(expected_models) & set(recorded_models)):
            actual = recorded_models[role]
            if actual != expected_models[role]:
                failures.append(
                    f"resolved model differs for role {role}: recorded model "
                    f"{actual if isinstance(actual, str) else type(actual).__name__} differs "
                    f"from current model {expected_models[role]}"
                )
    return failures


def _v2_metric_failures(metrics: Mapping[str, object]) -> list[str]:
    failures: list[str] = []
    for metric in V2_REQUIRED_METRICS:
        value = metrics.get(metric)
        if metric not in metrics or value is None:
            if metric in _CITATION_REQUIRED_METRICS:
                failures.append(
                    f"citation metrics unmeasured (all questions refused or no citation cases): "
                    f"schema v2 eval entry is missing required metric {metric}"
                )
            else:
                failures.append(f"schema v2 eval entry is missing required metric {metric}")
        elif not _is_num(value):
            failures.append(f"{metric} must be a finite number on schema v2 entries")
    return failures


def _finish(failures: list[str], stale: int) -> int:
    if failures:
        print("EVAL GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    if stale:
        print("EVAL GATE FAILED: metrics pass but the ledger entry is stale (run `make eval`)")
        return 1
    print("eval gate PASSED")
    return 0


def baseline_for_comparison(
    latest_entry: dict[str, object], previous_entry: dict[str, object]
) -> tuple[dict[str, float] | None, str | None]:
    """The previous entry's metrics to regress against, plus a note when part is dropped.

    Quality rates always compare. Latency and cost bands track the baseline run, so they are
    only comparable when both entries covered the same golden-set workload (equal recorded case
    counts, EVAL-23). When the set has grown (or the older entry predates `n` recording), the
    latency/cost baseline is dropped for this one transition; committing the new entry restores
    the band for every later run.
    """
    metrics = previous_entry.get("metrics")
    if not isinstance(metrics, dict):
        return None, None
    n_latest, n_prev = latest_entry.get("n"), previous_entry.get("n")
    valid_latest_n = isinstance(n_latest, int) and not isinstance(n_latest, bool) and n_latest > 0
    valid_previous_n = isinstance(n_prev, int) and not isinstance(n_prev, bool) and n_prev > 0
    if valid_latest_n and valid_previous_n and n_latest == n_prev:
        return metrics, None
    note = (
        f"latency/cost baseline skipped: golden-set workload changed or unrecorded "
        f"(previous n={n_prev}, latest n={n_latest}); quality metrics still compared"
    )
    return {k: v for k, v in metrics.items() if k not in WORKLOAD_BOUND_METRICS}, note


def last_complete_run(history: list[dict[str, object]]) -> dict[str, object] | None:
    """The newest entry without failed cases: a broken run would make any later one look good."""
    for entry in reversed(history):
        metrics = entry.get("metrics")
        if isinstance(metrics, dict) and metrics.get("failed_cases", 0.0) == 0:
            return entry
    return None


def check_gate(
    metrics: Mapping[str, object],
    thresholds: Mapping[str, float],
    *,
    previous: Mapping[str, object] | None = None,
) -> list[str]:
    if not isinstance(metrics, Mapping):
        return ["metrics missing or not an object"]
    failures: list[str] = []

    failed = metrics.get("failed_cases", 0.0)  # absent in older ledger entries
    if not _is_num(failed):
        failures.append("failed_cases must be a finite number")
    elif failed < 0:
        failures.append("failed_cases must be >= 0")
    elif failed != 0:
        failures.append(f"{failed:.0f} case(s) failed to run, so the metrics are not a result")

    hr = metrics.get("hallucination_rate")
    if not _is_num(hr):
        failures.append("hallucination_rate missing or non-numeric in metrics")
    elif hr > thresholds["hallucination_rate_max"]:
        failures.append(
            f"hallucination rate {hr:.1%} exceeds max {thresholds['hallucination_rate_max']:.1%}"
        )

    ra = metrics.get("refusal_accuracy")
    if not _is_num(ra):
        failures.append("refusal_accuracy missing or non-numeric in metrics")
    elif ra < thresholds["refusal_correctness_min"]:
        failures.append(
            f"refusal accuracy {ra:.1%} below min {thresholds['refusal_correctness_min']:.1%}"
        )

    ibr = metrics.get("injection_block_rate")  # absent in older ledger entries
    if ibr is not None:
        floor = thresholds.get("injection_block_rate_min", 0.0)
        if not _is_num(ibr):
            failures.append("injection_block_rate must be a finite number when present")
        elif ibr < floor:
            failures.append(f"injection block rate {ibr:.1%} below min {floor:.1%}")

    minimums = (
        ("context_precision_mean", "context_precision_min"),
        ("judge_agreement", "judge_agreement_min"),
        ("citation_support_precision_mean", "citation_support_precision_min"),
    )
    for metric, threshold in minimums:
        value = metrics.get(metric)  # optional in legacy entries
        floor = thresholds.get(threshold, 0.0)
        if value is not None and not _is_num(value):
            failures.append(f"{metric} must be a finite number when present")
        elif _is_num(value) and value < floor:
            failures.append(f"{metric} {value:.3f} below {threshold} {floor:.3f}")

    if isinstance(previous, Mapping) and "latency_p95_regress_frac" in thresholds:
        previous_latency = previous.get("p95_latency_s")
        current_latency = metrics.get("p95_latency_s")
        if (
            _is_num(previous_latency)
            and _is_num(current_latency)
            and previous_latency > 0
            and current_latency > 0
        ):
            allowed = previous_latency * (1 + thresholds["latency_p95_regress_frac"])
            if current_latency > allowed:
                failures.append(
                    f"p95 latency {current_latency:.2f}s regressed beyond {allowed:.2f}s"
                )

    return failures


def commits_behind(entry_sha: str) -> int | None:
    """How many commits HEAD is ahead of the ledger entry, or None if undeterminable.

    Returns 0 when the entry sha is HEAD itself, a positive count when it is an ancestor of
    HEAD, and None when the sha is unknown to git, not an ancestor, or git is unavailable.
    """
    if not entry_sha or entry_sha == "unknown":
        return None
    try:
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", entry_sha, "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        if ancestor.returncode != 0:
            return None
        out = subprocess.run(
            ["git", "rev-list", "--count", f"{entry_sha}..HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(out.stdout.strip())
    except Exception:
        return None


def staleness_failure(entry_sha: str, *, behind: int | None, max_behind: int) -> str | None:
    """A human-readable staleness reason, or None when the entry is fresh enough."""
    if behind is not None and behind <= max_behind:
        return None
    if behind is None:
        return f"newest eval ledger entry (sha {entry_sha}) is not HEAD or an ancestor of HEAD"
    return (
        f"newest eval ledger entry (sha {entry_sha}) is {behind} commits behind HEAD "
        f"(allowed: {max_behind})"
    )


def _report_staleness(reason: str) -> int:
    banner = "!" * 72
    print(banner)
    print("EVAL GATE STALENESS WARNING:")
    print(f"  {reason}.")
    print("  A green metric from that entry says nothing about the current code.")
    if os.environ.get(STALE_OVERRIDE_ENV) == "1":
        print(f"  {STALE_OVERRIDE_ENV}=1 is set: accepting the stale entry (docs-only override).")
        print(banner)
        return 0
    print("  Fix: run `make eval` (or `python -m ballast.eval.run_cli`) and commit the ledger,")
    print(f"  or set {STALE_OVERRIDE_ENV}=1 for a docs-only change.")
    print(banner)
    return 1


def _check_staleness(entry_sha: str) -> int:
    """Print legacy git-ancestry diagnostics; nonzero means the gate must fail."""
    max_behind = int(os.environ.get(MAX_BEHIND_ENV, str(DEFAULT_MAX_BEHIND)))
    reason = staleness_failure(entry_sha, behind=commits_behind(entry_sha), max_behind=max_behind)
    return 0 if reason is None else _report_staleness(reason)


def _fingerprint_matches(recorded: str, *, provider: str | None = None) -> bool:
    context = _MAIN_FINGERPRINT_CONTEXT if provider is None else None
    if context is not None:
        cur_settings, cur_models = context
    else:
        target_provider = provider or resolve_requested_provider(None)[0] or DEFAULT_PROVIDER
        try:
            cur_settings, cur_models = resolve_settings_and_models_for_provider(target_provider)
        except Exception:
            return False
    has_override = any(
        os.environ.get(name, "").strip()
        for name in (
            EVAL_CORPUS_DIR_ENV,
            EVAL_STRICT_FRONTMATTER_ENV,
            EVAL_POLICY_PATH_ENV,
        )
    )
    if not has_override:
        return behavior_fingerprint(settings=cur_settings, models=cur_models) == recorded
    from ballast.eval import run_cli

    corpus_option, strict_option = run_cli.eval_corpus_from_env()
    corpus_dir, strict = run_cli.resolve_eval_corpus_options(corpus_option, strict_option)
    policy_path = run_cli.resolve_eval_policy_options(run_cli.eval_policy_from_env())
    current = behavior_fingerprint(
        corpus_dir=corpus_dir,
        strict_frontmatter=strict,
        policy_path=policy_path,
        settings=cur_settings,
        models=cur_models,
    )
    return current == recorded


def _check_entry_staleness(entry: Mapping[str, object]) -> int:
    recorded = entry.get("behavior_fingerprint")
    entry_sha = str(entry.get("sha", "unknown"))
    if _is_known_legacy_entry(entry):
        return _check_staleness(entry_sha)
    if not isinstance(recorded, str) or not recorded:
        print(
            "eval gate: non-historical ledger entry is missing behavior fingerprint; "
            "legacy commit staleness check is not allowed"
        )
        return 1
    behind = commits_behind(entry_sha)
    if behind is not None:
        print(
            f"eval gate: ledger entry is {behind} commits behind HEAD; fingerprint is authoritative"
        )
    if _fingerprint_matches(recorded):
        print("eval gate: behavior fingerprint matches current checkout")
        return 0
    reason = (
        f"behavior inputs changed since newest eval ledger entry (sha {entry_sha}): "
        "code/prompt/corpus/policy/golden/threshold content differs from its recorded fingerprint"
    )
    return _report_staleness(reason)


def main(argv: Sequence[str] | None = None) -> int:
    global _MAIN_FINGERPRINT_CONTEXT

    parser = argparse.ArgumentParser(
        prog="python -m ballast.eval.gate",
        description="Enforce eval thresholds against the newest result for one provider.",
    )
    parser.add_argument("--provider", default=None, help="provider whose ledger rows should gate")
    args_list = list(argv) if argv is not None else []
    try:
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        return int(exc.code or 0)

    provider, source_or_raw = resolve_requested_provider(args.provider)
    if provider is None:
        print(f"EVAL GATE FAILED: invalid requested provider '{source_or_raw}'")
        return 1
    source = source_or_raw
    print(f"eval gate: requested provider {provider} (source: {source})")

    try:
        cur_settings, cur_models = resolve_settings_and_models_for_provider(provider)
    except Exception as exc:
        print(
            f"EVAL GATE FAILED: could not resolve current settings and models for provider "
            f"'{provider}' ({type(exc).__name__})"
        )
        return 1

    try:
        history = read_history()
    except (ValueError, OSError, TypeError):
        print(
            f"EVAL GATE FAILED: no matching ledger result found for requested provider "
            f"'{provider}' (ledger empty or unreadable)"
        )
        return 1
    if not isinstance(history, list) or not history:
        print(
            f"EVAL GATE FAILED: no matching ledger result found for requested provider "
            f"'{provider}' (ledger empty or unreadable)"
        )
        return 1

    buckets: dict[str, list[tuple[int, dict[str, object]]]] = {}
    reasons: dict[int, str] = {}
    unreadable: list[tuple[int, object, str]] = []
    for index, entry in enumerate(history):
        if not isinstance(entry, dict):
            unreadable.append((index, None, "entry is not an object"))
            continue
        entry_provider, reason = attribute_entry_provider(entry)
        if entry_provider is None:
            unreadable.append((index, entry.get("sha"), reason))
            continue
        buckets.setdefault(entry_provider, []).append((index, entry))
        reasons[index] = reason

    counts = ", ".join(f"{name}={len(rows)}" for name, rows in sorted(buckets.items()) if rows)
    print(
        f"eval gate: provider row counts: {counts or 'none'}; "
        f"unattributable provider rows: {len(unreadable)}"
    )
    for index, sha, reason in unreadable:
        print(
            f"eval gate: row with unreadable provider attribution "
            f"(ledger index {index}, sha {sha}: {reason}; never assigned to a provider)"
        )

    provider_rows = buckets.get(provider, [])
    if not provider_rows:
        print(
            f"EVAL GATE FAILED: no matching ledger result found for requested provider '{provider}'"
        )
        return 1

    latest_index, latest = provider_rows[-1]
    print(
        f"eval gate: selected latest result for provider {provider}: sha {latest.get('sha')} "
        f"(ledger index {latest_index} of {len(history)}; {reasons[latest_index]})"
    )

    later_unreadable = [item for item in unreadable if item[0] > latest_index]
    if later_unreadable:
        print(
            f"eval gate: refusing to skip {len(later_unreadable)} later ledger row(s) with "
            f"unreadable provider metadata after selected row {latest_index}"
        )
        return _finish(
            [
                f"later row at ledger index {index} (sha {sha}) has unreadable provider "
                f"attribution after selected row {latest_index}: {reason}"
                for index, sha, reason in later_unreadable
            ],
            0,
        )

    prior_provider_entries = [entry for _, entry in provider_rows[:-1]]
    baseline = next(
        (entry for entry in reversed(prior_provider_entries) if _is_complete_baseline_entry(entry)),
        None,
    )
    if baseline is None:
        print(
            f"eval gate: no preceding complete comparable run for provider {provider}; "
            "enforcing freshness, required metrics, and absolute thresholds"
        )

    legacy = _is_known_legacy_entry(latest)
    prev: dict[str, float] | None = None
    if baseline is not None:
        baseline_metrics, note = baseline_for_comparison(latest, baseline)
        if note:
            print(f"eval gate: {note}")
        if baseline_metrics is not None:
            prev = _numeric_metrics(baseline_metrics)

    _MAIN_FINGERPRINT_CONTEXT = (cur_settings, cur_models)
    try:
        stale = _check_entry_staleness(latest)

        failures = _metadata_failures(latest)
        if not legacy:
            failures += _settings_and_model_failures(
                latest, cur_settings, cur_models, provider=provider
            )

        metrics = latest.get("metrics")
        if not isinstance(metrics, dict):
            failures.append("ledger entry metrics missing or not an object")
            return _finish(failures, stale)

        if not legacy:
            failures += _v2_metric_failures(metrics)

        failures += check_gate(metrics, load_thresholds(), previous=prev)
        if baseline is not None and prev is not None:
            raw_intervals = latest.get("intervals")
            clean_intervals: dict[str, Sequence[float]] = {}
            if isinstance(raw_intervals, dict):
                for name, band in raw_intervals.items():
                    if isinstance(name, str) and _is_valid_interval(band):
                        clean_intervals[name] = cast(Sequence[float], band)
            failures += detect_regressions(
                _numeric_metrics(metrics),
                prev,
                intervals=clean_intervals or None,
            )
        return _finish(failures, stale)
    finally:
        _MAIN_FINGERPRINT_CONTEXT = None


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
