#!/usr/bin/env python3
"""Portable local CI gates for maintainers and secretless contributor checkouts.

The maintainer merge gate runs locally via `python scripts/local_ci.py`; `make local-ci` calls
the same command. Outside contributors and the optional read-only pull request workflow run:

    python scripts/local_ci.py --contributor

Contributor mode needs no API key or private terms file and prints every relaxed or skipped
check. The maintainer eval gate also fails when the newest eval/history.jsonl entry is stale
relative to HEAD; refresh it with `make eval`, or set BALLAST_EVAL_GATE_ALLOW_STALE=1 for a
docs-only change.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Each step is (label, argv).
STEPS: list[tuple[str, list[str]]] = [
    ("secret scan", [sys.executable, "scripts/secret_scan.py"]),
    ("leak scan", [sys.executable, "scripts/leak_scan.py"]),
    ("dependency audit", [sys.executable, "scripts/dep_audit.py"]),
    ("ruff check", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
    (
        "ruff format --check",
        [sys.executable, "-m", "ruff", "format", "--check", "src", "tests"],
    ),
    ("mypy", [sys.executable, "-m", "mypy"]),
    ("pytest", [sys.executable, "-m", "pytest"]),
    ("eval gate", [sys.executable, "-m", "ballast.eval.gate"]),
]

LEAK_SCAN_RELAXATION = (
    "relaxed from fail-closed private-terms scan to --builtin-only "
    "(private .leak_scan_terms not required)"
)
PYTEST_RELAXATION = "strict lockfile version equality via BALLAST_STRICT_LOCK=1 is not applied"
EVAL_GATE_SKIP = (
    "maintainer ledger freshness and threshold baseline belong to maintainer merge review; "
    "no paid model evaluation is run"
)


@dataclass(frozen=True)
class PlannedStep:
    label: str
    argv: list[str]
    relaxed_reason: str | None = None
    skipped_reason: str | None = None


def build_plan(contributor: bool = False) -> list[PlannedStep]:
    plan: list[PlannedStep] = []
    for label, argv in STEPS:
        step_argv = list(argv)
        relaxed_reason: str | None = None
        skipped_reason: str | None = None
        if contributor:
            if label == "leak scan":
                step_argv.append("--builtin-only")
                relaxed_reason = LEAK_SCAN_RELAXATION
            elif label == "pytest":
                relaxed_reason = PYTEST_RELAXATION
            elif label == "eval gate":
                skipped_reason = EVAL_GATE_SKIP
        plan.append(PlannedStep(label, step_argv, relaxed_reason, skipped_reason))
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contributor",
        action="store_true",
        help=(
            "run secretless fork checks with no API key or .leak_scan_terms; "
            "print every relaxed or skipped check"
        ),
    )
    args = parser.parse_args(argv)
    plan = build_plan(contributor=args.contributor)
    failures: list[str] = []

    for step in plan:
        marker = ""
        if step.relaxed_reason is not None:
            marker = " [RELAXED]"
        elif step.skipped_reason is not None:
            marker = " [SKIPPED]"
        print(f"\n=== {step.label}{marker} ===", flush=True)

        if step.skipped_reason is not None:
            print(f"SKIPPED: {step.skipped_reason}", flush=True)
            continue
        if step.relaxed_reason is not None:
            print(f"RELAXED: {step.relaxed_reason}", flush=True)

        env: dict[str, str] | None = None
        if step.label == "pytest":
            env = os.environ.copy()
            if args.contributor:
                env.pop("BALLAST_STRICT_LOCK", None)
            else:
                env["BALLAST_STRICT_LOCK"] = "1"
        result = subprocess.run(step.argv, cwd=ROOT, env=env)
        if result.returncode != 0:
            failures.append(step.label)

    if args.contributor:
        print("\nContributor mode relaxed or skipped checks:")
        for step in plan:
            if step.skipped_reason is not None:
                print(f"- {step.label} [SKIPPED]: {step.skipped_reason}")
            elif step.relaxed_reason is not None:
                print(f"- {step.label} [RELAXED]: {step.relaxed_reason}")
    print()
    if failures:
        print(f"local-ci FAILED: {', '.join(failures)}")
        return 1
    if args.contributor:
        print("local-ci PASSED (contributor mode)")
    else:
        print("local-ci PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
