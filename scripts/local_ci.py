#!/usr/bin/env python3
"""Portable local CI gate: scans, lint, type-check, test, and the eval gate.

This is the single source of truth for the merge gate. `make local-ci` calls it, and on
machines without `make` (this Windows box, for one) it runs directly:

    python scripts/local_ci.py
    python scripts/local_ci.py --contributor

`--contributor` relaxes or skips the checks that need maintainer-only files or a paid evaluation
so the gate can pass on a fresh clone. Each relaxed or skipped check is printed.

Contributor checks now run on GitHub Actions on pull requests in contributor mode; the maintainer
gate in this script still runs locally. The eval gate step also checks freshness of the newest
matching-provider row in eval/history.jsonl: commit count for the four historical rows, or
behavior fingerprint and settings/models match for schema v2 rows.
BALLAST_EVAL_GATE_ALLOW_STALE=1 waives staleness only, never metric or settings checks.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Each step is (label, argv).
STEPS: list[tuple[str, list[str]]] = [
    ("secret scan", [sys.executable, "scripts/secret_scan.py"]),
    ("leak scan", [sys.executable, "scripts/leak_scan.py"]),
    ("dependency audit", [sys.executable, "scripts/dep_audit.py"]),
    ("ruff check", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
    ("ruff format --check", [sys.executable, "-m", "ruff", "format", "--check", "src", "tests"]),
    ("mypy", [sys.executable, "-m", "mypy"]),
    ("pytest", [sys.executable, "-m", "pytest"]),
    ("eval gate", [sys.executable, "-m", "ballast.eval.gate"]),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contributor",
        action="store_true",
        help="relax or skip checks that need maintainer-only files or a paid evaluation",
    )
    args = parser.parse_args(argv)
    failures: list[str] = []
    for label, base_argv in STEPS:
        step_argv = list(base_argv)
        env: dict[str, str] | None = None
        if args.contributor:
            if label == "leak scan":
                step_argv.append("--builtin-only")
                print(
                    "contributor mode: relaxed leak scan to --builtin-only (private terms skipped)",
                    flush=True,
                )
            elif label == "pytest":
                env = {k: v for k, v in os.environ.items() if k != "BALLAST_STRICT_LOCK"}
                print(
                    "contributor mode: relaxed pytest (BALLAST_STRICT_LOCK disabled)",
                    flush=True,
                )
            elif label == "eval gate":
                print(
                    (
                        "contributor mode: skipped eval gate (checks a paid baseline ledger: "
                        "four historical rows expire on commit count, schema v2 rows expire on "
                        "content/settings/models fingerprint match, not commit count; "
                        "contributors never need to refresh it)"
                    ),
                    flush=True,
                )
                continue
        print(f"\n=== {label} ===", flush=True)
        if label == "pytest" and env is None:
            env = {**os.environ, "BALLAST_STRICT_LOCK": "1"}
        result = subprocess.run(step_argv, cwd=ROOT, env=env)
        if result.returncode != 0:
            failures.append(label)
    print()
    if failures:
        print(f"local-ci FAILED: {', '.join(failures)}")
        return 1
    print("local-ci PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
