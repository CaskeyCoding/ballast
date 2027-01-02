"""Per-run trace store (OBS-1): persist each run's trace to runs/<run_id>.json for inspection.

Debugging a self-heal loop or a guardrail block is far easier from a durable trace than from stdout.
The runs/ directory is gitignored (regenerable exhaust).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ballast.core.trace import Trace

REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_REPO_RUNS = REPO_ROOT / "runs"
RUNS_DIR = _DEFAULT_REPO_RUNS


def default_runs_dir() -> Path:
    """Return `<repo>/runs` inside a clone, or `./runs` when installed as a package."""
    if RUNS_DIR != _DEFAULT_REPO_RUNS:
        return RUNS_DIR
    if (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / "src" / "ballast").is_dir():
        return RUNS_DIR
    return Path.cwd() / "runs"


def save_trace(trace: Trace, *, runs_dir: Path | None = None) -> Path:
    target = default_runs_dir() if runs_dir is None else runs_dir
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{trace.run_id}.json"
    path.write_text(json.dumps(trace.to_dict(), indent=2), encoding="utf-8")
    return path


def load_trace(run_id: str, *, runs_dir: Path | None = None) -> dict[str, Any]:
    target = default_runs_dir() if runs_dir is None else runs_dir
    path = target / f"{run_id}.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
