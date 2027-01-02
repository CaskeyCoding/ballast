"""Tests for the local CI gate, including contributor mode."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts import local_ci


def test_contributor_mode_relaxes_and_skips_maintainer_only_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[list[str], Path, dict[str, str] | None]] = []

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        calls.append((argv, cwd, env))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(local_ci.subprocess, "run", fake_run)
    assert local_ci.main(["--contributor"]) == 0

    leak_calls = [argv for argv, _, _ in calls if "scripts/leak_scan.py" in argv]
    assert leak_calls == [[sys.executable, "scripts/leak_scan.py", "--builtin-only"]]
    assert not any("ballast.eval.gate" in argv for argv, _, _ in calls)
    pytest_calls = [(argv, env) for argv, _, env in calls if "pytest" in argv]
    assert len(pytest_calls) == 1
    assert pytest_calls[0][1] is not None
    assert "BALLAST_STRICT_LOCK" not in pytest_calls[0][1]

    output = capsys.readouterr().out
    assert "relaxed leak scan" in output
    assert "relaxed pytest" in output
    assert "skipped eval gate" in output
    assert "local-ci PASSED" in output


def test_default_mode_keeps_maintainer_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[list[str], Path, dict[str, str] | None]] = []

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        calls.append((argv, cwd, env))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(local_ci.subprocess, "run", fake_run)
    assert local_ci.main([]) == 0

    leak_calls = [argv for argv, _, _ in calls if "scripts/leak_scan.py" in argv]
    assert leak_calls == [[sys.executable, "scripts/leak_scan.py"]]
    assert any("ballast.eval.gate" in argv for argv, _, _ in calls)
    pytest_calls = [(argv, env) for argv, _, env in calls if "pytest" in argv]
    assert pytest_calls[0][1] is not None
    assert pytest_calls[0][1]["BALLAST_STRICT_LOCK"] == "1"

    output = capsys.readouterr().out
    assert "contributor mode" not in output
    assert "local-ci PASSED" in output


def test_contributor_mode_reports_failed_steps(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1 if "pytest" in argv else 0)

    monkeypatch.setattr(local_ci.subprocess, "run", fake_run)
    assert local_ci.main(["--contributor"]) == 1
    assert "local-ci FAILED: pytest" in capsys.readouterr().out
