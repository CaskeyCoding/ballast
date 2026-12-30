"""SEC-7: publish scans require usable private terms and preserve default fail-closed behavior."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from scripts import leak_scan

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNER_SOURCE = REPO_ROOT / "scripts" / "leak_scan.py"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text(".leak_scan_terms\n", encoding="utf-8")
    (repo / "README.md").write_text("A benign synthetic fixture.\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".gitignore", "README.md")
    return repo


def _run_scan(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *args: str,
    publish_env: bool = False,
) -> tuple[int, str]:
    monkeypatch.setattr(leak_scan, "ROOT", repo)
    monkeypatch.delenv("BALLAST_LEAK_SCAN_PUBLISH", raising=False)
    if publish_env:
        monkeypatch.setenv("BALLAST_LEAK_SCAN_PUBLISH", "1")
    returncode = leak_scan.main(list(args), terms_path=repo / ".leak_scan_terms")
    captured = capsys.readouterr()
    return returncode, captured.out + captured.err


def _terms(repo: Path, contents: str) -> str:
    marker = f"ZZTESTTERM{uuid4().hex}"
    (repo / ".leak_scan_terms").write_text(contents.replace("{marker}", marker), encoding="utf-8")
    return marker


def _track(repo: Path, name: str, contents: str) -> None:
    (repo / name).write_text(contents, encoding="utf-8")
    _git(repo, "add", name)


def test_publish_missing_terms_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish")

    assert returncode == 2
    assert ".leak_scan_terms" in output
    assert "missing" in output
    assert "requires" in output


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param("", id="zero-bytes"),
        pytest.param(" \n\t\n", id="whitespace-only"),
        pytest.param("# comment only\n  # another comment\n\n", id="comments-only"),
    ],
)
def test_publish_rejects_zero_usable_terms(
    tmp_path: Path,
    contents: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_repo(tmp_path)
    _terms(repo, contents)

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish")

    assert returncode == 2
    assert ".leak_scan_terms" in output
    assert "no usable terms" in output


def test_publish_clean_tree_passes_with_synthetic_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    _terms(repo, "{marker}\n")

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish")

    assert returncode == 0, output
    assert "leak scan clean" in output


def test_publish_detects_private_term_without_printing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    marker = _terms(repo, "{marker}\n")
    _track(repo, "README.md", f"Disclosure fixture: {marker}\n")

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish")

    assert returncode == 1
    assert "private term (line 1)" in output
    assert marker not in output


def test_publish_detects_builtin_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    _terms(repo, "{marker}\n")
    home_path = "C:" + "\\" + "Users" + "\\" + "alice" + "\\" + "notes.txt"
    _track(repo, "README.md", f"Disclosure fixture: {home_path}\n")

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish")

    assert returncode == 1
    assert "home path (leaks username)" in output


def test_default_missing_terms_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    returncode, output = _run_scan(repo, monkeypatch, capsys)

    assert returncode == 2
    assert "LEAK SCAN FAILED: .leak_scan_terms is missing" in output
    assert "the scan cannot prove the tree clean" in output


def test_script_default_missing_terms_fails_closed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    scripts = repo / "scripts"
    scripts.mkdir()
    shutil.copyfile(SCANNER_SOURCE, scripts / "leak_scan.py")
    env = os.environ.copy()
    for name in ("BALLAST_LEAK_SCAN_PUBLISH", "PYTHONPATH", "MYPYPATH"):
        env.pop(name, None)

    result = subprocess.run(
        [sys.executable, str(scripts / "leak_scan.py")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 2
    assert "LEAK SCAN FAILED: .leak_scan_terms is missing" in result.stdout


def test_default_builtin_only_without_terms_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--builtin-only")

    assert returncode == 0, output
    assert "--builtin-only in effect" in output
    assert "leak scan clean" in output


def test_publish_rejects_builtin_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    _terms(repo, "{marker}\n")

    returncode, output = _run_scan(repo, monkeypatch, capsys, "--publish", "--builtin-only")

    assert returncode == 2
    assert "--publish" in output
    assert "--builtin-only" in output
    assert "private terms are required" in output


def test_publish_environment_flag_requires_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    returncode, output = _run_scan(repo, monkeypatch, capsys, publish_env=True)

    assert returncode == 2
    assert ".leak_scan_terms" in output
    assert "missing" in output


def test_publish_environment_flag_passes_on_clean_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    _terms(repo, "{marker}\n")

    returncode, output = _run_scan(repo, monkeypatch, capsys, publish_env=True)

    assert returncode == 0, output
    assert "leak scan clean" in output
