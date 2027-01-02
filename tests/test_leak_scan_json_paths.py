"""Built-in leak scan detection of JSON-escaped Windows home paths."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAK_SCAN_SCRIPT = REPO_ROOT / "scripts" / "leak_scan.py"


def _load_leak_scan_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("leak_scan_guard_target", LEAK_SCAN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bs() -> str:
    return chr(92)


def _win_path() -> str:
    bs = _bs()
    return "C:" + bs + "Users" + bs + "someone" + bs + "models" + bs + "m"


def _json_text_with_escaped_path(style: str) -> str:
    bad = _win_path()
    bs = _bs()
    if style == "json-dumps-dict":
        return json.dumps({"sha": "abc1234", "embed_model": bad})
    if style == "json-dumps-nested":
        return json.dumps({"answer_settings": {"embed_model": bad}, "models": [bad]}, indent=2)
    if style == "explicit-doubled-json":
        return '{"embed_model": "C:' + bs + bs + "Users" + bs + bs + 'someone"}'
    if style == "explicit-mixed-json":
        return '{"embed_model": "C:' + bs + bs + "Users" + bs + 'someone/models/m"}'
    raise AssertionError(f"unknown style {style}")


def _isolated_git_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("GIT_"):
            env.pop(key, None)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_leak_scan_cli_in_temp_repo(
    repo_dir: Path, tracked_files: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    scripts_dir = repo_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    target_script = scripts_dir / "leak_scan.py"
    target_script.write_bytes(LEAK_SCAN_SCRIPT.read_bytes())
    for rel, content in tracked_files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")

    env = _isolated_git_env()
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=env, check=True, timeout=30)
    for rel in tracked_files:
        subprocess.run(
            ["git", "add", "--", rel],
            cwd=repo_dir,
            env=env,
            check=True,
            timeout=30,
        )
    return subprocess.run(
        [sys.executable, "-B", str(target_script), "--builtin-only"],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "style",
    ["json-dumps-dict", "json-dumps-nested", "explicit-doubled-json", "explicit-mixed-json"],
)
def test_escaped_home_paths_flagged_by_builtin_scan_text(style: str) -> None:
    module = _load_leak_scan_module()
    text = _json_text_with_escaped_path(style)
    hits = module.scan_text(text, module.BUILTIN)
    assert hits, f"builtin leak scan missed home path in JSON text style={style}"
    assert "home path (leaks username)" in hits


@pytest.mark.parametrize("suffix", [".jsonl", ".json"])
def test_cli_builtin_only_flags_staged_json_with_doubled_backslashes(
    suffix: str, tmp_path: Path
) -> None:
    repo_dir = tmp_path / f"repo-{suffix.lstrip('.')}"
    repo_dir.mkdir()
    payload = _json_text_with_escaped_path("json-dumps-dict") + "\n"
    completed = _run_leak_scan_cli_in_temp_repo(repo_dir, {f"ledger{suffix}": payload})
    assert (
        completed.returncode != 0
    ), f"leak scan CLI exited 0 on JSON file with doubled backslashes: {completed.stdout}"
    assert "LEAK SCAN FAILED" in completed.stdout


@pytest.mark.parametrize(
    "path_builder",
    [
        lambda: "C:" + chr(92) + "Users" + chr(92) + "someone" + chr(92) + "m",
        lambda: "C:" + "/Users/someone/m",
        lambda: "C:" + chr(92) + "Users" + "/someone/m",
        lambda: "C:" + "/Users" + chr(92) + "someone/m",
    ],
)
def test_single_slash_and_mixed_separator_paths_also_flagged(path_builder: Any) -> None:
    module = _load_leak_scan_module()
    sample = path_builder()
    assert module.scan_text(sample, module.BUILTIN)
    json_text = json.dumps({"path": sample})
    assert module.scan_text(json_text, module.BUILTIN)


def test_clean_model_ids_and_relative_paths_not_flagged(tmp_path: Path) -> None:
    module = _load_leak_scan_module()
    clean_strings = [
        "all-MiniLM-L6-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
        "claude-sonnet-5-5",
        "gpt-5.4-mini",
        "src/ballast/eval/fingerprint.py",
        "users/local-relative-notes",
        "ordinary diversification notes",
    ]
    for text in clean_strings:
        assert module.scan_text(text, module.BUILTIN) == [], text

    clean_row = (
        json.dumps({"embed_model": "all-MiniLM-L6-v2", "generation_prompt": "concise"}) + "\n"
    )
    clean_repo = tmp_path / "clean-repo"
    clean_repo.mkdir()
    completed = _run_leak_scan_cli_in_temp_repo(clean_repo, {"ledger.jsonl": clean_row})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "leak scan clean" in completed.stdout
