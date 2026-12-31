"""Default terms-file behavior of the disclosure scanner, using synthetic stand-in terms only."""

from __future__ import annotations

import base64
import codecs
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.leak_scan import (
    _read_terms,
    derived_encoded_patterns,
    load_private_patterns,
    main,
)
from scripts.local_ci import STEPS

_ROOT = Path(__file__).resolve().parents[1]
_NOREPLY = "1+tester@users.noreply.github.com"
_FAKE_TERM = "zzzfakequuxterm"


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env = {k: v for k, v in env.items() if k.lower() != "nodefaultcurrentdirectoryinexepath"}
    env.pop("BALLAST_LEAK_SCAN_PUBLISH", None)
    env |= {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Tester",
        "GIT_AUTHOR_EMAIL": _NOREPLY,
        "GIT_COMMITTER_NAME": "Tester",
        "GIT_COMMITTER_EMAIL": _NOREPLY,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
    }
    return env


def _run_git(
    cwd: Path, env: dict[str, str], *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if check and r.returncode != 0:
        raise AssertionError(f"git {args} failed rc={r.returncode}: {r.stderr[-500:]}")
    return r


def _make_scan_repo(tmp_path: Path, terms_bytes: bytes | None) -> tuple[Path, dict[str, str]]:
    env = _clean_env()
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(_ROOT / "scripts" / "leak_scan.py", repo / "scripts" / "leak_scan.py")
    (repo / ".gitignore").write_text(".leak_scan_terms\n", encoding="utf-8", newline="\n")
    (repo / "clean.txt").write_text("ordinary clean text\n", encoding="utf-8", newline="\n")
    _run_git(repo, env, "init", "-q", "-b", "main")
    _run_git(repo, env, "add", ".gitignore", "clean.txt", "scripts/leak_scan.py")
    _run_git(repo, env, "commit", "-qm", "init")
    if terms_bytes is not None:
        (repo / ".leak_scan_terms").write_bytes(terms_bytes)
    return repo, env


def _run_default_scan(
    repo: Path, env: dict[str, str], extra: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/leak_scan.py", *extra],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )


def test_read_terms_handles_utf8_bom_and_line_numbers(tmp_path: Path) -> None:
    p = tmp_path / ".leak_scan_terms"
    p.write_bytes(codecs.BOM_UTF8 + f"# header\n{_FAKE_TERM}\n".encode())
    assert _read_terms(p) == [(2, _FAKE_TERM)]
    patterns = load_private_patterns(p)
    assert patterns is not None
    assert list(patterns) == ["private term (line 2)"]
    assert patterns["private term (line 2)"].search(_FAKE_TERM.upper())


def test_derived_encodings_handle_utf8_bom(tmp_path: Path) -> None:
    p = tmp_path / ".leak_scan_terms"
    p.write_bytes(codecs.BOM_UTF8 + f"{_FAKE_TERM}\n".encode())
    enc = derived_encoded_patterns(p)
    b64 = base64.b64encode(_FAKE_TERM.encode("utf-8")).decode("ascii")
    hexed = _FAKE_TERM.encode("utf-8").hex()
    assert any(rx.search(b64) for rx in enc.values())
    assert any(rx.search(hexed) for rx in enc.values())


def test_cli_accepts_bom_terms_on_clean_tree(tmp_path: Path) -> None:
    repo, env = _make_scan_repo(tmp_path, codecs.BOM_UTF8 + f"{_FAKE_TERM}\n".encode())
    r = _run_default_scan(repo, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "leak scan clean" in r.stdout


def test_cli_planted_bom_term_caught_without_printing_term_value(tmp_path: Path) -> None:
    repo, env = _make_scan_repo(tmp_path, codecs.BOM_UTF8 + f"{_FAKE_TERM}\n".encode())
    (repo / "note.txt").write_text(f"mentions {_FAKE_TERM} inline\n", encoding="utf-8")
    _run_git(repo, env, "add", "note.txt")

    r = _run_default_scan(repo, env)
    combined = r.stdout + r.stderr
    assert r.returncode != 0
    assert "private term (line 1)" in r.stdout
    assert "note.txt" in r.stdout
    assert _FAKE_TERM not in combined
    assert "leak scan clean" not in r.stdout


def test_cli_planted_encoded_term_caught_without_printing_secret_forms(tmp_path: Path) -> None:
    repo, env = _make_scan_repo(tmp_path, f"{_FAKE_TERM}\n".encode())
    b64 = base64.b64encode(_FAKE_TERM.encode("utf-8")).decode("ascii")
    (repo / "blob.txt").write_text(f"payload {b64} end\n", encoding="utf-8")
    _run_git(repo, env, "add", "blob.txt")

    r = _run_default_scan(repo, env)
    combined = r.stdout + r.stderr
    assert r.returncode != 0
    assert "encoded private term" in r.stdout
    assert _FAKE_TERM not in combined and b64 not in combined


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\n\n",
        b"   \n\t\n",
        b"# only a comment\n\n",
        b"# first\n   # indented comment\n\n",
    ],
)
def test_cli_refuses_empty_or_comment_only_terms_by_default(tmp_path: Path, content: bytes) -> None:
    repo, env = _make_scan_repo(tmp_path, content)
    r = _run_default_scan(repo, env)
    assert r.returncode != 0
    assert r.returncode == 2
    assert "no usable terms" in r.stdout
    assert ".leak_scan_terms" in r.stdout
    assert "leak scan clean" not in r.stdout


def test_cli_refuses_missing_terms_by_default(tmp_path: Path) -> None:
    repo, env = _make_scan_repo(tmp_path, None)
    r = _run_default_scan(repo, env)
    assert r.returncode != 0
    assert ".leak_scan_terms is missing" in r.stdout
    assert "leak scan clean" not in r.stdout


def test_legacy_opt_in_flag_removed_and_env_ignored(tmp_path: Path) -> None:
    legacy_flag = "-" * 2 + "publish"
    src = (_ROOT / "scripts" / "leak_scan.py").read_text(encoding="utf-8")
    assert legacy_flag not in src
    assert "BALLAST_LEAK_SCAN_PUBLISH" not in src
    terms = tmp_path / ".leak_scan_terms"
    terms.write_text(f"{_FAKE_TERM}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main([legacy_flag], terms_path=terms)
    assert excinfo.value.code == 2

    env = dict(os.environ, BALLAST_LEAK_SCAN_PUBLISH="1")
    repo, base_env = _make_scan_repo(tmp_path / "clean", f"{_FAKE_TERM}\n".encode())
    r_env = _run_default_scan(repo, env | base_env)
    assert r_env.returncode == 0, r_env.stdout + r_env.stderr


def test_builtin_only_opt_out_unchanged_with_empty_or_missing_terms(tmp_path: Path) -> None:
    repo_empty, env_empty = _make_scan_repo(tmp_path / "empty", b"")
    assert _run_default_scan(repo_empty, env_empty, ("--builtin-only",)).returncode == 0
    repo_missing, env_missing = _make_scan_repo(tmp_path / "missing", None)
    assert _run_default_scan(repo_missing, env_missing, ("--builtin-only",)).returncode == 0

    sep = "\\"
    home_literal = "C:" + sep + "Users" + sep + "sampleuser" + sep
    (repo_missing / "path.txt").write_text(home_literal, encoding="utf-8")
    _run_git(repo_missing, env_missing, "add", "path.txt")
    r_hit = _run_default_scan(repo_missing, env_missing, ("--builtin-only",))
    assert r_hit.returncode == 1
    assert "home path (leaks username)" in r_hit.stdout
    assert "sampleuser" not in r_hit.stdout


def test_local_ci_leak_scan_step_is_default_invocation_and_refuses_empty(tmp_path: Path) -> None:
    leak_steps = [argv for label, argv in STEPS if label == "leak scan"]
    assert leak_steps == [[sys.executable, "scripts/leak_scan.py"]]
    argv = leak_steps[0]

    repo, env = _make_scan_repo(tmp_path, b"# comment only\n")
    r_empty = subprocess.run(
        argv,
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert r_empty.returncode != 0
    assert "no usable terms" in r_empty.stdout

    (repo / ".leak_scan_terms").write_bytes(f"{_FAKE_TERM}\n".encode())
    r_ok = subprocess.run(
        argv,
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr


class _HookRepo:
    def __init__(self, path: Path, env: dict[str, str]) -> None:
        self.path = path
        self.env = env

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return _run_git(self.path, self.env, *args, check=check)

    def commit(self, name: str, text: str = "clean\n", message: str = "change") -> None:
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        self.git("add", "-A", "-f", name)
        self.git("commit", "-q", "-m", message)

    def push(self, refspec: str) -> subprocess.CompletedProcess[str]:
        r = subprocess.run(
            ["git", "push", "origin", refspec],
            cwd=self.path,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        return r

    def remote_refs(self) -> str:
        return self.git("ls-remote", "origin").stdout


@pytest.fixture(scope="module")
def hook_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("hookseed")
    env = _clean_env()
    seed = _HookRepo(root, env)
    seed.git("init", "-q", "--bare", "-b", "main", "origin.git")
    seed.git("clone", "-q", "origin.git", "work")
    work = _HookRepo(root / "work", env)
    work.git("remote", "set-url", "origin", "../origin.git")
    work.git("switch", "-q", "-C", "main")
    for rel in (".githooks/pre-push", "scripts/leak_scan.py", ".gitignore"):
        target = work.path / rel
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(_ROOT / rel, target)
    (work.path / ".githooks" / "pre-push").chmod(0o755)
    work.git("add", "-A")
    old_env = env | {
        "GIT_AUTHOR_EMAIL": "old@example.com",
        "GIT_COMMITTER_EMAIL": "old@example.com",
    }
    _run_git(work.path, old_env, "commit", "-qm", "base")
    work.git("push", "-q", "origin", "main")
    work.git("config", "core.hooksPath", ".githooks")
    (work.path / ".leak_scan_terms").write_text(f"{_FAKE_TERM}\n", encoding="utf-8")
    work.git("switch", "-q", "-c", "topic")
    return root, env


@pytest.fixture
def hook_repo(tmp_path: Path, hook_seed: tuple[Path, dict[str, str]]) -> _HookRepo:
    src_root, env = hook_seed
    shutil.copytree(src_root, tmp_path / "copied")
    return _HookRepo(tmp_path / "copied" / "work", env)


@pytest.mark.parametrize("terms_text", ["", "# comment only\n\n", "   \n\t\n"])
def test_pre_push_hook_refuses_empty_or_comment_only_terms(
    hook_repo: _HookRepo, terms_text: str
) -> None:
    (hook_repo.path / ".leak_scan_terms").write_text(terms_text, encoding="utf-8", newline="\n")
    hook_repo.commit("one.txt")
    before = hook_repo.remote_refs()
    result = hook_repo.push("topic")
    assert result.returncode != 0
    assert "leak scan failed" in result.stderr
    assert "no usable terms" in result.stderr
    assert hook_repo.remote_refs() == before


def test_pre_push_hook_refuses_planted_term_from_bom_terms_without_leaking(
    hook_repo: _HookRepo,
) -> None:
    (hook_repo.path / ".leak_scan_terms").write_bytes(codecs.BOM_UTF8 + f"{_FAKE_TERM}\n".encode())
    hook_repo.commit("leakfile.txt", f"contains {_FAKE_TERM} here\n")
    result = hook_repo.push("topic")
    assert result.returncode != 0
    assert "leak scan failed" in result.stderr
    assert "private term (line 1)" in result.stderr
    assert _FAKE_TERM not in (result.stdout + result.stderr)


def test_pre_push_hook_allows_clean_push_with_nonempty_terms(hook_repo: _HookRepo) -> None:
    hook_repo.commit("two.txt")
    result = hook_repo.push("topic")
    assert result.returncode == 0, result.stderr
    assert "refs/heads/topic" in hook_repo.remote_refs()
