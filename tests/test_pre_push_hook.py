"""The pre-push hook lets clean topic branches out and refuses everything else.

Each test makes a real `git push` from a clone to a local bare repository with the real hook and
the real leak scanner, then checks what arrived. No network and no private terms are involved.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_NOREPLY = "1+tester@users.noreply.github.com"
_TERM = "secretcodename"


class Repo:
    """A clone of a local bare `origin`, with the hook active."""

    def __init__(self, path: Path, env: dict[str, str]) -> None:
        self.path = path
        self.env = env

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["git", *args], cwd=self.path, env=self.env, capture_output=True, text=True
        )
        if check and result.returncode != 0:
            raise AssertionError(f"git {args} failed: {result.stderr}")
        return result

    def commit(
        self,
        name: str,
        text: str = "clean\n",
        *,
        message: str = "change",
        author: str = _NOREPLY,
        committer: str = _NOREPLY,
    ) -> None:
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        self.git("add", "-A", "-f", name)
        env = self.env | {"GIT_AUTHOR_EMAIL": author, "GIT_COMMITTER_EMAIL": committer}
        Repo(self.path, env).git("commit", "-q", "-m", message)

    def push(self, refspec: str) -> subprocess.CompletedProcess[str]:
        return self.git("push", "origin", refspec, check=False)

    def remote_refs(self) -> str:
        return self.git("ls-remote", "origin").stdout


@pytest.fixture(scope="module")
def seed_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    """Build the starting repositories once; each test works on its own copy."""
    root = tmp_path_factory.mktemp("seed")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    # Some shells set this Windows safeguard already. Drop it, so the hook has to protect itself.
    env = {k: v for k, v in env.items() if k.lower() != "nodefaultcurrentdirectoryinexepath"}
    env |= {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Tester",
        "GIT_AUTHOR_EMAIL": _NOREPLY,
        "GIT_COMMITTER_NAME": "Tester",
        "GIT_COMMITTER_EMAIL": _NOREPLY,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    }
    seed = Repo(root, env)
    seed.git("init", "-q", "--bare", "-b", "main", "origin.git")
    seed.git("clone", "-q", "origin.git", "work")
    work = Repo(root / "work", env)
    work.git("remote", "set-url", "origin", "../origin.git")  # relative, so copies stay separate
    work.git("switch", "-q", "-C", "main")
    for name in (".githooks/pre-push", "scripts/leak_scan.py", ".gitignore"):
        target = work.path / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy(_ROOT / name, target)
    (work.path / ".githooks" / "pre-push").chmod(0o755)
    work.git("add", "-A")
    # origin/main may already hold commits with other identities; they are public and not rechecked.
    Repo(work.path, env | {"GIT_AUTHOR_EMAIL": "old@example.com"}).git("commit", "-qm", "base")
    work.git("push", "-q", "origin", "main")  # before the hook is active
    work.git("config", "core.hooksPath", ".githooks")
    (work.path / ".leak_scan_terms").write_text(f"{_TERM}\n", encoding="utf-8")
    work.git("switch", "-q", "-c", "topic")
    return root, env


@pytest.fixture
def repo(tmp_path: Path, seed_dir: tuple[Path, dict[str, str]]) -> Repo:
    root, env = seed_dir
    shutil.copytree(root, tmp_path / "repos")
    return Repo(tmp_path / "repos" / "work", env)


def _refused(repo: Repo, refspec: str, reason: str) -> None:
    before = repo.remote_refs()
    result = repo.push(refspec)
    assert result.returncode != 0
    assert reason in result.stderr
    assert repo.remote_refs() == before


def test_allows_a_clean_topic_branch(repo: Repo) -> None:
    repo.commit("one.txt")
    repo.commit("two.txt")
    result = repo.push("topic")
    assert result.returncode == 0, result.stderr
    assert "refs/heads/topic" in repo.remote_refs()


def test_allows_a_rewritten_topic_branch(repo: Repo) -> None:
    repo.commit("one.txt", message="first try")
    assert repo.push("topic").returncode == 0
    repo.git("commit", "-q", "--amend", "-m", "second try")
    result = repo.push("+topic")
    assert result.returncode == 0, result.stderr


def test_linked_worktree_uses_shared_terms_and_leaves_its_index_alone(repo: Repo) -> None:
    repo.git("worktree", "add", "-q", "../linked", "-b", "linked", "origin/main")
    linked = Repo(repo.path.parent / "linked", repo.env)
    linked.commit("one.txt")
    result = linked.push("linked")
    assert result.returncode == 0, result.stderr
    assert linked.git("status", "--porcelain").stdout == ""
    linked.commit("two.txt", f"{_TERM}\n")
    _refused(linked, "linked", "leak scan failed")
    assert linked.git("status", "--porcelain").stdout == ""


@pytest.mark.parametrize("refspec", ["topic:main", "+topic:main"])
def test_refuses_a_push_to_main(repo: Repo, refspec: str) -> None:
    repo.commit("one.txt")
    _refused(repo, refspec, "main changes only through a pull request")


def test_refuses_when_only_one_of_several_refs_is_bad(repo: Repo) -> None:
    repo.commit("one.txt")
    before = repo.remote_refs()
    result = repo.git("push", "origin", "topic:good", "topic:main", check=False)
    assert result.returncode != 0
    assert repo.remote_refs() == before


def test_refuses_unrelated_history(repo: Repo) -> None:
    repo.git("switch", "-q", "--orphan", "private")
    repo.commit("private.txt")
    repo.git("switch", "-q", "topic")  # the hook runs from the checked-out branch
    _refused(repo, "private", "does not descend from origin/main")


def test_refuses_a_branch_behind_main(repo: Repo) -> None:
    repo.git("branch", "old", "origin/main")
    repo.commit("one.txt")
    repo.git("update-ref", "refs/remotes/origin/main", "topic")
    _refused(repo, "old", "does not descend from origin/main")


def test_refuses_a_merge_that_carries_unrelated_history(repo: Repo) -> None:
    repo.git("switch", "-q", "--orphan", "private")
    repo.commit("private.txt")
    repo.git("switch", "-q", "topic")
    repo.git("merge", "-q", "--allow-unrelated-histories", "-m", "merge", "private")
    _refused(repo, "topic", "merges in a history that is not from origin/main")


def test_refuses_a_leak_in_the_files(repo: Repo) -> None:
    repo.commit("one.txt", f"about {_TERM}\n")
    _refused(repo, "topic", "leak scan failed")


def test_refuses_a_leak_that_a_later_commit_removed(repo: Repo) -> None:
    repo.commit("one.txt", f"about {_TERM}\n")
    repo.commit("one.txt", "clean\n")
    _refused(repo, "topic", "leak scan failed")


def test_refuses_a_leak_in_a_commit_message(repo: Repo) -> None:
    repo.commit("one.txt", message=f"add {_TERM}")
    _refused(repo, "topic", "leak scan failed")


def test_refuses_a_leak_when_the_branch_weakens_the_scanner(repo: Repo) -> None:
    repo.commit("scripts/leak_scan.py", "raise SystemExit(0)\n")
    repo.commit("one.txt", f"about {_TERM}\n")
    _refused(repo, "topic", "leak scan failed")


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows looks in the current folder")
def test_does_not_run_a_git_program_planted_in_the_commit(repo: Repo) -> None:
    # Any program that is not git will do: if the scanner ran it, the scan of this clean commit
    # would fail and the push would be refused.
    planted = Path(os.environ["SystemRoot"]) / "System32" / "whoami.exe"
    shutil.copy(planted, repo.path / "git.exe")
    repo.commit("one.txt")
    repo.git("add", "-f", "git.exe")
    repo.git("commit", "-q", "-m", "planted program")
    result = repo.push("topic")
    assert result.returncode == 0, result.stderr


def test_refuses_the_terms_file_itself(repo: Repo) -> None:
    repo.commit(".leak_scan_terms", "unrelated\n")
    _refused(repo, "topic", "leak scan failed")


def test_refuses_when_the_terms_file_is_missing(repo: Repo) -> None:
    repo.commit("one.txt")
    (repo.path / ".leak_scan_terms").unlink()
    _refused(repo, "topic", ".leak_scan_terms is missing")


@pytest.mark.parametrize("role", ["author", "committer"])
def test_refuses_a_personal_email(repo: Repo, role: str) -> None:
    repo.commit("one.txt", **{role: "person@example.com"})
    repo.commit("two.txt")  # the tip is fine; the earlier commit is not
    _refused(repo, "topic", "must use the GitHub noreply identity")


def test_refuses_a_tag(repo: Repo) -> None:
    repo.git("tag", "v1")
    _refused(repo, "v1", "only topic branches may be pushed")


def test_refuses_a_deletion(repo: Repo) -> None:
    repo.commit("one.txt")
    assert repo.push("topic").returncode == 0
    _refused(repo, ":topic", "does not allow deleting")


def test_refuses_when_origin_main_is_unknown(repo: Repo) -> None:
    repo.commit("one.txt")
    repo.git("update-ref", "-d", "refs/remotes/origin/main")
    _refused(repo, "topic", "origin/main is unknown")
