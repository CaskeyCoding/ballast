from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "local_ci.py"
WORKFLOW = ROOT / ".github" / "workflows" / "contributor-checks.yml"

MAINTAINER_STEPS = [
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

CONTRIBUTOR_STEPS = [
    ("secret scan", [sys.executable, "scripts/secret_scan.py"]),
    ("leak scan", [sys.executable, "scripts/leak_scan.py", "--builtin-only"]),
    ("dependency audit", [sys.executable, "scripts/dep_audit.py"]),
    ("ruff check", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
    (
        "ruff format --check",
        [sys.executable, "-m", "ruff", "format", "--check", "src", "tests"],
    ),
    ("mypy", [sys.executable, "-m", "mypy"]),
    ("pytest", [sys.executable, "-m", "pytest"]),
]

Call = tuple[list[str], dict[str, str] | None]


def _load_local_ci() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ballast_local_ci_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _install_fake_run(
    local_ci: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    failed_argvs: list[list[str]] | None = None,
    fail_closed_leak_scan: bool = False,
) -> list[Call]:
    calls: list[Call] = []
    failures = failed_argvs or []

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None
    ) -> subprocess.CompletedProcess[list[str]]:
        assert cwd == ROOT
        calls.append((list(argv), None if env is None else dict(env)))
        if fail_closed_leak_scan and argv == MAINTAINER_STEPS[1][1]:
            print(
                "LEAK SCAN FAILED: .leak_scan_terms is missing; "
                "the scan cannot prove the tree clean"
            )
            return subprocess.CompletedProcess(argv, 2)
        returncode = 1 if list(argv) in failures else 0
        return subprocess.CompletedProcess(argv, returncode)

    monkeypatch.setattr(local_ci.subprocess, "run", fake_run)
    return calls


def test_contributor_happy_path_relaxes_only_documented_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local_ci = _load_local_ci()
    monkeypatch.setenv("BALLAST_STRICT_LOCK", "1")
    monkeypatch.setenv("LOCAL_CI_TEST_SENTINEL", "preserved")
    calls = _install_fake_run(local_ci, monkeypatch)

    result = local_ci.main(["--contributor"])

    assert result == 0
    assert all(argv != MAINTAINER_STEPS[-1][1] for argv, _ in calls)
    assert [argv for argv, _ in calls] == [argv for _, argv in CONTRIBUTOR_STEPS]
    for (label, _), (_, env) in zip(CONTRIBUTOR_STEPS, calls, strict=True):
        if label == "pytest":
            assert env is not None
            assert "BALLAST_STRICT_LOCK" not in env
            assert env["LOCAL_CI_TEST_SENTINEL"] == "preserved"
        else:
            assert env is None

    output = capsys.readouterr().out
    assert "=== leak scan [RELAXED] ===" in output
    assert "=== pytest [RELAXED] ===" in output
    assert "=== eval gate [SKIPPED] ===" in output
    summary = output.split("Contributor mode relaxed or skipped checks:", 1)[1]
    assert "leak scan" in summary
    assert "fail-closed private-terms scan" in summary
    assert "--builtin-only" in summary
    assert ".leak_scan_terms" in summary
    assert "pytest" in summary
    assert "BALLAST_STRICT_LOCK" in summary
    assert "eval gate" in summary
    assert "maintainer" in summary
    assert "no paid model evaluation" in summary
    assert output.rstrip().endswith("local-ci PASSED (contributor mode)")


@pytest.mark.parametrize(
    ("failed_label", "failed_argv"),
    CONTRIBUTOR_STEPS,
    ids=[label for label, _ in CONTRIBUTOR_STEPS],
)
def test_contributor_reports_each_executed_step_failure(
    failed_label: str,
    failed_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_ci = _load_local_ci()
    calls = _install_fake_run(local_ci, monkeypatch, failed_argvs=[failed_argv])

    result = local_ci.main(["--contributor"])

    assert result == 1
    assert len(calls) == 7
    output = capsys.readouterr().out
    assert f"local-ci FAILED: {failed_label}" in output
    assert "local-ci PASSED" not in output
    assert "Contributor mode relaxed or skipped checks:" in output


def test_default_mode_preserves_maintainer_plan_and_fresh_clone_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local_ci = _load_local_ci()
    monkeypatch.delenv("BALLAST_STRICT_LOCK", raising=False)
    calls = _install_fake_run(
        local_ci,
        monkeypatch,
        failed_argvs=[MAINTAINER_STEPS[6][1], MAINTAINER_STEPS[7][1]],
        fail_closed_leak_scan=True,
    )

    result = local_ci.main([])

    assert result == 1
    assert [argv for argv, _ in calls] == [argv for _, argv in MAINTAINER_STEPS]
    assert calls[1][0] == [sys.executable, "scripts/leak_scan.py"]
    pytest_env = calls[6][1]
    assert pytest_env is not None
    assert pytest_env["BALLAST_STRICT_LOCK"] == "1"
    assert calls[7][0] == [sys.executable, "-m", "ballast.eval.gate"]
    output = capsys.readouterr().out
    assert "LEAK SCAN FAILED: .leak_scan_terms is missing" in output
    assert "local-ci FAILED: leak scan, pytest, eval gate" in output
    assert "Contributor mode relaxed or skipped checks:" not in output


def test_default_mode_all_green_prints_maintainer_success(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local_ci = _load_local_ci()
    calls = _install_fake_run(local_ci, monkeypatch)

    result = local_ci.main([])

    assert result == 0
    assert len(calls) == 8
    output = capsys.readouterr().out
    assert output.rstrip().endswith("local-ci PASSED")
    assert "local-ci PASSED (contributor mode)" not in output


def test_default_mode_never_skips_eval_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local_ci = _load_local_ci()
    calls = _install_fake_run(local_ci, monkeypatch, failed_argvs=[MAINTAINER_STEPS[7][1]])

    result = local_ci.main([])

    assert result == 1
    assert calls[-1][0] == [sys.executable, "-m", "ballast.eval.gate"]
    assert "local-ci FAILED: eval gate" in capsys.readouterr().out


def test_help_documents_contributor_mode() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0
    assert "--contributor" in result.stdout


def test_contributor_workflow_is_secretless_read_only_pull_request_ci() -> None:
    assert WORKFLOW.is_file()
    text = WORKFLOW.read_text(encoding="utf-8")

    assert "pull_request:" in text
    assert "pull_request_target" not in text
    assert "permissions:" in text
    assert "contents: read" in text
    assert "persist-credentials: false" in text
    assert "fetch-depth: 0" in text
    assert "github.event.pull_request.head.sha" in text
    assert "secrets." not in text
    assert "secrets[" not in text
    assert "ANTHROPIC_API_KEY" not in text
    assert "AWS_" not in text
    assert "python scripts/local_ci.py --contributor" in text
    assert "timeout-minutes:" in text

    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict)
    assert "pull_request" in triggers
    assert triggers["pull_request"]["branches"] == ["main"]
    assert triggers["pull_request"]["types"] == ["opened", "synchronize", "reopened"]
    assert data["permissions"] == {"contents": "read"}

    steps = data["jobs"]["contributor-checks"]["steps"]
    checkout = next(
        step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout["with"] == {
        "ref": "${{ github.event.pull_request.head.sha }}",
        "persist-credentials": False,
        "fetch-depth": 0,
    }


def test_contributor_documentation_and_make_target_are_consistent() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    for document in (readme, contributing):
        assert "scripts/local_ci.py --contributor" in document
        assert "make local-ci-contributor" in document

    support_section = re.search(r"## Support and contribution\n(.*?)\n## Quickstart", readme, re.S)
    assert support_section is not None
    support_text = support_section.group(1)
    assert "scripts/local_ci.py --contributor" in support_text
    assert "make local-ci-contributor" in support_text
    assert ".leak_scan_terms" in support_text
    assert "--builtin-only" in support_text
    assert "strict lockfile pytest" in support_text
    assert "maintainer eval gate" in support_text
    assert "fails closed" in support_text
    assert "exit 2" in support_text
    assert "fails closed" in contributing

    module_forms = re.search(
        r"### No `make`\? Use the module forms\n(.*?)\n## Commands", readme, re.S
    )
    assert module_forms is not None
    assert "Outside contributors" not in module_forms.group(1)
    assert (
        "python scripts/local_ci.py --contributor  "
        "# contributor checks: secretless, prints relaxed/skipped" in module_forms.group(1)
    )
    original_commands = (
        "python scripts/secret_scan.py",
        "python scripts/leak_scan.py --builtin-only",
        "python scripts/dep_audit.py",
        "python -m ruff check src tests",
        "python -m ruff format --check src tests",
        "python -m mypy",
        "python -m pytest",
    )
    for command in original_commands:
        assert command in contributing

    described_targets = dict(re.findall(r"^([a-zA-Z_-]+):.*?## (.+)$", makefile, re.M))
    assert "local-ci-contributor" in described_targets
    assert "\tpython scripts/local_ci.py --contributor" in makefile
    commands_block = re.search(r"## Commands\s+```bash\n(.*?)```", readme, re.S)
    assert commands_block is not None
    assert (
        "make local-ci-contributor   # contributor checks "
        "(no private terms, strict lock or eval gate)" in commands_block.group(1)
    )
