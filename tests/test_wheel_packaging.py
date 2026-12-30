"""Packaging and wheel smoke tests for the `ballast-llm` distribution."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"

_CLOUD_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _CLOUD_ENV_VARS}
    if extra:
        env.update(extra)
    return env


def test_pyproject_declares_ballast_llm_cli_and_package_data() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "ballast-llm"
    assert project["scripts"]["ballast"] == "ballast.cli:main"

    setuptools_cfg = data["tool"]["setuptools"]
    assert setuptools_cfg["packages"]["find"]["where"] == ["src"]

    pkg_data = setuptools_cfg["package-data"]
    assert "py.typed" in pkg_data["ballast"]
    assert "policy.yaml" in pkg_data["ballast.gateway"]


def test_built_wheel_contents_and_offline_smoke(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()

    build_dir = ROOT / "build"
    build_existed = build_dir.exists()
    try:
        build = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                str(wheel_dir),
                str(ROOT),
            ],
            cwd=tmp_path,
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if not build_existed and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
    assert build.returncode == 0, f"wheel build failed:\n{build.stdout}\n{build.stderr}"

    wheels = list(wheel_dir.glob("ballast_llm-*.whl"))
    assert len(wheels) == 1, f"expected one ballast_llm wheel, found {wheels}"
    wheel_path = wheels[0]

    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
        assert "ballast/__init__.py" in names
        assert "ballast/cli.py" in names
        assert "ballast/py.typed" in names
        assert "ballast/gateway/policy.yaml" in names

        if (ROOT / "src" / "ballast" / "mcp" / "server.py").is_file():
            assert "ballast/mcp/server.py" in names

        entry_points_members = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        assert len(entry_points_members) == 1
        entry_points = zf.read(entry_points_members[0]).decode("utf-8")
        assert "[console_scripts]" in entry_points
        assert "ballast = ballast.cli:main" in entry_points

        forbidden_prefixes = (
            "tests/",
            "eval/",
            "corpus/",
            "scripts/",
            "proposals/",
            ".githooks/",
        )
        leaked = [
            n
            for n in names
            if n.startswith(forbidden_prefixes) or ".leak_scan_terms" in n or Path(n).name == ".env"
        ]
        assert not leaked, f"wheel leaked non-package files: {leaked}"

        unpacked = tmp_path / "site"
        zf.extractall(unpacked)

    # Verify PolicyGuard.from_yaml(), `ballast --version`, and `ballast guard` outside the repo.
    smoke_env = _clean_env({"PYTHONPATH": str(unpacked)})
    # Run from tmp_path so the checkout's src/ is not on sys.path; -s avoids user site overrides.
    policy_check = subprocess.run(
        [
            sys.executable,
            "-s",
            "-c",
            (
                "import pathlib; "
                "import ballast.gateway.policy as p; "
                "guard = p.PolicyGuard.from_yaml(); "
                "print(pathlib.Path(p.__file__).resolve())"
            ),
        ],
        cwd=tmp_path,
        env=smoke_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert policy_check.returncode == 0, policy_check.stderr
    assert str(unpacked.resolve()) in policy_check.stdout

    version_check = subprocess.run(
        [
            sys.executable,
            "-s",
            "-c",
            "from ballast.cli import main; raise SystemExit(main(['--version']))",
        ],
        cwd=tmp_path,
        env=smoke_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert version_check.returncode == 0, version_check.stderr
    assert version_check.stdout.strip().startswith("ballast ")

    guard_check = subprocess.run(
        [
            sys.executable,
            "-s",
            "-c",
            (
                "from ballast.cli import main; "
                "raise SystemExit(main(['guard', 'Email pat@example.com', '--json']))"
            ),
        ],
        cwd=tmp_path,
        env=smoke_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_check.returncode == 0, guard_check.stderr
    guard_payload = json.loads(guard_check.stdout)
    assert guard_payload["blocked"] is False
    assert guard_payload["redacted"] == "Email [REDACTED_EMAIL]"
