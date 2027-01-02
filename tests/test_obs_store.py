"""OBS-1: a run's trace persists to runs/<run_id>.json and round-trips."""

from __future__ import annotations

from pathlib import Path

import pytest

from ballast.core.trace import Trace
from ballast.gateway.gateway import Gateway
from ballast.gateway.types import Answer, HookResult, Request
from ballast.obs import store as obs_store
from ballast.obs.store import default_runs_dir, load_trace, save_trace


def test_save_and_load_trace(tmp_path: Path) -> None:
    trace = Trace(run_id="run-xyz")
    trace.record_node("retrieve", "3 chunks")
    trace.record_decision("critic", "pass", "supported")

    path = save_trace(trace, runs_dir=tmp_path)
    assert path.name == "run-xyz.json"

    loaded = load_trace("run-xyz", runs_dir=tmp_path)
    assert loaded["run_id"] == "run-xyz"
    assert loaded["nodes"][0]["name"] == "retrieve"
    assert loaded["decisions"][0]["outcome"] == "pass"
    assert loaded["decisions"][0]["rule"] == ""


def test_default_runs_dir_uses_cwd_outside_clone_and_honors_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_site_root = tmp_path / "site_packages_parent"
    fake_site_root.mkdir()
    work_dir = tmp_path / "user_project"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(obs_store, "REPO_ROOT", fake_site_root)
    monkeypatch.setattr(obs_store, "_DEFAULT_REPO_RUNS", fake_site_root / "runs")
    monkeypatch.setattr(obs_store, "RUNS_DIR", fake_site_root / "runs")

    assert default_runs_dir() == work_dir / "runs"
    saved = save_trace(Trace(run_id="pkg-run"))
    assert saved == work_dir / "runs" / "pkg-run.json"
    assert not (fake_site_root / "runs").exists()

    custom_override = tmp_path / "override_runs"
    monkeypatch.setattr(obs_store, "RUNS_DIR", custom_override)
    assert default_runs_dir() == custom_override


def test_gateway_decision_rule_round_trips_through_trace_store(tmp_path: Path) -> None:
    class BlockInput:
        name = "input-guard"

        def check(self, request: Request) -> HookResult:
            return HookResult.block("pii", "sensitive input")

    def handler(question: str, correction: str | None) -> Answer:
        raise AssertionError("Blocked input must not reach the handler")

    trace = Trace(run_id="gateway-rule")
    response = Gateway(handler, pre_hooks=[BlockInput()], trace=trace).process("hello")
    assert response.blocked is True
    save_trace(trace, runs_dir=tmp_path)

    loaded = load_trace("gateway-rule", runs_dir=tmp_path)
    assert loaded["decisions"] == [
        {
            "kind": "gateway.input",
            "outcome": "block",
            "reason": "",
            "rule": "pii",
            "hook": "input-guard",
        }
    ]
