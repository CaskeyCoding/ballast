from __future__ import annotations

import argparse
import os
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import ballast.core.ingest as ingest_mod
from ballast import cli
from ballast.core.config import ModelRegistry, Settings
from ballast.eval import run_cli
from ballast.eval import schema as schema_mod


class _ControlStopError(Exception):
    pass


class _SpyGoldenPath:
    def __init__(self, inner: Path, events: list[str]) -> None:
        self._inner = inner
        self._events = events

    def is_file(self) -> bool:
        self._events.append("clone_check")
        return self._inner.is_file()


@pytest.fixture(autouse=True)
def _offline_isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network forbidden in offline combined tests")

    monkeypatch.setattr(socket.socket, "connect", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    for name in tuple(os.environ):
        if (
            name.startswith("AWS_")
            or name.endswith("_API_KEY")
            or name.endswith("_SECRET_ID")
            or name.endswith("_TOKEN")
        ):
            monkeypatch.delenv(name, raising=False)
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_PROFILE",
        "OFFLINE",
        "OFFLINE_MODE",
        "OPENAI_MODEL",
        "BALLAST_EVAL_CORPUS_DIR",
        "BALLAST_EVAL_STRICT_FRONTMATTER",
        "BALLAST_EVAL_POLICY_PATH",
        "LLM_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("CREDENTIAL_SOURCE", "env_only")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "user_db"))


def _make_corpus_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "sample.md").write_text("Sample heading\n\nbody text\n", encoding="utf-8")
    return root


def _make_golden_file(path: Path) -> Path:
    path.write_bytes(b"{}\n")
    return path


def _user_db_snapshot(user_db: Path) -> dict[str, bytes]:
    if not user_db.exists():
        return {}
    return {
        str(p.relative_to(user_db)): p.read_bytes()
        for p in sorted(user_db.rglob("*"))
        if p.is_file()
    }


def _install_forbidden_spies(monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> list[str]:
    calls: list[str] = []

    def _make_spy(name: str) -> Callable[..., Any]:
        def _spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"unexpected call to {name}")

        return _spy

    for name in names:
        monkeypatch.setattr(run_cli, name, _make_spy(name))
    return calls


_ALL_HEAVY_NAMES = (
    "validate_run_model_inputs",
    "create_registry",
    "get_embedder",
    "get_store",
    "build_index",
    "create_client",
    "run_metadata",
    "append_entry",
)


def test_run_cli_offline_env_refuses_before_model_index_or_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    calls = _install_forbidden_spies(monkeypatch, _ALL_HEAVY_NAMES)
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "offline" in captured.err.lower()
    assert "Traceback" not in captured.err
    assert calls == []
    assert not user_db.exists()
    assert _user_db_snapshot(user_db) == before == {}


def test_run_cli_offline_env_from_offline_mode_variable_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    custom = _make_corpus_dir(tmp_path / "custom_docs")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setenv("OFFLINE_MODE", "true")
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    calls = _install_forbidden_spies(monkeypatch, _ALL_HEAVY_NAMES)
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "offline" in captured.err.lower()
    assert "Traceback" not in captured.err
    assert calls == []
    assert _user_db_snapshot(user_db) == before


def test_run_cli_non_offline_passes_offline_gate_to_model_validation_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    custom = _make_corpus_dir(tmp_path / "custom_docs")
    golden = _make_golden_file(tmp_path / "golden.jsonl")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", golden)
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    validation_calls: list[str] = []

    def _spy_validate(settings: Settings) -> None:
        validation_calls.append("model_validation")
        raise _ControlStopError("control reached model validation")

    monkeypatch.setattr(run_cli, "validate_run_model_inputs", _spy_validate)
    blocked_calls = _install_forbidden_spies(
        monkeypatch,
        (
            "create_registry",
            "get_embedder",
            "get_store",
            "build_index",
            "create_client",
            "run_metadata",
            "append_entry",
        ),
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(_ControlStopError, match="control reached model validation"):
        run_cli.main()

    assert validation_calls == ["model_validation"]
    assert blocked_calls == []
    captured = capsys.readouterr()
    assert "requires a live LLM provider" not in captured.err
    assert "offline" not in captured.err.lower()
    assert _user_db_snapshot(user_db) == before


def test_run_cli_clone_check_uses_custom_corpus_dir_when_default_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    custom = _make_corpus_dir(tmp_path / "custom_docs")
    absent_default = tmp_path / "absent_default_corpus"
    golden = _make_golden_file(tmp_path / "golden.jsonl")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setattr(run_cli, "CORPUS_DIR", absent_default)
    monkeypatch.setattr(ingest_mod, "CORPUS_DIR", absent_default)
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", golden)
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    validation_calls: list[str] = []

    def _spy_validate(settings: Settings) -> None:
        validation_calls.append("model_validation")
        raise _ControlStopError("control reached model validation")

    monkeypatch.setattr(run_cli, "validate_run_model_inputs", _spy_validate)
    blocked_calls = _install_forbidden_spies(
        monkeypatch,
        (
            "create_registry",
            "get_embedder",
            "get_store",
            "build_index",
            "create_client",
            "run_metadata",
            "append_entry",
        ),
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(_ControlStopError, match="control reached model validation"):
        run_cli.main()

    assert validation_calls == ["model_validation"]
    assert blocked_calls == []
    assert not absent_default.exists()
    captured = capsys.readouterr()
    assert "clone" not in captured.err.lower()
    assert "Traceback" not in captured.err
    assert _user_db_snapshot(user_db) == before


def test_run_cli_clone_check_refuses_missing_custom_corpus_even_if_default_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    default_corpus = tmp_path / "default_corpus"
    default_corpus.mkdir()
    missing_custom = tmp_path / "missing_custom_docs"
    golden = _make_golden_file(tmp_path / "golden.jsonl")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(missing_custom))
    monkeypatch.setattr(run_cli, "CORPUS_DIR", default_corpus)
    monkeypatch.setattr(ingest_mod, "CORPUS_DIR", default_corpus)
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", golden)
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    calls = _install_forbidden_spies(monkeypatch, _ALL_HEAVY_NAMES)
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "clone" in captured.err
    assert "Traceback" not in captured.err
    assert calls == []
    assert not missing_custom.exists()
    assert _user_db_snapshot(user_db) == before


def test_run_cli_clone_check_refuses_missing_golden_with_custom_corpus_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    custom = _make_corpus_dir(tmp_path / "custom_docs")
    absent_golden = tmp_path / "absent_golden.jsonl"
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", absent_golden)
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])
    calls = _install_forbidden_spies(monkeypatch, _ALL_HEAVY_NAMES)
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "clone" in captured.err
    assert "Traceback" not in captured.err
    assert calls == []
    assert _user_db_snapshot(user_db) == before


def test_cli_eval_allows_valid_custom_corpus_dir_without_default_corpus_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    custom = _make_corpus_dir(tmp_path / "custom_docs")
    missing_default = tmp_path / "missing_default_corpus"
    golden = _make_golden_file(tmp_path / "golden.jsonl")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setattr(run_cli, "CORPUS_DIR", missing_default)
    monkeypatch.setattr(ingest_mod, "CORPUS_DIR", missing_default)
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", golden)
    monkeypatch.setattr(schema_mod, "GOLDEN_PATH", golden)
    monkeypatch.setattr(sys, "argv", ["ballast", "eval", "--limit", "1"])
    assert not hasattr(cli, "CORPUS_DIR")
    validation_calls: list[str] = []

    def _spy_validate(settings: Settings) -> None:
        validation_calls.append("model_validation")
        raise _ControlStopError("control reached model validation")

    monkeypatch.setattr(run_cli, "validate_run_model_inputs", _spy_validate)
    blocked_calls = _install_forbidden_spies(
        monkeypatch,
        (
            "create_registry",
            "get_embedder",
            "get_store",
            "build_index",
            "create_client",
            "run_metadata",
            "append_entry",
        ),
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(_ControlStopError, match="control reached model validation"):
        cli.main(["eval", "--limit", "1"])

    assert validation_calls == ["model_validation"]
    assert blocked_calls == []
    assert not missing_default.exists()
    captured = capsys.readouterr()
    assert "requires a repository clone" not in captured.err
    assert "clone" not in captured.err.lower()
    assert "Traceback" not in captured.err
    assert _user_db_snapshot(user_db) == before


def test_cli_eval_missing_default_and_unset_override_still_refuses_via_run_cli_clone_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_db = tmp_path / "user_db"
    missing_default = tmp_path / "missing_default_corpus"
    golden = _make_golden_file(tmp_path / "golden.jsonl")
    monkeypatch.delenv("BALLAST_EVAL_CORPUS_DIR", raising=False)
    monkeypatch.setattr(run_cli, "CORPUS_DIR", missing_default)
    monkeypatch.setattr(ingest_mod, "CORPUS_DIR", missing_default)
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", golden)
    monkeypatch.setattr(schema_mod, "GOLDEN_PATH", golden)
    monkeypatch.setattr(sys, "argv", ["ballast", "eval", "--limit", "1"])
    calls = _install_forbidden_spies(monkeypatch, _ALL_HEAVY_NAMES)
    before = _user_db_snapshot(user_db)

    rc = cli.main(["eval", "--limit", "1"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "clone" in captured.err
    assert "Traceback" not in captured.err
    assert calls == []
    assert not missing_default.exists()
    assert _user_db_snapshot(user_db) == before


def _install_order_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    offline: bool,
    golden_exists: bool,
) -> tuple[list[str], list[str], list[str], Path]:
    events: list[str] = []
    registry_calls: list[str] = []
    user_db = tmp_path / "user_db"
    custom_corpus = _make_corpus_dir(tmp_path / "order_docs")
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom_corpus))
    settings_obj = Settings(
        offline_mode=offline,
        embedder="hashing",
        chroma_dir=user_db,
        vector_store="memory",
        credential_source="env_only",
    )
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])

    original_stdio = run_cli._reconfigure_stdio
    original_corpus_env = run_cli.eval_corpus_from_env
    original_corpus_resolve = run_cli.resolve_eval_corpus_options
    original_policy_resolve = run_cli.resolve_eval_policy_options
    original_parse_args = argparse.ArgumentParser.parse_args

    def _spy_stdio() -> None:
        events.append("stdio")
        original_stdio()

    def _spy_corpus_env(*args: Any, **kwargs: Any) -> Any:
        events.append("corpus_env")
        return original_corpus_env(*args, **kwargs)

    def _spy_corpus_resolve(*args: Any, **kwargs: Any) -> Any:
        events.append("corpus_resolve")
        return original_corpus_resolve(*args, **kwargs)

    def _spy_policy_resolve(*args: Any, **kwargs: Any) -> Any:
        events.append("policy_resolve")
        return original_policy_resolve(*args, **kwargs)

    def _spy_parse_args(self: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> Any:
        result = original_parse_args(self, *args, **kwargs)
        events.append("args_parsed")
        return result

    def _fake_settings_factory() -> Settings:
        events.append("settings_init")
        return settings_obj

    def _spy_validate(settings: Settings) -> None:
        events.append("model_validation")

    def _spy_registry(settings: Settings) -> ModelRegistry:
        registry_calls.append("create_registry")
        return ModelRegistry()

    def _spy_metadata(*args: Any, **kwargs: Any) -> Any:
        events.append("fingerprint")
        raise _ControlStopError("control reached fingerprint")

    monkeypatch.setattr(run_cli, "_reconfigure_stdio", _spy_stdio)
    monkeypatch.setattr(run_cli, "eval_corpus_from_env", _spy_corpus_env)
    monkeypatch.setattr(run_cli, "resolve_eval_corpus_options", _spy_corpus_resolve)
    monkeypatch.setattr(run_cli, "resolve_eval_policy_options", _spy_policy_resolve)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _spy_parse_args)
    monkeypatch.setattr(run_cli, "Settings", _fake_settings_factory)

    golden_path = tmp_path / "order_golden.jsonl"
    if golden_exists:
        _make_golden_file(golden_path)
    monkeypatch.setattr(run_cli, "GOLDEN_PATH", _SpyGoldenPath(golden_path, events))
    monkeypatch.setattr(run_cli, "validate_run_model_inputs", _spy_validate)
    monkeypatch.setattr(run_cli, "create_registry", _spy_registry)
    monkeypatch.setattr(run_cli, "run_metadata", _spy_metadata)

    blocked_calls = _install_forbidden_spies(
        monkeypatch,
        ("get_embedder", "get_store", "build_index", "create_client", "append_entry"),
    )
    return events, blocked_calls, registry_calls, user_db


def test_run_cli_check_order_full_pipeline_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, blocked_calls, registry_calls, user_db = _install_order_harness(
        monkeypatch, tmp_path, offline=False, golden_exists=True
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(_ControlStopError, match="control reached fingerprint"):
        run_cli.main()

    assert events == [
        "stdio",
        "args_parsed",
        "corpus_env",
        "corpus_resolve",
        "policy_resolve",
        "settings_init",
        "clone_check",
        "model_validation",
        "fingerprint",
    ]
    assert events.index("stdio") == 0
    assert "args_parsed" in events
    assert events.index("stdio") < events.index("args_parsed")
    assert events.index("args_parsed") < events.index("corpus_env")
    assert events.index("args_parsed") < events.index("corpus_resolve")
    assert events.index("args_parsed") < events.index("policy_resolve")
    assert events.index("corpus_env") < events.index("settings_init")
    assert events.index("corpus_resolve") < events.index("settings_init")
    assert events.index("policy_resolve") < events.index("settings_init")
    assert events.index("settings_init") < events.index("clone_check")
    assert events.index("clone_check") < events.index("model_validation")
    assert events.index("clone_check") < events.index("fingerprint")
    assert events.index("model_validation") < events.index("fingerprint")
    assert events.count("settings_init") == 1
    assert blocked_calls == []
    assert registry_calls == ["create_registry"]
    assert _user_db_snapshot(user_db) == before


def test_run_cli_offline_refusal_precedes_clone_check_and_all_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events, blocked_calls, registry_calls, user_db = _install_order_harness(
        monkeypatch, tmp_path, offline=True, golden_exists=True
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "offline" in captured.err.lower()
    assert "Traceback" not in captured.err
    assert events[0] == "stdio"
    assert events == [
        "stdio",
        "args_parsed",
        "corpus_env",
        "corpus_resolve",
        "policy_resolve",
        "settings_init",
    ]
    assert "clone_check" not in events
    assert "model_validation" not in events
    assert "fingerprint" not in events
    assert blocked_calls == []
    assert registry_calls == []
    assert _user_db_snapshot(user_db) == before


def test_run_cli_clone_refusal_precedes_model_validation_fingerprint_and_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    events, blocked_calls, registry_calls, user_db = _install_order_harness(
        monkeypatch, tmp_path, offline=False, golden_exists=False
    )
    before = _user_db_snapshot(user_db)

    with pytest.raises(SystemExit) as exc_info:
        run_cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "clone" in captured.err
    assert "Traceback" not in captured.err
    assert events == [
        "stdio",
        "args_parsed",
        "corpus_env",
        "corpus_resolve",
        "policy_resolve",
        "settings_init",
        "clone_check",
    ]
    assert "model_validation" not in events
    assert "fingerprint" not in events
    assert blocked_calls == []
    assert registry_calls == []
    assert _user_db_snapshot(user_db) == before
