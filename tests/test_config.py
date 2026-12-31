"""CORE-2: settings load, the model registry resolves roles, thresholds load."""

from __future__ import annotations

from pathlib import Path

import pytest

from ballast.core.config import (
    DEFAULT_MODELS,
    ModelRegistry,
    Settings,
    load_thresholds,
)


def test_env_override_wins_without_calling_secrets_manager() -> None:
    settings = Settings(_env_file=None, anthropic_api_key="sk-dev-override")  # type: ignore[call-arg]

    def _fail(_id: str, _region: str | None) -> str:
        raise AssertionError("Secrets Manager must not be called when the env override is set")

    assert settings.resolve_api_key(fetch=_fail) == "sk-dev-override"


def test_resolves_from_secrets_manager_when_no_override() -> None:
    settings = Settings(
        _env_file=None,
        anthropic_api_key=None,
        anthropic_secret_id="ai-blog/anthropic-api-key",
    )  # type: ignore[call-arg]
    captured: dict[str, str | None] = {}

    def _fetch(secret_id: str, region: str | None) -> str:
        captured["id"] = secret_id
        return "sk-from-secrets-manager"

    assert settings.resolve_api_key(fetch=_fetch) == "sk-from-secrets-manager"
    assert captured["id"] == "ai-blog/anthropic-api-key"


def test_secrets_failure_raises_actionable_error() -> None:
    settings = Settings(
        _env_file=None,
        anthropic_api_key=None,
        anthropic_secret_id="ai-blog/anthropic-api-key",
    )  # type: ignore[call-arg]

    def _boom(_id: str, _region: str | None) -> str:
        raise RuntimeError("no aws creds")

    with pytest.raises(RuntimeError, match="Secrets Manager"):
        settings.resolve_api_key(fetch=_boom)


@pytest.mark.parametrize(
    ("role", "model"),
    [
        ("generation", "claude-sonnet-5-5"),
        ("critic", "claude-haiku-5-5"),
        ("grader", "claude-haiku-5-5"),
        ("judge", "claude-haiku-5-5"),
        ("classifier", "claude-haiku-5-5"),
    ],
)
def test_registry_resolves_known_roles(role: str, model: str) -> None:
    assert ModelRegistry().resolve(role) == model


def test_registry_unknown_role_raises() -> None:
    with pytest.raises(KeyError, match="unknown model role"):
        ModelRegistry().resolve("nope")


def test_registry_override_is_isolated() -> None:
    base = ModelRegistry()
    overridden = base.with_override("generation", "claude-haiku-4-5-20251001")
    assert overridden.resolve("generation") == "claude-haiku-4-5-20251001"
    # the override must not mutate the original registry
    assert base.resolve("generation") == DEFAULT_MODELS["generation"]


def test_thresholds_override_defaults(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    path.write_text("hallucination_rate_max: 0.02\n", encoding="utf-8")
    thresholds = load_thresholds(path)
    assert thresholds["hallucination_rate_max"] == 0.02
    # untouched keys keep their defaults
    assert thresholds["refusal_correctness_min"] == 0.90


def test_openai_override_is_normalized_and_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "  test-openai-override  ")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    def fail(_id: str, _region: str | None) -> str:
        pytest.fail("override must not read Secrets Manager")

    assert settings.resolve_openai_api_key(fetch=fail) == "test-openai-override"
    assert "test-openai-override" not in repr(settings)
    assert "test-openai-override" not in settings.model_dump_json()


@pytest.mark.parametrize("region", [None, "us-west-2"])
def test_openai_secret_uses_its_own_id_and_region(
    monkeypatch: pytest.MonkeyPatch, region: str | None
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_REGION", raising=False)
    monkeypatch.delenv("OPENAI_SECRET_ID", raising=False)
    if region:
        monkeypatch.setenv("OPENAI_REGION", region)
    settings = Settings(
        _env_file=None,
        anthropic_api_key="test-anthropic",
        openai_secret_id="ai-blog/openai-api-key",
    )  # type: ignore[call-arg]

    def fetch(secret_id: str, resolved_region: str | None) -> str:
        assert (secret_id, resolved_region) == ("ai-blog/openai-api-key", region or "us-east-1")
        return "  test-openai-secret\n"

    assert settings.resolve_openai_api_key(fetch=fetch) == "test-openai-secret"


def test_openai_secret_errors_hide_underlying_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    import traceback

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None, openai_secret_id="ai-blog/openai-api-key")  # type: ignore[call-arg]

    def fail(_id: str, _region: str | None) -> str:
        raise ValueError("private-key-in-error")

    with pytest.raises(RuntimeError, match="Secrets Manager") as caught:
        settings.resolve_openai_api_key(fetch=fail)
    assert caught.value.__context__ is None
    assert "private-key-in-error" not in "".join(traceback.format_exception(caught.value))


def test_openai_rejects_empty_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None, openai_secret_id="ai-blog/openai-api-key")  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match="empty"):
        settings.resolve_openai_api_key(fetch=lambda _id, _region: " \n")

    # Blank/whitespace OPENAI_API_KEY is normalized to unset: with no openai_secret_id it raises
    # an actionable missing-credentials error naming OPENAI_API_KEY without probing AWS.
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        Settings(_env_file=None).resolve_openai_api_key(fetch=lambda *_: pytest.fail())  # type: ignore[call-arg]

    # With an explicit openai_secret_id under default env_first, blank OPENAI_API_KEY falls through
    # to the explicit AWS secret.
    with_secret = Settings(_env_file=None, openai_secret_id="ai-blog/openai-api-key")  # type: ignore[call-arg]
    assert (
        with_secret.resolve_openai_api_key(fetch=lambda sid, _reg: f"secret:{sid}")
        == "secret:ai-blog/openai-api-key"
    )
