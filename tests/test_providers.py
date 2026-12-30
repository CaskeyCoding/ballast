"""Offline provider routing checks through the factories and runtime entrypoints."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from ballast.core.config import DEFAULT_MODELS, Settings
from ballast.core.llm import LLMError
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.eval import calibration, matrix, run_cli
from ballast.rag import ask

OPENAI_MODEL = "gpt-5.4-mini"
OPENAI_DATED = "gpt-5.4-mini-2026-03-17"


def fail(*args: Any, **kwargs: Any) -> None:
    pytest.fail("unexpected call")


def test_factories_preserve_anthropic_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from ballast.core import providers

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings(_env_file=None, anthropic_api_key="test-anthropic")  # type: ignore[call-arg]
    fake = FakeLLMClient()

    def claude(key: str) -> FakeLLMClient:
        assert key == "test-anthropic"
        return fake

    monkeypatch.setattr(providers, "ClaudeClient", claude)
    monkeypatch.setattr(providers, "OpenAIClient", fail)
    assert settings.llm_provider == "anthropic"
    assert providers.create_registry(settings).models == DEFAULT_MODELS
    assert providers.create_client(settings) is fake


@pytest.mark.parametrize(
    "model", ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", OPENAI_MODEL, OPENAI_DATED]
)
def test_openai_factories_map_all_roles_and_use_only_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    from ballast.core import providers

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    settings = Settings(_env_file=None, openai_model=model)  # type: ignore[call-arg]
    fake = FakeLLMClient()

    def openai(key: str) -> FakeLLMClient:
        assert key == "test-openai"
        return fake

    monkeypatch.setattr(providers, "ClaudeClient", fail)
    monkeypatch.setattr(providers, "OpenAIClient", openai)
    monkeypatch.setattr(Settings, "resolve_api_key", fail)
    assert providers.create_registry(settings).models == {
        "generation": model,
        "critic": model,
        "grader": model,
        "judge": model,
        "classifier": model,
    }
    assert providers.create_client(settings) is fake


def test_openai_defaults_split_roles_like_the_claude_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ballast.core import providers

    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    settings = Settings(_env_file=None, llm_provider="openai")  # type: ignore[call-arg]
    registry = providers.create_registry(settings)
    assert registry.models == {
        "generation": "gpt-6.2-sol",
        "critic": "gpt-6-luna",
        "grader": "gpt-6-luna",
        "judge": "gpt-6-luna",
        "classifier": "gpt-6-luna",
    }

    def shares_the_generation_model(models: dict[str, str]) -> dict[str, bool]:
        return {role: model == models["generation"] for role, model in models.items()}

    assert shares_the_generation_model(registry.models) == shares_the_generation_model(
        DEFAULT_MODELS
    )


@pytest.mark.parametrize("role", list(DEFAULT_MODELS))
def test_each_openai_role_can_be_overridden(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    from ballast.core import providers

    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    settings = Settings(_env_file=None, llm_provider="openai")  # type: ignore[call-arg]
    base = providers.create_registry(settings)
    changed = base.with_override(role, "gpt-6.1-terra").models
    assert changed == base.models | {role: "gpt-6.1-terra"}


def test_settings_reject_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings()


def test_unsupported_openai_model_fails_before_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from ballast.core import providers

    monkeypatch.setattr(Settings, "resolve_openai_api_key", fail)
    settings = Settings(llm_provider="openai", openai_model="gpt-unknown")
    with pytest.raises(LLMError, match="model"):
        providers.create_client(settings)


@pytest.mark.parametrize(
    ("provider", "model"),
    [("openai", "haiku"), ("openai", "gpt-unknown"), ("anthropic", OPENAI_MODEL)],
)
def test_matrix_rejects_incompatible_model_before_credentials(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setattr(sys, "argv", ["matrix", "--matrix", model])
    monkeypatch.setattr(Settings, "resolve_api_key", fail)
    monkeypatch.setattr(Settings, "resolve_openai_api_key", fail)
    monkeypatch.setattr(matrix, "get_embedder", fail)
    with pytest.raises(SystemExit) as caught:
        matrix.main()
    assert caught.value.code == 2


@pytest.fixture
def openai_runtime(monkeypatch: pytest.MonkeyPatch) -> FakeLLMClient:
    from ballast.core import providers

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("OPENAI_MODEL", OPENAI_MODEL)
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("EVAL_CACHE", "false")
    monkeypatch.setattr(Settings, "resolve_api_key", fail)
    fake = FakeLLMClient(default='{"supported": true, "relevant": true, "reason": "fixture"}')

    def openai(key: str) -> FakeLLMClient:
        assert key == "test-openai"
        return fake

    monkeypatch.setattr(providers, "OpenAIClient", openai)
    return fake


@pytest.mark.parametrize("injected", [False, True])
def test_ask_uses_provider_roles_and_honors_injected_client(
    monkeypatch: pytest.MonkeyPatch, openai_runtime: FakeLLMClient, injected: bool
) -> None:
    from ballast.core import providers

    calls = []
    if injected:
        monkeypatch.setattr(providers, "OpenAIClient", fail)

    def pipeline(
        settings: Settings, client: Any, registry: Any, trace: Trace, **kwargs: Any
    ) -> Any:
        for model in registry.models.values():
            calls.append(client.complete([], model=model).model)
        return SimpleNamespace(invoke=fail)

    monkeypatch.setattr(ask, "build_pipeline", pipeline)
    ask.build_gateway(Trace("test"), base_client=openai_runtime if injected else None)
    assert calls == [OPENAI_MODEL] * 5
    assert len(openai_runtime.calls) == 5


@pytest.mark.parametrize("entrypoint", [run_cli, matrix])
def test_eval_and_matrix_keep_judges_on_selected_provider(
    monkeypatch: pytest.MonkeyPatch, openai_runtime: FakeLLMClient, entrypoint: Any
) -> None:
    generation_models = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--limit", "1"]
        if entrypoint is run_cli
        else ["matrix", "--matrix", f"mini,{OPENAI_DATED}", "--limit", "1"],
    )

    def pipeline(
        settings: Settings, client: Any, registry: Any, trace: Trace, **kwargs: Any
    ) -> Any:
        generation_models.append(registry.resolve("generation"))
        client.complete([], model=registry.resolve("generation"))
        return SimpleNamespace(invoke=lambda _: {"answer": "offline", "citations": []})

    def evaluate(records: Any, *, process: Any, judge_faithful: Any, **kwargs: Any) -> Any:
        process(records[0].question)
        assert judge_faithful("question", "answer", ["source"]) == 1.0
        if entrypoint is run_cli:
            assert kwargs["judge_relevant"]("question", "answer") == 1.0
        return SimpleNamespace(metrics={}, per_category={}, cases=[])

    monkeypatch.setattr(entrypoint, "run_evaluation", evaluate)
    monkeypatch.setattr(entrypoint, "build_pipeline", pipeline)
    monkeypatch.setenv("PRE_HOOKS", "[]")
    monkeypatch.setenv("POST_HOOKS", "[]")
    if entrypoint is run_cli:
        monkeypatch.setattr(run_cli, "write_results", lambda *_: "offline")
        monkeypatch.setattr(run_cli, "save_trace", lambda *_: None)
        monkeypatch.setattr(run_cli, "append_entry", fail)
    entrypoint.main()
    expected_generations = [OPENAI_MODEL] if entrypoint is run_cli else [OPENAI_MODEL, OPENAI_DATED]
    assert generation_models == expected_generations
    expected_calls = (
        [OPENAI_MODEL] * 3
        if entrypoint is run_cli
        else [
            OPENAI_MODEL,
            OPENAI_MODEL,
            OPENAI_DATED,
            OPENAI_MODEL,
        ]
    )
    assert [call["model"] for call in openai_runtime.calls] == expected_calls


def test_calibration_uses_selected_judge(
    monkeypatch: pytest.MonkeyPatch, openai_runtime: FakeLLMClient
) -> None:
    monkeypatch.setattr(
        calibration,
        "load_labels",
        lambda: [calibration.LabeledExample(question="q", answer="a", source="s", faithful=True)],
    )
    calibration.main()
    assert [call["model"] for call in openai_runtime.calls] == [OPENAI_MODEL]


def test_openai_matrix_changes_only_the_generation_model(
    monkeypatch: pytest.MonkeyPatch, openai_runtime: FakeLLMClient
) -> None:
    monkeypatch.delenv("OPENAI_MODEL")
    monkeypatch.setenv("PRE_HOOKS", "[]")
    monkeypatch.setenv("POST_HOOKS", "[]")
    monkeypatch.setattr(sys, "argv", ["matrix", "--matrix", "sol,terra,luna,mini", "--limit", "1"])
    roles: list[dict[str, str]] = []

    def pipeline(
        settings: Settings, client: Any, registry: Any, trace: Trace, **kwargs: Any
    ) -> Any:
        roles.append(dict(registry.models))
        return SimpleNamespace(invoke=lambda _: {"answer": "offline", "citations": []})

    def evaluate(records: Any, *, process: Any, **kwargs: Any) -> Any:
        process(records[0].question)
        return SimpleNamespace(metrics={}, per_category={}, cases=[])

    monkeypatch.setattr(matrix, "build_pipeline", pipeline)
    monkeypatch.setattr(matrix, "run_evaluation", evaluate)
    matrix.main()
    assert [r.pop("generation") for r in roles] == [
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.4-mini",
    ]
    assert {model for r in roles for model in r.values()} == {"gpt-6-luna"}
