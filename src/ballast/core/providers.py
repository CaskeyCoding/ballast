"""Shared runtime factories for the selected LLM provider."""

from __future__ import annotations

import inspect
from typing import Any

from ballast.core import llm as _llm
from ballast.core.config import (
    DEFAULT_MODELS,
    GEMINI_MODELS,
    OPENAI_DEFAULT_MODELS,
    OPENAI_MODELS,
    ModelRegistry,
    SecretFetcher,
    Settings,
)
from ballast.core.gemini_client import GeminiLLMClient
from ballast.core.llm import ClaudeClient, LLMClient, LLMError
from ballast.core.openai_client import OpenAIClient

_DEFAULT_CLAUDE_CLIENT = ClaudeClient


def _openai_models(settings: Settings) -> dict[str, str]:
    if settings.openai_model is None:
        return dict(OPENAI_DEFAULT_MODELS)
    if settings.openai_model not in OPENAI_MODELS:
        raise LLMError("unsupported OpenAI model configured by OPENAI_MODEL")
    return dict.fromkeys(DEFAULT_MODELS, settings.openai_model)


def _gemini_model(settings: Settings) -> str:
    if settings.gemini_model not in GEMINI_MODELS:
        raise LLMError("unsupported Gemini model configured by GEMINI_MODEL")
    return settings.gemini_model


def create_client(settings: Settings, *, fetch: SecretFetcher | None = None) -> LLMClient:
    """Build the configured provider client without cross-provider credential fallback."""
    provider: str = settings.llm_provider
    if provider == "openai":
        _openai_models(settings)  # reject a bad name before reading the key
        key = (
            settings.resolve_openai_api_key(fetch=fetch)
            if fetch is not None
            else settings.resolve_openai_api_key()
        )
        return OpenAIClient(key)
    if provider == "gemini":
        _gemini_model(settings)  # reject a bad name before reading the key
        key = (
            settings.resolve_gemini_api_key(fetch=fetch)
            if fetch is not None
            else settings.resolve_gemini_api_key()
        )
        return GeminiLLMClient(key)
    if provider == "anthropic":
        key = (
            settings.resolve_api_key(fetch=fetch)
            if fetch is not None
            else settings.resolve_api_key()
        )
        claude_cls: Any = (
            ClaudeClient if ClaudeClient is not _DEFAULT_CLAUDE_CLIENT else _llm.ClaudeClient
        )
        if (
            getattr(settings, "prompt_caching", False)
            and "prompt_caching" in inspect.signature(claude_cls).parameters
        ):
            client: LLMClient = claude_cls(key, prompt_caching=True)
            return client
        client = claude_cls(key)
        return client
    raise LLMError(f"unsupported llm_provider: {provider!r}")


def create_registry(settings: Settings) -> ModelRegistry:
    """Build the role-to-model registry for the configured LLM provider."""
    provider: str = settings.llm_provider
    if provider == "openai":
        return ModelRegistry(models=_openai_models(settings))
    if provider == "gemini":
        return ModelRegistry(models=dict.fromkeys(DEFAULT_MODELS, _gemini_model(settings)))
    if provider == "anthropic":
        return ModelRegistry()
    raise LLMError(f"unsupported llm_provider: {provider!r}")
