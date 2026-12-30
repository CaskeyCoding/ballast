"""Shared runtime factories for the selected LLM provider."""

from ballast.core.config import (
    DEFAULT_MODELS,
    OPENAI_DEFAULT_MODELS,
    OPENAI_MODELS,
    ModelRegistry,
    Settings,
)
from ballast.core.llm import ClaudeClient, LLMClient, LLMError
from ballast.core.openai_client import OpenAIClient


def _openai_models(settings: Settings) -> dict[str, str]:
    if settings.openai_model is None:
        return dict(OPENAI_DEFAULT_MODELS)
    if settings.openai_model not in OPENAI_MODELS:
        raise LLMError("unsupported OpenAI model configured by OPENAI_MODEL")
    return dict.fromkeys(DEFAULT_MODELS, settings.openai_model)


def create_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        _openai_models(settings)  # reject a bad name before reading the key
        return OpenAIClient(settings.resolve_openai_api_key())
    key = settings.resolve_api_key()
    if settings.prompt_caching:
        return ClaudeClient(key, prompt_caching=True)
    return ClaudeClient(key)


def create_registry(settings: Settings) -> ModelRegistry:
    if settings.llm_provider == "openai":
        return ModelRegistry(models=_openai_models(settings))
    return ModelRegistry()
