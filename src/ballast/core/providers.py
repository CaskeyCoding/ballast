"""Shared runtime factories for the selected LLM provider."""

from ballast.core.config import DEFAULT_MODELS, OPENAI_MODELS, ModelRegistry, Settings
from ballast.core.llm import ClaudeClient, LLMClient, LLMError
from ballast.core.openai_client import OpenAIClient


def _openai_model(settings: Settings) -> str:
    if settings.openai_model not in OPENAI_MODELS:
        raise LLMError("unsupported OpenAI model configured by OPENAI_MODEL")
    return settings.openai_model


def create_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        _openai_model(settings)
        return OpenAIClient(settings.resolve_openai_api_key())
    return ClaudeClient(settings.resolve_api_key())


def create_registry(settings: Settings) -> ModelRegistry:
    if settings.llm_provider == "openai":
        model = _openai_model(settings)
        return ModelRegistry(models=dict.fromkeys(DEFAULT_MODELS, model))
    return ModelRegistry()
