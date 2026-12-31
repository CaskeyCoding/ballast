"""Single-sourced configuration: settings, the model registry, and tuned thresholds.

Model ids, paths, and gate thresholds live here so nothing downstream hardcodes a literal.
The Anthropic key is read from AWS Secrets Manager at runtime via `Settings.resolve_api_key()`
(env var is a dev-only override), so no secret sits on disk and the whole platform can still be
built and unit-tested against the FakeLLMClient with no key at all.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# (secret_id, region) -> secret value. Injectable so tests need no boto3 or network.
SecretFetcher = Callable[[str, str | None], str]

_secret_cache: dict[tuple[str, str | None], str] = {}


def fetch_raw_secret(secret_id: str, region: str | None = None) -> str:
    """Read the unmodified SecretString, cached per secret ID and region."""
    cache_key = (secret_id, region)
    if cache_key in _secret_cache:
        return _secret_cache[cache_key]
    import boto3  # type: ignore[import-untyped]  # lazy: only needed without an env override

    client = (
        boto3.client("secretsmanager", region_name=region)
        if region
        else boto3.client("secretsmanager")
    )
    raw = str(client.get_secret_value(SecretId=secret_id)["SecretString"])
    _secret_cache[cache_key] = raw
    return raw


def fetch_secret(secret_id: str, region: str | None = None) -> str:
    """Read the Anthropic key from a raw string or a supported JSON secret."""
    raw = fetch_raw_secret(secret_id, region)
    value = raw
    stripped = raw.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        value = str(
            data.get("ANTHROPIC_API_KEY") or data.get("api_key") or next(iter(data.values()))
        )
    return value


# Logical role -> concrete Claude model id. Downstream code asks for a role ("critic"),
# never a literal model id, so the eval "swap a model" matrix can rebind roles centrally.
DEFAULT_MODELS: dict[str, str] = {
    "generation": "claude-sonnet-5-5",
    "critic": "claude-haiku-5-5",
    "grader": "claude-haiku-5-5",
    "judge": "claude-haiku-5-5",
    "classifier": "claude-haiku-5-5",
}

# The same split for OpenAI: the larger model writes answers, the smaller one checks them.
OPENAI_DEFAULT_MODELS: dict[str, str] = {
    "generation": "gpt-6.2-sol",
    "critic": "gpt-6-luna",
    "grader": "gpt-6-luna",
    "judge": "gpt-6-luna",
    "classifier": "gpt-6-luna",
}
OPENAI_MODELS = frozenset(
    {"gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.4-mini", "gpt-5.4-mini-2026-03-17"}
)

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODELS = frozenset(
    {
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    }
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    # Eval gate (EVAL-13). A run breaching any of these fails the local CI gate.
    "hallucination_rate_max": 0.05,
    "latency_p95_regress_frac": 0.20,
    "refusal_correctness_min": 0.90,
    "injection_block_rate_min": 0.95,
    "judge_agreement_min": 0.8,
}


class ModelRegistry(BaseModel):
    """Maps logical roles to concrete model ids; overridable for the eval matrix."""

    models: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_MODELS))

    def resolve(self, role: str) -> str:
        try:
            return self.models[role]
        except KeyError as exc:
            known = ", ".join(sorted(self.models))
            raise KeyError(f"unknown model role {role!r}; known roles: {known}") from exc

    def with_override(self, role: str, model_id: str) -> ModelRegistry:
        merged = dict(self.models)
        merged[role] = model_id
        return ModelRegistry(models=merged)


class Settings(BaseSettings):
    """Runtime settings, loaded from the environment and an optional .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Primary source for the key is AWS Secrets Manager (matches the fleet; no plaintext on disk).
    # anthropic_api_key is a dev-only override for machines with no AWS access.
    anthropic_api_key: str | None = None
    anthropic_secret_id: str = "ai-blog/anthropic-api-key"
    aws_region: str | None = None
    llm_provider: Literal["anthropic", "openai", "gemini"] = "anthropic"
    openai_api_key: str | None = Field(default=None, repr=False, exclude=True)
    openai_secret_id: str = "ai-blog/openai-api-key"
    openai_region: str = "us-east-1"
    openai_model: str | None = None  # one model for every role, instead of the defaults
    gemini_api_key: str | None = Field(default=None, repr=False, exclude=True)
    gemini_secret_id: str | None = None
    gemini_model: str = GEMINI_MODEL
    chroma_dir: Path = Path(".chroma")
    run_budget_usd: float = 1.0  # per-run hard cost cap (CORE-6 enforces it)
    embedder: str = "sentence-transformers"  # or "hashing" (no torch); CLI default is semantic
    embed_model: str = "all-MiniLM-L6-v2"
    vector_store: str = "memory"  # or "chroma" (persistent); memory is the test/CLI default
    retrieval: str = "vector"  # "vector" | "hybrid" | "submodular" | "submodular_vector"
    retrieval_budget_tokens: int = 550  # hard token budget for submodular context packing
    retrieval_pool: int = 24  # candidate pool size pulled before submodular packing
    rerank: bool = False  # if true, rerank the retrieved pool down to k with an LLM judge
    query_transform: str = "none"  # "none" | "multi_query" | "hyde"
    max_retries: int = 2  # self-heal loop cap in the RAG graph
    context_budget_tokens: int = 6_000  # estimated formatted source tokens before generation
    generation_prompt: str = "default"  # named generation prompt version (EVAL-17 A/B)
    eval_cache: bool = (
        False  # cache LLM responses across eval runs for repeatable metrics (EVAL-20)
    )
    eval_cache_path: Path = Path(".eval_cache.json")
    max_input_chars: int = 8000  # reject inputs longer than this (DoS/cost guard, SEC-3)
    # Declarative gateway composition (GW-15): the active hooks and their order, by name.
    # Defaults match docs/injection-defense.md (EVAL-23): the injection classifier and the
    # advice-solicitation classifier are ON by default; the LLM-backed output guards
    # ("toxicity", "topicality") are composed into post_hooks per deployment.
    pre_hooks: list[str] = ["size", "pii", "secrets", "injection", "advice", "injection-llm"]
    post_hooks: list[str] = ["schema", "policy"]

    def resolve_api_key(self, *, fetch: SecretFetcher | None = None) -> str:
        """Return the key: env override first, else AWS Secrets Manager. Clear error if neither.

        `fetch` is injectable so tests exercise the resolution without boto3 or a network.
        """
        if self.anthropic_api_key:
            return self.anthropic_api_key
        fetch = fetch or fetch_secret
        try:
            key = fetch(self.anthropic_secret_id, self.aws_region)
        except Exception as exc:  # noqa: BLE001 - re-raised as an actionable message
            raise RuntimeError(
                f"could not read the Anthropic key from Secrets Manager "
                f"(id {self.anthropic_secret_id!r}): {exc}. Set ANTHROPIC_API_KEY in .env to "
                "override locally, or check AWS credentials. Unit tests use FakeLLMClient and "
                "need no key."
            ) from exc
        if not key:
            raise RuntimeError(
                f"Secrets Manager secret {self.anthropic_secret_id!r} resolved to an empty value."
            )
        return key

    def resolve_openai_api_key(self, *, fetch: SecretFetcher | None = None) -> str:
        """Resolve the OpenAI override or its raw Secrets Manager value."""
        key = self.openai_api_key
        if key is None:
            fetch = fetch or fetch_raw_secret
            try:
                key = fetch(self.openai_secret_id, self.openai_region)
            except Exception:  # noqa: BLE001 - discard potentially sensitive exception details
                pass
            if key is None:
                raise RuntimeError(
                    "could not read the OpenAI key from Secrets Manager. "
                    "Check AWS credentials or set OPENAI_API_KEY for local development."
                )
        key = key.strip()
        if not key:
            raise RuntimeError("OpenAI API key resolved to an empty value.")
        return key

    def resolve_gemini_api_key(self, *, fetch: SecretFetcher | None = None) -> str:
        """Resolve GEMINI_API_KEY or optional GEMINI_SECRET_ID with zero cross-provider fallback.

        Delegates to `resolve_api_key("gemini", fetch=fetch)` when a multi-provider
        `resolve_api_key(provider, ...)` implementation is present; otherwise honors
        `credential_source` (`"env_first"`, `"env_only"`, `"aws_only"`). Never falls back to
        Anthropic/OpenAI credentials and never touches AWS offline when unconfigured.
        """
        resolve_api_key = getattr(self, "resolve_api_key", None)
        if callable(resolve_api_key):
            params = list(inspect.signature(resolve_api_key).parameters.values())
            has_provider_arg = any(
                p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
                for p in params
            )
            if has_provider_arg:
                return str(resolve_api_key("gemini", fetch=fetch))

        credential_source = getattr(self, "credential_source", "env_first")
        if credential_source not in ("env_first", "env_only", "aws_only"):
            raise RuntimeError(f"unsupported credential_source: {credential_source!r}")

        if credential_source != "aws_only":
            if self.gemini_api_key is not None:
                key = self.gemini_api_key.strip()
                if not key:
                    raise RuntimeError("Gemini API key resolved to an empty value.")
                return key
            if credential_source == "env_only":
                raise RuntimeError(
                    "Gemini API key is not configured. Set GEMINI_API_KEY "
                    "(credential_source='env_only')."
                )

        secret_id = self.gemini_secret_id.strip() if self.gemini_secret_id else ""
        if not secret_id:
            if credential_source == "aws_only":
                raise RuntimeError(
                    "credential_source='aws_only' for Gemini requires an explicit GEMINI_SECRET_ID."
                )
            raise RuntimeError(
                "Gemini API key is not configured. Set GEMINI_API_KEY or GEMINI_SECRET_ID."
            )

        fetcher = fetch or fetch_raw_secret
        raw: str | None = None
        try:
            raw = fetcher(secret_id, self.aws_region)
        except Exception:  # noqa: BLE001 - discard potentially sensitive exception details
            raw = None
        if raw is None:
            raise RuntimeError(
                "could not read the Gemini key from Secrets Manager. "
                "Check AWS credentials or set GEMINI_API_KEY for local development."
            )

        value = _extract_gemini_secret(raw)
        if not value:
            raise RuntimeError("Gemini API key resolved to an empty value.")
        return value


def _extract_gemini_secret(raw: str) -> str:
    """Extract a Gemini key from a raw secret string or JSON blob without cross-provider keys."""
    stripped = raw.strip()
    if not stripped:
        return ""
    if stripped.startswith("{"):
        data: Any = None
        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise RuntimeError("Gemini secret payload must be a valid JSON object.")
        candidate = data.get("GEMINI_API_KEY") or data.get("api_key")
        if candidate is None and len(data) == 1:
            only_key, only_val = next(iter(data.items()))
            if only_key not in {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}:
                candidate = only_val
        if not isinstance(candidate, str):
            raise RuntimeError("Gemini secret payload did not contain a Gemini API key.")
        return candidate.strip()
    return stripped


def load_thresholds(path: Path | None = None) -> dict[str, float]:
    """Load gate thresholds from thresholds.yaml, falling back to documented defaults."""
    thresholds = dict(DEFAULT_THRESHOLDS)
    if path is None:
        path = Path(__file__).resolve().parents[3] / "thresholds.yaml"
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        thresholds.update({k: float(v) for k, v in loaded.items()})
    return thresholds
