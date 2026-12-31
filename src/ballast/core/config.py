"""Single-sourced configuration: settings, the model registry, and tuned thresholds.

Model ids, paths, and gate thresholds live here so nothing downstream hardcodes a literal.
Credential resolution is env-first by default (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). AWS
Secrets Manager is probed only when explicitly opted in via a provider-specific `*_secret_id`
(or `credential_source="aws_only"` for isolated paid runners). Keyless offline operation is
available via `Settings.offline()` or `OFFLINE=true`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ballast.core.redact import redact

# (secret_id, region) -> secret value. Injectable so tests need no boto3 or network.
SecretFetcher = Callable[[str, str | None], str]

ProviderName = Literal["anthropic", "openai"]
CredentialSource = Literal["env_first", "env_only", "aws_only"]

PROVIDER_ENV_VARS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

PROVIDER_LABELS: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
}

PROVIDER_JSON_KEYS: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY", "api_key", "anthropic_api_key"),
    "openai": ("OPENAI_API_KEY", "api_key", "openai_api_key"),
}

ALL_PROVIDER_JSON_KEYS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "anthropic_api_key",
        "openai_api_key",
        "gemini_api_key",
        "google_api_key",
    }
)

PROVIDER_SECRET_ID_ENV_VARS: dict[str, str] = {
    "anthropic": "ANTHROPIC_SECRET_ID",
    "openai": "OPENAI_SECRET_ID",
}

_ALL_PROVIDER_SECRET_ID_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_SECRET_ID",
    "OPENAI_SECRET_ID",
    "GEMINI_SECRET_ID",
)

ALL_PROVIDER_KEY_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)

OFFLINE_PRE_HOOKS: tuple[str, ...] = ("size", "pii", "secrets", "injection")
DEFAULT_PRE_HOOKS: tuple[str, ...] = (
    "size",
    "pii",
    "secrets",
    "injection",
    "advice",
    "injection-llm",
)
DEFAULT_POST_HOOKS: tuple[str, ...] = ("schema", "policy")
DEFAULT_RUN_BUDGET_USD: float = 1.0

_secret_cache: dict[tuple[str, str | None], str] = {}


def fetch_raw_secret(secret_id: str, region: str | None = None) -> str:
    """Read a raw secret string from AWS Secrets Manager, cached per process. boto3 is lazy."""
    cache_key = (secret_id, region)
    if cache_key in _secret_cache:
        return _secret_cache[cache_key]
    import boto3  # type: ignore[import-untyped]  # lazy: only needed on explicit AWS opt-in

    client = (
        boto3.client("secretsmanager", region_name=region)
        if region
        else boto3.client("secretsmanager")
    )
    raw = str(client.get_secret_value(SecretId=secret_id)["SecretString"])
    _secret_cache[cache_key] = raw
    return raw


def fetch_secret(
    secret_id: str,
    region: str | None = None,
    *,
    json_keys: Sequence[str] = ("ANTHROPIC_API_KEY", "api_key"),
) -> str:
    """Read a secret from AWS Secrets Manager, accepting a raw string or JSON payload."""
    raw = fetch_raw_secret(secret_id, region)
    stripped = raw.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        for name in json_keys:
            if data.get(name):
                return str(data[name])
        return str(next(iter(data.values())))
    return raw


def _extract_secret_value(raw: str, target: str) -> str:
    label = PROVIDER_LABELS[target]
    stripped = raw.strip()
    if stripped.startswith("{"):
        invalid_json = False
        data: Any = None
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            invalid_json = True
        if invalid_json:
            raise RuntimeError(f"{label} API key secret contains invalid JSON.")
        if not isinstance(data, dict) or not data:
            raise RuntimeError(f"{label} API key not found in JSON secret.")
        allowed = PROVIDER_JSON_KEYS[target]
        saw_allowed = False
        for name in allowed:
            if name in data:
                saw_allowed = True
                value = data[name]
                if value is not None and str(value).strip():
                    return str(value).strip()
        if saw_allowed:
            return ""
        if len(data) == 1:
            only_key, only_val = next(iter(data.items()))
            if str(only_key) in ALL_PROVIDER_JSON_KEYS:
                raise RuntimeError(f"{label} API key not found in JSON secret.")
            return "" if only_val is None else str(only_val).strip()
        raise RuntimeError(f"{label} API key not found in JSON secret.")
    return stripped


def _scrub_secrets(text: str, secrets: Sequence[str | None]) -> str:
    cleaned = redact(text)
    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
    return cleaned


def isolated_runner_env(
    env: Mapping[str, str] | None = None,
    *,
    provider: ProviderName,
    secret_id: str,
    aws_region: str | None = None,
) -> dict[str, str]:
    """Return a sanitized environment for an isolated paid runner.

    Clears stray provider keys and explicitly pins every `.env`-loadable `Settings` field to its
    default paid-runner value so neither ambient environment variables nor a `.env` file in the
    working directory can inject local keys, caching flags, model overrides, or altered budgets.
    """
    if provider not in PROVIDER_ENV_VARS:
        known = ", ".join(sorted(PROVIDER_ENV_VARS))
        raise ValueError(f"unknown provider {provider!r}; expected one of: {known}")
    if not secret_id.strip():
        raise ValueError("isolated_runner_env requires a non-empty provider-specific secret_id")

    sanitized = dict(os.environ if env is None else env)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_SECRET_ID"):
        sanitized.pop(var, None)

    sanitized.update(
        {
            "LLM_PROVIDER": provider,
            "CREDENTIAL_SOURCE": "aws_only",
            "ANTHROPIC_API_KEY": "",
            "OPENAI_API_KEY": "",
            "ANTHROPIC_SECRET_ID": secret_id.strip() if provider == "anthropic" else "",
            "OPENAI_SECRET_ID": secret_id.strip() if provider == "openai" else "",
            "AWS_REGION": aws_region if aws_region is not None else "",
            "OPENAI_REGION": aws_region if aws_region is not None else "us-east-1",
            "OPENAI_MODEL": "",
            "OFFLINE": "false",
            "OFFLINE_MODE": "false",
            "PROMPT_CACHING": "false",
            "CACHE_ENABLED": "false",
            "CACHE_DIR": ".ballast_cache",
            "CACHE_TTL_SECONDS": "",
            "CACHE_MAX_ENTRIES": "1024",
            "CHROMA_DIR": ".chroma",
            "RUN_BUDGET_USD": str(DEFAULT_RUN_BUDGET_USD),
            "EMBEDDER": "sentence-transformers",
            "EMBED_MODEL": "all-MiniLM-L6-v2",
            "VECTOR_STORE": "memory",
            "RETRIEVAL": "vector",
            "RETRIEVAL_BUDGET_TOKENS": "550",
            "RETRIEVAL_POOL": "24",
            "RERANK": "false",
            "QUERY_TRANSFORM": "none",
            "MAX_RETRIES": "2",
            "CONTEXT_BUDGET_TOKENS": "6000",
            "GENERATION_PROMPT": "default",
            "EVAL_CACHE": "false",
            "EVAL_CACHE_PATH": ".eval_cache.json",
            "MAX_INPUT_CHARS": "8000",
            "PRE_HOOKS": json.dumps(list(DEFAULT_PRE_HOOKS)),
            "POST_HOOKS": json.dumps(list(DEFAULT_POST_HOOKS)),
        }
    )
    return sanitized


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

    # Provider selection and credential resolution. Standard env vars are checked first; AWS
    # Secrets Manager is probed only when a provider-specific *_secret_id is explicitly set.
    llm_provider: ProviderName = "anthropic"
    credential_source: CredentialSource = "env_first"
    anthropic_api_key: str | None = Field(default=None, repr=False, exclude=True)
    openai_api_key: str | None = Field(default=None, repr=False, exclude=True)
    anthropic_secret_id: str | None = None
    openai_secret_id: str | None = None
    aws_region: str | None = None
    openai_region: str = "us-east-1"
    openai_model: str | None = None  # one model for every role, instead of the defaults

    # Opt-in keyless offline mode (also activated by OFFLINE=true or Settings.offline()).
    offline_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("offline_mode", "offline"),
    )

    # Opt-in Anthropic provider-side prompt caching (default off because writes cost 1.25x).
    prompt_caching: bool = False

    # Opt-in local runtime response and embedding caches (strictly separate from prompt caching).
    cache_enabled: bool = False
    cache_dir: Path = Path(".ballast_cache")
    cache_ttl_seconds: float | None = None
    cache_max_entries: int = 1024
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

    @field_validator(
        "anthropic_api_key",
        "openai_api_key",
        "anthropic_secret_id",
        "openai_secret_id",
        "aws_region",
        "openai_model",
        "cache_ttl_seconds",
        mode="before",
    )
    @classmethod
    def _blank_credential_as_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def model_post_init(self, __context: Any) -> None:
        if self.offline_mode:
            if "embedder" not in self.model_fields_set:
                self.embedder = "hashing"
            if "pre_hooks" not in self.model_fields_set:
                self.pre_hooks = list(OFFLINE_PRE_HOOKS)
            if "credential_source" not in self.model_fields_set:
                self.credential_source = "env_only"

    def _secret_values(self) -> tuple[str | None, ...]:
        return (self.anthropic_api_key, self.openai_api_key)

    def __repr__(self) -> str:
        return _scrub_secrets(super().__repr__(), self._secret_values())

    def __str__(self) -> str:
        return _scrub_secrets(super().__str__(), self._secret_values())

    @classmethod
    def offline(cls, **overrides: Any) -> Settings:
        """Return a keyless offline preset using hashing embeddings and pattern-only pre-hooks."""
        params: dict[str, Any] = {
            "_env_file": None,
            "offline_mode": True,
            "embedder": "hashing",
            "pre_hooks": list(OFFLINE_PRE_HOOKS),
            "credential_source": "env_only",
            "anthropic_api_key": None,
            "openai_api_key": None,
            "anthropic_secret_id": None,
            "openai_secret_id": None,
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def for_isolated_paid_runner(
        cls,
        *,
        provider: ProviderName,
        secret_id: str | None = None,
        aws_secret_id: str | None = None,
        aws_region: str | None = None,
        **overrides: Any,
    ) -> Settings:
        """Build settings for an isolated paid runner: ignores ambient env keys, uses AWS only."""
        if provider not in PROVIDER_ENV_VARS:
            known = ", ".join(sorted(PROVIDER_ENV_VARS))
            raise ValueError(f"unknown provider {provider!r}; expected one of: {known}")
        resolved_secret_id = secret_id if secret_id is not None else aws_secret_id
        if not resolved_secret_id or not resolved_secret_id.strip():
            raise ValueError("for_isolated_paid_runner requires a non-empty secret_id")
        params: dict[str, Any] = {
            "_env_file": None,
            "llm_provider": provider,
            "credential_source": "aws_only",
            "offline_mode": False,
            "cache_enabled": False,
            "cache_dir": Path(".ballast_cache"),
            "cache_ttl_seconds": None,
            "cache_max_entries": 1024,
            "chroma_dir": Path(".chroma"),
            "prompt_caching": False,
            "eval_cache": False,
            "eval_cache_path": Path(".eval_cache.json"),
            "openai_model": None,
            "run_budget_usd": DEFAULT_RUN_BUDGET_USD,
            "embedder": "sentence-transformers",
            "embed_model": "all-MiniLM-L6-v2",
            "vector_store": "memory",
            "retrieval": "vector",
            "retrieval_budget_tokens": 550,
            "retrieval_pool": 24,
            "rerank": False,
            "query_transform": "none",
            "max_retries": 2,
            "context_budget_tokens": 6_000,
            "generation_prompt": "default",
            "max_input_chars": 8000,
            "pre_hooks": list(DEFAULT_PRE_HOOKS),
            "post_hooks": list(DEFAULT_POST_HOOKS),
            "anthropic_api_key": None,
            "openai_api_key": None,
            "anthropic_secret_id": None,
            "openai_secret_id": None,
            f"{provider}_secret_id": resolved_secret_id.strip(),
            "aws_region": aws_region,
            "openai_region": aws_region if aws_region is not None else "us-east-1",
        }
        params.update(overrides)
        return cls(**params)

    def _provider_fields(
        self, provider: str
    ) -> tuple[str | None, str | None, str | None, str, str]:
        if provider == "anthropic":
            return (
                self.anthropic_api_key,
                self.anthropic_secret_id,
                self.aws_region,
                PROVIDER_ENV_VARS["anthropic"],
                PROVIDER_SECRET_ID_ENV_VARS["anthropic"],
            )
        if provider == "openai":
            region = (
                self.openai_region
                if ("openai_region" in self.model_fields_set or self.aws_region is None)
                else self.aws_region
            )
            return (
                self.openai_api_key,
                self.openai_secret_id,
                region,
                PROVIDER_ENV_VARS["openai"],
                PROVIDER_SECRET_ID_ENV_VARS["openai"],
            )
        known = ", ".join(sorted(PROVIDER_ENV_VARS))
        raise ValueError(f"unknown provider {provider!r}; expected one of: {known}")

    def _resolve_provider_api_key(
        self,
        target: ProviderName,
        *,
        fetch: SecretFetcher | None = None,
    ) -> str:
        env_key, secret_id, region, env_var, secret_env_var = self._provider_fields(target)
        label = PROVIDER_LABELS[target]
        env_key_clean = env_key.strip() if isinstance(env_key, str) and env_key.strip() else None
        secret_id_clean = (
            secret_id.strip() if isinstance(secret_id, str) and secret_id.strip() else None
        )

        if self.credential_source in ("env_first", "env_only"):
            if env_key_clean is not None:
                return env_key_clean
            if self.credential_source == "env_only":
                raise RuntimeError(
                    f"no API key configured for provider {target!r} "
                    f"(credential_source='env_only'): set {env_var}, "
                    "or run offline without keys via Settings.offline()."
                )
            if not secret_id_clean:
                raise RuntimeError(
                    f"no API key configured for provider {target!r}: set {env_var} "
                    f"(or opt into AWS Secrets Manager with {secret_env_var}), "
                    "or run offline without keys via Settings.offline()."
                )

        if self.credential_source == "aws_only" and not secret_id_clean:
            raise RuntimeError(
                f"credential_source='aws_only' for provider {target!r} requires an explicit "
                f"{secret_env_var}; set {secret_env_var} or use Settings.offline() for keyless "
                "offline execution."
            )

        assert secret_id_clean is not None
        fetcher = fetch or fetch_raw_secret
        raw: str | None = None
        err_name: str | None = None
        try:
            raw = fetcher(secret_id_clean, region)
        except Exception as exc:  # noqa: BLE001 - discard potentially sensitive exception details
            err_name = type(exc).__name__
        if err_name is not None:
            raise RuntimeError(
                f"could not read the {label} key from AWS Secrets Manager "
                f"(secret {secret_id_clean!r}): {err_name}. Set {env_var} for local "
                "env-first execution, check AWS credentials, or use Settings.offline() "
                "without keys."
            )

        assert raw is not None
        resolved = _extract_secret_value(raw, target)
        if not resolved:
            raise RuntimeError(
                f"{label} API key resolved to an empty value from AWS Secrets Manager "
                f"(secret {secret_id_clean!r}). Set {env_var} or use Settings.offline()."
            )
        return resolved

    def resolve_api_key(
        self,
        provider: ProviderName | None = None,
        *,
        fetch: SecretFetcher | None = None,
    ) -> str:
        """Resolve API key for `provider` (default `self.llm_provider`), no cross-fallback.

        - `env_first` (default): checks the provider's env var first; probes AWS Secrets Manager
          only when that provider's `*_secret_id` is explicitly configured.
        - `env_only`: checks only the provider's env var; never probes AWS Secrets Manager.
        - `aws_only`: ignores ambient env keys and requires an explicit provider `*_secret_id`.
        """
        target = provider or self.llm_provider
        return self._resolve_provider_api_key(target, fetch=fetch)

    def resolve_openai_api_key(self, *, fetch: SecretFetcher | None = None) -> str:
        """Resolve the OpenAI API key without falling back to any other provider."""
        return self._resolve_provider_api_key("openai", fetch=fetch)


def load_thresholds(path: Path | None = None) -> dict[str, float]:
    """Load gate thresholds from thresholds.yaml, falling back to documented defaults."""
    thresholds = dict(DEFAULT_THRESHOLDS)
    if path is None:
        path = Path(__file__).resolve().parents[3] / "thresholds.yaml"
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        thresholds.update({k: float(v) for k, v in loaded.items()})
    return thresholds
