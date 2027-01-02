"""Content fingerprints and schema v2 metadata for reproducible eval baselines."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from ballast.core.config import ModelRegistry, Settings
from ballast.core.corpus import iter_corpus_paths, resolve_strict_frontmatter

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_CORPUS_DIR_ENV = "BALLAST_EVAL_CORPUS_DIR"
EVAL_STRICT_FRONTMATTER_ENV = "BALLAST_EVAL_STRICT_FRONTMATTER"
EVAL_POLICY_PATH_ENV = "BALLAST_EVAL_POLICY_PATH"
_BUNDLED_POLICY_REL_POSIX = "src/ballast/gateway/policy.yaml"
_CONFIG_FIELDS = (
    "retrieval",
    "embedder",
    "embed_model",
    "vector_store",
    "rerank",
    "query_transform",
    "retrieval_budget_tokens",
    "context_budget_tokens",
    "max_retries",
    "pre_hooks",
    "post_hooks",
)

# Every Settings field is classified exactly once as (category, reason). Answer-affecting
# values (and resolved model IDs) enter the preimage and ledger metadata; credentials,
# secret identifiers, region/credential config, and local cache/path knobs never do.
SETTINGS_CLASSIFICATION: dict[str, tuple[str, str]] = {
    "llm_provider": ("answer_affecting", "selects the model provider family and model registry"),
    "credential_source": (
        "not_answer_affecting",
        "credential lookup policy only; excluded from answer values for credential hygiene",
    ),
    "anthropic_api_key": (
        "not_answer_affecting",
        "API secret value; never recorded in fingerprint or metadata",
    ),
    "openai_api_key": (
        "not_answer_affecting",
        "API secret value; never recorded in fingerprint or metadata",
    ),
    "anthropic_secret_id": (
        "not_answer_affecting",
        "secret identifier; excluded for credential hygiene",
    ),
    "openai_secret_id": (
        "not_answer_affecting",
        "secret identifier; excluded for credential hygiene",
    ),
    "aws_region": (
        "not_answer_affecting",
        "credential or endpoint region config; value excluded for secret hygiene",
    ),
    "openai_region": (
        "not_answer_affecting",
        "credential or endpoint region config; value excluded for secret hygiene",
    ),
    "openai_model": (
        "answer_affecting",
        "overrides OpenAI generation and judge model selection",
    ),
    "offline_mode": (
        "answer_affecting",
        "offline mode selects hashing embedder and offline pre-hook defaults",
    ),
    "prompt_caching": (
        "not_answer_affecting",
        "provider billing cache feature; does not change requested answer content",
    ),
    "cache_enabled": (
        "not_answer_affecting",
        "local runtime cache returns stored replies without changing generation inputs",
    ),
    "cache_dir": ("not_answer_affecting", "local runtime cache storage path only"),
    "cache_ttl_seconds": ("not_answer_affecting", "local runtime cache expiry policy only"),
    "cache_max_entries": ("not_answer_affecting", "local runtime cache eviction capacity only"),
    "chroma_dir": (
        "not_answer_affecting",
        "evaluation runs index into a fresh temporary directory per run, so persisted "
        "chroma_dir contents and path never affect evaluation retrieval or answers",
    ),
    "run_budget_usd": (
        "not_answer_affecting",
        "spend ceiling tracked via cost metrics rather than prompt or retrieval content",
    ),
    "embedder": ("answer_affecting", "selects embedding function for retrieval"),
    "embed_model": ("answer_affecting", "selects embedding model affecting retrieval vectors"),
    "vector_store": ("answer_affecting", "selects vector index backend"),
    "retrieval": ("answer_affecting", "selects retrieval strategy"),
    "retrieval_budget_tokens": (
        "answer_affecting",
        "limits context tokens packed into prompts",
    ),
    "retrieval_pool": (
        "answer_affecting",
        "candidate pool size pulled before reranking or packing",
    ),
    "rerank": ("answer_affecting", "enables LLM reranking of retrieved candidates"),
    "query_transform": ("answer_affecting", "selects query transformation strategy"),
    "max_retries": ("answer_affecting", "caps self-healing retry loop iterations"),
    "context_budget_tokens": (
        "answer_affecting",
        "limits formatted source tokens in the generation prompt",
    ),
    "generation_prompt": ("answer_affecting", "selects named generation prompt version"),
    "eval_cache": (
        "not_answer_affecting",
        "evaluation reply cache toggle; cached replies are recorded separately",
    ),
    "eval_cache_path": ("not_answer_affecting", "evaluation reply cache file path only"),
    "max_input_chars": (
        "answer_affecting",
        "input length guard can reject long questions before generation",
    ),
    "pre_hooks": (
        "answer_affecting",
        "ordered gateway pre-hooks determine input blocking and checks",
    ),
    "post_hooks": (
        "answer_affecting",
        "ordered gateway post-hooks determine output filtering and guards",
    ),
}

# Provider scope of each Settings field: shared fields apply to every provider, while
# openai_model only affects OpenAI runs and is neither recorded nor compared for other providers.
SETTING_PROVIDER_APPLICABILITY: dict[str, str] = {
    name: ("openai" if name == "openai_model" else "all") for name in Settings.model_fields
}

_ALLOWED_CLASSIFICATION_CATEGORIES = frozenset({"answer_affecting", "not_answer_affecting"})
_ALLOWED_PROVIDER_SCOPES = frozenset({"all", "openai", "anthropic"})

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_JWT_RE = re.compile(r"^eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}")
_HEX_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{32,}$")
_KEY_PREFIXES = ("sk-", "sk_", "pk-", "pk_", "api_key", "apikey")


def _is_key_like(value: str) -> bool:
    low = value.lower()
    return (
        low.startswith(_KEY_PREFIXES)
        or low.startswith("bearer ")
        or "api_key=" in low
        or _JWT_RE.match(value) is not None
        or _HEX_TOKEN_RE.match(value) is not None
    )


def validate_model_identifier_value(value: object, field_name: str = "model") -> None:
    """Raise ValueError (naming only field_name) if value looks like a path, key, or free text."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field_name} must be a non-empty trimmed model identifier")
    if len(value) > 128 or any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError(f"{field_name} must not contain whitespace or control characters")
    if "\\" in value or ":" in value or _DRIVE_RE.match(value) or value.startswith(("/", "~")):
        raise ValueError(f"{field_name} must not be a filesystem path or URL")
    if (
        value.count("/") > 1
        or ".." in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError(f"{field_name} must be a model ID or namespace/model, not a path")
    if value.lower().endswith(".exe") or _is_key_like(value):
        raise ValueError(f"{field_name} must be a model identifier, not a path or credential")


def validate_prompt_label_value(value: object, field_name: str = "generation_prompt") -> None:
    """Raise ValueError (naming only field_name) unless value is a short label token."""
    if (
        not isinstance(value, str)
        or _SAFE_TOKEN_RE.fullmatch(value) is None
        or ".." in value
        or _is_key_like(value)
    ):
        raise ValueError(f"{field_name} must be a short identifier label without paths or keys")


def validate_safe_setting_token(value: object, field_name: str) -> None:
    """Raise ValueError (naming only field_name) unless value is a compact safe token."""
    if (
        not isinstance(value, str)
        or _SAFE_TOKEN_RE.fullmatch(value) is None
        or ".." in value
        or _is_key_like(value)
    ):
        raise ValueError(f"{field_name} must be a short identifier token without paths or keys")


def _validate_no_path_or_key_text(value: str, field_name: str) -> None:
    """Reject path separators, drives, URLs, and key-like tokens without echoing value."""
    if (
        "\\" in value
        or "/" in value
        or ":" in value
        or value.startswith("~")
        or _DRIVE_RE.match(value) is not None
        or _is_key_like(value)
    ):
        raise ValueError(f"{field_name} must not contain paths, URLs, or credential-like tokens")


def validate_settings_classification(
    field_names: Iterable[str],
    classification: Mapping[str, tuple[str, str]] | None = None,
) -> None:
    """Raise ValueError if classification does not cover exactly field_names with valid entries."""
    cls: Mapping[str, tuple[str, str]] = (
        SETTINGS_CLASSIFICATION if classification is None else classification
    )
    expected = set(field_names)
    actual = set(cls.keys())
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(f"unclassified Settings fields: {', '.join(missing)}")
    extra = sorted(actual - expected)
    if extra:
        raise ValueError(f"classification entries for unknown Settings fields: {', '.join(extra)}")
    for name, entry in cls.items():
        if (
            not isinstance(entry, tuple)
            or len(entry) != 2
            or entry[0] not in _ALLOWED_CLASSIFICATION_CATEGORIES
            or not isinstance(entry[1], str)
            or not entry[1].strip()
        ):
            raise ValueError(f"invalid classification entry for Settings field {name}")


def validate_provider_applicability(
    field_names: Iterable[str],
    applicability: Mapping[str, str] | None = None,
) -> None:
    """Raise ValueError if applicability does not cover exactly field_names with valid scopes."""
    app: Mapping[str, str] = (
        SETTING_PROVIDER_APPLICABILITY if applicability is None else applicability
    )
    expected = set(field_names)
    actual = set(app.keys())
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(f"unscoped Settings fields: {', '.join(missing)}")
    extra = sorted(actual - expected)
    if extra:
        raise ValueError(f"applicability entries for unknown Settings fields: {', '.join(extra)}")
    for name, scope in app.items():
        if scope not in _ALLOWED_PROVIDER_SCOPES:
            raise ValueError(f"invalid provider applicability for Settings field {name}")


validate_settings_classification(tuple(Settings.model_fields), SETTINGS_CLASSIFICATION)
validate_provider_applicability(tuple(Settings.model_fields), SETTING_PROVIDER_APPLICABILITY)


def answer_affecting_field_names(provider: str | None = None) -> tuple[str, ...]:
    """Return sorted answer-affecting field names; scoped to provider when one is given."""
    return tuple(
        sorted(
            name
            for name, (category, _reason) in SETTINGS_CLASSIFICATION.items()
            if category == "answer_affecting"
            and (
                provider is None
                or SETTING_PROVIDER_APPLICABILITY.get(name, "all") in ("all", provider)
            )
        )
    )


def _json_safe_setting_value(value: object) -> object:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, list | tuple):
        return [_json_safe_setting_value(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _validate_answer_setting_value(name: str, value: object) -> None:
    if value is None:
        return
    if name == "embed_model" or name == "openai_model":
        validate_model_identifier_value(value, name)
    elif name == "generation_prompt":
        validate_prompt_label_value(value, name)
    elif name == "llm_provider":
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string provider label")
        _validate_no_path_or_key_text(value, name)
    elif name in ("embedder", "vector_store", "retrieval", "query_transform"):
        validate_safe_setting_token(value, name)
    elif name in ("pre_hooks", "post_hooks"):
        if not isinstance(value, list | tuple):
            raise ValueError(f"{name} must be a list of hook name tokens")
        for item in value:
            validate_safe_setting_token(item, name)


def answer_affecting_settings(settings: Settings, provider: str | None = None) -> dict[str, object]:
    """Return JSON-safe, validated answer-affecting values applicable to the provider."""
    effective_provider = provider or getattr(settings, "llm_provider", None) or "anthropic"
    out: dict[str, object] = {}
    for name in answer_affecting_field_names(effective_provider):
        raw = getattr(settings, name, None)
        _validate_answer_setting_value(name, raw)
        out[name] = _json_safe_setting_value(raw)
    return out


def resolve_settings_and_models_for_provider(provider: str) -> tuple[Settings, dict[str, str]]:
    """Resolve ambient Settings for a provider label plus its resolved role model map.

    Starts from Settings() (ambient environment and optional .env, as in run_cli). When
    llm_provider differs from provider, overrides llm_provider via model_copy. For the LLM
    providers anthropic and openai, resolves models with create_registry (raising on an
    invalid OPENAI_MODEL override); other provider bucket labels use ModelRegistry defaults.
    """
    from ballast.core.providers import create_registry

    settings = Settings()
    if settings.llm_provider != provider:
        settings = settings.model_copy(update={"llm_provider": provider})
    if provider in {"anthropic", "openai"}:
        models = dict(create_registry(settings).models)
    else:
        models = dict(ModelRegistry().models)
    return settings, models


def _lf_text_bytes(path: Path) -> bytes:
    """Read UTF-8 text bytes with universal newline normalization (CRLF and CR -> LF)."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _validate_corpus_root_identity(identity: str) -> str:
    parts = identity.split("/")
    if (
        not identity
        or identity.strip() != identity
        or identity.startswith("/")
        or "\\" in identity
        or _is_key_like(identity)
        or any(part in {"", ".", ".."} or ":" in part for part in parts)
    ):
        raise ValueError(
            "corpus_root_identity must be a non-empty relative POSIX identifier "
            "without backslashes, dot segments, whitespace padding, or drive colons"
        )
    return identity


def _resolve_corpus_context(
    root: Path | None,
    corpus_dir: Path | str | None,
    strict_frontmatter: bool | None,
    corpus_root_identity: str | None,
) -> tuple[Path, Path, bool, str]:
    repo_root = Path(root).resolve() if root is not None else REPO_ROOT.resolve()
    corpus_root = (
        Path(corpus_dir).resolve() if corpus_dir is not None else (repo_root / "corpus").resolve()
    )
    strict = resolve_strict_frontmatter(corpus_root, strict_frontmatter)
    if corpus_root_identity is not None:
        identity = corpus_root_identity
    elif corpus_root.is_relative_to(repo_root):
        identity = corpus_root.relative_to(repo_root).as_posix()
    else:
        identity = corpus_root.name
    return repo_root, corpus_root, strict, _validate_corpus_root_identity(identity)


def _default_policy_file(repo_root: Path) -> Path:
    candidate = repo_root / _BUNDLED_POLICY_REL_POSIX
    if candidate.is_file():
        return candidate
    package_local = Path(__file__).resolve().parents[1] / "gateway" / "policy.yaml"
    if package_local.is_file():
        return package_local
    raise FileNotFoundError(f"default policy file not found under {repo_root} or package")


def _resolve_policy_input(repo_root: Path, policy_path: Path | str | None) -> tuple[str, str]:
    """Return (logical non-absolute label, sha256 of LF-normalized policy text bytes)."""
    if policy_path is not None:
        target = Path(policy_path)
        if not target.is_file():
            raise FileNotFoundError(f"policy file not found: {target}")
        label = "custom-policy"
    else:
        target = _default_policy_file(repo_root)
        label = (
            target.relative_to(repo_root).as_posix()
            if target.is_relative_to(repo_root)
            else "default-policy"
        )
    digest = hashlib.sha256(_lf_text_bytes(target)).hexdigest()
    return label, digest


def _behavior_entries(
    repo_root: Path,
    corpus_root: Path,
    identity: str,
) -> list[tuple[str, Path]]:
    entries: dict[str, Path] = {}
    for pattern in ("src/ballast/**/*.py", "src/ballast/**/*.yaml"):
        for path in repo_root.glob(pattern):
            if path.is_file():
                key = path.relative_to(repo_root).as_posix()
                if key == _BUNDLED_POLICY_REL_POSIX:
                    continue
                entries[key] = path
    for path in (
        repo_root / "eval" / "golden.jsonl",
        repo_root / "eval" / "labels.jsonl",
        repo_root / "thresholds.yaml",
    ):
        if path.is_file():
            entries[path.relative_to(repo_root).as_posix()] = path

    for path in iter_corpus_paths(corpus_root):
        rel_corpus = path.relative_to(corpus_root).as_posix()
        entries[f"{identity}/{rel_corpus}"] = path

    return sorted(entries.items(), key=lambda item: item[0])


def _behavior_paths(
    root: Path,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
) -> list[Path]:
    repo_root, corpus_root, _, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    return [path for _, path in _behavior_entries(repo_root, corpus_root, identity)]


def _canonical_sha256(payload: object) -> str:
    preimage = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(preimage).hexdigest()


def behavior_preimage(
    root: Path | None = None,
    *,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
    policy_path: Path | str | None = None,
    settings: Settings | None = None,
    models: Mapping[str, str] | None = None,
    provider: str | None = None,
) -> dict[str, object]:
    """Build the canonical preimage dict hashed by behavior_fingerprint.

    Defaults settings to Settings() and models to create_registry(settings).models so
    zero-extra-arg callers hash ambient settings and resolved models. Corpus files are
    keyed by logical folder-relative POSIX path (no entry resolve alias collapse) and all
    file digests hash LF-normalized text bytes. answer_settings contains only fields
    applicable to the effective provider (settings.llm_provider unless provider given).
    """
    if settings is None:
        settings = Settings()
    if models is None:
        from ballast.core.providers import create_registry

        models = create_registry(settings).models
    repo_root, corpus_root, strict, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    policy_label, policy_sha = _resolve_policy_input(repo_root, policy_path)
    rows = [
        [key, hashlib.sha256(_lf_text_bytes(path)).hexdigest()]
        for key, path in _behavior_entries(repo_root, corpus_root, identity)
    ]
    return {
        "preimage_version": 2,
        "strict_frontmatter": strict,
        "corpus_root_identity": identity,
        "policy_label": policy_label,
        "policy_sha256": policy_sha,
        "files": rows,
        "answer_settings": answer_affecting_settings(settings, provider=provider),
        "models": {str(k): str(v) for k, v in sorted(models.items())},
    }


def behavior_fingerprint(
    root: Path | None = None,
    *,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
    policy_path: Path | str | None = None,
    settings: Settings | None = None,
    models: Mapping[str, str] | None = None,
    provider: str | None = None,
) -> str:
    """Hash corpus selection, source/config inputs, policy content, settings, and models.

    Corpus paths come exclusively from ``ballast.core.corpus.iter_corpus_paths`` on the
    resolved corpus root, keyed by logical folder-relative POSIX path. File and policy
    digests hash LF-normalized text bytes. Preimage is canonical JSON with no absolute
    host paths and no secret values.
    """
    return _canonical_sha256(
        behavior_preimage(
            root,
            corpus_dir=corpus_dir,
            strict_frontmatter=strict_frontmatter,
            corpus_root_identity=corpus_root_identity,
            policy_path=policy_path,
            settings=settings,
            models=models,
            provider=provider,
        )
    )


def corpus_only_digest(corpus_dir: Path | str) -> str:
    """Hash ``iter_corpus_paths(corpus_dir)`` selection by logical relative path and LF text.

    Formula: SHA-256 hex of UTF-8 canonical JSON (``ensure_ascii=False``,
    ``separators=(',', ':')``, ``sort_keys=True``) over
    ``[[rel_posix, sha256_lf_text_bytes], ...]`` sorted by ``rel_posix``, where ``rel_posix``
    is the logical path relative to ``corpus_dir`` (entry paths are not resolved to their
    symlink targets). Path argument is the corpus directory itself (not its parent repo).
    """
    corpus_root = Path(corpus_dir).resolve()
    rows = [
        [path.relative_to(corpus_root).as_posix(), hashlib.sha256(_lf_text_bytes(path)).hexdigest()]
        for path in iter_corpus_paths(corpus_root)
    ]
    rows.sort(key=lambda row: row[0])
    return _canonical_sha256(rows)


def run_metadata(
    settings: Settings,
    registry: ModelRegistry,
    *,
    provider: str | None = None,
    cached_replies: int | None = None,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
    policy_path: Path | str | None = None,
    root: Path | None = None,
) -> dict[str, object]:
    """Describe a run; append_entry merges these schema v2 fields at the entry top level.

    Only validated identifier strings are written for models, settings, hooks, and labels;
    invalid values raise ValueError naming the field rather than being recorded raw.
    """
    resolved_provider = provider or getattr(settings, "llm_provider", None) or "anthropic"
    if isinstance(resolved_provider, str):
        _validate_no_path_or_key_text(resolved_provider, "provider")
    answer_settings = answer_affecting_settings(settings, provider=resolved_provider)
    for field_name in ("embed_model", "openai_model"):
        val = getattr(settings, field_name, None)
        if val is not None:
            validate_model_identifier_value(val, field_name)
    models_clean: dict[str, str] = {}
    for role, model_id in registry.models.items():
        validate_safe_setting_token(str(role), "models")
        validate_model_identifier_value(model_id, "models")
        models_clean[str(role)] = str(model_id)

    repo_root, corpus_root, strict, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    _, policy_sha = _resolve_policy_input(repo_root, policy_path)
    if (
        root is None
        and corpus_dir is None
        and strict_frontmatter is None
        and corpus_root_identity is None
        and policy_path is None
    ):
        recorded_fp = behavior_fingerprint(
            settings=settings, models=registry.models, provider=resolved_provider
        )
    else:
        recorded_fp = behavior_fingerprint(
            root=repo_root,
            corpus_dir=corpus_root,
            strict_frontmatter=strict,
            corpus_root_identity=identity,
            policy_path=policy_path,
            settings=settings,
            models=registry.models,
            provider=resolved_provider,
        )
    metadata: dict[str, object] = {
        "schema_version": 2,
        "provider": resolved_provider,
        "models": models_clean,
        "answer_settings": answer_settings,
        "behavior_fingerprint": recorded_fp,
        "eval_cache_enabled": bool(getattr(settings, "eval_cache", False)),
        "corpus_root_identity": identity,
        "strict_frontmatter": strict,
        "policy_sha256": policy_sha,
    }
    judge_model = registry.models.get("judge") or registry.models.get("grader")
    if judge_model is not None:
        validate_model_identifier_value(judge_model, "judge_model")
        metadata["judge_model"] = judge_model
    if cached_replies is not None:
        metadata["cached_replies"] = cached_replies
    for name in _CONFIG_FIELDS:
        if not hasattr(settings, name) or name not in answer_settings:
            continue
        value = answer_settings[name]
        metadata[name] = list(value) if isinstance(value, list) else value
    return metadata
