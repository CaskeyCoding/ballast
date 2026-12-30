"""Content fingerprints and schema v2 metadata for reproducible eval baselines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ballast.core.config import ModelRegistry, Settings
from ballast.core.corpus import iter_corpus_paths, resolve_strict_frontmatter

REPO_ROOT = Path(__file__).resolve().parents[3]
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


def _validate_corpus_root_identity(identity: str) -> str:
    parts = identity.split("/")
    if (
        not identity
        or identity.startswith("/")
        or "\\" in identity
        or any(part in {"", ".", ".."} or ":" in part for part in parts)
    ):
        raise ValueError(
            "corpus_root_identity must be a non-empty relative POSIX identifier "
            "without backslashes, dot segments, or drive colons"
        )
    return identity


def _resolve_corpus_context(
    root: Path | None,
    corpus_dir: Path | str | None,
    strict_frontmatter: bool | None,
    corpus_root_identity: str | None,
) -> tuple[Path, Path, bool, str]:
    repo_root = Path(root).resolve() if root is not None else REPO_ROOT.resolve()
    corpus_root = Path(corpus_dir).resolve() if corpus_dir is not None else repo_root / "corpus"
    strict = resolve_strict_frontmatter(corpus_root, strict_frontmatter)
    if corpus_root_identity is not None:
        identity = corpus_root_identity
    elif corpus_root.is_relative_to(repo_root):
        identity = corpus_root.relative_to(repo_root).as_posix()
    else:
        identity = corpus_root.name
    return repo_root, corpus_root, strict, _validate_corpus_root_identity(identity)


def _behavior_entries(repo_root: Path, corpus_root: Path, identity: str) -> list[tuple[str, Path]]:
    paths = [
        path.resolve()
        for pattern in ("src/ballast/**/*.py", "src/ballast/**/*.yaml")
        for path in repo_root.glob(pattern)
        if path.is_file()
    ]
    entries = [(path.relative_to(repo_root).as_posix(), path) for path in paths]
    resolved_corpus = corpus_root.resolve()
    entries.extend(
        (
            f"{identity}/{path.resolve().relative_to(resolved_corpus).as_posix()}",
            path.resolve(),
        )
        for path in iter_corpus_paths(resolved_corpus)
    )
    explicit = (repo_root / "eval" / "golden.jsonl", repo_root / "thresholds.yaml")
    entries.extend(
        (path.relative_to(repo_root).as_posix(), path.resolve())
        for path in explicit
        if path.is_file()
    )
    return sorted(entries, key=lambda entry: entry[0])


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


def behavior_fingerprint(
    root: Path | None = None,
    *,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
) -> str:
    """Hash loader-selected corpus and other behavior inputs by logical relative path."""
    repo_root, corpus_root, strict, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    rows = [
        [key, hashlib.sha256(path.read_bytes()).hexdigest()]
        for key, path in _behavior_entries(repo_root, corpus_root, identity)
    ]
    preimage = json.dumps(
        {"strict_frontmatter": strict, "files": rows},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(preimage).hexdigest()


def corpus_only_digest(corpus_dir: Path | str) -> str:
    """Hash exactly the files selected by the corpus loader, by relative path and content."""
    corpus_root = Path(corpus_dir).resolve()
    rows = [
        [
            path.resolve().relative_to(corpus_root).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]
        for path in iter_corpus_paths(corpus_root)
    ]
    rows.sort(key=lambda row: row[0])
    preimage = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    return hashlib.sha256(preimage).hexdigest()


def run_metadata(
    settings: Settings,
    registry: ModelRegistry,
    *,
    provider: str | None = None,
    cached_replies: int | None = None,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
    root: Path | None = None,
) -> dict[str, object]:
    """Describe a run; append_entry merges these schema v2 fields at the entry top level."""
    repo_root, corpus_root, strict, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    metadata: dict[str, object] = {
        "schema_version": 2,
        "provider": provider or getattr(settings, "llm_provider", None) or "anthropic",
        "models": dict(registry.models),
        "behavior_fingerprint": behavior_fingerprint(
            root=repo_root,
            corpus_dir=corpus_root,
            strict_frontmatter=strict,
            corpus_root_identity=identity,
        ),
        "eval_cache_enabled": bool(getattr(settings, "eval_cache", False)),
        "corpus_root_identity": identity,
        "strict_frontmatter": strict,
    }
    judge_model = registry.models.get("judge") or registry.models.get("grader")
    if judge_model is not None:
        metadata["judge_model"] = judge_model
    if cached_replies is not None:
        metadata["cached_replies"] = cached_replies
    for name in _CONFIG_FIELDS:
        if not hasattr(settings, name):
            continue
        value = getattr(settings, name)
        metadata[name] = list(value) if name in {"pre_hooks", "post_hooks"} else value
    return metadata
