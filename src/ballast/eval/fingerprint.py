"""Content fingerprints and schema v2 metadata for reproducible eval baselines."""

from __future__ import annotations

import hashlib
import json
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


def _validate_corpus_root_identity(identity: str) -> str:
    parts = identity.split("/")
    if (
        not identity
        or identity.strip() != identity
        or identity.startswith("/")
        or "\\" in identity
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
    """Return (logical non-absolute label, sha256 of raw policy bytes actually selected)."""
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
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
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
    for path in (repo_root / "eval" / "golden.jsonl", repo_root / "thresholds.yaml"):
        if path.is_file():
            entries[path.relative_to(repo_root).as_posix()] = path

    resolved_corpus = corpus_root.resolve()
    for path in iter_corpus_paths(corpus_root):
        rel_corpus = path.resolve().relative_to(resolved_corpus).as_posix()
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


def behavior_fingerprint(
    root: Path | None = None,
    *,
    corpus_dir: Path | str | None = None,
    strict_frontmatter: bool | None = None,
    corpus_root_identity: str | None = None,
    policy_path: Path | str | None = None,
) -> str:
    """Hash loader-selected corpus, source/config inputs, and selected policy content.

    Corpus paths come exclusively from ``ballast.core.corpus.iter_corpus_paths`` on the
    resolved corpus root. Preimage is canonical JSON with no absolute host paths.
    """
    repo_root, corpus_root, strict, identity = _resolve_corpus_context(
        root, corpus_dir, strict_frontmatter, corpus_root_identity
    )
    policy_label, policy_sha = _resolve_policy_input(repo_root, policy_path)
    rows = [
        [key, hashlib.sha256(path.read_bytes()).hexdigest()]
        for key, path in _behavior_entries(repo_root, corpus_root, identity)
    ]
    preimage = {
        "preimage_version": 2,
        "strict_frontmatter": strict,
        "corpus_root_identity": identity,
        "policy_label": policy_label,
        "policy_sha256": policy_sha,
        "files": rows,
    }
    return _canonical_sha256(preimage)


def corpus_only_digest(corpus_dir: Path | str) -> str:
    """Hash ``iter_corpus_paths(corpus_dir)`` selection by relative path and raw bytes.

    Formula: SHA-256 hex of UTF-8 canonical JSON (``ensure_ascii=False``,
    ``separators=(',', ':')``, ``sort_keys=True``) over ``[[rel_posix, sha256_raw_bytes], ...]``
    sorted by ``rel_posix``. Path argument is the corpus directory itself (not its parent repo).
    """
    corpus_root = Path(corpus_dir).resolve()
    by_rel: dict[str, str] = {}
    for path in iter_corpus_paths(corpus_root):
        rel = path.resolve().relative_to(corpus_root).as_posix()
        by_rel[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [[rel, by_rel[rel]] for rel in sorted(by_rel)]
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
    """Describe a run; append_entry merges these schema v2 fields at the entry top level."""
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
        recorded_fp = behavior_fingerprint()
    else:
        recorded_fp = behavior_fingerprint(
            root=repo_root,
            corpus_dir=corpus_root,
            strict_frontmatter=strict,
            corpus_root_identity=identity,
            policy_path=policy_path,
        )
    metadata: dict[str, object] = {
        "schema_version": 2,
        "provider": provider or getattr(settings, "llm_provider", None) or "anthropic",
        "models": dict(registry.models),
        "behavior_fingerprint": recorded_fp,
        "eval_cache_enabled": bool(getattr(settings, "eval_cache", False)),
        "corpus_root_identity": identity,
        "strict_frontmatter": strict,
        "policy_sha256": policy_sha,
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
