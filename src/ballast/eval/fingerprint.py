"""Content fingerprints and schema v2 metadata for reproducible eval baselines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ballast.core.config import ModelRegistry, Settings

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


def _behavior_paths(root: Path) -> list[Path]:
    paths = [
        path
        for pattern in ("src/ballast/**/*.py", "src/ballast/**/*.yaml")
        for path in root.glob(pattern)
        if path.is_file()
    ]
    paths.extend(
        path
        for path in (root / "corpus").glob("*.md")
        if path.is_file() and path.name.lower() != "readme.md" and not path.name.startswith("_")
    )
    explicit = (root / "eval" / "golden.jsonl", root / "thresholds.yaml")
    paths.extend(path for path in explicit if path.is_file())
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def behavior_fingerprint(root: Path | None = None) -> str:
    """Hash behavior inputs by relative POSIX path and file content, independent of git."""
    root = root or REPO_ROOT
    rows = [
        (path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in _behavior_paths(root)
    ]
    preimage = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(preimage).hexdigest()


def run_metadata(
    settings: Settings,
    registry: ModelRegistry,
    *,
    provider: str | None = None,
    cached_replies: int | None = None,
) -> dict[str, object]:
    """Describe a run; append_entry merges these schema v2 fields at the entry top level."""
    metadata: dict[str, object] = {
        "schema_version": 2,
        "provider": provider or getattr(settings, "llm_provider", None) or "anthropic",
        "models": dict(registry.models),
        "behavior_fingerprint": behavior_fingerprint(),
        "eval_cache_enabled": bool(getattr(settings, "eval_cache", False)),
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
