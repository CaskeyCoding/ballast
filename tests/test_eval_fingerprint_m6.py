"""M6 behavior fingerprints and schema v2 eval run metadata."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ballast.core.config import ModelRegistry
from ballast.core.corpus import iter_corpus_paths, load_corpus
from ballast.eval.ledger import append_entry, read_history


def _fingerprint() -> ModuleType:
    return importlib.import_module("ballast.eval.fingerprint")


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _corpus_document(title: str, body: str) -> str:
    return (
        "---\n"
        f"title: {title}\n"
        "source: Example\n"
        "url: https://example.com/corpus\n"
        "published: 2026-01-01\n"
        "---\n"
        f"{body}\n"
    )


def _behavior_tree(root: Path) -> None:
    _write(root, "src/ballast/rag/grader.py", "GRADER_PROMPT = 'grounded'\n")
    _write(root, "src/ballast/gateway/policy.yaml", "advice: block\n")
    _write(
        root,
        "corpus/diversification.md",
        _corpus_document("Diversification", "Diversification spreads risk."),
    )
    _write(root, "eval/golden.jsonl", '{"id": "q1"}\n')
    _write(root, "thresholds.yaml", "hallucination_rate_max: 0.05\n")
    _write(root, "README.md", "Documentation only.\n")
    _write(root, "docs/design.md", "More documentation.\n")
    _write(root, "tests/test_grader.py", "assert False\n")
    _write(root, "eval/history.jsonl", '{"metrics": {}}\n')


def test_same_content_in_different_roots_has_identical_fingerprint(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _behavior_tree(first)
    _behavior_tree(second)

    module = _fingerprint()
    fingerprint = module.behavior_fingerprint(first)
    assert module.behavior_fingerprint(first) == fingerprint
    assert module.behavior_fingerprint(second) == fingerprint


def test_docs_tests_and_ledger_do_not_change_fingerprint(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    module = _fingerprint()
    before = module.behavior_fingerprint(tmp_path)

    _write(tmp_path, "README.md", "Updated documentation.\n")
    _write(tmp_path, "docs/design.md", "A new design.\n")
    _write(tmp_path, "tests/test_grader.py", "assert True\n")
    _write(tmp_path, "eval/history.jsonl", '{"metrics": {"new": 1}}\n')
    _write(tmp_path, "eval/results/run.json", "{}\n")
    _write(tmp_path, "runs/trace.json", "{}\n")
    _write(tmp_path, ".eval_cache.json", "{}\n")

    assert module.behavior_fingerprint(tmp_path) == before


@pytest.mark.parametrize(
    ("relative", "changed"),
    [
        ("src/ballast/rag/grader.py", "GRADER_PROMPT = 'stricter'\n"),
        ("src/ballast/gateway/policy.yaml", "advice: allow\n"),
        ("eval/golden.jsonl", '{"id": "q2"}\n'),
        ("thresholds.yaml", "hallucination_rate_max: 0.04\n"),
    ],
)
def test_behavior_input_change_changes_fingerprint(
    tmp_path: Path, relative: str, changed: str
) -> None:
    _behavior_tree(tmp_path)
    module = _fingerprint()
    before = module.behavior_fingerprint(tmp_path)

    _write(tmp_path, relative, changed)

    assert module.behavior_fingerprint(tmp_path) != before


@pytest.mark.parametrize(
    "relative",
    [
        "corpus/README.md",
        "corpus/readme.md",
        "corpus/README.txt",
        "corpus/readme.txt",
        "corpus/_scratch.md",
        "corpus/_sub/doc.md",
        "corpus/.draft/doc.md",
        "corpus/.hidden.md",
    ],
    ids=[
        "readme",
        "readme-lowercase",
        "readme-text",
        "readme-text-lowercase",
        "underscore-file",
        "underscore-directory",
        "dot-directory",
        "dot-file",
    ],
)
def test_ignored_corpus_files_do_not_change_fingerprint(tmp_path: Path, relative: str) -> None:
    _behavior_tree(tmp_path)
    module = _fingerprint()
    corpus_root = tmp_path / "corpus"
    before = module.behavior_fingerprint(tmp_path)
    before_digest = module.corpus_only_digest(corpus_root)
    before_paths = {path.resolve() for path in iter_corpus_paths(corpus_root)}
    before_docs = {Path(doc.path).resolve() for doc in load_corpus(corpus_root)}

    def assert_ignored() -> None:
        assert module.behavior_fingerprint(tmp_path) == before
        assert module.corpus_only_digest(corpus_root) == before_digest
        assert {path.resolve() for path in iter_corpus_paths(corpus_root)} == before_paths
        assert {Path(doc.path).resolve() for doc in load_corpus(corpus_root)} == before_docs

    _write(tmp_path, relative, "Draft corpus notes.\n")
    assert_ignored()

    _write(tmp_path, relative, "Updated draft corpus notes.\n")
    assert_ignored()


def test_top_level_corpus_body_and_frontmatter_changes_change_fingerprint(
    tmp_path: Path,
) -> None:
    _behavior_tree(tmp_path)
    module = _fingerprint()
    before = module.behavior_fingerprint(tmp_path)

    _write(
        tmp_path,
        "corpus/diversification.md",
        _corpus_document("Diversification", "Diversification changes risk."),
    )
    body_changed = module.behavior_fingerprint(tmp_path)
    assert body_changed != before

    _write(
        tmp_path,
        "corpus/diversification.md",
        _corpus_document("Spreading risk", "Diversification spreads risk."),
    )
    frontmatter_changed = module.behavior_fingerprint(tmp_path)
    assert frontmatter_changed != before
    assert frontmatter_changed != body_changed


def test_new_top_level_corpus_document_changes_fingerprint_and_loader_set(
    tmp_path: Path,
) -> None:
    _behavior_tree(tmp_path)
    module = _fingerprint()
    before = module.behavior_fingerprint(tmp_path)
    before_count = len(load_corpus(tmp_path / "corpus"))

    _write(
        tmp_path,
        "corpus/new-method.md",
        _corpus_document("New method", "A new method for diversification."),
    )

    assert module.behavior_fingerprint(tmp_path) != before
    assert len(load_corpus(tmp_path / "corpus")) == before_count + 1


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        retrieval="hybrid",
        embedder="hashing",
        embed_model="hash-v1",
        vector_store="memory",
        rerank=True,
        query_transform="multi_query",
        retrieval_budget_tokens=550,
        context_budget_tokens=6000,
        max_retries=2,
        eval_cache=False,
        pre_hooks=["size", "injection"],
        post_hooks=["schema", "policy"],
    )


def test_run_metadata_is_json_serializable_and_covers_run_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fingerprint()
    calls: list[dict[str, object]] = []

    def fake_fingerprint(**kwargs: object) -> str:
        calls.append(kwargs)
        return "behavior-123"

    monkeypatch.setattr(module, "behavior_fingerprint", fake_fingerprint)
    registry = ModelRegistry(models={"generation": "model-g", "judge": "model-j"})
    settings = _settings()

    metadata = module.run_metadata(settings, registry)

    assert metadata["schema_version"] == 2
    assert metadata["provider"] == "anthropic"
    assert metadata["models"] == {"generation": "model-g", "judge": "model-j"}
    assert metadata["judge_model"] == "model-j"
    assert metadata["behavior_fingerprint"] == "behavior-123"
    assert metadata["corpus_root_identity"] == "corpus"
    assert metadata["strict_frontmatter"] is True
    assert calls[0] == {
        "root": module.REPO_ROOT.resolve(),
        "corpus_dir": module.REPO_ROOT.resolve() / "corpus",
        "strict_frontmatter": True,
        "corpus_root_identity": "corpus",
    }
    assert metadata["retrieval"] == "hybrid"
    assert metadata["embedder"] == "hashing"
    assert metadata["embed_model"] == "hash-v1"
    assert metadata["vector_store"] == "memory"
    assert metadata["rerank"] is True
    assert metadata["query_transform"] == "multi_query"
    assert metadata["retrieval_budget_tokens"] == 550
    assert metadata["context_budget_tokens"] == 6000
    assert metadata["max_retries"] == 2
    assert metadata["eval_cache_enabled"] is False
    assert "cached_replies" not in metadata
    assert metadata["pre_hooks"] == ["size", "injection"]
    assert metadata["post_hooks"] == ["schema", "policy"]
    json.dumps(metadata)

    settings.llm_provider = "bedrock"
    assert module.run_metadata(settings, registry)["provider"] == "bedrock"
    explicit = module.run_metadata(settings, registry, provider="local")
    assert explicit["provider"] == "local"

    grader_only = ModelRegistry(models={"grader": "model-grader"})
    assert module.run_metadata(settings, grader_only)["judge_model"] == "model-grader"
    no_judge = ModelRegistry(models={"generation": "model-g"})
    assert "judge_model" not in module.run_metadata(settings, no_judge)


def test_run_metadata_records_eval_cache_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fingerprint()
    monkeypatch.setattr(module, "behavior_fingerprint", lambda **kwargs: "behavior-123")
    settings = _settings()
    settings.eval_cache = True

    metadata = module.run_metadata(settings, ModelRegistry(), cached_replies=3)

    assert metadata["eval_cache_enabled"] is True
    assert metadata["cached_replies"] == 3


def test_ledger_metadata_merges_at_top_level(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"

    entry = append_entry(
        {"hallucination_rate": 0.0},
        path=path,
        sha="abc123",
        timestamp="2026-12-30T00:00:00+00:00",
        metadata={"schema_version": 2, "behavior_fingerprint": "abc", "provider": "anthropic"},
    )

    assert entry["schema_version"] == 2
    assert entry["behavior_fingerprint"] == "abc"
    assert read_history(path) == [entry]


def test_ledger_default_metadata_preserves_legacy_shape(tmp_path: Path) -> None:
    entry = append_entry(
        {"hallucination_rate": 0.0},
        path=tmp_path / "history.jsonl",
        sha="abc123",
        timestamp="2026-12-30T00:00:00+00:00",
    )

    assert set(entry) == {"sha", "timestamp", "metrics", "intervals"}


@pytest.mark.parametrize("reserved", ["sha", "timestamp", "metrics", "intervals", "n"])
def test_ledger_metadata_rejects_reserved_keys(tmp_path: Path, reserved: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        append_entry(
            {"hallucination_rate": 0.0},
            path=tmp_path / "history.jsonl",
            metadata={reserved: "clobber"},
        )
