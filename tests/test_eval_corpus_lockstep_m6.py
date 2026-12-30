"""Regression coverage for corpus loader, fingerprint, metadata, and CLI lockstep."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ballast.core.corpus as corpus_module
from ballast.core.config import ModelRegistry, Settings
from ballast.core.corpus import iter_corpus_paths, load_corpus
from ballast.core.ingest import CORPUS_DIR
from ballast.core.testing import FakeLLMClient
from ballast.eval import fingerprint, run_cli
from ballast.eval.ledger import append_entry, read_history
from ballast.eval.runner import EvalResult
from ballast.eval.schema import GoldenRecord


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


def _loader_paths(corpus_root: Path) -> set[Path]:
    return {Path(doc.path).resolve() for doc in load_corpus(corpus_root, strict_frontmatter=False)}


@pytest.mark.parametrize(
    "relative",
    [
        "corpus/a.txt",
        "corpus/nested/doc.md",
        "corpus/nested/doc.txt",
        "corpus/upper.MD",
        "corpus/upper.TXT",
    ],
    ids=["top-text", "nested-markdown", "nested-text", "upper-markdown", "upper-text"],
)
def test_selected_text_nested_and_uppercase_files_change_hashes_and_loader_set(
    tmp_path: Path, relative: str
) -> None:
    _behavior_tree(tmp_path)
    corpus_root = tmp_path / "corpus"
    before_fingerprint = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    before_digest = fingerprint.corpus_only_digest(corpus_root)
    before_paths = {path.resolve() for path in iter_corpus_paths(corpus_root)}

    is_markdown = Path(relative).suffix.lower() == ".md"
    initial = _corpus_document("Added", "Initial body.") if is_markdown else "Initial body.\n"
    _write(tmp_path, relative, initial)
    selected = (tmp_path / relative).resolve()
    added_fingerprint = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    added_digest = fingerprint.corpus_only_digest(corpus_root)

    assert selected in {path.resolve() for path in iter_corpus_paths(corpus_root)}
    assert selected in _loader_paths(corpus_root)
    assert _loader_paths(corpus_root) == before_paths | {selected}
    assert added_fingerprint != before_fingerprint
    assert added_digest != before_digest

    updated = _corpus_document("Added", "Updated body.") if is_markdown else "Updated body.\n"
    _write(tmp_path, relative, updated)
    assert fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False) != added_fingerprint
    assert fingerprint.corpus_only_digest(corpus_root) != added_digest
    assert selected in {path.resolve() for path in iter_corpus_paths(corpus_root)}
    assert selected in _loader_paths(corpus_root)


def test_hasher_selector_and_flexible_loader_select_exactly_the_same_files(
    tmp_path: Path,
) -> None:
    _behavior_tree(tmp_path)
    selected = {
        "corpus/plain.md": "Plain markdown without frontmatter.\n",
        "corpus/a.txt": "Plain text.\n",
        "corpus/nested/doc.md": _corpus_document("Nested", "Nested markdown."),
        "corpus/nested/doc.txt": "Nested text.\n",
        "corpus/upper.MD": _corpus_document("Upper", "Uppercase suffix."),
        "corpus/upper.TXT": "Uppercase text suffix.\n",
    }
    ignored = (
        "corpus/README.md",
        "corpus/readme.txt",
        "corpus/_scratch.md",
        "corpus/_sub/doc.txt",
        "corpus/.draft/doc.md",
        "corpus/.hidden.txt",
    )
    for relative, content in selected.items():
        _write(tmp_path, relative, content)
    for relative in ignored:
        _write(tmp_path, relative, "Ignored draft.\n")

    corpus_root = tmp_path / "corpus"
    selected_paths = {path.resolve() for path in iter_corpus_paths(corpus_root)}
    hashed_paths = {
        path.resolve()
        for path in fingerprint._behavior_paths(tmp_path, strict_frontmatter=False)
        if path.resolve().is_relative_to(corpus_root.resolve())
    }

    assert hashed_paths == selected_paths
    assert _loader_paths(corpus_root) == selected_paths


@pytest.mark.parametrize(
    ("relative", "changed"),
    [
        ("src/ballast/core/foo.py", "VALUE = 'changed'\n"),
        ("thresholds.yaml", "hallucination_rate_max: 0.04\n"),
        ("eval/golden.jsonl", '{"id": "q2"}\n'),
    ],
    ids=["source", "thresholds", "golden"],
)
def test_corpus_only_digest_excludes_non_corpus_behavior_inputs(
    tmp_path: Path, relative: str, changed: str
) -> None:
    _behavior_tree(tmp_path)
    before_fingerprint = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    before_digest = fingerprint.corpus_only_digest(tmp_path / "corpus")

    _write(tmp_path, relative, changed)

    assert fingerprint.corpus_only_digest(tmp_path / "corpus") == before_digest
    assert (
        fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False) != before_fingerprint
    )


def test_corpus_only_digest_excludes_strict_mode_while_fingerprint_includes_it(
    tmp_path: Path,
) -> None:
    _behavior_tree(tmp_path)
    digest = fingerprint.corpus_only_digest(tmp_path / "corpus")
    flexible = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    strict = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=True)

    assert fingerprint.corpus_only_digest(tmp_path / "corpus") == digest
    assert flexible != strict


def test_corpus_only_digest_is_stable_hex_and_cross_root_deterministic(
    tmp_path: Path,
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        _behavior_tree(root)
        _write(root, "corpus/nested/doc.txt", "Same nested content.\n")

    first_digest = fingerprint.corpus_only_digest(first / "corpus")
    second_digest = fingerprint.corpus_only_digest(second / "corpus")

    assert first_digest == second_digest
    assert fingerprint.corpus_only_digest(first / "corpus") == first_digest
    assert len(first_digest) == 64
    assert set(first_digest) <= set("0123456789abcdef")
    assert first_digest != fingerprint.behavior_fingerprint(first)


def test_run_metadata_bundled_defaults_match_direct_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _behavior_tree(tmp_path)
    monkeypatch.setattr(corpus_module, "BUNDLED_CORPUS_DIR", tmp_path / "corpus")

    metadata = fingerprint.run_metadata(_settings(), ModelRegistry(), root=tmp_path)

    assert metadata["strict_frontmatter"] is True
    assert metadata["corpus_root_identity"] == "corpus"
    assert metadata["behavior_fingerprint"] == fingerprint.behavior_fingerprint(tmp_path)


def test_run_metadata_custom_corpus_inside_repo_uses_relative_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _behavior_tree(tmp_path)
    monkeypatch.setattr(corpus_module, "BUNDLED_CORPUS_DIR", tmp_path / "corpus")
    custom = tmp_path / "user-corpus"
    _write(tmp_path, "user-corpus/extra.txt", "Initial custom text.\n")

    metadata = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=tmp_path, corpus_dir=custom
    )

    assert metadata["strict_frontmatter"] is False
    assert metadata["corpus_root_identity"] == "user-corpus"
    assert str(tmp_path) not in str(metadata["corpus_root_identity"])
    assert metadata["behavior_fingerprint"] == fingerprint.behavior_fingerprint(
        tmp_path, corpus_dir=custom
    )
    _write(tmp_path, "user-corpus/extra.txt", "Edited custom text.\n")
    assert (
        fingerprint.behavior_fingerprint(tmp_path, corpus_dir=custom)
        != metadata["behavior_fingerprint"]
    )


def test_run_metadata_external_corpus_uses_logical_identity_and_strict_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    external = tmp_path / "external-docs"
    _behavior_tree(repo)
    _write(tmp_path, "external-docs/plain.md", "External flexible document.\n")
    monkeypatch.setattr(corpus_module, "BUNDLED_CORPUS_DIR", repo / "corpus")

    flexible = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=repo, corpus_dir=external
    )
    strict = fingerprint.run_metadata(
        _settings(),
        ModelRegistry(),
        root=repo,
        corpus_dir=external,
        strict_frontmatter=True,
    )

    identity = flexible["corpus_root_identity"]
    assert identity == "external-docs"
    assert str(tmp_path) not in str(identity)
    assert ":" not in str(identity)
    assert "\\" not in str(identity)
    assert not str(identity).startswith("/")
    assert flexible["strict_frontmatter"] is False
    assert strict["strict_frontmatter"] is True
    assert flexible["behavior_fingerprint"] != strict["behavior_fingerprint"]
    assert strict["behavior_fingerprint"] == fingerprint.behavior_fingerprint(
        repo, corpus_dir=external, strict_frontmatter=True
    )


def test_strict_metadata_matches_real_loader_outcome_on_identical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    custom = repo / "user-corpus"
    _behavior_tree(repo)
    _write(repo, "user-corpus/plain.md", "No frontmatter here.\n")
    monkeypatch.setattr(corpus_module, "BUNDLED_CORPUS_DIR", repo / "corpus")

    flexible = fingerprint.run_metadata(
        _settings(),
        ModelRegistry(),
        root=repo,
        corpus_dir=custom,
        strict_frontmatter=False,
    )
    strict = fingerprint.run_metadata(
        _settings(),
        ModelRegistry(),
        root=repo,
        corpus_dir=custom,
        strict_frontmatter=True,
    )

    [document] = load_corpus(custom, strict_frontmatter=False)
    assert document.url == "local:plain.md"
    assert flexible["strict_frontmatter"] is False
    assert strict["strict_frontmatter"] is True
    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_corpus(custom, strict_frontmatter=True)
    assert flexible["behavior_fingerprint"] != strict["behavior_fingerprint"]

    bundled_override = fingerprint.run_metadata(
        _settings(),
        ModelRegistry(),
        root=repo,
        strict_frontmatter=False,
    )
    assert bundled_override["strict_frontmatter"] is False
    assert bundled_override["corpus_root_identity"] == "corpus"


def test_run_metadata_is_cross_root_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _behavior_tree(first)
    _behavior_tree(second)

    first_metadata = fingerprint.run_metadata(_settings(), ModelRegistry(), root=first)
    second_metadata = fingerprint.run_metadata(_settings(), ModelRegistry(), root=second)

    assert first_metadata["behavior_fingerprint"] == second_metadata["behavior_fingerprint"]
    assert first_metadata["corpus_root_identity"] == second_metadata["corpus_root_identity"]
    assert first_metadata["strict_frontmatter"] == second_metadata["strict_frontmatter"]


def test_real_ledger_round_trip_merges_lockstep_metadata_at_top_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _behavior_tree(tmp_path)
    monkeypatch.setattr(corpus_module, "BUNDLED_CORPUS_DIR", tmp_path / "corpus")
    metadata = fingerprint.run_metadata(_settings(), ModelRegistry(), root=tmp_path)
    path = tmp_path / "history.jsonl"
    real_history = Path(__file__).resolve().parents[1] / "eval" / "history.jsonl"
    real_history_before = real_history.read_bytes()

    entry = append_entry(
        {"hallucination_rate": 0.0},
        path=path,
        sha="abc123",
        timestamp="2026-12-30T00:00:00+00:00",
        intervals={"p95_latency_s": [0.5, 1.5]},
        n=1,
        metadata=metadata,
    )

    expected = {
        "sha",
        "timestamp",
        "metrics",
        "intervals",
        "n",
        "corpus_root_identity",
        "strict_frontmatter",
        "behavior_fingerprint",
    }
    assert expected <= set(entry)
    assert "metadata" not in entry
    assert read_history(path) == [entry]
    assert json.loads(json.dumps(entry))["strict_frontmatter"] is True
    assert real_history.read_bytes() == real_history_before


def test_eval_corpus_env_defaults_and_custom_root(tmp_path: Path) -> None:
    corpus_root, strict_option = run_cli.eval_corpus_from_env({})
    assert corpus_root == CORPUS_DIR
    assert strict_option is None
    assert run_cli.resolve_eval_corpus_options() == (CORPUS_DIR, True)

    custom = tmp_path / "user-corpus"
    corpus_root, strict_option = run_cli.eval_corpus_from_env(
        {"BALLAST_EVAL_CORPUS_DIR": str(custom)}
    )
    assert corpus_root == custom
    assert strict_option is None
    assert run_cli.resolve_eval_corpus_options(corpus_root, strict_option) == (custom, False)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("", None),
    ],
)
def test_eval_corpus_env_parses_strict_frontmatter(raw: str, expected: bool | None) -> None:
    corpus_root, strict = run_cli.eval_corpus_from_env({"BALLAST_EVAL_STRICT_FRONTMATTER": raw})
    assert corpus_root == CORPUS_DIR
    assert strict is expected


def test_eval_corpus_env_rejects_invalid_strict_frontmatter() -> None:
    with pytest.raises(ValueError, match="BALLAST_EVAL_STRICT_FRONTMATTER"):
        run_cli.eval_corpus_from_env({"BALLAST_EVAL_STRICT_FRONTMATTER": "maybe"})


def _stub_eval_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    build_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    chunk_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    append_calls: list[tuple[dict[str, float], dict[str, object]]] = []
    write_calls: list[tuple[object, ...]] = []
    store = object()
    embedder = object()

    monkeypatch.setattr(
        run_cli,
        "Settings",
        lambda: Settings(
            _env_file=None,
            anthropic_api_key="test-key",
            embedder="hashing",
            vector_store="memory",
            eval_cache=False,
            pre_hooks=[],
            post_hooks=[],
        ),
    )
    monkeypatch.setattr(run_cli, "get_embedder", lambda *args, **kwargs: embedder)
    monkeypatch.setattr(run_cli, "get_store", lambda *args, **kwargs: store)

    def build_spy(*args: object, **kwargs: object) -> object:
        build_calls.append((args, kwargs))
        return store

    def chunk_spy(*args: object, **kwargs: object) -> list[object]:
        chunk_calls.append((args, kwargs))
        return []

    def append_spy(metrics: dict[str, float], **kwargs: object) -> dict[str, object]:
        append_calls.append((metrics, kwargs))
        return {}

    def write_spy(*args: object) -> Path:
        write_calls.append(args)
        return tmp_path / "results.json"

    monkeypatch.setattr(run_cli, "build_index", build_spy)
    monkeypatch.setattr(run_cli, "chunk_corpus", chunk_spy)
    monkeypatch.setattr(run_cli, "append_entry", append_spy)
    monkeypatch.setattr(run_cli, "write_results", write_spy)
    monkeypatch.setattr(run_cli, "ClaudeClient", lambda key: FakeLLMClient(default="unused"))
    monkeypatch.setattr(run_cli, "compose_pre", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_cli, "compose_post", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_cli, "git_sha", lambda: "abc123")
    monkeypatch.setattr(run_cli, "case_log_path", lambda sha: tmp_path / "cases.jsonl")
    records = [
        GoldenRecord(
            id=f"q{index}",
            question=f"Question {index}",
            category="answerable",
            expected="answer",
        )
        for index in (1, 2)
    ]
    monkeypatch.setattr(run_cli, "load_golden", lambda: records)
    result = EvalResult(n=2, metrics={"hallucination_rate": 0.0}, per_category={})
    monkeypatch.setattr(run_cli, "run_evaluation", lambda *args, **kwargs: result)
    monkeypatch.setattr("ballast.eval.calibration.agreement", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr("ballast.eval.calibration.load_labels", lambda: [])
    return SimpleNamespace(
        build=build_calls,
        chunk=chunk_calls,
        append=append_calls,
        write=write_calls,
        store=store,
        embedder=embedder,
    )


def test_run_cli_main_wires_identical_corpus_and_strict_mode_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom-corpus"
    _write(tmp_path, "custom-corpus/doc.txt", "Custom eval corpus.\n")
    calls = _stub_eval_main(monkeypatch, tmp_path)
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(custom))
    monkeypatch.setenv("BALLAST_EVAL_STRICT_FRONTMATTER", "false")
    monkeypatch.setattr(sys, "argv", ["run_cli"])
    real_history = Path(__file__).resolve().parents[1] / "eval" / "history.jsonl"
    real_history_before = real_history.read_bytes()

    run_cli.main()

    build_args, build_kwargs = calls.build[0]
    assert build_args == (custom, calls.embedder)
    assert build_kwargs["store"] is calls.store
    assert build_kwargs["strict_frontmatter"] is False
    chunk_args, chunk_kwargs = calls.chunk[0]
    assert chunk_args == (custom,)
    assert chunk_kwargs["strict_frontmatter"] is False

    _, ledger_kwargs = calls.append[0]
    metadata = ledger_kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["strict_frontmatter"] is False
    assert metadata["corpus_root_identity"] == "custom-corpus"
    assert str(custom) not in str(metadata["corpus_root_identity"])
    assert metadata["behavior_fingerprint"] == fingerprint.behavior_fingerprint(
        corpus_dir=custom, strict_frontmatter=False
    )
    assert "path" not in ledger_kwargs
    assert real_history.read_bytes() == real_history_before


def test_run_cli_subset_never_appends_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_eval_main(monkeypatch, tmp_path)
    monkeypatch.setenv("BALLAST_EVAL_CORPUS_DIR", str(tmp_path / "custom-corpus"))
    monkeypatch.setenv("BALLAST_EVAL_STRICT_FRONTMATTER", "0")
    monkeypatch.setattr(sys, "argv", ["run_cli", "--limit", "1"])

    run_cli.main()

    assert calls.append == []
    assert len(calls.write) == 1


def test_run_cli_rejects_invalid_strict_env_before_index_or_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_calls: list[tuple[object, ...]] = []
    monkeypatch.setenv("BALLAST_EVAL_STRICT_FRONTMATTER", "maybe")
    monkeypatch.setattr(sys, "argv", ["run_cli"])
    monkeypatch.setattr(run_cli, "build_index", lambda *args: build_calls.append(args))
    monkeypatch.setattr(run_cli, "Settings", lambda: pytest.fail("Settings created too early"))
    monkeypatch.setattr(
        run_cli, "ClaudeClient", lambda key: pytest.fail("model client created too early")
    )

    with pytest.raises(ValueError, match="BALLAST_EVAL_STRICT_FRONTMATTER"):
        run_cli.main()

    assert build_calls == []
