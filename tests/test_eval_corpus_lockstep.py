"""Offline regression tests for corpus, policy, and fingerprint lockstep."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ballast.eval.calibration as calibration
from ballast.core.config import ModelRegistry, Settings
from ballast.core.corpus import (
    iter_corpus_paths,
    load_corpus,
    load_document,
    resolve_strict_frontmatter,
)
from ballast.core.embed import HashingEmbedder
from ballast.core.ingest import CORPUS_DIR
from ballast.core.testing import FakeLLMClient
from ballast.eval import fingerprint, gate, run_cli
from ballast.eval.ledger import append_entry, read_history
from ballast.eval.schema import GoldenRecord
from ballast.gateway.policy import PolicyGuard, load_rules

_VALID_POLICY = (
    "rules:\n"
    "  - name: always-cite-sources\n"
    "    type: require_citation\n"
    "    message: answers must cite their sources\n"
    "  - name: no-short-ban-word\n"
    "    type: forbid_patterns\n"
    "    message: blocked phrase\n"
    "    patterns:\n"
    '      - "forbiddenword"\n'
)


@pytest.fixture(autouse=True)
def _clean_eval_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        run_cli.EVAL_CORPUS_DIR_ENV,
        run_cli.EVAL_STRICT_FRONTMATTER_ENV,
        run_cli.EVAL_POLICY_PATH_ENV,
        "BALLAST_EVAL_GATE_PROVIDER",
        "BALLAST_EVAL_GATE_ALLOW_STALE",
        "BALLAST_EVAL_GATE_MAX_BEHIND",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDER", "hashing")


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(_lf_bytes(path)).hexdigest()


def _full_doc(title: str, body: str) -> str:
    return (
        "---\n"
        f"title: {title}\n"
        "source: Example Source\n"
        "url: https://example.com/doc\n"
        "published: 2026-01-01\n"
        "---\n"
        f"{body}\n"
    )


def _behavior_tree(root: Path) -> None:
    _write(root, "src/ballast/rag/grader.py", "GRADER_PROMPT = 'grounded'\n")
    _write(root, "src/ballast/gateway/policy.yaml", _VALID_POLICY)
    _write(
        root,
        "corpus/diversification.md",
        _full_doc("Diversification", "Diversification spreads risk."),
    )
    _write(root, "eval/golden.jsonl", '{"id": "q1"}\n')
    _write(root, "thresholds.yaml", "hallucination_rate_max: 0.05\n")


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        llm_provider="anthropic",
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


def _custom_policy_text(extra_pattern: str, extra_message: str) -> str:
    return (
        _VALID_POLICY.rstrip("\n")
        + "\n"
        + "  - name: custom-lockstep-probe\n"
        + "    type: forbid_patterns\n"
        + f'    message: "{extra_message}"\n'
        + "    patterns:\n"
        + f'      - "{extra_pattern}"\n'
    )


@pytest.mark.parametrize(
    "relative",
    [
        "corpus/notes.txt",
        "corpus/a.txt",
        "corpus/nested/scratch.md",
        "corpus/nested/doc.txt",
        "corpus/nested/deep/n.md",
        "corpus/upper.TXT",
        "corpus/subdir.with.dot/doc.md",
    ],
    ids=["notes-txt", "top-txt", "nested-md", "nested-txt", "deep-md", "upper-txt", "dot-name-dir"],
)
def test_loader_selected_files_change_fingerprint_and_corpus_digest(
    tmp_path: Path, relative: str
) -> None:
    _behavior_tree(tmp_path)
    corpus_dir = tmp_path / "corpus"
    fp0 = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    d0 = fingerprint.corpus_only_digest(corpus_dir)

    p = _write(tmp_path, relative, "Initial plain content without frontmatter.\n")
    assert p.resolve() in {q.resolve() for q in iter_corpus_paths(corpus_dir)}
    assert p.resolve() in {
        d.path.resolve() for d in load_corpus(corpus_dir, strict_frontmatter=False)
    }

    fp1 = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    d1 = fingerprint.corpus_only_digest(corpus_dir)
    assert fp1 != fp0
    assert d1 != d0

    _write(tmp_path, relative, "Updated plain content without frontmatter.\n")
    assert fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False) != fp1
    assert fingerprint.corpus_only_digest(corpus_dir) != d1


@pytest.mark.parametrize(
    "relative",
    [
        "corpus/README.md",
        "corpus/readme.md",
        "corpus/README.txt",
        "corpus/readme.txt",
        "corpus/_draft.md",
        "corpus/_notes.txt",
        "corpus/.hidden.md",
        "corpus/.hdir/x.md",
        "corpus/.hidden/y.md",
        "corpus/_sub/doc.md",
        "corpus/data.json",
        "corpus/notes.md.bak",
    ],
    ids=[
        "readme-md",
        "readme-lower",
        "readme-txt",
        "readme-txt-lower",
        "underscore-md",
        "underscore-txt",
        "dot-file-md",
        "dot-dir-md",
        "dot-hidden-dir",
        "underscore-dir",
        "json-ext",
        "bak-ext",
    ],
)
def test_loader_ignored_files_change_neither_fingerprint_nor_digest(
    tmp_path: Path, relative: str
) -> None:
    _behavior_tree(tmp_path)
    corpus_dir = tmp_path / "corpus"
    fp0 = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    d0 = fingerprint.corpus_only_digest(corpus_dir)
    selected_before = {q.resolve() for q in iter_corpus_paths(corpus_dir)}
    loaded_before = {d.path.resolve() for d in load_corpus(corpus_dir, strict_frontmatter=False)}

    p = _write(tmp_path, relative, "Draft note version one.\n")
    assert p.resolve() not in {q.resolve() for q in iter_corpus_paths(corpus_dir)}
    assert {
        d.path.resolve() for d in load_corpus(corpus_dir, strict_frontmatter=False)
    } == loaded_before
    assert {q.resolve() for q in iter_corpus_paths(corpus_dir)} == selected_before
    assert fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False) == fp0
    assert fingerprint.corpus_only_digest(corpus_dir) == d0

    _write(tmp_path, relative, "Draft note version two with more words.\n")
    assert fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False) == fp0
    assert fingerprint.corpus_only_digest(corpus_dir) == d0


def test_corpus_only_digest_exact_formula_over_iter_corpus_paths(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    _write(tmp_path, "corpus/plain.txt", "plain text body\n")
    _write(tmp_path, "corpus/nested/inner.md", _full_doc("Inner", "Inner body text."))
    _write(tmp_path, "corpus/README.md", "ignored readme\n")
    corpus_dir = tmp_path / "corpus"

    selected = iter_corpus_paths(corpus_dir)
    docs = load_corpus(corpus_dir, strict_frontmatter=False)
    assert {p.resolve() for p in selected} == {d.path.resolve() for d in docs}
    assert len(selected) == len(docs)

    root = corpus_dir.resolve()
    rows = [[p.relative_to(root).as_posix(), _lf_sha256(p)] for p in selected]
    rows.sort(key=lambda row: row[0])
    preimage = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    expected = hashlib.sha256(preimage).hexdigest()
    assert fingerprint.corpus_only_digest(corpus_dir) == expected


def test_external_corpus_root_identity_and_no_absolute_host_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _behavior_tree(repo)
    ext = tmp_path / "external-place" / "custom-corpus"
    _write(ext, "doc.md", _full_doc("Ext", "External body v1."))
    _write(ext, "README.md", "external readme ignored\n")

    fp_default = fingerprint.behavior_fingerprint(repo)
    fp_ext = fingerprint.behavior_fingerprint(repo, corpus_dir=ext)
    assert fp_ext != fp_default

    _write(ext, "doc.md", _full_doc("Ext", "External body v2 changed."))
    assert fingerprint.behavior_fingerprint(repo, corpus_dir=ext) != fp_ext
    # README edit on external corpus does not change digest or fingerprint
    f_before_readme = fingerprint.behavior_fingerprint(repo, corpus_dir=ext)
    d_before_readme = fingerprint.corpus_only_digest(ext)
    _write(ext, "README.md", "changed external readme\n")
    assert fingerprint.behavior_fingerprint(repo, corpus_dir=ext) == f_before_readme
    assert fingerprint.corpus_only_digest(ext) == d_before_readme

    explicit_id = "team/custom-v2"
    m = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=repo, corpus_dir=ext, corpus_root_identity=explicit_id
    )
    assert m["corpus_root_identity"] == explicit_id
    assert isinstance(m["strict_frontmatter"], bool)
    serialized = json.dumps(m)
    assert str(tmp_path) not in serialized
    assert str(ext.resolve()) not in serialized

    m_auto = fingerprint.run_metadata(_settings(), ModelRegistry(), root=repo, corpus_dir=ext)
    assert m_auto["corpus_root_identity"] == ext.resolve().name
    m_in_repo = fingerprint.run_metadata(_settings(), ModelRegistry(), root=repo)
    assert m_in_repo["corpus_root_identity"] == "corpus"


@pytest.mark.parametrize(
    "bad_identity",
    ["", "/abs", "a\\b", "a/../b", "./x", "a//b", "C:/drive", " leading", "trailing "],
)
def test_corpus_root_identity_rejects_non_logical_values(tmp_path: Path, bad_identity: str) -> None:
    _behavior_tree(tmp_path)
    with pytest.raises(ValueError, match="corpus_root_identity"):
        fingerprint.behavior_fingerprint(tmp_path, corpus_root_identity=bad_identity)
    with pytest.raises(ValueError, match="corpus_root_identity"):
        fingerprint.run_metadata(
            _settings(), ModelRegistry(), root=tmp_path, corpus_root_identity=bad_identity
        )


def test_external_folder_name_collision_boundary_and_content_disambiguation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _behavior_tree(repo)
    a = tmp_path / "loc-a" / "shared-corpus"
    b = tmp_path / "loc-b" / "shared-corpus"
    _write(a, "doc.md", _full_doc("Same", "Identical body."))
    _write(b, "doc.md", _full_doc("Same", "Identical body."))

    m_a = fingerprint.run_metadata(_settings(), ModelRegistry(), root=repo, corpus_dir=a)
    m_b = fingerprint.run_metadata(_settings(), ModelRegistry(), root=repo, corpus_dir=b)
    # Both are outside repo: folder-name label collision boundary gives same default identity.
    assert m_a["corpus_root_identity"] == m_b["corpus_root_identity"] == "shared-corpus"
    assert m_a["behavior_fingerprint"] == m_b["behavior_fingerprint"]

    # Different file content still differs even under the same default folder-name identity.
    _write(b, "doc.md", _full_doc("Same", "Different body."))
    m_b2 = fingerprint.run_metadata(_settings(), ModelRegistry(), root=repo, corpus_dir=b)
    assert m_b2["behavior_fingerprint"] != m_a["behavior_fingerprint"]

    # Explicit identity distinguishes two same-content external directories when caller supplies it.
    _write(b, "doc.md", _full_doc("Same", "Identical body."))
    assert m_a["behavior_fingerprint"] == fingerprint.behavior_fingerprint(
        repo,
        corpus_dir=b,
        corpus_root_identity="shared-corpus",
        settings=_settings(),
        models=ModelRegistry().models,
    )
    assert fingerprint.behavior_fingerprint(
        repo,
        corpus_dir=a,
        corpus_root_identity="team-a",
        settings=_settings(),
        models=ModelRegistry().models,
    ) != fingerprint.behavior_fingerprint(
        repo,
        corpus_dir=b,
        corpus_root_identity="team-b",
        settings=_settings(),
        models=ModelRegistry().models,
    )

    # Inside repo, distinct subdirectories get distinct repo-relative identities by default.
    _write(repo, "loc-a/shared-corpus/doc.md", _full_doc("Same", "Identical body."))
    _write(repo, "loc-b/shared-corpus/doc.md", _full_doc("Same", "Identical body."))
    m_in_a = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=repo, corpus_dir=repo / "loc-a" / "shared-corpus"
    )
    m_in_b = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=repo, corpus_dir=repo / "loc-b" / "shared-corpus"
    )
    assert m_in_a["corpus_root_identity"] == "loc-a/shared-corpus"
    assert m_in_b["corpus_root_identity"] == "loc-b/shared-corpus"
    assert m_in_a["behavior_fingerprint"] != m_in_b["behavior_fingerprint"]


def test_strict_frontmatter_resolution_loader_and_preimage_parity(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    _write(tmp_path, "corpus/partial.md", "---\ntitle: Only Title\n---\nBody without all fields.\n")
    cdir = tmp_path / "corpus"

    assert resolve_strict_frontmatter(cdir, None) is False
    _, resolved_strict = run_cli.resolve_eval_corpus_options(cdir, None)
    assert resolved_strict is False

    flex_docs = load_corpus(cdir, strict_frontmatter=False)
    partial_doc = next(d for d in flex_docs if d.path.name == "partial.md")
    assert partial_doc.source == "local"
    assert partial_doc.url == "local:partial.md"
    assert partial_doc.published == "undated"

    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_corpus(cdir, strict_frontmatter=True)

    fp_flex = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=False)
    fp_strict = fingerprint.behavior_fingerprint(tmp_path, strict_frontmatter=True)
    assert fp_flex != fp_strict

    # Also on an all-valid corpus, strict flag alone changes fingerprint via preimage
    clean = tmp_path / "clean-root"
    _behavior_tree(clean)
    assert fingerprint.behavior_fingerprint(
        clean, strict_frontmatter=False
    ) != fingerprint.behavior_fingerprint(clean, strict_frontmatter=True)

    m = fingerprint.run_metadata(
        _settings(), ModelRegistry(), root=tmp_path, strict_frontmatter=True
    )
    assert m["strict_frontmatter"] is True


def test_custom_policy_content_hash_and_policy_guard_behavior_change(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    custom = tmp_path / "outside-policies" / "custom-policy.yaml"
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_text(
        _custom_policy_text("probealpha", "custom block alpha"), encoding="utf-8", newline="\n"
    )

    from ballast.gateway.types import Answer

    ans_a = Answer(text="Mentions probealpha with source [1].", citations=["doc"])
    ans_b = Answer(text="Mentions probebeta with source [1].", citations=["doc"])
    default_guard = PolicyGuard.from_yaml(tmp_path / "src" / "ballast" / "gateway" / "policy.yaml")
    guard_before = PolicyGuard.from_yaml(custom)
    assert default_guard.check(None, ans_a).action == "allow"  # type: ignore[arg-type]
    assert guard_before.check(None, ans_a).action == "block"  # type: ignore[arg-type]

    h_before = fingerprint.behavior_fingerprint(tmp_path, policy_path=custom)
    custom.write_text(
        _custom_policy_text("probebeta", "custom block beta"), encoding="utf-8", newline="\n"
    )
    guard_after = PolicyGuard.from_yaml(custom)
    assert guard_after.check(None, ans_a).action == "allow"  # type: ignore[arg-type]
    res_b = guard_after.check(None, ans_b)  # type: ignore[arg-type]
    assert res_b.action == "block" and res_b.reason == "custom block beta"

    h_after = fingerprint.behavior_fingerprint(tmp_path, policy_path=custom)
    assert h_before != h_after

    # Identical bytes at a different path string do not change hash (no path-string hashing).
    copy_same = custom.parent / "identical-copy-other-name.yaml"
    copy_same.write_bytes(custom.read_bytes())
    assert fingerprint.behavior_fingerprint(tmp_path, policy_path=copy_same) == h_after

    # Missing custom policy fails closed with FileNotFoundError like policy loader
    with pytest.raises(FileNotFoundError):
        fingerprint.behavior_fingerprint(tmp_path, policy_path=custom.parent / "missing.yaml")

    m = fingerprint.run_metadata(_settings(), ModelRegistry(), root=tmp_path, policy_path=custom)
    assert m["policy_sha256"] == _lf_sha256(custom)
    assert str(tmp_path) not in json.dumps(m)


def test_selected_policy_only_hashes_effective_policy_not_unused_default(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    custom = tmp_path / "custom.yaml"
    custom.write_text(_VALID_POLICY, encoding="utf-8", newline="\n")
    bundled = tmp_path / "src" / "ballast" / "gateway" / "policy.yaml"
    orig_bundled = bundled.read_bytes()

    # Default policy selected: editing bundled policy changes fingerprint
    fp_def_1 = fingerprint.behavior_fingerprint(tmp_path, policy_path=None)
    _write(
        tmp_path,
        "src/ballast/gateway/policy.yaml",
        _VALID_POLICY.replace("blocked phrase", "changed phrase"),
    )
    fp_def_2 = fingerprint.behavior_fingerprint(tmp_path, policy_path=None)
    assert fp_def_1 != fp_def_2

    # Custom policy selected: editing unused bundled default policy does NOT change fingerprint
    bundled.write_bytes(orig_bundled)
    fp_custom_1 = fingerprint.behavior_fingerprint(tmp_path, policy_path=custom)
    _write(
        tmp_path,
        "src/ballast/gateway/policy.yaml",
        _VALID_POLICY + "\n# unused default comment edit\n",
    )
    fp_custom_2 = fingerprint.behavior_fingerprint(tmp_path, policy_path=custom)
    assert fp_custom_1 == fp_custom_2


def test_default_run_metadata_fingerprint_matches_gate_zero_arg_and_explicit_defaults() -> None:
    s = Settings(_env_file=None, embedder="hashing", vector_store="memory")
    reg = ModelRegistry()
    zero_arg = fingerprint.behavior_fingerprint()
    assert fingerprint.run_metadata(s, reg)["behavior_fingerprint"] == zero_arg
    explicit_defaults = fingerprint.run_metadata(
        s, reg, corpus_dir=CORPUS_DIR, strict_frontmatter=False, policy_path=None
    )
    assert explicit_defaults["behavior_fingerprint"] == zero_arg
    assert explicit_defaults["corpus_root_identity"] == "corpus"
    assert explicit_defaults["strict_frontmatter"] is False


def test_run_metadata_and_ledger_merge_lockstep_keys_and_reject_reserved(tmp_path: Path) -> None:
    _behavior_tree(tmp_path)
    meta = fingerprint.run_metadata(
        _settings(),
        ModelRegistry(models={"generation": "model-g1"}),
        root=tmp_path,
        strict_frontmatter=False,
        corpus_root_identity="custom-id",
    )
    hist = tmp_path / "history.jsonl"
    entry = append_entry(
        {"hallucination_rate": 0.0},
        path=hist,
        sha="abc1234",
        metadata=meta,
        n=2,
    )
    assert entry["corpus_root_identity"] == "custom-id"
    assert entry["strict_frontmatter"] is False
    assert entry["policy_sha256"] == meta["policy_sha256"]
    assert entry["metrics"] == {"hallucination_rate": 0.0}
    assert read_history(hist) == [entry]
    for key in ("corpus_root_identity", "strict_frontmatter", "policy_sha256"):
        assert key not in {"sha", "timestamp", "metrics", "intervals", "n"}


@pytest.mark.parametrize("reserved", ["sha", "timestamp", "metrics", "intervals", "n"])
def test_lockstep_metadata_reserved_keys_still_rejected(tmp_path: Path, reserved: str) -> None:
    meta = fingerprint.run_metadata(_settings(), ModelRegistry())
    meta[reserved] = "clobber"
    with pytest.raises(ValueError, match="reserved"):
        append_entry({"hallucination_rate": 0.0}, path=tmp_path / "h.jsonl", metadata=meta)


def test_run_cli_main_zero_arg_signature_and_flags_preserved(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(inspect.signature(run_cli.main).parameters) == 0
    monkeypatch.setattr("sys.argv", ["run_cli", "--help"])
    with pytest.raises(SystemExit) as stop:
        run_cli.main()
    assert stop.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--limit", "--only", "--category"):
        assert flag in out


@pytest.mark.parametrize(
    ("raw_strict", "expected"),
    [
        ("", None),
        ("1", True),
        ("true", True),
        ("YES", True),
        ("  True  ", True),
        ("0", False),
        ("false", False),
        ("No", False),
    ],
)
def test_eval_corpus_from_env_strict_values(raw_strict: str, expected: bool | None) -> None:
    env = {run_cli.EVAL_STRICT_FRONTMATTER_ENV: raw_strict}
    cdir, strict = run_cli.eval_corpus_from_env(env)
    assert cdir == CORPUS_DIR
    assert strict is expected


def test_eval_corpus_from_env_custom_dir_and_invalid_strict() -> None:
    cdir, strict = run_cli.eval_corpus_from_env(
        {
            run_cli.EVAL_CORPUS_DIR_ENV: "custom-corpus-dir",
            run_cli.EVAL_STRICT_FRONTMATTER_ENV: "yes",
        }
    )
    assert cdir == Path("custom-corpus-dir")
    assert strict is True
    with pytest.raises(ValueError, match=run_cli.EVAL_STRICT_FRONTMATTER_ENV):
        run_cli.eval_corpus_from_env({run_cli.EVAL_STRICT_FRONTMATTER_ENV: "maybe"})


def test_eval_policy_env_and_validation(tmp_path: Path) -> None:
    assert run_cli.eval_policy_from_env({}) is None
    assert run_cli.eval_policy_from_env({run_cli.EVAL_POLICY_PATH_ENV: "   "}) is None
    p = tmp_path / "custom.yaml"
    p.write_text(_VALID_POLICY, encoding="utf-8", newline="\n")
    assert run_cli.eval_policy_from_env({run_cli.EVAL_POLICY_PATH_ENV: str(p)}) == p
    assert run_cli.resolve_eval_policy_options(p) == p.resolve()
    assert run_cli.resolve_eval_policy_options(None) is None

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("rules: not-a-list\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError):
        run_cli.resolve_eval_policy_options(bad_yaml)
    assert load_rules(p)[0].name == "always-cite-sources"


@pytest.mark.parametrize(
    ("case", "exc_type"),
    [
        ("bad-strict", ValueError),
        ("missing-policy", FileNotFoundError),
        ("invalid-policy", ValueError),
    ],
)
def test_run_cli_invalid_overrides_fail_before_settings_index_or_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, exc_type: type[Exception]
) -> None:
    calls: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        calls.append("called")
        raise AssertionError("must not construct settings, index, or client before validating env")

    monkeypatch.setattr(run_cli, "Settings", forbidden)
    monkeypatch.setattr(run_cli, "build_index", forbidden)
    monkeypatch.setattr(run_cli, "create_client", forbidden)
    monkeypatch.setattr("sys.argv", ["run_cli"])

    if case == "bad-strict":
        monkeypatch.setenv(run_cli.EVAL_STRICT_FRONTMATTER_ENV, "not-a-bool")
    elif case == "missing-policy":
        monkeypatch.setenv(run_cli.EVAL_POLICY_PATH_ENV, str(tmp_path / "does-not-exist.yaml"))
    else:
        bad = tmp_path / "bad-policy.yaml"
        bad.write_text("rules: 123\n", encoding="utf-8", newline="\n")
        monkeypatch.setenv(run_cli.EVAL_POLICY_PATH_ENV, str(bad))

    with pytest.raises(exc_type):
        run_cli.main()
    assert calls == []


@pytest.mark.parametrize("mode", ["default", "custom-flex", "custom-strict"])
def test_run_cli_offline_end_to_end_corpus_strict_policy_lockstep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    worktree_history = Path(fingerprint.REPO_ROOT) / "eval" / "history.jsonl"
    history_before = worktree_history.read_bytes()

    custom_corpus = tmp_path / "custom-eval-corpus"
    custom_policy = tmp_path / "custom-eval-policy.yaml"
    if mode != "default":
        _write(custom_corpus, "alpha.md", _full_doc("Alpha", "Alpha diversification body."))
        if mode == "custom-flex":
            _write(
                custom_corpus, "plain-note.txt", "Plain text without frontmatter for flex mode.\n"
            )
        else:
            _write(
                custom_corpus,
                "plain-note.txt",
                _full_doc("Plain Note", "Plain text doc with full frontmatter."),
            )
        if mode == "custom-flex":
            _write(custom_corpus, "nested/deep.txt", "Nested text content.\n")
        else:
            _write(
                custom_corpus,
                "nested/deep.txt",
                _full_doc("Deep Text", "Nested text with frontmatter."),
            )
        _write(custom_corpus, "README.md", "Ignored readme.\n")
        _write(custom_corpus, "_draft.md", "Ignored draft.\n")
        custom_policy.write_text(
            _custom_policy_text("customprobeblock", "custom probe block message"),
            encoding="utf-8",
            newline="\n",
        )
        monkeypatch.setenv(run_cli.EVAL_CORPUS_DIR_ENV, str(custom_corpus))
        monkeypatch.setenv(
            run_cli.EVAL_STRICT_FRONTMATTER_ENV, "true" if mode == "custom-strict" else "0"
        )
        monkeypatch.setenv(run_cli.EVAL_POLICY_PATH_ENV, str(custom_policy))

    index_calls: list[tuple[Path, Any]] = []
    chunk_calls: list[tuple[Path, Any]] = []
    policy_rule_names: list[list[str]] = []

    real_build_index = run_cli.build_index
    real_chunk_corpus = run_cli.chunk_corpus
    real_compose_post = run_cli.compose_post

    def spy_build_index(corpus_dir: Any, embedder: Any, **kwargs: Any) -> Any:
        index_calls.append((Path(corpus_dir).resolve(), kwargs.get("strict_frontmatter")))
        return real_build_index(corpus_dir, embedder, **kwargs)

    def spy_chunk_corpus(corpus_dir: Any, **kwargs: Any) -> Any:
        chunk_calls.append((Path(corpus_dir).resolve(), kwargs.get("strict_frontmatter")))
        return real_chunk_corpus(corpus_dir, **kwargs)

    def spy_compose_post(names: Any, ctx: Any, **kwargs: Any) -> Any:
        hooks = real_compose_post(names, ctx, **kwargs)
        for hook in hooks:
            if isinstance(hook, PolicyGuard):
                policy_rule_names.append([r.name for r in hook.rules])
        return hooks

    monkeypatch.setattr(run_cli, "build_index", spy_build_index)
    monkeypatch.setattr(run_cli, "chunk_corpus", spy_chunk_corpus)
    monkeypatch.setattr(run_cli, "compose_post", spy_compose_post)
    monkeypatch.setattr(run_cli, "get_embedder", lambda *a, **k: HashingEmbedder())
    monkeypatch.setattr(run_cli, "create_client", lambda s: FakeLLMClient(default="offline"))
    monkeypatch.setattr(run_cli, "create_registry", lambda s: ModelRegistry())
    monkeypatch.setenv("PRE_HOOKS", "[]")
    monkeypatch.setenv("POST_HOOKS", '["policy"]')
    monkeypatch.setattr(
        run_cli,
        "Settings",
        lambda: Settings(
            _env_file=None,
            llm_provider="anthropic",
            anthropic_api_key="offline-test-key",
            vector_store="memory",
            embedder="hashing",
            eval_cache=False,
            pre_hooks=[],
            post_hooks=["policy"],
        ),
    )
    monkeypatch.setattr(
        run_cli,
        "build_pipeline",
        lambda *a, **k: SimpleNamespace(
            invoke=lambda state: {"answer": "Grounded answer [1].", "citations": ["doc"]}
        ),
    )

    records = [
        GoldenRecord(
            id="q1", question="What is diversification?", category="answerable", expected="risk"
        ),
        GoldenRecord(
            id="q2", question="What is an asset?", category="answerable", expected="value"
        ),
    ]
    monkeypatch.setattr(run_cli, "load_golden", lambda: list(records))
    monkeypatch.setattr(calibration, "load_labels", lambda: [])
    monkeypatch.setattr(calibration, "agreement", lambda labels, judge: 0.95)

    def fake_run_evaluation(recs: Any, *, process: Any, **kwargs: Any) -> Any:
        out = process(recs[0].question)
        assert "Grounded answer" in out.answer_text
        return SimpleNamespace(
            metrics={"hallucination_rate": 0.0, "failed_cases": 0.0},
            intervals={},
            cases=[],
            per_category={},
            n=len(recs),
        )

    monkeypatch.setattr(run_cli, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(run_cli, "write_results", lambda result, sha: tmp_path / "results.json")
    monkeypatch.setattr(run_cli, "save_trace", lambda trace: None)
    monkeypatch.setattr(run_cli, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(run_cli, "case_log_path", lambda sha: tmp_path / "cases.jsonl")
    tmp_ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(
        run_cli,
        "append_entry",
        lambda metrics, **kw: append_entry(metrics, path=tmp_ledger, **kw),
    )
    monkeypatch.setattr("sys.argv", ["run_cli"])

    run_cli.main()

    rows = read_history(tmp_ledger)
    assert len(rows) == 1
    row = rows[0]
    assert row["schema_version"] == 2
    assert row["provider"] == "anthropic"
    assert len(policy_rule_names) == 1

    if mode == "default":
        assert index_calls == [(CORPUS_DIR.resolve(), False)]
        assert chunk_calls == [(CORPUS_DIR.resolve(), False)]
        assert row["corpus_root_identity"] == "corpus"
        assert row["strict_frontmatter"] is False
        assert row["policy_sha256"] == _lf_sha256(
            Path(fingerprint.REPO_ROOT) / "src" / "ballast" / "gateway" / "policy.yaml"
        )
        assert row["behavior_fingerprint"] == fingerprint.behavior_fingerprint()
        assert "custom-lockstep-probe" not in policy_rule_names[0]
    else:
        expected_strict = mode == "custom-strict"
        assert index_calls == [(custom_corpus.resolve(), expected_strict)]
        assert chunk_calls == [(custom_corpus.resolve(), expected_strict)]
        assert row["corpus_root_identity"] == custom_corpus.resolve().name
        assert row["strict_frontmatter"] is expected_strict
        assert row["policy_sha256"] == _lf_sha256(custom_policy)
        expected_fp = fingerprint.behavior_fingerprint(
            corpus_dir=custom_corpus,
            strict_frontmatter=expected_strict,
            policy_path=custom_policy,
        )
        assert row["behavior_fingerprint"] == expected_fp
        assert row["behavior_fingerprint"] != fingerprint.behavior_fingerprint()
        assert "custom-lockstep-probe" in policy_rule_names[0]
        assert str(tmp_path) not in json.dumps(row)

    # Gate freshness helper resolves the same corpus/strict/policy overrides
    assert gate._fingerprint_matches(str(row["behavior_fingerprint"])) is True
    assert worktree_history.read_bytes() == history_before
    target_cdir = CORPUS_DIR if mode == "default" else custom_corpus
    assert len(iter_corpus_paths(target_cdir)) >= 1


def test_gate_matches_custom_corpus_fingerprint_and_detects_custom_corpus_staleness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_corpus = tmp_path / "gate-custom-corpus"
    _write(custom_corpus, "doc.md", _full_doc("Gate Doc", "Gate corpus body version one."))
    _write(custom_corpus, "extra.txt", "Selected plain text extra.\n")
    custom_policy = tmp_path / "gate-custom-policy.yaml"
    custom_policy.write_text(_VALID_POLICY, encoding="utf-8", newline="\n")

    monkeypatch.setenv(run_cli.EVAL_CORPUS_DIR_ENV, str(custom_corpus))
    monkeypatch.setenv(run_cli.EVAL_STRICT_FRONTMATTER_ENV, "0")
    monkeypatch.setenv(run_cli.EVAL_POLICY_PATH_ENV, str(custom_policy))
    monkeypatch.delenv(gate.STALE_OVERRIDE_ENV, raising=False)

    fp_custom = fingerprint.behavior_fingerprint(
        corpus_dir=custom_corpus, strict_frontmatter=False, policy_path=custom_policy
    )
    assert gate._fingerprint_matches(fp_custom) is True
    assert gate._fingerprint_matches(fingerprint.behavior_fingerprint()) is False

    # Editing an ignored README does not stale; editing a selected .txt stales
    _write(custom_corpus, "README.md", "ignored readme edit\n")
    assert gate._fingerprint_matches(fp_custom) is True
    _write(custom_corpus, "extra.txt", "Changed plain text extra content.\n")
    assert gate._fingerprint_matches(fp_custom) is False

    # Editing custom policy content also stales and refreshes on re-recorded fingerprint
    custom_policy.write_text(
        _VALID_POLICY.replace("blocked phrase", "changed phrase"), encoding="utf-8", newline="\n"
    )
    fp_refreshed = fingerprint.behavior_fingerprint(
        corpus_dir=custom_corpus, strict_frontmatter=False, policy_path=custom_policy
    )
    assert gate._fingerprint_matches(fp_custom) is False
    assert gate._fingerprint_matches(fp_refreshed) is True


def test_load_document_bypasses_selection_filter_while_iter_and_load_corpus_filter(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "README.md", "Readme text body.\n")
    _write(tmp_path, "doc.md", "Regular body.\n")
    assert len(iter_corpus_paths(tmp_path)) == 1
    assert len(load_corpus(tmp_path, strict_frontmatter=False)) == 1
    # Direct load_document is a single-file parser; selection lives in iter_corpus_paths/load_corpus
    d = load_document(tmp_path / "README.md", strict_frontmatter=False)
    assert d.title != ""
