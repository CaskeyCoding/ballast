"""Tests for flexible user corpus loading (.md + .txt) and strict bundled-corpus provenance."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ballast.core import corpus as corpus_mod
from ballast.core.config import Settings
from ballast.core.corpus import (
    BUNDLED_CORPUS_DIR,
    iter_corpus_paths,
    load_corpus,
    load_document,
    resolve_strict_frontmatter,
)
from ballast.core.embed import HashingEmbedder
from ballast.core.index import build_index as build_corpus_index
from ballast.core.ingest import build_index, chunk_corpus
from ballast.core.retrieve import Retriever


def test_bundled_corpus_defaults_to_strict_and_rejects_missing_frontmatter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve_strict_frontmatter(BUNDLED_CORPUS_DIR, None) is True
    assert resolve_strict_frontmatter(tmp_path, None) is False

    # Simulate the bundled corpus directory containing a doc without required frontmatter.
    fake_bundled = tmp_path / "bundled_corpus"
    fake_bundled.mkdir()
    (fake_bundled / "missing.md").write_text(
        "# Unverified Note\n\nNo frontmatter.", encoding="utf-8"
    )
    monkeypatch.setattr(corpus_mod, "BUNDLED_CORPUS_DIR", fake_bundled)

    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_corpus(fake_bundled)
    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_corpus(fake_bundled, strict_frontmatter=True)


def test_user_dir_strict_true_rejects_missing_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "plain.txt").write_text("Plain text without frontmatter.", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_corpus(tmp_path, strict_frontmatter=True)
    with pytest.raises(ValueError, match="missing required frontmatter"):
        chunk_corpus(tmp_path, strict_frontmatter=True)
    with pytest.raises(ValueError, match="missing required frontmatter"):
        build_index(tmp_path, HashingEmbedder(), strict_frontmatter=True)


def test_user_dir_loads_txt_and_md_with_safe_local_provenance(tmp_path: Path) -> None:
    user_dir = tmp_path / "team_docs"
    nested = user_dir / "ops"
    nested.mkdir(parents=True)

    # Excluded metadata/helper files
    (user_dir / "README.md").write_text("# Readme\nNot knowledge.", encoding="utf-8")
    (user_dir / "README.txt").write_text("Also excluded.", encoding="utf-8")
    (user_dir / "_scratch.md").write_text("# Draft\nExcluded.", encoding="utf-8")
    hidden_dir = user_dir / ".hidden"
    hidden_dir.mkdir()
    (hidden_dir / "secret.txt").write_text("Hidden excluded.", encoding="utf-8")

    # 1. Raw .txt file (with a leading # comment that should NOT be treated as Markdown H1)
    (nested / "incident_runbook.txt").write_text(
        "# not a markdown heading\nRestart the queue worker when lag exceeds 5000 messages.\n",
        encoding="utf-8",
    )
    # 2. Frontmatter-less .md file with fenced code block before its real H1 heading
    (user_dir / "release-guide.md").write_text(
        "```bash\n# shell comment inside fence\n```\n\n"
        "# Release Checklist\n\nRun smoke tests before promoting to production.\n",
        encoding="utf-8",
    )
    # 3. Frontmatter-less .md file with no H1 heading -> humanized filename stem
    (user_dir / "q3_onboarding-notes.md").write_text(
        "## Overview\n\nNew engineers complete setup on day one.\n",
        encoding="utf-8",
    )
    # 4. Partial frontmatter .md file -> explicit fields kept, missing ones filled safely
    (user_dir / "a-partial.md").write_text(
        "---\ntitle: Custom Policy Brief\npublished: 2026-04-01\n---\n\n"
        "Rotation happens every ninety days.\n",
        encoding="utf-8",
    )

    docs = load_corpus(user_dir)
    assert [d.url for d in docs] == [
        "local:a-partial.md",
        "local:ops/incident_runbook.txt",
        "local:q3_onboarding-notes.md",
        "local:release-guide.md",
    ]

    by_url = {d.url: d for d in docs}
    assert by_url["local:ops/incident_runbook.txt"].title == "Incident Runbook"
    assert by_url["local:ops/incident_runbook.txt"].source == "local"
    assert by_url["local:ops/incident_runbook.txt"].published == "undated"

    assert by_url["local:release-guide.md"].title == "Release Checklist"
    assert by_url["local:release-guide.md"].source == "local"
    assert by_url["local:release-guide.md"].published == "undated"

    assert by_url["local:q3_onboarding-notes.md"].title == "Q3 Onboarding Notes"
    assert by_url["local:a-partial.md"].title == "Custom Policy Brief"
    assert by_url["local:a-partial.md"].published == "2026-04-01"
    assert by_url["local:a-partial.md"].source == "local"

    # Never leak absolute host paths into url or source
    abs_root_str = str(user_dir.resolve())
    abs_root_posix = user_dir.resolve().as_posix()
    for doc in docs:
        assert doc.url.startswith("local:")
        rel_part = doc.url.removeprefix("local:")
        assert not Path(rel_part).is_absolute()
        assert ":" not in rel_part
        assert "\\" not in doc.url
        assert abs_root_str not in doc.url
        assert abs_root_posix not in doc.url
        assert abs_root_str not in doc.source
        assert abs_root_posix not in doc.source
        assert tmp_path.name not in doc.url
        assert tmp_path.name not in doc.source


def test_load_document_non_strict_without_corpus_dir_uses_filename_only(tmp_path: Path) -> None:
    note = tmp_path / "deep" / "sub" / "field_notes.txt"
    note.parent.mkdir(parents=True)
    note.write_text("Telemetry confirms normal drift.", encoding="utf-8")

    doc = load_document(note, strict_frontmatter=False)
    assert doc.url == "local:field_notes.txt"
    assert doc.title == "Field Notes"
    assert doc.source == "local"
    assert doc.published == "undated"
    assert str(tmp_path) not in doc.url


def test_ingest_and_retrieve_user_txt_and_md_cites_local_relpath(tmp_path: Path) -> None:
    (tmp_path / "handbook.txt").write_text(
        "Blue-green deployments switch traffic only after canary health checks pass.",
        encoding="utf-8",
    )
    sub = tmp_path / "guides"
    sub.mkdir()
    (sub / "backups.md").write_text(
        "# Backup Verification\n\nNightly snapshots are restored into staging every Sunday.\n",
        encoding="utf-8",
    )

    embedder = HashingEmbedder()
    store = build_index(tmp_path, embedder)
    retriever = Retriever(store=store, embedder=embedder)

    txt_hits = retriever.retrieve("canary health checks blue-green deployments", k=2)
    assert txt_hits
    assert txt_hits[0].chunk.url == "local:handbook.txt"
    assert txt_hits[0].chunk.source == "local"

    md_hits = retriever.retrieve("nightly snapshots restored into staging", k=2)
    assert md_hits
    assert md_hits[0].chunk.url == "local:guides/backups.md"
    assert md_hits[0].chunk.title == "Backup Verification"


def test_out_of_tree_directory_junction_is_skipped_without_crash_or_leak(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus_root"
    outside_dir = tmp_path / "outside_secrets"
    corpus_dir.mkdir()
    outside_dir.mkdir()

    (corpus_dir / "inside.txt").write_text("Approved in-tree handbook content.", encoding="utf-8")
    (outside_dir / "leaked.txt").write_text("TOP SECRET OUTSIDE CONTENT", encoding="utf-8")
    (outside_dir / "leaked.md").write_text(
        "# Secret\n\nDo not index outside files.", encoding="utf-8"
    )

    junction = corpus_dir / "linked_outside"
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(outside_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        junction.symlink_to(outside_dir, target_is_directory=True)

    try:
        paths = iter_corpus_paths(corpus_dir)
        assert [p.name for p in paths] == ["inside.txt"]

        docs = load_corpus(corpus_dir)
        assert [d.url for d in docs] == ["local:inside.txt"]
        assert all("TOP SECRET" not in d.body for d in docs)
    finally:
        if sys.platform == "win32":
            os.rmdir(junction)
        else:
            junction.unlink()


def test_out_of_tree_file_symlink_simulated_via_resolve_is_skipped_and_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus_root"
    outside_dir = tmp_path / "outside_target"
    corpus_dir.mkdir()
    outside_dir.mkdir()

    in_tree = corpus_dir / "safe.md"
    in_tree.write_text("# Safe Doc\n\nIn-tree knowledge.", encoding="utf-8")
    escaped_entry = corpus_dir / "escaped_link.txt"
    escaped_entry.write_text("placeholder", encoding="utf-8")
    outside_target = outside_dir / "private.txt"
    outside_target.write_text("OUTSIDE PRIVATE TEXT", encoding="utf-8")

    real_resolve = Path.resolve
    escaped_real = real_resolve(escaped_entry)
    outside_real = real_resolve(outside_target)

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        resolved = real_resolve(self, strict=strict)
        if resolved == escaped_real:
            return outside_real
        return resolved

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    paths = iter_corpus_paths(corpus_dir)
    assert [p.name for p in paths] == ["safe.md"]

    docs = load_corpus(corpus_dir)
    assert [d.url for d in docs] == ["local:safe.md"]
    assert all("OUTSIDE PRIVATE" not in d.body for d in docs)

    with pytest.raises(ValueError, match="outside corpus_dir"):
        load_document(escaped_entry, strict_frontmatter=False, corpus_dir=corpus_dir)


def test_bundled_corpus_returns_exact_24_sorted_documents() -> None:
    paths = iter_corpus_paths(BUNDLED_CORPUS_DIR)
    docs = load_corpus(BUNDLED_CORPUS_DIR)
    expected_names = sorted(
        p.name
        for p in BUNDLED_CORPUS_DIR.glob("*.md")
        if p.name.lower() != "readme.md" and not p.name.startswith("_")
    )
    assert len(paths) == 24
    assert len(docs) == 24
    assert [p.name for p in paths] == expected_names
    assert [d.path.name for d in docs] == expected_names


def test_subfolder_duplicate_filenames_produce_unique_posix_chunk_ids(tmp_path: Path) -> None:
    (tmp_path / "sub_a").mkdir()
    (tmp_path / "sub_b").mkdir()
    (tmp_path / "guide.md").write_text(
        "# Root Guide\n\nRoot pelican checklist applies to base deployments.",
        encoding="utf-8",
    )
    (tmp_path / "sub_a" / "guide.md").write_text(
        "# Alpha Guide\n\nAlpha narwhal procedure handles staging failovers.",
        encoding="utf-8",
    )
    (tmp_path / "sub_b" / "guide.md").write_text(
        "# Beta Guide\n\nBeta albatross runbook governs archive recovery.",
        encoding="utf-8",
    )
    (tmp_path / "sub_a" / "notes.txt").write_text(
        "Alpha txt cobalt alert threshold is 42.",
        encoding="utf-8",
    )
    (tmp_path / "sub_b" / "notes.txt").write_text(
        "Beta txt tungsten alert threshold is 99.",
        encoding="utf-8",
    )

    chunks = chunk_corpus(tmp_path)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == 5
    assert len(set(chunk_ids)) == 5
    assert all("\\" not in cid for cid in chunk_ids)
    assert set(chunk_ids) == {
        "guide#0",
        "sub_a/guide#0",
        "sub_b/guide#0",
        "sub_a/notes#0",
        "sub_b/notes#0",
    }

    embedder = HashingEmbedder()
    store = build_index(tmp_path, embedder)
    assert store.count() == 5

    cfg = Settings(_env_file=None, embedder="hashing", vector_store="memory")  # type: ignore[call-arg]
    warm = build_corpus_index(tmp_path, settings=cfg, embedder=embedder)
    assert warm.doc_count == 5
    assert warm.chunk_count == 5
    assert warm.store.count() == 5

    retriever = warm.as_retriever(
        Settings(_env_file=None, embedder="hashing", vector_store="memory", retrieval="hybrid")  # type: ignore[call-arg]
    )
    assert retriever.retrieve("narwhal staging failovers", k=1)[0].chunk.chunk_id == "sub_a/guide#0"
    assert (
        retriever.retrieve("albatross archive recovery", k=1)[0].chunk.chunk_id == "sub_b/guide#0"
    )
    assert retriever.retrieve("pelican base deployments", k=1)[0].chunk.chunk_id == "guide#0"
    assert retriever.retrieve("cobalt alert threshold", k=1)[0].chunk.chunk_id == "sub_a/notes#0"
    assert retriever.retrieve("tungsten alert threshold", k=1)[0].chunk.chunk_id == "sub_b/notes#0"


def test_same_folder_md_and_txt_stems_do_not_collide(tmp_path: Path) -> None:
    sub = tmp_path / "nested"
    sub.mkdir()
    (tmp_path / "foo.md").write_text("# Foo MD\n\nMarkdown obsidian facts.", encoding="utf-8")
    (tmp_path / "foo.txt").write_text("Plaintext quartz facts.", encoding="utf-8")
    (tmp_path / "foo.md.txt").write_text("Double extension amethyst facts.", encoding="utf-8")
    (sub / "foo.md").write_text(
        "# Nested Foo MD\n\nNested markdown jasper facts.", encoding="utf-8"
    )
    (sub / "foo.txt").write_text("Nested plaintext onyx facts.", encoding="utf-8")

    chunks = chunk_corpus(tmp_path)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == 5
    assert len(set(chunk_ids)) == 5
    assert set(chunk_ids) == {
        "foo.md#0",
        "foo.txt#0",
        "foo.md.txt#0",
        "nested/foo.md#0",
        "nested/foo.txt#0",
    }

    embedder = HashingEmbedder()
    cfg = Settings(_env_file=None, embedder="hashing", vector_store="memory")  # type: ignore[call-arg]
    warm = build_corpus_index(tmp_path, settings=cfg, embedder=embedder)
    assert warm.store.count() == 5
    retriever = warm.as_retriever()
    assert retriever.retrieve("obsidian facts", k=1)[0].chunk.chunk_id == "foo.md#0"
    assert retriever.retrieve("quartz facts", k=1)[0].chunk.chunk_id == "foo.txt#0"
    assert retriever.retrieve("amethyst facts", k=1)[0].chunk.chunk_id == "foo.md.txt#0"
    assert retriever.retrieve("jasper facts", k=1)[0].chunk.chunk_id == "nested/foo.md#0"
    assert retriever.retrieve("onyx facts", k=1)[0].chunk.chunk_id == "nested/foo.txt#0"
