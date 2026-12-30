"""Tests for flexible user corpus loading (.md + .txt) and strict bundled-corpus provenance."""

from __future__ import annotations

from pathlib import Path

import pytest

from ballast.core import corpus as corpus_mod
from ballast.core.corpus import (
    BUNDLED_CORPUS_DIR,
    load_corpus,
    load_document,
    resolve_strict_frontmatter,
)
from ballast.core.embed import HashingEmbedder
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
