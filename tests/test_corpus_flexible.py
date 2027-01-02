"""Tests for flexible user corpus loading (.md + .txt) and strict bundled-corpus provenance."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from ballast.core.index import build_retrieval_index
from ballast.core.ingest import build_index, chunk_corpus
from ballast.core.llm import LLMResponse, Message
from ballast.core.retrieve import Retriever
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.rag.ask import build_gateway


def test_strict_frontmatter_opt_in_rejects_missing_frontmatter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve_strict_frontmatter(BUNDLED_CORPUS_DIR, None) is False
    assert resolve_strict_frontmatter(tmp_path, None) is False
    assert resolve_strict_frontmatter(BUNDLED_CORPUS_DIR, True) is True

    # Bundled corpus directory still validates strictly when strict_frontmatter=True.
    fake_bundled = tmp_path / "bundled_corpus"
    fake_bundled.mkdir()
    (fake_bundled / "missing.md").write_text(
        "# Unverified Note\n\nNo frontmatter.", encoding="utf-8"
    )
    monkeypatch.setattr(corpus_mod, "BUNDLED_CORPUS_DIR", fake_bundled)

    docs = load_corpus(fake_bundled)
    assert len(docs) == 1
    assert docs[0].url == "local:missing.md"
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
    warm = build_retrieval_index(tmp_path, settings=cfg, embedder=embedder)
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
    warm = build_retrieval_index(tmp_path, settings=cfg, embedder=embedder)
    assert warm.store.count() == 5
    retriever = warm.as_retriever()
    assert retriever.retrieve("obsidian facts", k=1)[0].chunk.chunk_id == "foo.md#0"
    assert retriever.retrieve("quartz facts", k=1)[0].chunk.chunk_id == "foo.txt#0"
    assert retriever.retrieve("amethyst facts", k=1)[0].chunk.chunk_id == "foo.md.txt#0"
    assert retriever.retrieve("jasper facts", k=1)[0].chunk.chunk_id == "nested/foo.md#0"
    assert retriever.retrieve("onyx facts", k=1)[0].chunk.chunk_id == "nested/foo.txt#0"


class _TopOneGatewayClient(FakeLLMClient):
    """Keeps the top-1 retrieved chunk so citations verify exact top-ranked retrieval."""

    def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        system = str(kwargs.get("system") or "")
        if "relevant_indices" in system:
            reply = '{"relevant_indices": [0]}'
        elif "grounded" in system:
            reply = '{"grounded": true, "relevant": true, "reason": "ok"}'
        else:
            reply = "Grounded reply [1]."
        self._scripted = [reply]
        return super().complete(messages, **kwargs)


def _gateway_client() -> FakeLLMClient:
    return _TopOneGatewayClient()


def test_chroma_subfolder_duplicate_filenames_through_build_gateway(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    folder = tmp_path / "policies"
    (folder / "hr").mkdir(parents=True)
    (folder / "sales").mkdir(parents=True)
    (folder / "hr" / "policy.md").write_text(
        "# HR Policy\n\nBereavement leave provides ten paid sabbatical days for employees.",
        encoding="utf-8",
    )
    (folder / "sales" / "policy.md").write_text(
        "# Sales Policy\n\nEnterprise discount tiers above thirty percent require VP signoff.",
        encoding="utf-8",
    )

    chroma_dir = tmp_path / "chroma"
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedder="hashing",
        vector_store="chroma",
        chroma_dir=chroma_dir,
        retrieval="hybrid",
        pre_hooks=[],
        post_hooks=[],
    )
    gateway = build_gateway(
        Trace("chroma-subfolders"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=cfg,
    )

    hr_citations = gateway.process("bereavement leave sabbatical days").answer.citations
    sales_citations = gateway.process("enterprise discount tiers VP signoff").answer.citations
    assert any(
        c["chunk_id"] == "hr/policy#0" and c["url"] == "local:hr/policy.md" for c in hr_citations
    )
    assert any(
        c["chunk_id"] == "sales/policy#0" and c["url"] == "local:sales/policy.md"
        for c in sales_citations
    )


def test_chroma_same_folder_md_and_txt_and_later_addition_through_build_gateway(
    tmp_path: Path,
) -> None:
    pytest.importorskip("chromadb")
    folder = tmp_path / "mixed_docs"
    folder.mkdir()
    (folder / "mix.md").write_text(
        "# Sapphire Protocol\n\nSapphire cold backup verification runs every Monday.",
        encoding="utf-8",
    )

    chroma_dir = tmp_path / "chroma"
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedder="hashing",
        vector_store="chroma",
        chroma_dir=chroma_dir,
        retrieval="hybrid",
        pre_hooks=[],
        post_hooks=[],
    )

    # First open: only mix.md exists -> indexed as mix#0.
    first = build_gateway(
        Trace("chroma-mix-1"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=cfg,
    )
    first_cits = first.process("sapphire cold backup verification").answer.citations
    assert any(c["chunk_id"] == "mix#0" and c["url"] == "local:mix.md" for c in first_cits)

    # Second open on the SAME CHROMA_DIR after adding mix.txt: no DuplicateIDError, old mix#0
    # pruned by keep_only, and both mix.md#0 and mix.txt#0 distinct and retrievable.
    (folder / "mix.txt").write_text(
        "Emerald hot rollback verification runs before every traffic cutover.",
        encoding="utf-8",
    )
    second = build_gateway(
        Trace("chroma-mix-2"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=cfg,
    )
    md_cits = second.process("sapphire cold backup verification").answer.citations
    txt_cits = second.process("emerald hot rollback cutover").answer.citations
    assert any(c["chunk_id"] == "mix.md#0" and c["url"] == "local:mix.md" for c in md_cits)
    assert any(c["chunk_id"] == "mix.txt#0" and c["url"] == "local:mix.txt" for c in txt_cits)
    assert all(c["chunk_id"] != "mix#0" for c in md_cits + txt_cits)

    # Fresh CHROMA_DIR with both files already present produces the exact same chunk IDs.
    fresh_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedder="hashing",
        vector_store="chroma",
        chroma_dir=tmp_path / "chroma_fresh",
        retrieval="hybrid",
        pre_hooks=[],
        post_hooks=[],
    )
    fresh = build_gateway(
        Trace("chroma-mix-fresh"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=fresh_cfg,
    )
    fresh_md = fresh.process("sapphire cold backup verification").answer.citations
    fresh_txt = fresh.process("emerald hot rollback cutover").answer.citations
    assert any(c["chunk_id"] == "mix.md#0" for c in fresh_md)
    assert any(c["chunk_id"] == "mix.txt#0" for c in fresh_txt)


def test_standalone_load_document_matches_load_corpus_on_multidot_chain(tmp_path: Path) -> None:
    (tmp_path / "foo.md").write_text("# Foo MD\n\nMarkdown obsidian facts.", encoding="utf-8")
    (tmp_path / "foo.txt").write_text("Plaintext quartz facts.", encoding="utf-8")
    (tmp_path / "foo.md.txt").write_text("Double extension amethyst facts.", encoding="utf-8")

    corpus_docs = load_corpus(tmp_path)
    by_name = {d.path.name: d.doc_id for d in corpus_docs}
    assert by_name == {
        "foo.md": "foo.md",
        "foo.txt": "foo.txt",
        "foo.md.txt": "foo.md.txt",
    }
    for name, expected_id in by_name.items():
        standalone = load_document(tmp_path / name, strict_frontmatter=False, corpus_dir=tmp_path)
        assert standalone.doc_id == expected_id


def test_five_file_multidot_chain_survives_memory_and_real_chroma(tmp_path: Path) -> None:
    folder = tmp_path / "chain"
    folder.mkdir()
    files = {
        "a.md": "# Doc 1\n\nUnique chain token alpha_one_garnet.",
        "a.txt": "Unique chain token beta_two_topaz.",
        "a.md.txt": "Unique chain token gamma_three_peridot.",
        "a.md.txt.md": "# Doc 4\n\nUnique chain token delta_four_zircon.",
        "a.md.txt.md.txt": "Unique chain token epsilon_five_spinel.",
    }
    for name, content in files.items():
        (folder / name).write_text(content, encoding="utf-8")

    expected_ids = {f"{name}#0" for name in files}
    chunks = chunk_corpus(folder)
    assert len(chunks) == 5
    assert {c.chunk_id for c in chunks} == expected_ids

    # Standalone load_document matches load_corpus for all 5 files.
    for name in files:
        doc = load_document(folder / name, strict_frontmatter=False, corpus_dir=folder)
        assert doc.doc_id == name

    # In-memory store retains all 5 chunks.
    mem_store = build_index(folder, HashingEmbedder())
    assert mem_store.count() == 5

    # Real ChromaDB 1.5.9 through build_gateway retains all 5 chunks with zero DuplicateIDError.
    pytest.importorskip("chromadb")
    chroma_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedder="hashing",
        vector_store="chroma",
        chroma_dir=tmp_path / "chroma",
        retrieval="hybrid",
        pre_hooks=[],
        post_hooks=[],
    )
    gw = build_gateway(
        Trace("chroma-5file-chain"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=chroma_cfg,
    )
    for name, query in (
        ("a.md", "alpha_one_garnet"),
        ("a.txt", "beta_two_topaz"),
        ("a.md.txt", "gamma_three_peridot"),
        ("a.md.txt.md", "delta_four_zircon"),
        ("a.md.txt.md.txt", "epsilon_five_spinel"),
    ):
        cits = gw.process(query).answer.citations
        assert any(c["chunk_id"] == f"{name}#0" for c in cits)


def test_leading_dash_non_yaml_divider_handled_gracefully(tmp_path: Path) -> None:
    log_file = tmp_path / "incident.txt"
    log_file.write_text(
        "---\n* [10:00:00] alert: queue: full\n---\nActual log body.",
        encoding="utf-8",
    )

    doc = load_document(log_file, strict_frontmatter=False, corpus_dir=tmp_path)
    assert doc.title == "Incident"
    assert doc.source == "local"
    assert doc.url == "local:incident.txt"
    assert doc.published == "undated"
    assert "Actual log body." in doc.body

    corpus_docs = load_corpus(tmp_path)
    assert len(corpus_docs) == 1
    assert corpus_docs[0].url == "local:incident.txt"

    with pytest.raises(ValueError, match="incident.txt"):
        load_document(log_file, strict_frontmatter=True, corpus_dir=tmp_path)


def test_uniform_default_strict_frontmatter_is_false(tmp_path: Path) -> None:
    bare = tmp_path / "bare_note.md"
    bare.write_text("# Bare Note\n\nNo frontmatter here.", encoding="utf-8")
    doc = load_document(bare)
    assert doc.title == "Bare Note"
    assert doc.source == "local"
    assert doc.url == "local:bare_note.md"
    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_document(bare, strict_frontmatter=True)


def test_load_corpus_200_files_is_linear_and_calls_resolve_doc_ids_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    paths = []
    for i in range(200):
        p = tmp_path / f"doc_{i:03d}.txt"
        p.write_text(f"Linear corpus note number {i} with token_{i:03d}.", encoding="utf-8")
        paths.append(p)
    # Prime OS/AV first-read cache on newly created temp files so timing measures load_corpus.
    for p in paths:
        p.read_bytes()

    calls = 0
    real_resolve = corpus_mod._resolve_doc_ids

    def counting_resolve(rel_paths: Sequence[str]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return real_resolve(rel_paths)

    monkeypatch.setattr(corpus_mod, "_resolve_doc_ids", counting_resolve)
    start = time.perf_counter()
    docs = load_corpus(tmp_path)
    elapsed = time.perf_counter() - start

    assert len(docs) == 200
    assert calls == 1
    assert elapsed < 2.0
    for sample in (docs[0], docs[100], docs[-1]):
        assert load_document(sample.path, corpus_dir=tmp_path).doc_id == sample.doc_id


def test_txt_hash_lines_are_kept_as_plain_text_not_headings(tmp_path: Path) -> None:
    folder = tmp_path / "txt_rules"
    folder.mkdir()
    (folder / "rules.txt").write_text(
        "# Refunds take five days\n# No returns after June\n",
        encoding="utf-8",
    )

    chunks = chunk_corpus(folder)
    assert len(chunks) == 1
    assert "Refunds take five days" in chunks[0].text
    assert "No returns after June" in chunks[0].text

    cfg = Settings(_env_file=None, embedder="hashing", pre_hooks=[], post_hooks=[])  # type: ignore[call-arg]
    gw = build_gateway(
        Trace("txt-hash-lines"),
        corpus_dir=folder,
        base_client=_gateway_client(),
        settings=cfg,
    )
    resp = gw.process("How long do refunds take?")
    assert any(c["url"] == "local:rules.txt" for c in resp.answer.citations)


def test_heading_only_md_warns_while_empty_files_stay_quiet(tmp_path: Path) -> None:
    import warnings

    heading_only = tmp_path / "headings.md"
    heading_only.write_text("# Heading Only\n## Subheading\n", encoding="utf-8")
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\t\n", encoding="utf-8")

    with pytest.warns(UserWarning, match="headings.md"):
        chunks = chunk_corpus(tmp_path)
    assert chunks == []

    # Truly empty file alone emits no warning.
    empty_dir = tmp_path / "only_empty"
    empty_dir.mkdir()
    (empty_dir / "blank.txt").write_text("   \n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert chunk_corpus(empty_dir) == []
    assert not caught


def test_unfielded_frontmatter_block_warns_and_preserves_body(tmp_path: Path) -> None:
    import warnings

    warning_file = tmp_path / "safety.txt"
    warning_file.write_text(
        "---\nWarning: never mix bleach and ammonia\n---\nStore bottles separately.",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="safety.txt"):
        doc = load_document(warning_file, strict_frontmatter=False, corpus_dir=tmp_path)
    assert "never mix bleach and ammonia" in doc.body
    assert "Store bottles separately." in doc.body
    assert doc.source == "local"
    assert doc.url == "local:safety.txt"

    # Recognized key (tags alone) strips frontmatter cleanly without warning.
    tags_only = tmp_path / "tagged.md"
    tags_only.write_text("---\ntags:\n  - ops\n---\nClean body only.", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc_tags = load_document(tags_only, strict_frontmatter=False, corpus_dir=tmp_path)
    assert not caught
    assert doc_tags.body == "Clean body only."
    assert "tags" not in doc_tags.body

    # Recognized key + unknown key strips unknown key cleanly so it never enters body.
    mixed_meta = tmp_path / "mixed.md"
    mixed_meta.write_text(
        "---\ntitle: Ops Guide\ninternal_note: do not leak\n---\nPublic guidance.",
        encoding="utf-8",
    )
    doc_mixed = load_document(mixed_meta, strict_frontmatter=False, corpus_dir=tmp_path)
    assert doc_mixed.title == "Ops Guide"
    assert doc_mixed.body == "Public guidance."
    assert "internal_note" not in doc_mixed.body
    assert "do not leak" not in doc_mixed.body

    # Strict mode still rejects missing required provenance fields.
    with pytest.raises(ValueError, match="missing required frontmatter"):
        load_document(warning_file, strict_frontmatter=True, corpus_dir=tmp_path)


@pytest.mark.parametrize("strict", [False, True])
def test_metadata_names_are_read_in_any_letter_case(tmp_path: Path, strict: bool) -> None:
    note = tmp_path / "a.md"
    note.write_text(
        "---\nTitle: Refund policy\nSOURCE: Shop\nURL: https://example.org/r\n"
        "Published: 2025-01-01\n---\nFive days.",
        encoding="utf-8",
    )
    doc = load_document(note, strict_frontmatter=strict)
    assert (doc.title, doc.source, doc.url) == ("Refund policy", "Shop", "https://example.org/r")
    assert doc.published == "2025-01-01"
    assert doc.body == "Five days."


def test_ignored_metadata_gives_a_warning(tmp_path: Path) -> None:
    note = tmp_path / "bleach.md"
    note.write_text("---\nOwner: Bob\nWarning: never mix\n---\nBody.", encoding="utf-8")
    with pytest.warns(UserWarning, match="bleach.md has metadata fields that are ignored: Warning"):
        load_document(note)

    note.write_text("---\ntitle: First\nTitle: Second\n---\nBody.", encoding="utf-8")
    with pytest.warns(UserWarning, match="bleach.md has metadata fields that are ignored: Title"):
        assert load_document(note).title == "First"


def test_a_file_with_only_metadata_gives_a_warning(tmp_path: Path) -> None:
    note = tmp_path / "only.md"
    note.write_text("---\ntitle: Refunds take five days\n---\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="only.md has metadata but no text"):
        load_document(note)
