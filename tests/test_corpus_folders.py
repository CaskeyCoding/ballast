"""`build_gateway(corpus_dir=...)` answers only from that folder, saved or not."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ballast.core.chunk import Chunk
from ballast.core.config import Settings
from ballast.core.embed import HashingEmbedder, SentenceTransformerEmbedder
from ballast.core.ingest import CORPUS_DIR, build_index, chunk_corpus
from ballast.core.llm import LLMResponse, Message
from ballast.core.store import ChromaStore, get_store
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.gateway.gateway import Gateway
from ballast.rag import ask
from ballast.rag.ask import build_gateway

README = Path(__file__).resolve().parents[1] / "README.md"
KEEP_ALL = '{"relevant_indices": [0, 1, 2, 3]}'
PASS = '{"grounded": true, "relevant": true, "reason": "ok"}'


class _Client(FakeLLMClient):
    """Keeps every retrieved chunk, so the citations show exactly what retrieval returned."""

    def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResponse:
        self._scripted = [self._reply(str(kwargs.get("system")))]
        return super().complete(messages, **kwargs)

    @staticmethod
    def _reply(system: str) -> str:
        if "relevant_indices" in system:
            return KEEP_ALL
        return PASS if "grounded" in system else "An answer [1]."


def _write(folder: Path, name: str, body: str) -> None:
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.md").write_text(
        f"---\ntitle: {name}\nsource: Test\nurl: https://example.org/{folder.name}/{name}\n"
        f"published: 2025-01-01\n---\n\n{body}\n",
        encoding="utf-8",
    )


def _gateway(folder: Path, **settings: Any) -> Gateway:
    base: dict[str, Any] = {"embedder": "hashing", "pre_hooks": [], "post_hooks": []}
    return build_gateway(
        Trace("folders"),
        corpus_dir=folder,
        base_client=_Client(),
        settings=Settings(_env_file=None, **{**base, **settings}),  # type: ignore[call-arg]
    )


def _cited(gateway: Gateway, question: str) -> list[str]:
    citations = gateway.process(question).answer.citations
    return [c["url"].removeprefix("https://example.org/") for c in citations]


# --- keyword index -------------------------------------------------------------------------------


def test_keyword_index_reads_the_custom_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "docs"
    for number in range(15):  # so many that vector search alone cannot reach the middle one
        _write(folder, f"a{number:02}", f"Ordinary note number {number}.")
        _write(folder, f"z{number:02}", f"Ordinary note number {number}.")
    _write(folder, "m-target", "The zorbium vault is in the harbour.")

    def same_vector(self: HashingEmbedder, text: str) -> Any:
        return np.eye(1, self.dim)[0]  # vector search cannot tell the documents apart

    monkeypatch.setattr(HashingEmbedder, "embed", same_vector)

    assert "docs/m-target" in _cited(_gateway(folder, retrieval="hybrid"), "Where is zorbium?")


# --- README example ------------------------------------------------------------------------------


def _readme_block(language: str, containing: str) -> str:
    blocks = re.findall(rf"```{language}\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    [block] = [b for b in blocks if containing in b]
    return str(block)


def test_readme_example_answers_from_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _Client()
    monkeypatch.setattr(ask, "create_client", lambda settings: client)
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my_docs").mkdir()
    document = _readme_block("markdown", "Refund policy")
    (tmp_path / "my_docs" / "refunds.md").write_text(document, encoding="utf-8")

    exec(_readme_block("python", 'corpus_dir=Path("my_docs")'), {})

    assert "An answer" in capsys.readouterr().out
    assert "Refunds take five working days." in str(client.calls[0]["messages"])


def test_folder_loading_matches_the_readme(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    _write(folder, "kept", "Zorbium one.")
    _write(folder, "README", "Zorbium two.")
    (folder / "README.txt").write_text("Zorbium readme txt.", encoding="utf-8")
    _write(folder, "_draft", "Zorbium three.")
    _write(folder / "sub", "nested", "Zorbium four.")
    (folder / "plain.txt").write_text("Zorbium five.", encoding="utf-8")
    (folder / "ignored.json").write_text('{"note": "Zorbium ignored."}', encoding="utf-8")
    hidden = folder / ".hidden"
    hidden.mkdir()
    (hidden / "secret.txt").write_text("Zorbium hidden.", encoding="utf-8")

    cited = _cited(_gateway(folder), "zorbium")
    assert sorted(cited) == ["docs/kept", "local:plain.txt", "sub/nested"]

    (folder / "bare.md").write_text("Zorbium six.", encoding="utf-8")
    assert "local:bare.md" in _cited(_gateway(folder), "zorbium")
    with pytest.raises(ValueError, match="bare.md is missing required frontmatter"):
        build_gateway(
            Trace("folders"),
            corpus_dir=folder,
            base_client=_Client(),
            settings=Settings(_env_file=None, embedder="hashing", pre_hooks=[], post_hooks=[]),  # type: ignore[call-arg]
            strict_frontmatter=True,
        )


def test_empty_or_missing_folder_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    for name in ("empty", "missing"):
        with pytest.raises(ValueError, match=f"no corpus documents found under .*{name}"):
            _gateway(tmp_path / name)


# --- saved Chroma database -----------------------------------------------------------------------


@pytest.fixture
def chroma(tmp_path: Path) -> dict[str, Any]:
    pytest.importorskip("chromadb")
    return {"vector_store": "chroma", "chroma_dir": tmp_path / "chroma"}


def test_two_folders_never_mix(tmp_path: Path, chroma: dict[str, Any]) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, "notes", "Zorbium is stored in a cobalt vault.")
    _write(b, "notes", "Quell licences are renewed every year.")
    _write(b, "other", "Quell offices close on Friday.")

    first_a = _gateway(a, **chroma)
    first_b = _gateway(b, **chroma)
    for gateway_a, gateway_b in (
        (first_a, first_b),  # both open at once
        (_gateway(a, **chroma), _gateway(b, **chroma)),  # switching back and forth
        (first_a, first_b),  # the first two still work
    ):
        assert _cited(gateway_a, "How is zorbium stored?") == ["a/notes"]
        assert sorted(_cited(gateway_b, "How is zorbium stored?")) == ["b/notes", "b/other"]


@pytest.mark.parametrize("bundled", [False, True])
def test_folders_that_differ_only_in_letter_case_never_mix(
    tmp_path: Path, chroma: dict[str, Any], monkeypatch: pytest.MonkeyPatch, bundled: bool
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    if os.name == "nt":  # Windows can tell "docs" from "Docs", but only where this is turned on
        command = ["fsutil", "file", "setCaseSensitiveInfo", str(parent), "enable"]
        subprocess.run(command, capture_output=True, check=False)
    lower, upper = parent / "docs", parent / "Docs"
    lower.mkdir()
    if upper.exists():
        pytest.skip(
            "'docs' and 'Docs' are the same folder here (on Windows, the temporary folder must "
            "allow `fsutil file setCaseSensitiveInfo`)"
        )
    _write(lower, "notes", "Zorbium is stored in a cobalt vault.")
    _write(upper, "notes", "Quell licences are renewed every year.")
    if bundled:
        monkeypatch.setattr(ask, "CORPUS_DIR", lower)

    first, second = _gateway(lower, **chroma), _gateway(upper, **chroma)

    assert _cited(first, "How is zorbium stored?") == ["docs/notes"]
    assert _cited(second, "How is zorbium stored?") == ["Docs/notes"]


@pytest.mark.parametrize("real_spelling_known", [True, False])
def test_one_folder_in_two_spellings_gives_the_same_answers(
    tmp_path: Path,
    chroma: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    real_spelling_known: bool,
) -> None:
    lower, upper = tmp_path / "docs", tmp_path / "DOCS"
    _write(lower, "notes", "Old zorbium rule.")
    _write(lower, "gone", "Zorbium was banned.")
    if not upper.exists():
        pytest.skip("this file system treats 'docs' and 'DOCS' as two folders")
    if not real_spelling_known:  # as on macOS, where resolve() keeps the spelling it was given
        monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self.absolute())
    assert len(_cited(_gateway(lower, **chroma), "zorbium rule")) == 2
    assert len(_cited(_gateway(upper, **chroma), "zorbium rule")) == 2

    _write(lower, "notes", "New zorbium rule.")
    (lower / "gone.md").unlink()

    for folder in (upper, lower):
        assert _cited(_gateway(folder, **chroma), "zorbium rule") == ["docs/notes"]
    if os.name == "nt":
        databases = list(chroma["chroma_dir"].glob("folder_*"))
        assert len(databases) == (1 if real_spelling_known else 2)


def test_edited_and_deleted_documents_are_replaced(tmp_path: Path, chroma: dict[str, Any]) -> None:
    folder = tmp_path / "docs"
    _write(folder, "long", "# One\n\nOld zorbium rule.\n\n# Two\n\nSecond zorbium rule.")
    _write(folder, "gone", "Zorbium was banned.")
    assert len(_cited(_gateway(folder, **chroma), "zorbium rule")) == 3

    _write(folder, "long", "New zorbium rule.")
    (folder / "gone.md").unlink()
    gateway = _gateway(folder, **chroma)

    assert _cited(gateway, "zorbium rule") == ["docs/long"]


class _FakeModel:
    """Stands in for a sentence-transformers model: same size for every name, different vectors."""

    def __init__(self, name: str) -> None:
        self.name = name

    def encode(self, texts: list[str], normalize_embeddings: bool) -> Any:
        out = np.zeros((len(texts), 384))
        for row, text in enumerate(texts):
            for word in set(re.findall(r"[a-z]{5,}", text.lower())):
                digest = hashlib.sha256(f"{self.name}:{word}".encode()).digest()
                out[row, int.from_bytes(digest[:4], "big") % 384] = 1.0
            out[row] /= max(np.linalg.norm(out[row]), 1.0)
        return out

    def get_sentence_embedding_dimension(self) -> int:
        return 384


@pytest.mark.parametrize("bundled", [False, True])
def test_each_embedding_model_has_its_own_vectors(
    tmp_path: Path, chroma: dict[str, Any], monkeypatch: pytest.MonkeyPatch, bundled: bool
) -> None:
    monkeypatch.setattr(
        SentenceTransformerEmbedder, "_ensure_model", lambda self: _FakeModel(self.model_name)
    )
    folder = CORPUS_DIR
    question = "What is diversification?"
    if not bundled:
        folder = tmp_path / "docs"
        for number in range(8):
            _write(folder, f"filler{number}", f"Ordinary subject{'x' * number} note.")
        _write(folder, "target", "Zorbium storage.")
        question = "zorbium"

    models: list[dict[str, Any]] = [
        {"embedder": "sentence-transformers", "embed_model": "all-MiniLM-L6-v2"},
        {"embedder": "sentence-transformers", "embed_model": "all-MiniLM-L12-v2"},
        {"embedder": "hashing"},  # a different vector size
    ]
    gateways = [_gateway(folder, **chroma, **model) for model in models]
    for gateway, model in zip(gateways, models, strict=True):  # asked after all three were built
        in_memory = _gateway(folder, **model)
        assert _cited(gateway, question)[0] == _cited(in_memory, question)[0]


def _collections(chroma_dir: Path) -> dict[str, int]:
    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_dir))
    return {c.name: c.count() for c in client.list_collections()}


def test_existing_database_of_the_bundled_documents_is_reused(chroma: dict[str, Any]) -> None:
    embedder = HashingEmbedder()
    old = get_store("chroma", chroma_dir=chroma["chroma_dir"])
    build_index(CORPUS_DIR, embedder, store=old)
    stray = Chunk("Zorbium is stored in a vault.", "Test", "https://example.org/x", "x", "x", "x#0")
    old.upsert([(stray, embedder.embed(stray.text))])  # left there by another folder

    gateway = _gateway(CORPUS_DIR, **chroma)

    assert _collections(chroma["chroma_dir"]) == {"corpus": len(chunk_corpus(CORPUS_DIR))}
    assert "x" not in _cited(gateway, "How is zorbium stored?")


def test_a_database_that_does_not_match_the_folder_is_an_error(
    tmp_path: Path, chroma: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "docs"
    _write(folder, "notes", "Zorbium is stored in a vault.")
    monkeypatch.setattr(ChromaStore, "upsert", lambda self, records: None)  # the write is lost
    with pytest.raises(RuntimeError, match="does not match the documents .0 saved chunks, 1 exp"):
        _gateway(folder, **chroma)
