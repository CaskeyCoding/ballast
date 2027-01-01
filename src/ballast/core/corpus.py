"""Corpus loader: read markdown and plain-text documents with provenance metadata.

Documents may carry `--- source / url / published / title ---` YAML frontmatter so retrieved
chunks can be cited back to where they came from. By default (`strict_frontmatter=False`),
plain `.txt` files and frontmatter-less `.md` files load with safe, deterministic local
provenance (`local:<posix_relpath>`), never leaking absolute host paths. Pass
`strict_frontmatter=True` to require all four provenance fields and reject missing metadata.
"""

from __future__ import annotations

import logging
import re
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("source", "url", "published", "title")
KNOWN_FRONTMATTER_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "source",
        "url",
        "published",
        "license",
        "attribution_string",
        "trust_tier",
        "last_reviewed",
        "source_type",
        "owner",
        "tags",
    }
)
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt"})
BUNDLED_CORPUS_DIR = Path(__file__).resolve().parents[3] / "corpus"

_FRONTMATTER_RE = re.compile(
    r"\A\s*---[ \t]*\r?\n(.*?)(?:\r?\n)?---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*$")


@dataclass(frozen=True)
class Document:
    """One corpus document with its provenance."""

    title: str
    source: str
    url: str
    published: str
    body: str
    path: Path
    doc_id: str = ""
    is_markdown: bool = True


def _warn(message: str) -> None:
    logger.warning(message)
    warnings.warn(message, UserWarning, stacklevel=4)


def _split_frontmatter(
    text: str,
    *,
    strict_frontmatter: bool = False,
    filename: str = "<document>",
) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text.strip()
    try:
        raw_meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        if strict_frontmatter:
            raise ValueError(f"{filename} has invalid frontmatter YAML: {exc}") from exc
        return {}, text.strip()
    if not isinstance(raw_meta, dict):
        return {}, text.strip()
    if not strict_frontmatter and raw_meta:
        lower_keys = {str(k).strip().lower() for k in raw_meta}
        if not (lower_keys & KNOWN_FRONTMATTER_KEYS):
            _warn(
                f"{filename} starts with a '---' block containing no recognized frontmatter "
                "fields; keeping the full text as document body"
            )
            return {}, text.strip()
    meta: dict[str, str] = {}
    ignored: list[str] = []
    for key, value in raw_meta.items():
        name = str(key).strip().lower()
        if name not in KNOWN_FRONTMATTER_KEYS or name in meta:
            ignored.append(str(key))
        elif value is not None:
            meta[name] = str(value)
    if ignored:
        _warn(f"{filename} has metadata fields that are ignored: {', '.join(ignored)}")
    body = text[match.end() :].strip()
    if raw_meta and not body:
        _warn(f"{filename} has metadata but no text, so it is never used in an answer")
    return meta, body


def _humanize_stem(stem: str) -> str:
    parts = [p for p in re.split(r"[-_\s]+", stem.strip()) if p]
    if not parts:
        return "Untitled"
    return " ".join(p.capitalize() if p.islower() else p for p in parts)


def _first_markdown_heading(body: str) -> str | None:
    in_fence = False
    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _H1_RE.match(line)
        if match:
            heading = match.group(1).rstrip("#").strip()
            if heading:
                return heading
    return None


def _resolved_relative(path: Path, resolved_root: Path) -> Path | None:
    """Return `path.resolve()` relative to `resolved_root`, or None if outside or unresolvable."""
    try:
        return path.resolve().relative_to(resolved_root)
    except (OSError, ValueError):
        return None


def _relative_posix(path: Path, corpus_dir: Path | None) -> str:
    if corpus_dir is not None:
        try:
            resolved_root = corpus_dir.resolve()
        except OSError as exc:
            raise ValueError(f"{path.name} resolves outside corpus_dir") from exc
        rel = _resolved_relative(path, resolved_root)
        if rel is None:
            raise ValueError(f"{path.name} resolves outside corpus_dir")
        return rel.as_posix()
    return path.name


def is_bundled_corpus(corpus_dir: Path | str) -> bool:
    """Return True when `corpus_dir` resolves to the repository's bundled `corpus/` directory."""
    # Compared as text, because Windows paths compare equal when only the letter case differs.
    return str(Path(corpus_dir).resolve()) == str(BUNDLED_CORPUS_DIR.resolve())


def resolve_strict_frontmatter(corpus_dir: Path | str, strict_frontmatter: bool | None) -> bool:
    """Resolve optional `strict_frontmatter` using the uniform `False` default."""
    del corpus_dir
    return False if strict_frontmatter is None else strict_frontmatter


def _resolve_doc_ids(rel_paths: Sequence[str]) -> dict[str, str]:
    """Map normalized POSIX relative paths to unique, deterministic `doc_id`s at fixed point.

    Non-colliding files keep their extensionless relative POSIX path (so top-level
    `diversification.md` stays `diversification` and `hr/policy.md` gets `hr/policy`).
    Any colliding group is promoted to its full relative POSIX path (including extension)
    and re-checked until no collisions remain.
    """
    unique_rels = list(dict.fromkeys(rel_paths))
    ids: dict[str, str] = {rel: Path(rel).with_suffix("").as_posix() for rel in unique_rels}
    while True:
        counts = Counter(ids.values())
        colliding = {doc_id for doc_id, count in counts.items() if count > 1}
        if not colliding:
            break
        changed = False
        for rel, current_id in list(ids.items()):
            if current_id in colliding and current_id != rel:
                ids[rel] = rel
                changed = True
        if not changed:
            break
    return ids


def _derive_doc_id(path: Path, corpus_dir: Path | None, rel_posix: str | None) -> str:
    """Derive a collision-free POSIX document id relative to `corpus_dir`."""
    if corpus_dir is None or rel_posix is None:
        return path.stem
    sibling_rels: list[str] = [rel_posix]
    try:
        for sibling in path.parent.iterdir():
            if not _is_content(sibling, corpus_dir):
                continue
            try:
                sib_rel = _relative_posix(sibling, corpus_dir)
            except ValueError:
                continue
            if sib_rel != rel_posix:
                sibling_rels.append(sib_rel)
    except OSError:
        return Path(rel_posix).with_suffix("").as_posix()
    return _resolve_doc_ids(sibling_rels)[rel_posix]


def _disambiguate_doc_ids(docs: list[Document], root: Path) -> list[Document]:
    """Ensure every document in a corpus has a unique `doc_id` via fixed-point resolution."""
    if not docs:
        return docs
    rels = [_relative_posix(doc.path, root) for doc in docs]
    resolved_map = _resolve_doc_ids(rels)
    return [
        doc if doc.doc_id == resolved_map[rel] else replace(doc, doc_id=resolved_map[rel])
        for doc, rel in zip(docs, rels, strict=True)
    ]


def _load_document_with_id(
    doc_path: Path,
    *,
    strict_frontmatter: bool,
    rel_posix: str | None,
    doc_id: str,
) -> Document:
    is_markdown = doc_path.suffix.lower() != ".txt"
    meta, body = _split_frontmatter(
        doc_path.read_text(encoding="utf-8-sig"),
        strict_frontmatter=strict_frontmatter,
        filename=doc_path.name,
    )
    if strict_frontmatter:
        missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
        if missing:
            raise ValueError(
                f"{doc_path.name} is missing required frontmatter: {', '.join(missing)}"
            )
        return Document(
            title=meta["title"],
            source=meta["source"],
            url=meta["url"],
            published=meta["published"],
            body=body,
            path=doc_path,
            doc_id=doc_id,
            is_markdown=is_markdown,
        )

    effective_rel = doc_path.name if rel_posix is None else rel_posix
    title = meta.get("title")
    if not title:
        if is_markdown:
            title = _first_markdown_heading(body) or _humanize_stem(doc_path.stem)
        else:
            title = _humanize_stem(doc_path.stem)
    return Document(
        title=title,
        source=meta.get("source") or "local",
        url=meta.get("url") or f"local:{effective_rel}",
        published=meta.get("published") or "undated",
        body=body,
        path=doc_path,
        doc_id=doc_id,
        is_markdown=is_markdown,
    )


def load_document(
    path: Path | str,
    *,
    strict_frontmatter: bool = False,
    corpus_dir: Path | None = None,
) -> Document:
    doc_path = Path(path)
    rel_posix: str | None = None
    if corpus_dir is not None:
        rel_posix = _relative_posix(doc_path, corpus_dir)
    doc_id = _derive_doc_id(doc_path, corpus_dir, rel_posix)
    return _load_document_with_id(
        doc_path,
        strict_frontmatter=strict_frontmatter,
        rel_posix=rel_posix,
        doc_id=doc_id,
    )


def _is_content_entry(
    path: Path,
    *,
    resolved_rel: Path,
    corpus_dir: Path | None = None,
) -> bool:
    """Content predicate when `path` is already verified inside `corpus_dir.resolve()`."""
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    if path.name.lower() in {"readme.md", "readme.txt"}:
        return False
    if corpus_dir is not None:
        try:
            lexical_parts = path.relative_to(corpus_dir).parts
        except ValueError:
            lexical_parts = ()
        if any(part.startswith(("_", ".")) for part in lexical_parts):
            return False
    return not any(part.startswith(("_", ".")) for part in resolved_rel.parts)


def _is_content(path: Path, corpus_dir: Path | None = None) -> bool:
    # README and underscore/dot-prefixed files or dirs are docs/metadata, not knowledge to ingest.
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    if path.name.lower() in {"readme.md", "readme.txt"}:
        return False
    if corpus_dir is not None:
        try:
            resolved_root = corpus_dir.resolve()
        except OSError:
            return False
        resolved_rel = _resolved_relative(path, resolved_root)
        if resolved_rel is None:
            return False
        rel_parts = resolved_rel.parts
        try:
            lexical_parts = path.relative_to(corpus_dir).parts
        except ValueError:
            lexical_parts = ()
        if any(part.startswith(("_", ".")) for part in lexical_parts):
            return False
    else:
        rel_parts = (path.name,)
    return not any(part.startswith(("_", ".")) for part in rel_parts)


def _iter_corpus_entries(corpus_dir: Path | str) -> list[tuple[str, Path]]:
    """Return `(rel_posix, path)` for every knowledge file under `corpus_dir`, sorted."""
    root = Path(corpus_dir)
    try:
        if not root.is_dir():
            return []
        resolved_root = root.resolve()
    except OSError:
        return []

    contained: list[tuple[str, Path]] = []
    visited_dirs: set[Path] = {resolved_root}
    stack: list[Path] = [root]

    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(("_", ".")):
                continue
            try:
                is_dir = entry.is_dir()
            except OSError:
                continue
            if is_dir:
                dir_rel = _resolved_relative(entry, resolved_root)
                if dir_rel is None or any(part.startswith(("_", ".")) for part in dir_rel.parts):
                    continue
                resolved_dir = resolved_root / dir_rel
                if resolved_dir not in visited_dirs:
                    visited_dirs.add(resolved_dir)
                    stack.append(entry)
                continue

            if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if entry.name.lower() in {"readme.md", "readme.txt"}:
                continue
            rel = _resolved_relative(entry, resolved_root)
            if rel is None:
                continue
            if _is_content_entry(entry, resolved_rel=rel, corpus_dir=root):
                contained.append((rel.as_posix(), entry))

    contained.sort(key=lambda item: item[0])
    return contained


def iter_corpus_paths(corpus_dir: Path | str) -> list[Path]:
    """Return every knowledge `.md` / `.txt` under `corpus_dir`, sorted by relative POSIX path."""
    return [path for _, path in _iter_corpus_entries(corpus_dir)]


def load_documents_for_paths(
    corpus_dir: Path | str,
    paths: Sequence[Path],
    *,
    strict_frontmatter: bool = False,
) -> list[Document]:
    """Load `paths` under `corpus_dir` in O(N) with a single fixed-point `doc_id` pass."""
    root = Path(corpus_dir)
    if not paths:
        return []
    resolved_root = root.resolve()
    rels: list[str] = []
    for path in paths:
        rel = _resolved_relative(path, resolved_root)
        if rel is None:
            raise ValueError(f"{path.name} resolves outside corpus_dir")
        rels.append(rel.as_posix())
    doc_id_map = _resolve_doc_ids(rels)
    return [
        _load_document_with_id(
            path,
            strict_frontmatter=strict_frontmatter,
            rel_posix=rel,
            doc_id=doc_id_map[rel],
        )
        for path, rel in zip(paths, rels, strict=True)
    ]


def load_corpus(
    corpus_dir: Path | str,
    *,
    strict_frontmatter: bool = False,
) -> list[Document]:
    """Load every knowledge `.md`/`.txt` under `corpus_dir` in deterministic sorted order."""
    root = Path(corpus_dir)
    entries = _iter_corpus_entries(root)
    if not entries:
        raise ValueError(f"no corpus documents found under {root}")
    rels = [rel for rel, _ in entries]
    doc_id_map = _resolve_doc_ids(rels)
    return [
        _load_document_with_id(
            path,
            strict_frontmatter=strict_frontmatter,
            rel_posix=rel,
            doc_id=doc_id_map[rel],
        )
        for rel, path in entries
    ]
