"""Corpus loader: read markdown and plain-text documents with provenance metadata.

Bundled corpus files carry `--- source / url / published / title ---` frontmatter so retrieved
chunks can be cited back to where they came from; strict validation stays enabled by default for
the repository's bundled `corpus/` directory. For user-supplied directories, `strict_frontmatter`
defaults to `False` so plain `.txt` files and frontmatter-less `.md` files can be indexed with
safe, deterministic local provenance (`local:<posix_relpath>`), never leaking absolute host paths.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

REQUIRED_FIELDS = ("source", "url", "published", "title")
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


def _split_frontmatter(
    text: str,
    *,
    strict_frontmatter: bool = True,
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
    meta = {str(k): str(v) for k, v in raw_meta.items() if v is not None}
    return meta, text[match.end() :].strip()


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
    """Default to strict frontmatter only for the bundled corpus; flexible for user dirs."""
    if strict_frontmatter is not None:
        return strict_frontmatter
    return is_bundled_corpus(corpus_dir)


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


def load_document(
    path: Path | str,
    *,
    strict_frontmatter: bool = True,
    corpus_dir: Path | None = None,
) -> Document:
    doc_path = Path(path)
    rel_posix: str | None = None
    if corpus_dir is not None:
        rel_posix = _relative_posix(doc_path, corpus_dir)
    doc_id = _derive_doc_id(doc_path, corpus_dir, rel_posix)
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
        )

    if rel_posix is None:
        rel_posix = doc_path.name
    title = meta.get("title")
    if not title:
        if doc_path.suffix.lower() == ".md":
            title = _first_markdown_heading(body) or _humanize_stem(doc_path.stem)
        else:
            title = _humanize_stem(doc_path.stem)
    return Document(
        title=title,
        source=meta.get("source") or "local",
        url=meta.get("url") or f"local:{rel_posix}",
        published=meta.get("published") or "undated",
        body=body,
        path=doc_path,
        doc_id=doc_id,
    )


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


def iter_corpus_paths(corpus_dir: Path | str) -> list[Path]:
    """Return every knowledge `.md` / `.txt` under `corpus_dir`, sorted by relative POSIX path."""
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

            rel = _resolved_relative(entry, resolved_root)
            if rel is None:
                continue
            if _is_content(entry, root):
                contained.append((rel.as_posix(), entry))

    contained.sort(key=lambda item: item[0])
    return [path for _, path in contained]


def load_documents_for_paths(
    corpus_dir: Path | str,
    paths: Sequence[Path],
    *,
    strict_frontmatter: bool | None = None,
) -> list[Document]:
    """Load `paths` under `corpus_dir` with collision-free `doc_id` assignment."""
    root = Path(corpus_dir)
    strict = resolve_strict_frontmatter(root, strict_frontmatter)
    docs = [load_document(p, strict_frontmatter=strict, corpus_dir=root) for p in paths]
    return _disambiguate_doc_ids(docs, root)


def load_corpus(
    corpus_dir: Path | str,
    *,
    strict_frontmatter: bool | None = None,
) -> list[Document]:
    """Load every knowledge `.md`/`.txt` under `corpus_dir` in deterministic sorted order."""
    root = Path(corpus_dir)
    paths = iter_corpus_paths(root)
    docs = load_documents_for_paths(root, paths, strict_frontmatter=strict_frontmatter)
    if not docs:
        raise ValueError(f"no corpus documents found under {root}")
    return docs
