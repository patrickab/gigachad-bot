"""Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files.

A name not found beside the note is looked up in the listed files of each mount (`file_walk.walk_files`), so files the
listings hide do not resolve there. Walking a mount takes seconds: each is walked only when a name still needs it, and at
most once per note.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
import re
from typing import TYPE_CHECKING
from urllib.parse import quote

from lib.file_walk import walk_files
from lib.mime import IMAGE_SUFFIXES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def _listed_paths_by_name(root: Path) -> dict[str, list[str]]:
    """Paths of all listed files below *root* by file name, in walk order."""
    paths: dict[str, list[str]] = {}
    for entry in walk_files(root):
        paths.setdefault(entry.name, []).append(entry.path)
    return paths


def _first_match(candidate: Path, root: Path, paths: Iterable[str]) -> Path | None:
    """The first of *paths* below *root* that ends with *candidate*, a file above its namesakes in subfolders."""
    parts = candidate.parts
    first: Path | None = None
    for path in map(Path, paths):
        if path.relative_to(root).parts[-len(parts):] != parts:
            continue
        # The folder *candidate* starts from. The walk may list a folder's subfolders before its own files.
        start = path.parents[len(parts) - 1]
        if first is None or first.is_relative_to(start):
            first = path
    return first


def _find(
    name: str,
    source_dir: Path,
    roots: Iterable[Path],
    contains: Callable[[Path], bool],
    listed_paths_by_name: Callable[[Path], dict[str, list[str]]],
) -> Path | None:
    """A file by name: the source directory first, then every root."""
    name = name.split("#")[0].strip()
    if not name:
        return None
    candidates = [name] if Path(name).suffix else [name + ".md", name]
    if source_dir.is_dir():
        for candidate in candidates:
            path = (source_dir / candidate).resolve()
            if path.is_file() and contains(path):
                return path
    for root in roots:
        if not root.is_dir():
            continue
        paths_by_name = listed_paths_by_name(root)
        for candidate in map(Path, candidates):
            match = _first_match(candidate, root, paths_by_name.get(candidate.name, ()))
            if match:
                return match
    return None


def resolve_wiki_content(content: str, source_path: str, roots: Iterable[Path], contains: Callable[[Path], bool]) -> str:
    """Rewrite the wiki links of *content*, read at *source_path*, against *roots*; *contains* admits a resolved path."""
    source_dir = Path(source_path).parent
    listed_paths_by_name = cache(_listed_paths_by_name)

    def _repl_embed(m: re.Match[str]) -> str:
        name = m.group(1).split("|")[0].strip()
        found = _find(name, source_dir, roots, contains, listed_paths_by_name)
        if not found:
            return m.group(0)
        if found.suffix.lower() in IMAGE_SUFFIXES:
            return f"![{name}](/api/fileviewer/raw?path={quote(str(found))})"
        return f"[{name}](#file:{quote(str(found))})"

    # Embeds run first, since `![[x]]` would otherwise match the plain `[[x]]` link pass.
    content = re.sub(r"!\[\[([^\]]+)\]\]", _repl_embed, content)

    def _repl_link(m: re.Match[str]) -> str:
        parts = m.group(1).split("|", 1)
        name = parts[0].strip()
        display = parts[1].strip() if len(parts) > 1 else name
        found = _find(name, source_dir, roots, contains, listed_paths_by_name)
        if found:
            return f"[{display}](#file:{quote(str(found))})"
        return f"[{display}](#)"

    content = re.sub(r"\[\[([^\]]+)\]\]", _repl_link, content)

    def _repl_rel_img(m: re.Match[str]) -> str:
        alt, src = m.group(1), m.group(2)
        if src.startswith(("/", "http://", "https://", "data:")):
            return m.group(0)
        resolved = (source_dir / src).resolve()
        if resolved.is_file() and contains(resolved):
            return f"![{alt}](/api/fileviewer/raw?path={quote(str(resolved))})"
        return m.group(0)

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _repl_rel_img, content)
