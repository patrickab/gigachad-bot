"""Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files.

A name not found beside the note is looked up in the listed files of each mount (`file_walk.walk_files`), so files the
listings hide do not resolve there. Walking a mount takes seconds: each is walked only when a name still needs it, and at
most once per note. Fenced code blocks, indented code blocks outside lists and inline code stay as written. In a list or a
footnote an indented block is taken for its continuation, also when it is code.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
import re
from typing import TYPE_CHECKING
from urllib.parse import quote

from lib.foundation.mime import IMAGE_SUFFIXES
from lib.host_files.file_walk import walk_files

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

# A fence may stand in a quote or a list item. Backticks followed by another backtick in the line are inline code.
_OPENING_FENCE = re.compile(r"(?P<indent>[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)*)(?P<fence>`{3,}(?!.*`)|~{3,})")
_CLOSING_FENCE = re.compile(r"(?P<indent>[ \t>]*)(?P<fence>`{3,}|~{3,})\s*$")
_MAX_EXTRA_FENCE_INDENT = 3
_CODE_INDENT = re.compile(r" {4}| {0,3}\t")
# A list item or a footnote definition, whose indented paragraphs are its continuation.
_LIST_ITEM = re.compile(r" {0,3}(?:(?:[-*+]|\d+[.)])\s|\[\^[^\]]+\]:)")
# Closed by a run of as many backticks in the same paragraph.
_CODE_SPAN = r"(?<![`\\])(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\r?\n)(?s:.))+?(?<!`)(?P=ticks)(?!`)"


def _closes(line: str, opening: re.Match[str]) -> bool:
    """Whether *line* ends the block of *opening*; a fence indented further is part of the code."""
    closing = _CLOSING_FENCE.match(line)
    if not closing:
        return False
    is_code = len(closing["indent"]) > len(opening["indent"]) + _MAX_EXTRA_FENCE_INDENT
    return not is_code and closing["fence"].startswith(opening["fence"])


def _split_code_blocks(content: str) -> Iterator[tuple[str, bool]]:
    """The parts of *content* in order, each with whether it is a code block; an unclosed fence runs to the end."""
    part: list[str] = []
    opening: re.Match[str] | None = None
    is_indented_code = is_in_list = False
    follows_blank = True
    for line in content.splitlines(keepends=True):
        if opening:
            part.append(line)
            if _closes(line, opening):
                yield "".join(part), True
                part, opening = [], None
            continue
        is_blank = not line.strip()
        is_indented = _CODE_INDENT.match(line) is not None
        starts_indented_code = follows_blank and is_indented and not is_blank and not is_in_list
        ends_indented_code = is_indented_code and not is_indented and not is_blank
        ends_list = follows_blank and not line[0].isspace()
        follows_blank = is_blank
        if ends_indented_code or (starts_indented_code and not is_indented_code):
            yield "".join(part), is_indented_code
            part, is_indented_code = [], starts_indented_code
        if is_indented_code:
            part.append(line)
            continue
        if _LIST_ITEM.match(line):
            is_in_list = True
        elif ends_list:
            is_in_list = False
        opening = _OPENING_FENCE.match(line)
        if opening:
            yield "".join(part), False
            part = []
        part.append(line)
    yield "".join(part), is_indented_code or opening is not None


def _sub_outside_code(pattern: str, replace: Callable[[re.Match[str]], str], content: str) -> str:
    """`re.sub` that leaves code blocks and inline code spans as written."""
    pattern_or_code_span = re.compile(f"{pattern}|{_CODE_SPAN}")

    def _replace_unless_code(m: re.Match[str]) -> str:
        return m.group(0) if m["ticks"] else replace(m)

    return "".join(
        part if is_code else pattern_or_code_span.sub(_replace_unless_code, part)
        for part, is_code in _split_code_blocks(content)
    )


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
    content = _sub_outside_code(r"!\[\[([^\]]+)\]\]", _repl_embed, content)

    def _repl_link(m: re.Match[str]) -> str:
        parts = m.group(1).split("|", 1)
        name = parts[0].strip()
        display = parts[1].strip() if len(parts) > 1 else name
        found = _find(name, source_dir, roots, contains, listed_paths_by_name)
        if found:
            return f"[{display}](#file:{quote(str(found))})"
        return f"[{display}](#)"

    content = _sub_outside_code(r"\[\[([^\]]+)\]\]", _repl_link, content)

    def _repl_rel_img(m: re.Match[str]) -> str:
        alt, src = m.group(1), m.group(2)
        if src.startswith(("/", "http://", "https://", "data:")):
            return m.group(0)
        resolved = (source_dir / src).resolve()
        if resolved.is_file() and contains(resolved):
            return f"![{alt}](/api/fileviewer/raw?path={quote(str(resolved))})"
        return m.group(0)

    return _sub_outside_code(r"!\[([^\]]*)\]\(([^)]+)\)", _repl_rel_img, content)
