"""Ignore-aware listing of a directory, as the file tree and the flat file lists show it.

`.gitignore` files count from the listed directory downward with git's precedence: the last matching pattern wins
and deeper files override shallower ones. Ignored folders are never entered and directory symlinks never followed.
LaTeX build output (`latex.is_build_output`) is never listed.

pathspec decides, but it tests a `.gitignore`'s patterns one by one, most of a listing's cost. Most entries match none,
so one regular expression of all patterns sorts those out first (`_Gitignore`).

git tolerates lines pathspec rejects, such as a lone `!`: such a line is logged and ignores nothing, the others apply.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING

from pathspec import GitIgnoreSpec
from pathspec.patterns.gitignore.spec import GitIgnoreSpecPattern

from lib.host_files.latex import BUILD_DIRECTORY, aux_source_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

log = logging.getLogger(__name__)

# Directories that hold app internals (e.g. Obsidian's) or noise rather than files, skipped even without a .gitignore.
_SKIP_DIRS = frozenset({".obsidian", ".trash", ".git", "node_modules"})
# pathspec opens this named group in its patterns, and one expression cannot hold a group name twice.
_PATHSPEC_NAMED_GROUP = "(?P<ps_d>"


def _valid_patterns(text: str, path: str) -> Iterator[GitIgnoreSpecPattern]:
    """The patterns of *text*, read from the `.gitignore` at *path*, without the lines pathspec rejects."""
    for line in text.splitlines():
        try:
            yield GitIgnoreSpecPattern(line)
        except (ValueError, re.error) as exc:
            log.warning("Skipping invalid line %r of %s: %s", line, path, exc)


@dataclass(frozen=True, slots=True)
class _Gitignore:
    """One compiled `.gitignore`: its *spec* and *any_pattern*, which finds exactly the paths some pattern matches."""

    spec: GitIgnoreSpec
    any_pattern: re.Pattern[str]

    @classmethod
    def parse(cls, text: str, path: str) -> _Gitignore | None:
        """The patterns of *text*, read from the `.gitignore` at *path*, None when it holds none."""
        spec = GitIgnoreSpec(list(_valid_patterns(text, path)))
        expressions = [pattern.regex.pattern for pattern in spec.patterns if pattern.regex is not None]
        if not expressions:
            return None
        alternatives = "|".join(f"(?:{expression})" for expression in expressions)
        return cls(spec, re.compile(alternatives.replace(_PATHSPEC_NAMED_GROUP, "(?:")))

    def verdict(self, relative_path: str) -> bool | None:
        """Whether the path is ignored (True) or re-included (False), None when no pattern matches it."""
        if self.any_pattern.search(relative_path) is None:
            return None
        return self.spec.check_file(relative_path).include


# Each layer is one directory's `.gitignore`: (directory path with a trailing separator, its patterns), outermost first.
_IgnoreLayers = tuple[tuple[str, _Gitignore], ...]
# Compiled `.gitignore` files by path with the stat stamp they were read at, so a listing recompiles only edited ones.
_compiled_gitignores: dict[str, tuple[tuple[int, ...], _Gitignore | None]] = {}
_MAX_COMPILED_GITIGNORES = 1024


def _with_gitignore(directory: Path | str, inherited: _IgnoreLayers) -> _IgnoreLayers:
    """*inherited* plus *directory*'s own `.gitignore`, if it has a readable one."""
    path = os.path.join(directory, ".gitignore")
    try:
        stat = os.stat(path)
    except OSError:
        return inherited
    gitignore = _compiled_gitignore(path, (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino))
    return inherited if gitignore is None else (*inherited, (os.path.join(directory, ""), gitignore))


def _compiled_gitignore(path: str, stamp: tuple[int, ...]) -> _Gitignore | None:
    """The `.gitignore` at *path*, None when unreadable or without patterns, reused while its *stamp* is unchanged."""
    cached = _compiled_gitignores.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    try:
        gitignore = _Gitignore.parse(Path(path).read_text(encoding="utf-8"), path)
    except (OSError, UnicodeDecodeError):
        gitignore = None
    if len(_compiled_gitignores) >= _MAX_COMPILED_GITIGNORES:
        _compiled_gitignores.clear()
    _compiled_gitignores[path] = (stamp, gitignore)
    return gitignore


def _is_ignored(path: str, is_dir: bool, layers: _IgnoreLayers) -> bool:
    """Git precedence: the last matching pattern wins, and deeper `.gitignore` files override shallower ones.

    *path* is a scandir path below every layer's directory, so slicing off the prefix is its relative path (pathlib's
    `relative_to` was most of a listing's cost).
    """
    ignored = False
    for prefix, gitignore in layers:
        relative = path[len(prefix):].replace(os.sep, "/")
        verdict = gitignore.verdict(f"{relative}/" if is_dir else relative)
        if verdict is not None:
            ignored = verdict
    return ignored


def _is_build_output(entry: os.DirEntry, siblings: dict[str, os.DirEntry]) -> bool:
    """`latex.is_build_output` of *entry*, answered from its scanned *siblings* instead of a stat per entry."""
    if entry.name == BUILD_DIRECTORY or entry.name.endswith(".view.pdf"):
        return True
    source = siblings.get(aux_source_name(entry.name) or "")
    return source is not None and source.is_file()


def _is_linked_worktree(directory: str) -> bool:
    """Whether *directory* is a git linked worktree: its `.git` is a file pointing into a clone's `.git/worktrees/`.

    Submodules also have a `.git` file, but it points into `.git/modules/`, so they stay listed.
    """
    try:
        with open(os.path.join(directory, ".git"), encoding="utf-8") as marker:
            pointer = marker.readline(4096)
    except (OSError, UnicodeDecodeError):
        return False
    return pointer.startswith("gitdir:") and "/worktrees/" in pointer.replace(os.sep, "/")


def _visible_entries(directory: Path | str, inherited: _IgnoreLayers) -> tuple[list[tuple[os.DirEntry, bool]], _IgnoreLayers]:
    """Entries of *directory* as ``(entry, is_dir)`` minus skipped, git-ignored and LaTeX build output ones.

    Also returns the ignore layers for its children.

    An ignored folder is dropped whole, as in git, so nothing inside it can be re-included.
    A linked worktree below *directory* is dropped whole too: it repeats its clone's files. *directory* itself is
    listed even when it is one, so a worktree shown as a mount's root still has its files.
    """
    layers = _with_gitignore(directory, inherited)
    if BUILD_DIRECTORY in Path(directory).parts:
        return [], layers
    try:
        siblings = {entry.name: entry for entry in os.scandir(directory)}
    except OSError:
        return [], layers
    visible = []
    for entry in siblings.values():
        is_dir = entry.is_dir(follow_symlinks=False)
        # A linked worktree's `.git` is a file pointing at the clone, skipped like the folder.
        if (is_dir and entry.name in _SKIP_DIRS) or entry.name == ".git" or _is_ignored(entry.path, is_dir, layers):
            continue
        if _is_build_output(entry, siblings) or (is_dir and _is_linked_worktree(entry.path)):
            continue
        visible.append((entry, is_dir))
    return visible, layers


def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]:
    """Yield listed files below *base*, skipping ignored entries and not following directory symlinks."""
    entries, layers = _visible_entries(base, inherited)
    for entry, is_dir in entries:
        if is_dir:
            yield from walk_files(entry.path, layers)
        elif entry.is_file():
            yield entry


def _closed_folder(folder: os.DirEntry, inherited: _IgnoreLayers) -> dict | None:
    """The node of *folder* without its `children`, None when it holds no listed file at any depth.

    `has_tex` tells that a `.tex` file lies directly in it, which its missing children cannot.
    """
    entries, layers = _visible_entries(folder.path, inherited)
    files = [entry.name for entry, is_dir in entries if not is_dir and entry.is_file()]
    if not files and not any(is_dir and next(walk_files(entry.path, layers), None) for entry, is_dir in entries):
        return None
    node: dict = {"name": folder.name, "path": folder.path, "type": "folder"}
    if any(name.lower().endswith(".tex") for name in files):
        node["has_tex"] = True
    return node


def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]:
    """Folder and file nodes below *directory*, folders without listed files pruned.

    With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.
    """
    # Folders first, then files, each alphabetical, matches a file browser.
    entries, layers = _visible_entries(directory, inherited)
    children: list[dict] = []
    for entry, is_dir in sorted(entries, key=lambda item: (not item[1], item[0].name.lower())):
        if is_dir and is_open is not None and not is_open(entry.path):
            closed = _closed_folder(entry, layers)
            if closed is not None:
                children.append(closed)
        elif is_dir:
            sub = build_tree(entry.path, layers, is_open)
            if sub:
                children.append({"name": entry.name, "path": entry.path, "type": "folder", "children": sub})
        elif entry.is_file():
            children.append({"name": entry.name, "path": entry.path, "type": "file"})
    return children
