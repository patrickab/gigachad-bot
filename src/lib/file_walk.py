"""Ignore-aware listing of a directory, as the file tree and the flat file lists show it.

`.gitignore` files count from the listed directory downward with git's precedence: the last matching pattern wins
and deeper files override shallower ones. Ignored folders are never entered and directory symlinks never followed.
LaTeX build output (`latex.is_build_output`) is never listed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from pathspec import GitIgnoreSpec

from lib.latex import BUILD_DIRECTORY, aux_source_name

if TYPE_CHECKING:
    from collections.abc import Iterator

# Directories that hold app internals (e.g. Obsidian's) or noise rather than files, skipped even without a .gitignore.
_SKIP_DIRS = frozenset({".obsidian", ".trash", ".git", "node_modules"})
# Each layer is one directory's `.gitignore`: (directory path with a trailing separator, compiled patterns), outermost first.
_IgnoreLayers = tuple[tuple[str, GitIgnoreSpec], ...]
# Compiled `.gitignore` files by path with the stat stamp they were read at, so a listing recompiles only edited ones.
_compiled_gitignores: dict[str, tuple[tuple[int, ...], GitIgnoreSpec | None]] = {}
_MAX_COMPILED_GITIGNORES = 1024


def _with_gitignore(directory: Path | str, inherited: _IgnoreLayers) -> _IgnoreLayers:
    """*inherited* plus *directory*'s own `.gitignore`, if it has a readable one."""
    path = os.path.join(directory, ".gitignore")
    try:
        stat = os.stat(path)
    except OSError:
        return inherited
    spec = _compiled_gitignore(path, (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino))
    return inherited if spec is None else (*inherited, (os.path.join(directory, ""), spec))


def _compiled_gitignore(path: str, stamp: tuple[int, ...]) -> GitIgnoreSpec | None:
    """Compiled patterns of the `.gitignore` at *path*, None when unreadable, reused while its *stamp* is unchanged."""
    cached = _compiled_gitignores.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    try:
        spec = GitIgnoreSpec.from_lines(Path(path).read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        spec = None
    if len(_compiled_gitignores) >= _MAX_COMPILED_GITIGNORES:
        _compiled_gitignores.clear()
    _compiled_gitignores[path] = (stamp, spec)
    return spec


def _is_ignored(path: str, is_dir: bool, layers: _IgnoreLayers) -> bool:
    """Git precedence: the last matching pattern wins, and deeper `.gitignore` files override shallower ones.

    *path* is a scandir path below every layer's directory, so slicing off the prefix is its relative path (pathlib's
    `relative_to` was most of a listing's cost).
    """
    ignored = False
    for prefix, spec in layers:
        relative = path[len(prefix):].replace(os.sep, "/")
        verdict = spec.check_file(f"{relative}/" if is_dir else relative).include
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


def build_tree(directory: Path | str, inherited: _IgnoreLayers = ()) -> list[dict]:
    """Folder and file nodes below *directory*, folders without listed files pruned."""
    # Folders first, then files, each alphabetical, matches a file browser.
    entries, layers = _visible_entries(directory, inherited)
    children: list[dict] = []
    for entry, is_dir in sorted(entries, key=lambda item: (not item[1], item[0].name.lower())):
        if is_dir:
            sub = build_tree(entry.path, layers)
            if sub:
                children.append({"name": entry.name, "path": entry.path, "type": "folder", "children": sub})
        elif entry.is_file():
            children.append({"name": entry.name, "path": entry.path, "type": "file"})
    return children
