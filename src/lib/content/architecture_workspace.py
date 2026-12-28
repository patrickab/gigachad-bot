"""Storage for LikeC4 architecture workspaces.

A workspace is a location (a database prefix or a directory on disk) and every
``*.c4`` file from there downward. Files may nest (``backend/backend.c4``);
LikeC4 merges them into one model. Saved positions are LikeC4's own manual
layouts, ``.likec4/<viewId>.likec4.snap`` at the workspace root. Parsing,
layout, and edits happen in the C4 service; this module only reads the files
and commits what changed.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from lib.foundation.atomic_write import write_atomically
from lib.foundation.git import run_git
from lib.host_files.project_folder import project_folder
from lib.storage.data_store import (
    ABSENT,
    ByteStore,
    DataStore,
    Entry,
    InvalidStorageKey,
    Revision,
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    read_text,
    validate_key,
)
from lib.storage.storage_namespace import GRAPH, architecture_prefix, project_json

if TYPE_CHECKING:
    from collections.abc import Iterable

SOURCE_SUFFIX = ".c4"
# Where a project's architecture lives inside its linked workspace (the file root named like the project).
WORKSPACE_ARCHITECTURE_DIR = "docs/architecture"
# LikeC4's default manual-layout location (its `manualLayouts.outDir`).
SNAPSHOT_DIR = ".likec4/"
SNAPSHOT_SUFFIX = ".likec4.snap"


class ArchitectureError(ValueError):
    """A request the workspace cannot honour."""


class ArchitectureNotFound(ArchitectureError, FileNotFoundError):
    """The project has no architecture workspace yet."""


def split_source_path(path: str) -> tuple[str, str] | None:
    """``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None."""
    prefix, _, rest = path.partition("/")
    slug, _, relative = rest.partition("/")
    return (slug, relative) if prefix == GRAPH and slug and relative.endswith(SOURCE_SUFFIX) else None


@dataclass(frozen=True)
class Snapshot:
    """Workspace contents plus the revisions a commit must still match."""

    # Workspace-relative path -> text of every ``.c4`` source.
    sources: dict[str, str]
    # Workspace-relative path -> text of every saved layout, e.g. ``.likec4/index.likec4.snap``.
    snapshots: dict[str, str]
    # Keyed by storage key (root-prefixed), unlike the relative-path dicts above.
    revisions: dict[str, Revision]


class DirectoryFiles:
    """A directory on disk as workspace storage, e.g. a checked-out repository.

    Revisions are content digests. ``apply`` checks every revision before
    writing anything, but unlike the database the writes are not one transaction.
    Inside a git work tree, listing follows git: ignored files and ``.git`` are
    skipped, exactly as ``git status`` sees them. Symlinks are never listed.
    """

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def directory(self, prefix: str) -> Path:
        """Absolute directory of the storage keys under *prefix*."""
        return self._path(prefix) if prefix else self._root

    def _path(self, key: str) -> Path:
        path = (self._root / validate_key(key)).resolve()
        if not path.is_relative_to(self._root):
            raise InvalidStorageKey(f"{key} leaves the workspace directory")
        return path

    @staticmethod
    def _revision(content: bytes) -> Revision:
        return Revision(hashlib.sha256(content).hexdigest())

    def read_bytes(self, key: str) -> tuple[bytes, Revision]:
        try:
            content = self._path(key).read_bytes()
        except (FileNotFoundError, IsADirectoryError) as exc:
            raise StorageNotFoundError(key) from exc
        return content, self._revision(content)

    def apply(self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str]) -> list[Revision]:
        for key, _, expected in writes:
            if expected is None:
                continue
            try:
                current = self.read_bytes(key)[1]
            except StorageNotFoundError:
                current = ABSENT
            if current != expected:
                raise StorageConflictError(f"{key} changed on disk; reload before saving")
        revisions = []
        for key, content, _ in writes:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomically(path, content)
            revisions.append(self._revision(content))
        for key in deletes:
            self.delete(key)
        return revisions

    def _files_under(self, base: Path) -> list[Path]:
        """Every file below *base* git does not ignore; every file when *base* is outside a work tree."""
        if not base.is_dir():
            return []
        listed = run_git(base, "ls-files", "--cached", "--others", "--exclude-standard", "-z", timeout=None, text=False, check=False)
        if listed.returncode == 0:
            # Tracked files deleted from disk are still listed; they are not part of the workspace.
            candidates = [base / name for name in sorted(listed.stdout.decode().split("\0")) if name]
        elif b"not a git repository" in listed.stderr:
            candidates = sorted(Path(directory) / name for directory, _, names in os.walk(base) for name in names)
        else:
            raise StorageError(f"git cannot list {base}: {listed.stderr.decode().strip()}")
        return [path for path in candidates if path.is_file() and not path.is_symlink()]

    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]:
        base = self.directory(prefix)
        entries: dict[str, Entry] = {}
        for path in self._files_under(base):
            relative = path.relative_to(base)
            if len(relative.parts) > 1 and not recursive:
                child = (base / relative.parts[0]).relative_to(self._root).as_posix()
                entries.setdefault(child, Entry(child, is_dir=True))
                continue
            key = path.relative_to(self._root).as_posix()
            entries[key] = Entry(key, is_dir=False, size=path.stat().st_size)
        return list(entries.values())

    def delete(self, key: str) -> None:
        try:
            self._path(key).unlink()
        except FileNotFoundError as exc:
            raise StorageNotFoundError(key) from exc


class ArchitectureStore:
    """Reads and commits the workspace rooted at one location of *files*."""

    def __init__(self, files: ByteStore, root: str = "") -> None:
        self._files = files
        self._root = validate_key(root, allow_empty=True)

    @classmethod
    def for_project(cls, docs: DataStore, slug: str, workspace_roots: Iterable[str] = ()) -> ArchitectureStore:
        """``docs/architecture`` of the project's linked file root once that directory exists, else the database's ``graph/<slug>/``.

        - Linked root: the project's folder (`project_folder`), only while it is a file root
        """
        try:
            linked_root = json.loads(read_text(docs, project_json(slug))[0]).get("linked_root")
        except (StorageNotFoundError, ValueError):
            linked_root = None
        with_architecture = [root for root in workspace_roots if (Path(root) / WORKSPACE_ARCHITECTURE_DIR).is_dir()]
        folder = project_folder(slug, linked_root, with_architecture)
        if folder in with_architecture:
            return cls(DirectoryFiles(Path(folder)), WORKSPACE_ARCHITECTURE_DIR)
        return cls(docs, architecture_prefix(slug))

    @property
    def folder(self) -> Path | None:
        """Absolute directory the sources lie in on disk, None for a workspace in the database."""
        return self._files.directory(self._root) if isinstance(self._files, DirectoryFiles) else None

    def key(self, relative: str) -> str:
        """Storage key of a workspace-relative path."""
        return f"{self._root}/{relative}" if self._root else relative

    def source_key(self, relative: str) -> str:
        """Storage key for a canonical workspace-relative ``.c4`` path, else ArchitectureError."""
        try:
            normalized = validate_key(relative)
        except InvalidStorageKey as exc:
            raise ArchitectureError(f"Not a workspace source file: {relative}") from exc
        if normalized != relative or not relative.endswith(SOURCE_SUFFIX):
            raise ArchitectureError(f"Not a workspace source file: {relative}")
        return self.key(relative)

    def _entries(self) -> list[tuple[str, Entry]]:
        """``(workspace-relative path, entry)`` for every file from the root downward."""
        skip = len(self._root) + 1 if self._root else 0
        return [(entry.key[skip:], entry) for entry in self._files.list(self._root, recursive=True) if not entry.is_dir]

    def source_paths(self) -> list[str]:
        """Workspace-relative paths of every ``.c4`` source, in path order."""
        return sorted(relative for relative, _ in self._entries() if relative.endswith(SOURCE_SUFFIX))

    def read_source(self, relative: str) -> str:
        """Text of one source; StorageNotFoundError when it does not exist."""
        return read_text(self._files, self.source_key(relative))[0]

    def read(self, *, allow_empty: bool = False) -> Snapshot:
        """Every source plus the saved layouts; a workspace without sources is not found unless *allow_empty*."""
        sources: dict[str, str] = {}
        snapshots: dict[str, str] = {}
        revisions: dict[str, Revision] = {}
        for relative, entry in self._entries():
            if relative.endswith(SOURCE_SUFFIX):
                sources[relative], revisions[entry.key] = read_text(self._files, entry.key)
            elif relative.startswith(SNAPSHOT_DIR) and relative.endswith(SNAPSHOT_SUFFIX):
                snapshots[relative], revisions[entry.key] = read_text(self._files, entry.key)
        if not sources and not allow_empty:
            raise ArchitectureNotFound("This project has no architecture yet")
        return Snapshot(sources=sources, snapshots=snapshots, revisions=revisions)

    def commit(self, snapshot: Snapshot, sources: dict[str, str], snapshots: dict[str, str], deleted: Iterable[str] = ()) -> None:
        """Write what changed since *snapshot* in one transaction; StorageConflictError when a changed file moved on.

        Changed files are revision-checked, new sources only if nothing appeared meanwhile.
        New layouts overwrite whatever appeared. The *deleted* sources and every layout missing
        from *snapshots* are deleted afterwards, one by one and unchecked: the C4 service leaves
        a layout out only when its view is gone from a model without errors. A leftover layout
        is harmless, as nothing reads one without its view.
        """
        gone = [self.source_key(relative) for relative in sorted(deleted)]
        gone += [self.key(relative) for relative in sorted(set(snapshot.snapshots) - set(snapshots))]
        writes: list[tuple[str, bytes, Revision | None]] = []
        for relative, text in sorted(sources.items()):
            if snapshot.sources.get(relative) != text:
                key = self.source_key(relative)
                writes.append((key, text.encode("utf-8"), snapshot.revisions.get(key, ABSENT)))
        for relative, text in sorted(snapshots.items()):
            if not (relative.startswith(SNAPSHOT_DIR) and relative.endswith(SNAPSHOT_SUFFIX)):
                raise ArchitectureError(f"Not a layout file: {relative}")
            if snapshot.snapshots.get(relative) != text:
                key = self.key(validate_key(relative))
                writes.append((key, text.encode("utf-8"), snapshot.revisions.get(key)))
        if writes:
            self._files.apply(writes, [])
        for key in gone:
            with suppress(StorageNotFoundError):
                self._files.delete(key)

