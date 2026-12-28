"""Reads and saves the files of a project's architecture workspace, in the database or in a directory on disk.

A workspace is every `.c4` source below one location, which LikeC4 merges into one model, and the saved layouts of its views.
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
# Inside the file root linked to the project.
WORKSPACE_ARCHITECTURE_DIR = "docs/architecture"
# LikeC4's default manual-layout location (its `manualLayouts.outDir`).
SNAPSHOT_DIR = ".likec4/"
SNAPSHOT_SUFFIX = ".likec4.snap"


class ArchitectureError(ValueError):
    """A request the workspace cannot honour."""


class ArchitectureNotFound(ArchitectureError, FileNotFoundError):
    """The project has no architecture workspace yet."""


def split_source_path(path: str) -> tuple[str, str] | None:
    """The project and workspace-relative path in `graph/<slug>/<relative>.c4`, None for any other path."""
    prefix, _, rest = path.partition("/")
    slug, _, relative = rest.partition("/")
    return (slug, relative) if prefix == GRAPH and slug and relative.endswith(SOURCE_SUFFIX) else None


@dataclass(frozen=True)
class Snapshot:
    """Workspace contents plus the revisions a commit must still match."""

    # The `.c4` sources by workspace-relative path.
    sources: dict[str, str]
    # The saved layouts by workspace-relative path.
    snapshots: dict[str, str]
    # By storage key, not by relative path.
    revisions: dict[str, Revision]


class DirectoryFiles:
    """A directory on disk as workspace storage, e.g. a checked-out repository.

    - A stale write is refused before anything is written. One that fails midway leaves the files written so far
    - Listing skips symlinks and, in a git work tree, what git ignores
    """

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def directory(self, prefix: str) -> Path:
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
        if not base.is_dir():
            return []
        listed = run_git(base, "ls-files", "--cached", "--others", "--exclude-standard", "-z", timeout=None, text=False, check=False)
        if listed.returncode == 0:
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
    """The architecture workspace at one location of *files*."""

    def __init__(self, files: ByteStore, root: str = "") -> None:
        self._files = files
        self._root = validate_key(root, allow_empty=True)

    @classmethod
    def for_project(cls, docs: DataStore, slug: str, workspace_roots: Iterable[str] = ()) -> ArchitectureStore:
        """The project's workspace: `docs/architecture` of its linked file root where that exists, else the one in the database."""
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
        """The directory on disk, None for a workspace in the database."""
        return self._files.directory(self._root) if isinstance(self._files, DirectoryFiles) else None

    def key(self, relative: str) -> str:
        return f"{self._root}/{relative}" if self._root else relative

    def source_key(self, relative: str) -> str:
        """The storage key of the source at *relative*; raises `ArchitectureError` when that is no canonical `.c4` path."""
        try:
            normalized = validate_key(relative)
        except InvalidStorageKey as exc:
            raise ArchitectureError(f"Not a workspace source file: {relative}") from exc
        if normalized != relative or not relative.endswith(SOURCE_SUFFIX):
            raise ArchitectureError(f"Not a workspace source file: {relative}")
        return self.key(relative)

    def _entries(self) -> list[tuple[str, Entry]]:
        """Every file of the workspace with its relative path."""
        skip = len(self._root) + 1 if self._root else 0
        return [(entry.key[skip:], entry) for entry in self._files.list(self._root, recursive=True) if not entry.is_dir]

    def source_paths(self) -> list[str]:
        return sorted(relative for relative, _ in self._entries() if relative.endswith(SOURCE_SUFFIX))

    def read_source(self, relative: str) -> str:
        return read_text(self._files, self.source_key(relative))[0]

    def read(self, *, allow_empty: bool = False) -> Snapshot:
        """The whole workspace; raises `ArchitectureNotFound` for one without sources unless *allow_empty*."""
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
        """Save the *sources* and *snapshots* that differ from *snapshot*, then delete the *deleted* sources and dropped layouts.

        Raises `StorageConflictError` and saves nothing when a file to write changed meanwhile or a new source exists by now.
        New layouts and deletions are not checked. A layout is dropped when *snapshots* lacks it, which the C4 service does
        only for a view gone from a model without errors.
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

