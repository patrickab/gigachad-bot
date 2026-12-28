"""Writes files in the mounted folders and records each change for the user's other devices."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lib.foundation.file_lock import file_lock
from lib.foundation.text_merge import text_over

if TYPE_CHECKING:
    from collections.abc import Iterable

    from lib.host_files.file_roots import FileRoots
    from lib.storage.changes import UserScope


class DiskFiles:
    def __init__(self, roots: FileRoots, scope: UserScope) -> None:
        self._roots = roots
        self._scope = scope

    def create(self, path: str | Path, data: str | bytes) -> Path:
        """Create *path*. FileExistsError when it is taken, ValueError outside the roots."""
        created = self._roots.create(str(path), data)
        self.record(created)
        return created

    def write(self, path: str, content: str) -> Path:
        """Create or overwrite *path*. ValueError outside the roots."""
        written = self._roots.write(path, content)
        self.record(written)
        return written

    def write_over(self, path: str, content: str, base: str) -> str:
        """Merge *content*, made from *base*, with what *path* holds now and return the stored text.

        - Raises TextMergeConflict and writes nothing when the two cannot be merged
        - Blocks while another process or thread does this for the same file: never call it on the event loop
        """
        with file_lock(f"disk-file:{Path(path).expanduser().resolve()}"):
            try:
                on_disk = self._roots.read(path)
            except FileNotFoundError:
                on_disk = None
            stored = text_over(path, content, base, on_disk)
            written = self._roots.write(path, stored)
        self.record(written)
        return stored

    def record(self, path: Path) -> None:
        """Record a write of *path* that already happened."""
        with self._scope.connection() as connection, connection.transaction():
            self._scope.record(connection, kind="document", key=str(path), operation="write")

    def record_removed(self, paths: Iterable[str | Path]) -> None:
        """Record a removal of *paths* that already happened."""
        with self._scope.connection() as connection, connection.transaction():
            for path in paths:
                self._scope.record(connection, kind="document", key=str(path), operation="delete")
