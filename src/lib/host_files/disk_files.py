"""Writes of file-root files that tell the user's other devices.

Every write through the app records one ``document`` change keyed by the resolved path, every removal one ``delete``
change. Disk files carry no version, so the change row's version is None: `write_over` compares texts instead.
It holds a cross-process lock of the resolved path while doing so; writers outside the app are not locked out.
"""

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
    """Creates and overwrites files under the file roots and records the change."""

    def __init__(self, roots: FileRoots, scope: UserScope) -> None:
        self._roots = roots
        self._scope = scope

    def create(self, path: str | Path, data: str | bytes) -> Path:
        """Create *path* exclusively (FileExistsError when taken, ValueError outside the roots) and record it."""
        created = self._roots.create(str(path), data)
        self.record(created)
        return created

    def write(self, path: str, content: str) -> Path:
        """Overwrite *path* (ValueError outside the roots) and record it."""
        written = self._roots.write(path, content)
        self.record(written)
        return written

    def write_over(self, path: str, content: str, base: str) -> str:
        """Write *content*, made from *base*, over whatever *path* holds now and return the stored text.

        - See `text_over`: TextMergeConflict, and nothing written, when the changes since *base* cannot be merged
        - A file that is gone is written anew, it holds nothing to lose
        - Blocks while another `write_over` of the same file runs, so never call it on the event loop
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
        """Record the change of *path* that a writer already made."""
        with self._scope.connection() as connection, connection.transaction():
            self._scope.record(connection, kind="document", key=str(path), operation="write")

    def record_removed(self, paths: Iterable[str | Path]) -> None:
        """Record the removal of *paths* that a deleter already removed, in one transaction."""
        with self._scope.connection() as connection, connection.transaction():
            for path in paths:
                self._scope.record(connection, kind="document", key=str(path), operation="delete")
