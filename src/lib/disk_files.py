"""Writes of file-root files that tell the user's other devices.

Every write through the app records one ``document`` change keyed by the resolved path, every removal one ``delete``
change. Disk files carry no version, so the change row's version is None: `write_over` compares texts instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lib.text_merge import merge_separate

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from lib.changes import UserScope
    from lib.file_roots import FileRoots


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

        - Changes the file got since *base* are merged in; TextMergeConflict, and nothing written, when they touch those of *content*
        - A file that is gone is written anew, it holds nothing to lose
        """
        try:
            on_disk = self._roots.read(path)
        except FileNotFoundError:
            on_disk = base
        stored = content if on_disk == base else merge_separate(base, content, on_disk)
        self.write(path, stored)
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
