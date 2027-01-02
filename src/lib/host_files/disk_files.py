"""Writes files in the mounted folders and records each change for the user's other devices."""

from __future__ import annotations

from pathlib import Path
import stat
from typing import TYPE_CHECKING

from lib.foundation.atomic_write import write_atomically
from lib.foundation.file_lock import file_lock
from lib.foundation.text_merge import text_over

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from contextlib import AbstractContextManager

    from lib.host_files.file_roots import FileRoots
    from lib.storage.changes import UserScope


class FileGoneError(Exception):
    """The file a text was made from is not there any more."""


def _save_lock(path: str | Path) -> AbstractContextManager[None]:
    return file_lock(f"disk-file:{Path(path).expanduser().resolve()}")


def rewrite_text(path: Path, change: Callable[[str], str]) -> bool:
    """Replace the UTF-8 text of *path* with what *change* makes of it, returning whether it differs.

    - Line endings reach *change* as they are
    - Blocks while a save of the same file runs, so never call it on the event loop
    - Does not record the change
    """
    with _save_lock(path):
        target = path.resolve()
        # Opened for writing too: a write-protected file is refused, which the rename would replace
        with target.open("r+b") as file:
            text = file.read().decode("utf-8")
        changed = change(text)
        if changed == text:
            return False
        write_atomically(target, changed.encode("utf-8"), mode=stat.S_IMODE(target.stat().st_mode))
    return True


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
        - Without the file an empty *base* creates it, any other raises FileGoneError: a save must not bring back a deleted file
        - Blocks while another process or thread does this for the same file: never call it on the event loop
        """
        with _save_lock(path):
            try:
                on_disk = self._roots.read(path)
            except FileNotFoundError as exc:
                if base:
                    raise FileGoneError(f"{path} was deleted or moved") from exc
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
