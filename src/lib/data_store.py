"""Backend-neutral storage for application-owned data.

Keys identify logical application artifacts, addressed by database-native
namespaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from datetime import datetime

# A small JSON object a writer derives from a file's content (chat tree fields), stored beside it.
Meta = dict[str, Any]


class StorageError(RuntimeError):
    """The configured persistent storage could not complete an operation."""


class StorageConflictError(StorageError):
    """A file changed after the caller read the revision it is trying to save."""


class StorageNotFoundError(StorageError, FileNotFoundError):
    """A requested storage key does not exist."""


class InvalidStorageKey(ValueError):
    """A caller supplied an absolute or traversal-containing storage key."""


@dataclass(frozen=True)
class Revision:
    """Opaque content revision; a digest of the stored bytes."""

    token: str


# Expected of a `DataStore` key that must not be stored yet.
ABSENT = Revision("absent")


@dataclass(frozen=True)
class Entry:
    """Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known."""
    key: str
    is_dir: bool
    size: int | None = None
    revision: Revision | None = None
    modified: datetime | None = None


class ByteStore(Protocol):
    """The key-addressed byte operations shared by the database store and a workspace directory."""
    def read_bytes(self, key: str) -> tuple[bytes, Revision]: ...
    def apply(self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str]) -> list[Revision]:
        """Write every ``(key, content, expected)`` then delete *deletes*, atomically: one stale revision aborts them all."""
        ...
    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]: ...
    def delete(self, key: str) -> None: ...


class DataStore(ByteStore, Protocol):
    """Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken."""
    # Every write replaces a file's meta (none given clears it), so stored meta never describes older content.
    def read_many(self, keys: Iterable[str]) -> dict[str, tuple[bytes, Revision]]:
        """Content and revision of every file among *keys* at once. Missing keys and directories are left out."""
        ...
    def apply(
        self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str], *,
        meta: Mapping[str, Meta] | None = None, expected_deletes: Mapping[str, Revision] | None = None,
        continued: Mapping[str, Revision] | None = None,
    ) -> list[Revision]:
        """`ByteStore.apply`, storing ``meta[key]`` with each written key that has one.

        - A delete is guarded by ``expected_deletes[key]`` where given: a stale one aborts everything too
        - A write of an `ABSENT` key that moves a file names in ``continued[key]`` the revision it had, which then never
          names a later state of the file, whichever key it is moved to
        """
        ...
    def write_bytes(self, key: str, content: bytes, *, expected: Revision | None = None, meta: Meta | None = None) -> Revision: ...
    def create_bytes(self, key: str, content: bytes) -> Revision:
        """Store a new file at *key*. Raises FileExistsError, leaving what is there, when the key is taken."""
        ...
    def list_meta(self, prefix: str) -> dict[str, Meta | None]:
        """Meta of every file under *prefix* in listing order, None when none was stored with its current content."""
        ...
    def write_meta(self, entries: Mapping[str, tuple[Meta, str]]) -> None:
        """Store ``(meta, sha256)`` per key on each file whose content still has that hex SHA-256, without a new revision."""
        ...
    def mkdir(self, key: str) -> None: ...
    def is_file(self, key: str) -> bool: ...
    def is_dir(self, key: str) -> bool: ...
    def exists(self, key: str) -> bool: ...
    def stat(self, key: str) -> Entry | None:
        """The file or directory at *key* (one implied by descendants is a directory) without content, or None when absent."""
        ...
    def read_range(self, key: str, start: int, length: int) -> bytes:
        """Up to *length* bytes of the file at *key* from offset *start*. Raises StorageNotFoundError."""
        ...
    def sha256(self, key: str) -> str:
        """Hex SHA-256 of the file at *key*, kept where it is stored so the content is not read. Raises StorageNotFoundError."""
        ...
    def sha256s(self, prefix: str) -> dict[str, str]:
        """Hex SHA-256 of every file under *prefix*, by key, like `sha256` but in one round trip."""
        ...
    def delete(self, key: str, *, recursive: bool = False) -> None: ...


def read_text(store: DataStore, key: str) -> tuple[str, Revision]:
    content, revision = store.read_bytes(key)
    return content.decode("utf-8"), revision


def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision:
    return store.write_bytes(key, content.encode("utf-8"), expected=expected)


def create_text(store: DataStore, key: str, content: str) -> Revision:
    """Store new text at *key*, raising FileExistsError when the key is taken."""
    return store.create_bytes(key, content.encode("utf-8"))


def read_text_or(store: DataStore, key: str, default: str | None = None) -> str | None:
    """Text stored at *key*, or *default* when the key does not exist."""
    try:
        return read_text(store, key)[0]
    except StorageNotFoundError:
        return default


def overwrite_bytes(store: DataStore, key: str, content: bytes) -> Revision:
    """Write *content* over the current value of *key*, guarded by the revision read just before."""
    current = store.stat(key)
    return store.write_bytes(key, content, expected=current.revision if current else None)


def overwrite_text(store: DataStore, key: str, content: str) -> Revision:
    return overwrite_bytes(store, key, content.encode("utf-8"))


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """Normalize a logical key and reject paths outside the storage root."""
    if not isinstance(key, str):
        raise InvalidStorageKey("Storage key must be a string")
    # Backslashes count as separators so `..\\x` can't bypass the traversal check.
    normalized = key.replace("\\", "/").strip()
    if PurePosixPath(normalized).is_absolute():
        raise InvalidStorageKey("Storage key must be relative and cannot traverse directories")
    # A leading slash is rejected above, so only trailing slashes are stripped here.
    normalized = normalized.strip("/")
    if not normalized:
        if allow_empty:
            return ""
        raise InvalidStorageKey("Storage key cannot be empty")
    path = PurePosixPath(normalized)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InvalidStorageKey("Storage key must be relative and cannot traverse directories")
    return path.as_posix()
