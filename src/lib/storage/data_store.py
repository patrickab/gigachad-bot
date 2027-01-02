"""The interface of the stores that keep files by key, their errors, and helpers for text, keys and write conflicts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from datetime import datetime

# What a writer derives from a file's content and stores beside it, for listings that do not read the content.
Meta = dict[str, Any]

# Runs of a guarded read-modify-write before it gives up, one per concurrent writer.
GUARDED_ATTEMPTS = 10


class StorageError(RuntimeError):
    """The configured persistent storage could not complete an operation."""


class StorageConflictError(StorageError):
    """A file changed after the caller read the revision it is trying to save."""


def retry_on_conflict[Result](
    operation: Callable[[], Result], give_up_message: str, *, on_conflict: Callable[[], None] | None = None,
) -> Result:
    """Run *operation*, again after each conflict with another writer.

    StorageConflictError with *give_up_message* once that keeps happening. *on_conflict* runs after every conflict.
    """
    for _ in range(GUARDED_ATTEMPTS):
        try:
            return operation()
        except StorageConflictError:
            if on_conflict:
                on_conflict()
    raise StorageConflictError(give_up_message)


class NameTaken(StorageError):
    """Something else already has the name or key an item was to get."""


class StorageNotFoundError(StorageError, FileNotFoundError):
    """No file is stored under the key."""


class InvalidStorageKey(ValueError):
    """The key is empty, absolute or leaves the storage root."""


@dataclass(frozen=True)
class Revision:
    """Names one state of a stored file. Only its store can read the token."""

    token: str


# Expected of a `DataStore` key that must not be stored yet.
ABSENT = Revision("absent")


@dataclass(frozen=True)
class Entry:
    """A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write."""

    key: str
    is_dir: bool
    size: int | None = None
    revision: Revision | None = None
    modified: datetime | None = None


class ByteStore(Protocol):
    """Files by key, in the database or in a workspace directory."""

    def read_bytes(self, key: str) -> tuple[bytes, Revision]: ...
    def apply(self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str]) -> list[Revision]:
        """Write every ``(key, content, expected)`` and delete *deletes*, all or, when one revision is stale, nothing."""
        ...
    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]: ...
    def delete(self, key: str) -> None: ...


class DataStore(ByteStore, Protocol):
    """One user's files by key.

    - A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken
    - Every write replaces the file's meta, or clears it when none is given
    """

    def read_many(self, keys: Iterable[str]) -> dict[str, tuple[bytes, Revision]]:
        """Content and revision of every file among *keys*. Missing keys and directories are left out."""
        ...
    def apply(
        self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str], *,
        meta: Mapping[str, Meta] | None = None, expected_deletes: Mapping[str, Revision] | None = None,
        continued: Mapping[str, Revision] | None = None,
    ) -> list[Revision]:
        """`ByteStore.apply` with the meta of the written keys and the expected revisions of the deleted ones.

        When a write moves a file to an `ABSENT` key, ``continued[key]`` names the revision the file had, so that no later
        state of it gets that revision again.
        """
        ...
    def write_bytes(self, key: str, content: bytes, *, expected: Revision | None = None, meta: Meta | None = None) -> Revision: ...
    def create_bytes(self, key: str, content: bytes) -> Revision:
        """Store a new file at *key*, FileExistsError when the key is taken."""
        ...
    def list_meta(self, prefix: str) -> dict[str, Meta | None]:
        """Meta of every file under *prefix* in listing order, None for a file whose current content has none."""
        ...
    def write_meta(self, entries: Mapping[str, tuple[Meta, str]]) -> None:
        """Store the meta of each ``(meta, sha256)`` if the file's content still has that hash. Its revision stays."""
        ...
    def mkdir(self, key: str) -> None: ...
    def is_file(self, key: str) -> bool: ...
    def is_dir(self, key: str) -> bool: ...
    def exists(self, key: str) -> bool: ...
    def stat(self, key: str) -> Entry | None:
        """The file or directory at *key*, None when there is neither. A key other keys lie below is a directory."""
        ...
    def read_range(self, key: str, start: int, length: int) -> bytes:
        """Up to *length* bytes from offset *start*, without loading the rest."""
        ...
    def sha256(self, key: str) -> str:
        """The file's hash in hex, without loading its content."""
        ...
    def sha256s(self, prefix: str) -> dict[str, str]:
        """`sha256` of every file under *prefix*, by key."""
        ...
    def delete(self, key: str, *, recursive: bool = False) -> None: ...


def read_text(store: DataStore, key: str) -> tuple[str, Revision]:
    content, revision = store.read_bytes(key)
    return content.decode("utf-8"), revision


def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision:
    return store.write_bytes(key, content.encode("utf-8"), expected=expected)


def create_text(store: DataStore, key: str, content: str) -> Revision:
    """Store a new file at *key*, FileExistsError when the key is taken."""
    return store.create_bytes(key, content.encode("utf-8"))


def read_text_or_none(store: DataStore, key: str) -> str | None:
    try:
        return read_text(store, key)[0]
    except StorageNotFoundError:
        return None


def overwrite_bytes(store: DataStore, key: str, content: bytes) -> Revision:
    """Replace whatever *key* holds.

    StorageConflictError when an existing file changes meanwhile; one created meanwhile is overwritten.
    """
    current = store.stat(key)
    return store.write_bytes(key, content, expected=current.revision if current else None)


def overwrite_text(store: DataStore, key: str, content: str) -> Revision:
    return overwrite_bytes(store, key, content.encode("utf-8"))


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """*key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root."""
    if not isinstance(key, str):
        raise InvalidStorageKey("Storage key must be a string")
    # Backslashes count as separators, else `..\\x` would pass the check below.
    normalized = key.replace("\\", "/").strip()
    if PurePosixPath(normalized).is_absolute():
        raise InvalidStorageKey("Storage key must be relative and cannot traverse directories")
    normalized = normalized.strip("/")
    if not normalized:
        if allow_empty:
            return ""
        raise InvalidStorageKey("Storage key cannot be empty")
    path = PurePosixPath(normalized)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InvalidStorageKey("Storage key must be relative and cannot traverse directories")
    return path.as_posix()
