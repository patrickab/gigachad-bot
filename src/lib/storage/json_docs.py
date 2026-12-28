"""Reads and writes JSON documents in a `DataStore`."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

from lib.foundation.json_io import dump_json, load_json
from lib.storage.data_store import DataStore, Entry, Meta, Revision, StorageNotFoundError, overwrite_bytes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

JsonValue = dict[str, Any] | list[Any]


class JsonDocs:
    def __init__(self, store: DataStore) -> None:
        self._store = store

    def read(self, key: str, default: object = None) -> Any:  # noqa: ANN401 - untyped until the caller checks it
        """The JSON at *key*, *default* when it is missing or malformed."""
        try:
            content, _ = self._store.read_bytes(key)
            return load_json(content)
        except StorageNotFoundError:
            return default
        except ValueError:
            return default

    def read_many(self, keys: Iterable[str], default: object = None) -> dict[str, Any]:
        """The JSON at each of *keys*, *default* for a missing or malformed one."""
        keys = list(keys)
        stored = self._store.read_many(keys)
        return {key: _parse(stored[key][0], default) if key in stored else default for key in keys}

    def list_meta(
        self, prefix: str, select: Callable[[str], bool], derive: Callable[[Any], Meta | None], *, require: Sequence[str] = ()
    ) -> dict[str, Meta | None]:
        """Meta of each file under *prefix* whose key *select* accepts, in listing order.

        Meta that is missing or lacks a field of *require* is made from the content by *derive* and stored.
        """
        found = {key: meta for key, meta in self._store.list_meta(prefix).items() if select(key)}
        missing = [key for key, meta in found.items() if meta is None or any(name not in meta for name in require)]
        if not missing:
            return found
        found.update(dict.fromkeys(missing))
        derived: dict[str, tuple[Meta, str]] = {}
        for key, (content, _) in self._store.read_many(missing).items():
            meta = found[key] = derive(_parse(content, None))
            if meta is not None:
                derived[key] = (meta, hashlib.sha256(content).hexdigest())
        self._store.write_meta(derived)
        return found

    def read_with_revision(self, key: str) -> tuple[Any, Revision]:
        """The JSON at *key* and its revision. StorageNotFoundError when missing, ValueError when malformed."""
        content, revision = self._store.read_bytes(key)
        return load_json(content), revision

    def write(self, key: str, data: JsonValue, *, expected: Revision | None = None, meta: Meta | None = None) -> Revision:
        return self._store.write_bytes(key, dump_json(data), expected=expected, meta=meta)

    def overwrite(self, key: str, data: JsonValue) -> Revision:
        """Replace whatever *key* holds.

        StorageConflictError when an existing file changes meanwhile; one created meanwhile is overwritten.
        """
        return overwrite_bytes(self._store, key, dump_json(data))

    def apply(
        self, writes: Iterable[tuple[str, JsonValue]], deletes: Sequence[str] = (), *,
        meta: Mapping[str, Meta] | None = None, expected: Mapping[str, Revision] | None = None,
        continued: Mapping[str, Revision] | None = None,
    ) -> list[Revision]:
        """Write and delete several documents, all or, when one of the *expected* revisions is stale, nothing.

        A key without an expected revision is written or deleted whatever it holds. *continued* is that of `DataStore.apply`.
        """
        expected = expected or {}
        expected_deletes = {key: expected[key] for key in deletes if key in expected}
        guarded_writes = [(key, dump_json(data), expected.get(key)) for key, data in writes]
        return self._store.apply(
            guarded_writes, list(deletes), meta=meta, expected_deletes=expected_deletes, continued=continued
        )

    def mkdir(self, key: str) -> None:
        self._store.mkdir(key)

    def is_dir(self, key: str) -> bool:
        return self._store.is_dir(key)

    def exists(self, key: str) -> bool:
        return self._store.exists(key)

    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]:
        return self._store.list(prefix, recursive=recursive)

    def delete(self, key: str, *, recursive: bool = False) -> None:
        self._store.delete(key, recursive=recursive)


def _parse(content: bytes, default: object) -> Any:  # noqa: ANN401 - untyped until the caller checks it
    try:
        return load_json(content)
    except ValueError:
        return default
