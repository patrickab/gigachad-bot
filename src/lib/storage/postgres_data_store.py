"""The `DataStore` that keeps a user's files in PostgreSQL."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from psycopg.types.json import Jsonb

from lib.storage.changes import UserScope, like_prefix
from lib.storage.data_store import (
    ABSENT,
    Entry,
    Meta,
    Revision,
    StorageConflictError,
    StorageNotFoundError,
    validate_key,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from datetime import datetime

    from psycopg import Connection


class PostgresDataStore:
    """One user's files. Every write and delete is logged for the user's devices."""

    def __init__(self, scope: UserScope) -> None:
        self._scope = scope

    def _entry(self, key: str, is_dir: bool, size: int, version: int, modified: datetime | None = None) -> Entry:
        if is_dir:
            return Entry(key, is_dir=True)
        return Entry(key, is_dir=False, size=size, revision=self.revision(version), modified=modified)

    @staticmethod
    def revision(version: int) -> Revision:
        return Revision(str(version))

    def read_bytes(self, key: str) -> tuple[bytes, Revision]:
        key = validate_key(key)
        with self._scope.connection() as connection:
            # Binary results move bytea as raw bytes instead of hex text, half the size and no decoding.
            row = connection.execute(
                "SELECT content, version FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir",
                (self._scope.user_id, key),
                binary=True,
            ).fetchone()
        if row is None:
            raise StorageNotFoundError(key)
        return bytes(row[0]), self.revision(row[1])

    def read_many(self, keys: Iterable[str]) -> dict[str, tuple[bytes, Revision]]:
        keys = [validate_key(key) for key in keys]
        if not keys:
            return {}
        with self._scope.connection() as connection:
            rows = connection.execute(
                "SELECT key, content, version FROM documents WHERE user_id = %s AND key = ANY(%s) AND NOT is_dir",
                (self._scope.user_id, keys),
                binary=True,
            ).fetchall()
        return {key: (bytes(content), self.revision(version)) for key, content, version in rows}

    def list_meta(self, prefix: str) -> dict[str, Meta | None]:
        prefix = validate_key(prefix, allow_empty=True)
        with self._scope.connection() as connection:
            # Meta carries the version it was written for: some writers leave the column alone, which makes it stale.
            rows = connection.execute(
                """
                SELECT key, CASE WHEN meta -> 'version' = to_jsonb(version) THEN meta - 'version' END
                FROM documents
                WHERE user_id = %s AND key LIKE %s ESCAPE '\\' AND NOT is_dir
                ORDER BY key
                """,
                (self._scope.user_id, like_prefix(prefix)),
            ).fetchall()
        return dict(rows)

    def write_meta(self, entries: Mapping[str, tuple[Meta, str]]) -> None:
        params = [
            (stored, self._scope.user_id, validate_key(key), bytes.fromhex(sha256))
            for key, (meta, sha256) in entries.items()
            if (stored := _jsonb(meta)) is not None
        ]
        if not params:
            return
        # Derived from the content, so no change to log.
        with self._scope.connection() as connection, connection.transaction(), connection.cursor() as cursor:
            cursor.executemany(
                """
                UPDATE documents SET meta = %s::jsonb || jsonb_build_object('version', version)
                WHERE user_id = %s AND key = %s AND NOT is_dir AND sha256 = %s
                """,
                params,
            )

    def _write(
        self, connection: Connection, key: str, content: bytes, expected: Revision | None, meta: Meta | None,
        continued: Revision | None = None,
    ) -> Revision:
        """Write one file as in `apply`, *continued* being the revision of the file that moves to *key*."""
        key = validate_key(key)
        stored = _jsonb(meta)
        # Meta counts only with the version of its content, see `list_meta`.
        if expected is None:
            row = connection.execute(
                """
                INSERT INTO documents (user_id, key, content, is_dir, meta)
                VALUES (%s, %s, %s, false, %s::jsonb || jsonb_build_object('version', 1))
                ON CONFLICT (user_id, key) DO UPDATE
                SET content = EXCLUDED.content, is_dir = false,
                    version = documents.version + 1, updated_at = now(),
                    meta = EXCLUDED.meta || jsonb_build_object('version', documents.version + 1)
                RETURNING version
                """,
                (self._scope.user_id, key, content, stored),
            ).fetchone()
        elif expected == ABSENT:
            first_version = 1 if continued is None else _version(key, continued) + 1
            row = connection.execute(
                """
                INSERT INTO documents (user_id, key, content, is_dir, version, meta)
                VALUES (%s, %s, %s, false, %s, %s::jsonb || jsonb_build_object('version', %s::bigint))
                ON CONFLICT (user_id, key) DO NOTHING
                RETURNING version
                """,
                (self._scope.user_id, key, content, first_version, stored, first_version),
            ).fetchone()
            if row is None:
                raise StorageConflictError(f"{key} was created on another device; reload before saving")
        else:
            row = connection.execute(
                """
                UPDATE documents
                SET content = %s, is_dir = false, version = version + 1, updated_at = now(),
                    meta = %s::jsonb || jsonb_build_object('version', version + 1)
                WHERE user_id = %s AND key = %s AND NOT is_dir AND version = %s
                RETURNING version
                """,
                (content, stored, self._scope.user_id, key, _version(key, expected)),
            ).fetchone()
            if row is None:
                raise StorageConflictError(f"{key} changed on another device; reload before saving")
        version = row[0]
        self._scope.record(connection, kind="document", key=key, operation="write", version=version)
        return self.revision(version)

    def _delete(self, connection: Connection, key: str, recursive: bool, expected: Revision | None = None) -> None:
        key = validate_key(key)
        expected_version = None if expected is None else _version(key, expected)
        if not recursive:
            child = connection.execute(
                "SELECT 1 FROM documents WHERE user_id = %s AND key LIKE %s ESCAPE '\\' LIMIT 1",
                (self._scope.user_id, like_prefix(key)),
            ).fetchone()
            if child is not None:
                raise OSError(f"Directory not empty: {key}")
        # An empty LIKE pattern matches no key.
        deleted = connection.execute(
            "DELETE FROM documents WHERE user_id = %s AND (key = %s OR key LIKE %s ESCAPE '\\')"
            " AND version = COALESCE(%s, version)",
            (self._scope.user_id, key, like_prefix(key) if recursive else "", expected_version),
        )
        if expected is not None and deleted.rowcount == 0:
            raise StorageConflictError(f"{key} changed on another device; reload before deleting")
        self._scope.record(connection, kind="document", key=key, operation="delete")

    def write_bytes(self, key: str, content: bytes, *, expected: Revision | None = None, meta: Meta | None = None) -> Revision:
        with self._scope.connection() as connection, connection.transaction():
            return self._write(connection, key, content, expected, meta)

    def create_bytes(self, key: str, content: bytes) -> Revision:
        key = validate_key(key)
        with self._scope.connection() as connection, connection.transaction():
            # The insert itself decides, so of two creations at once only one succeeds.
            row = connection.execute(
                """
                INSERT INTO documents (user_id, key, content, is_dir) VALUES (%s, %s, %s, false)
                ON CONFLICT (user_id, key) DO NOTHING
                RETURNING version
                """,
                (self._scope.user_id, key, content),
            ).fetchone()
            if row is None:
                raise FileExistsError(key)
            self._scope.record(connection, kind="document", key=key, operation="write", version=row[0])
            return self.revision(row[0])

    def apply(
        self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str], *,
        meta: Mapping[str, Meta] | None = None, expected_deletes: Mapping[str, Revision] | None = None,
        continued: Mapping[str, Revision] | None = None,
    ) -> list[Revision]:
        meta = meta or {}
        expected_deletes = expected_deletes or {}
        continued = continued or {}
        with self._scope.connection() as connection, connection.transaction():
            revisions = [
                self._write(connection, key, content, expected, meta.get(key), continued.get(key))
                for key, content, expected in writes
            ]
            for key in deletes:
                self._delete(connection, key, recursive=False, expected=expected_deletes.get(key))
            return revisions

    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]:
        prefix = validate_key(prefix, allow_empty=True)
        with self._scope.connection() as connection:
            rows = connection.execute(
                """
                SELECT key, is_dir, octet_length(content), version, updated_at
                FROM documents
                WHERE user_id = %s AND key LIKE %s ESCAPE '\\'
                ORDER BY key
                """,
                (self._scope.user_id, like_prefix(prefix)),
            ).fetchall()

        # Directories can be implicit (only descendants stored), so synthesize missing ancestors.
        entries: dict[str, Entry] = {}
        for key, is_dir, size, version, modified in rows:
            parts = PurePosixPath(key).relative_to(prefix).parts
            if recursive:
                for index in range(1, len(parts)):
                    ancestor = PurePosixPath(prefix, *parts[:index]).as_posix()
                    entries.setdefault(ancestor, Entry(ancestor, is_dir=True))
                entries[key] = self._entry(key, is_dir, size, version, modified)
            else:
                child = PurePosixPath(prefix, parts[0]).as_posix()
                if len(parts) == 1:
                    entries[child] = self._entry(child, is_dir, size, version, modified)
                else:
                    entries.setdefault(child, Entry(child, is_dir=True))
        return list(entries.values())

    def is_file(self, key: str) -> bool:
        key = validate_key(key)
        with self._scope.connection() as connection:
            return connection.execute(
                "SELECT EXISTS (SELECT 1 FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir)",
                (self._scope.user_id, key),
            ).fetchone()[0]

    def is_dir(self, key: str) -> bool:
        key = validate_key(key)
        with self._scope.connection() as connection:
            return connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM documents WHERE user_id = %s AND (key = %s AND is_dir OR key LIKE %s ESCAPE '\\')
                )
                """,
                (self._scope.user_id, key, like_prefix(key)),
            ).fetchone()[0]

    def exists(self, key: str) -> bool:
        key = validate_key(key)
        with self._scope.connection() as connection:
            return connection.execute(
                "SELECT EXISTS (SELECT 1 FROM documents WHERE user_id = %s AND (key = %s OR key LIKE %s ESCAPE '\\'))",
                (self._scope.user_id, key, like_prefix(key)),
            ).fetchone()[0]

    def stat(self, key: str) -> Entry | None:
        key = validate_key(key)
        with self._scope.connection() as connection:
            row = connection.execute(
                """
                SELECT key = %s, is_dir, octet_length(content), version, updated_at
                FROM documents
                WHERE user_id = %s AND (key = %s OR key LIKE %s ESCAPE '\\')
                ORDER BY key = %s DESC
                LIMIT 1
                """,
                (key, self._scope.user_id, key, like_prefix(key), key),
            ).fetchone()
        if row is None:
            return None
        exact, is_dir, size, version, modified = row
        if not exact or is_dir:
            return Entry(key, is_dir=True)
        return Entry(key, is_dir=False, size=size, revision=self.revision(version), modified=modified)

    def read_range(self, key: str, start: int, length: int) -> bytes:
        key = validate_key(key)
        with self._scope.connection() as connection:
            row = connection.execute(
                "SELECT substring(content FROM %s FOR %s) FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir",
                (start + 1, length, self._scope.user_id, key),
                binary=True,
            ).fetchone()
        if row is None:
            raise StorageNotFoundError(key)
        return bytes(row[0])

    def sha256(self, key: str) -> str:
        key = validate_key(key)
        with self._scope.connection() as connection:
            row = connection.execute(
                "SELECT encode(sha256, 'hex') FROM documents WHERE user_id = %s AND key = %s AND NOT is_dir",
                (self._scope.user_id, key),
            ).fetchone()
        if row is None:
            raise StorageNotFoundError(key)
        return row[0]

    def sha256s(self, prefix: str) -> dict[str, str]:
        with self._scope.connection() as connection:
            return dict(connection.execute(
                "SELECT key, encode(sha256, 'hex') FROM documents WHERE user_id = %s AND key LIKE %s ESCAPE '\\' AND NOT is_dir",
                (self._scope.user_id, like_prefix(validate_key(prefix, allow_empty=True))),
            ).fetchall())

    def mkdir(self, key: str) -> None:
        key = validate_key(key)
        with self._scope.connection() as connection, connection.transaction():
            row = connection.execute(
                "SELECT is_dir FROM documents WHERE user_id = %s AND key = %s FOR UPDATE", (self._scope.user_id, key)
            ).fetchone()
            if row is not None:
                if not row[0]:
                    raise FileExistsError(key)
                return
            connection.execute(
                "INSERT INTO documents (user_id, key, content, is_dir) VALUES (%s, %s, '', true)",
                (self._scope.user_id, key),
            )
            self._scope.record(connection, kind="document", key=key, operation="write", version=1)

    def delete(self, key: str, *, recursive: bool = False) -> None:
        with self._scope.connection() as connection, connection.transaction():
            self._delete(connection, key, recursive)


def _version(key: str, revision: Revision) -> int:
    """The version *revision* names, StorageConflictError when it names none."""
    try:
        return int(revision.token)
    except ValueError as exc:
        raise StorageConflictError(f"Invalid revision for {key}") from exc


def _jsonb(meta: Meta | None) -> Jsonb | None:
    """*meta* as a jsonb parameter, None when absent or when jsonb would not hand its values back unchanged."""
    # The order of the top-level keys may change: readers pick fields by name.
    if meta is None or not all(isinstance(key, str) and _jsonb_exact(key) and _jsonb_exact(value) for key, value in meta.items()):
        return None
    return Jsonb(meta)


def _jsonb_exact(value: object) -> bool:
    """Whether jsonb hands *value* back as the same Python value with the same key order."""
    # It refuses NUL and lone surrogates, may turn a float into an int and sorts keys, shorter ones first, then by bytes.
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, str):
        return "\x00" not in value and (value.isascii() or _encodes(value))
    if isinstance(value, list):
        return all(_jsonb_exact(item) for item in value)
    if isinstance(value, dict):
        keys = list(value)
        return (
            all(isinstance(key, str) and _jsonb_exact(key) for key in keys)
            and keys == sorted(keys, key=lambda key: (len(key.encode()), key.encode()))
            and all(_jsonb_exact(item) for item in value.values())
        )
    return False


def _encodes(text: str) -> bool:
    # A lone surrogate has no UTF-8 form.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True
