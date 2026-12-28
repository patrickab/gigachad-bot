"""Stores which folders a user mounted as file roots and which they unmounted. File contents never pass through here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

    from lib.storage.changes import UserScope


def all_mounted_folders(pool: ConnectionPool) -> list[str]:
    """The mounted folders of every user as registered, some with `~` for the home directory."""
    with pool.connection() as connection:
        rows = connection.execute("SELECT DISTINCT path FROM vault_roots ORDER BY path").fetchall()
    return [path for (path,) in rows]


class FileRootRepository(Protocol):
    """The folders one user mounted.

    Requests overlap, so a write must change only the folders it names, never replace the whole list.
    """

    def load(self) -> list[str]:
        """The mounted folders as registered, oldest first."""

    def add(self, folder: str) -> None:
        """Register *folder* and forget that the user unmounted it."""

    def add_unless_removed(self, folders: list[str]) -> list[str]:
        """Register *folders* except those the user unmounted, return the newly registered ones."""

    def remove(self, folder: str, registered_as: list[str]) -> None:
        """Delete *registered_as*, the registered spellings of *folder*, and remember it as unmounted if one existed."""


class PostgresFileRootRepository:
    def __init__(self, scope: UserScope) -> None:
        self._scope = scope

    def load(self) -> list[str]:
        with self._scope.connection() as connection:
            rows = connection.execute(
                "SELECT path FROM vault_roots WHERE user_id = %s ORDER BY created_at, path",
                (self._scope.user_id,),
            ).fetchall()
        return [path for (path,) in rows]

    def add(self, folder: str) -> None:
        with self._scope.connection() as connection, connection.transaction():
            connection.execute("DELETE FROM removed_mounts WHERE user_id = %s AND path = %s", (self._scope.user_id, folder))
            self._insert_unless_removed(connection, [folder])

    def add_unless_removed(self, folders: list[str]) -> list[str]:
        with self._scope.connection() as connection, connection.transaction():
            return self._insert_unless_removed(connection, folders)

    def remove(self, folder: str, registered_as: list[str]) -> None:
        with self._scope.connection() as connection, connection.transaction():
            removed = connection.execute(
                "DELETE FROM vault_roots WHERE user_id = %s AND path = ANY(%s::text[]) RETURNING path",
                (self._scope.user_id, registered_as),
            ).fetchall()
            if not removed:
                return
            connection.execute(
                "INSERT INTO removed_mounts (user_id, path) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (self._scope.user_id, folder),
            )
            for (path,) in removed:
                self._scope.record(connection, kind="vault_root", key=path, operation="delete")

    def _insert_unless_removed(self, connection: Connection, folders: list[str]) -> list[str]:
        inserted = connection.execute(
            """
            INSERT INTO vault_roots (user_id, path)
            SELECT %(user_id)s, folder FROM unnest(%(folders)s::text[]) AS folder
            WHERE NOT EXISTS (SELECT 1 FROM removed_mounts WHERE user_id = %(user_id)s AND path = folder)
            ON CONFLICT (user_id, path) DO NOTHING
            RETURNING path
            """,
            {"user_id": self._scope.user_id, "folders": folders},
        ).fetchall()
        paths = [path for (path,) in inserted]
        for path in paths:
            self._scope.record(connection, kind="vault_root", key=path, operation="write")
        return paths
