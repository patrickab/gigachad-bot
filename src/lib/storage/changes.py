"""The log of each user's changes, numbered in the order they become visible, from which devices sync."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from uuid import UUID

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

# Every committed change is announced here, by `publish_change` and `UserScope.announce`.
CHANNEL = "gigachad_changes"
EVENT_KEYS = ("seq", "resource_kind", "resource_key", "version", "operation", "device_id", "moved_to")


def like_prefix(key: str) -> str:
    """The LIKE pattern (escape character backslash) of all keys below *key*. An empty *key* matches everything."""
    escaped = key.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}/%" if escaped else "%"


@dataclass(frozen=True)
class UserScope:
    """The user, and the device (one loaded page) they act from, that database access is limited to."""

    pool: ConnectionPool
    user_id: UUID
    device_id: UUID | None = None

    def connection(self) -> AbstractContextManager[Connection]:
        return self.pool.connection()

    def record(
        self, connection: Connection, *, kind: str, key: str, operation: str, version: int | None = None, moved_to: str | None = None,
    ) -> None:
        """Log a change in the transaction that makes it, which may record changes of one user only.

        *version* is None when the database holds no content at *key* afterwards, *moved_to* where a renamed resource now lives.
        """
        # The commit locks the user's numbering, so transactions over several users would deadlock. Only then does the row
        # get its final `seq` (trigger `publish_change`): never return the one of this insert.
        # A row another transaction holds is left for the resource's next write instead of waited for.
        connection.execute(
            """
            WITH superseded AS (
                SELECT seq FROM changes
                WHERE user_id = %(user_id)s AND resource_kind = %(kind)s AND resource_key = %(key)s
                FOR UPDATE SKIP LOCKED
            ), pruned AS (
                DELETE FROM changes WHERE seq IN (SELECT seq FROM superseded)
            )
            INSERT INTO changes (user_id, resource_kind, resource_key, version, operation, device_id, moved_to)
            VALUES (%(user_id)s, %(kind)s, %(key)s, %(version)s, %(operation)s, %(device_id)s, %(moved_to)s)
            """,
            {"user_id": self.user_id, "kind": kind, "key": key, "version": version, "operation": operation,
             "device_id": self.device_id, "moved_to": moved_to},
        )


    def announce(self, connection: Connection, *, kind: str, key: str) -> None:
        """Tell every backend worker about a change that devices do not sync, once the transaction commits."""
        # `seq` 0 is below every cursor, so the sync streams pass over it.
        event = {"user_id": str(self.user_id), "seq": 0, "resource_kind": kind, "resource_key": key}
        connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, json.dumps(event)))


def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]:
    """The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`."""
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT seq, resource_kind, resource_key, version, operation, device_id, moved_to FROM (
                SELECT DISTINCT ON (resource_kind, resource_key)
                    seq, resource_kind, resource_key, version, operation, device_id, moved_to
                FROM changes
                WHERE user_id = %s AND seq > %s
                ORDER BY resource_kind, resource_key, seq DESC
            ) latest
            ORDER BY seq
            """,
            (user_id, since),
        ).fetchall()
    return [dict(zip(EVENT_KEYS, row, strict=True)) for row in rows]


def head_cursor(pool: ConnectionPool, user_id: UUID) -> int:
    """The user's highest sequence number, 0 before their first change."""
    with pool.connection() as connection:
        return connection.execute("SELECT coalesce(max(seq), 0) FROM changes WHERE user_id = %s", (user_id,)).fetchone()[0]
