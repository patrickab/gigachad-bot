"""Which user owns which agent thread: the one authoritative record, the `agent_threads` table.

- Every thread created through gigachad is registered to its creator before its id reaches a browser
- Unknown and foreign threads raise the same `ThreadNotOwned` (HTTP 404), so a thread's existence never leaks
- The engine (`lib.engine`) knows nothing of users; only this module writes `agent_threads`
- Routes reach it through the `owned_thread` dependency in `backend.routes.deps`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg_pool import ConnectionPool


class ThreadNotOwned(LookupError):
    """The user does not own the thread, or no such thread is registered."""


class ThreadOwners:
    """One user's view of thread ownership."""

    def __init__(self, pool: ConnectionPool, user_id: UUID) -> None:
        self._pool = pool
        self._user_id = user_id

    def register(self, thread_id: str) -> None:
        """Record the user as the thread's owner; a no-op when they already own it."""
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                "INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s) ON CONFLICT (thread_id) DO NOTHING",
                (thread_id, self._user_id),
            )
            owner = connection.execute("SELECT user_id FROM agent_threads WHERE thread_id = %s", (thread_id,)).fetchone()
        if owner[0] != self._user_id:
            raise ThreadNotOwned(thread_id)

    def require(self, thread_id: str) -> None:
        """Raise `ThreadNotOwned` unless the user owns the thread."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM agent_threads WHERE thread_id = %s AND user_id = %s", (thread_id, self._user_id)
            ).fetchone()
        if row is None:
            raise ThreadNotOwned(thread_id)

    def owned(self) -> list[str]:
        """Every thread id the user owns, newest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id FROM agent_threads WHERE user_id = %s ORDER BY created_at DESC", (self._user_id,)
            ).fetchall()
        return [row[0] for row in rows]

    def forget(self, thread_id: str) -> None:
        """Drop the user's ownership record after the thread is deleted."""
        with self._pool.connection() as connection:
            connection.execute(
                "DELETE FROM agent_threads WHERE thread_id = %s AND user_id = %s", (thread_id, self._user_id)
            )
