"""Which user owns which agent thread, and which owned threads lists hide.

An unknown thread and another user's raise the same `ThreadNotOwned`, so that a thread's existence never leaks. The ids of
created threads are also kept in a file that every backend of this host shares.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import TYPE_CHECKING, NamedTuple

from config import state_dir
from lib.storage.postgres_pool import listen

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from datetime import datetime
    from pathlib import Path
    from uuid import UUID

    from psycopg import Connection
    from psycopg.types.json import Jsonb
    from psycopg_pool import ConnectionPool


# NOT EXISTS, not NOT IN, which scans the tables whole: `is_listed` runs per engine event.
# `thread_factory_sessions` holds factory sessions from before the engine could hide a session; nothing writes it any more.
_HIDDEN = (
    " AND NOT EXISTS (SELECT 1 FROM thread_side_questions side WHERE side.thread_id = agent_threads.thread_id)"
    " AND NOT EXISTS (SELECT 1 FROM thread_factory_sessions factory WHERE factory.thread_id = agent_threads.thread_id)"
    " AND NOT EXISTS (SELECT 1 FROM thread_spares spare WHERE spare.thread_id = agent_threads.thread_id)"
)

CHANGES_CHANNEL = "agent_threads"
CREATED_THREADS_FILE = "created-threads"
_CREATED_THREADS_FILE_MODE = 0o600


def created_threads_path() -> Path:
    """The file with the id of every thread a backend of this host created."""
    return state_dir() / CREATED_THREADS_FILE


def created_thread_ids() -> set[str]:
    """The threads the backends of this host created; `OSError` when their file exists but cannot be read."""
    try:
        return set(created_threads_path().read_text().split())
    except FileNotFoundError:
        return set()


def _record_created(thread_id: str) -> None:
    path = created_threads_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, _CREATED_THREADS_FILE_MODE)
    try:
        # One appending write, so that lines of concurrent backends never interleave.
        os.write(descriptor, f"{thread_id}\n".encode())
    finally:
        os.close(descriptor)


class ThreadNotOwned(LookupError):
    """The user does not own the thread, or no such thread is registered."""


class SparePlace(NamedTuple):
    """What a spare thread was started for, in the order of its columns; '' stands for no branch or agent."""

    cwd: str
    branch: str
    role: str
    agent: str
    model: Jsonb | None


def announce_change(connection: Connection, thread_id: str) -> None:
    """Tell every worker that the thread's entry in the lists changed, once *connection*'s transaction commits."""
    connection.execute("SELECT pg_notify(%s, %s)", (CHANGES_CHANNEL, thread_id))


@asynccontextmanager
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]:
    """Yields the ids given to `announce_change` from now on, of every user and by any worker."""
    async with listen(pool, CHANGES_CHANNEL) as thread_ids:
        yield thread_ids


def owner_of(pool: ConnectionPool, thread_id: str) -> UUID:
    """The user who owns the thread; `ThreadNotOwned` when nobody does."""
    with pool.connection() as connection:
        row = connection.execute("SELECT user_id FROM agent_threads WHERE thread_id = %s", (thread_id,)).fetchone()
    if row is None:
        raise ThreadNotOwned(thread_id)
    return row[0]


def listed_of_everyone(pool: ConnectionPool) -> list[str]:
    """Every user's threads that lists show, newest first."""
    with pool.connection() as connection:
        rows = connection.execute(f"SELECT thread_id FROM agent_threads WHERE true{_HIDDEN} ORDER BY created_at DESC").fetchall()
    return [row[0] for row in rows]


def side_questions_among(pool: ConnectionPool, thread_ids: list[str]) -> set[str]:
    """Those of *thread_ids* that are side questions, of any user."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id FROM thread_side_questions WHERE thread_id = ANY(%s)", (thread_ids,)
        ).fetchall()
    return {row[0] for row in rows}


class ThreadOwners:
    """The threads one user owns."""

    def __init__(self, pool: ConnectionPool, user_id: UUID) -> None:
        self._pool = pool
        self._user_id = user_id

    def register(self, thread_id: str) -> None:
        """Record the user as the thread's owner; a no-op when they already own it."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)

    def _register(self, connection: Connection, thread_id: str) -> None:
        inserted = connection.execute(
            "INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)"
            " ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id",
            (thread_id, self._user_id),
        ).fetchone()
        if inserted is not None:
            _record_created(thread_id)
            announce_change(connection, thread_id)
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
        """Every thread the user owns, newest first, also those that lists hide."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id FROM agent_threads WHERE user_id = %s ORDER BY created_at DESC", (self._user_id,)
            ).fetchall()
        return [row[0] for row in rows]

    def listed(self) -> list[str]:
        """The user's threads that lists show, newest first: all but side questions, spares and factory sessions."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT thread_id FROM agent_threads WHERE user_id = %s{_HIDDEN} ORDER BY created_at DESC",
                (self._user_id,),
            ).fetchall()
        return [row[0] for row in rows]

    def mark_read(self, thread_id: str) -> None:
        """Record that the user reads the thread now; a no-op for a thread they do not own."""
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                "UPDATE agent_threads SET read_at = clock_timestamp() WHERE thread_id = %s AND user_id = %s",
                (thread_id, self._user_id),
            )
            announce_change(connection, thread_id)

    def read_times(self, thread_ids: list[str]) -> dict[str, datetime]:
        """When the user last read each of *thread_ids*, without those they do not own."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id, read_at FROM agent_threads WHERE thread_id = ANY(%s) AND user_id = %s",
                (thread_ids, self._user_id),
            ).fetchall()
        return dict(rows)

    def is_listed(self, thread_id: str) -> bool:
        """Whether the user owns the thread and it is no side question, spare or factory session, which lists hide."""
        with self._pool.connection() as connection:
            row = connection.execute(
                f"SELECT 1 FROM agent_threads WHERE thread_id = %s AND user_id = %s{_HIDDEN}",
                (thread_id, self._user_id),
            ).fetchone()
        return row is not None

    def register_side_question(self, thread_id: str, parent_thread_id: str) -> None:
        """Record the user as owner of *thread_id*, a side question of *parent_thread_id* hidden from lists."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)
            connection.execute(
                "INSERT INTO thread_side_questions (thread_id, parent_thread_id) VALUES (%s, %s)"
                " ON CONFLICT (thread_id) DO NOTHING",
                (thread_id, parent_thread_id),
            )

    def register_spare(self, thread_id: str, place: SparePlace) -> None:
        """Record the user as owner of *thread_id*, a spare hidden from lists until `reveal_spare`."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)
            connection.execute(
                "INSERT INTO thread_spares (thread_id, cwd, branch, role, agent, model) VALUES (%s, %s, %s, %s, %s, %s)",
                (thread_id, *place),
            )

    def reveal_spare(self, thread_id: str) -> None:
        """Make the spare a thread like any other, registered now."""
        with self._pool.connection() as connection, connection.transaction():
            connection.execute("DELETE FROM thread_spares WHERE thread_id = %s", (thread_id,))
            connection.execute(
                "UPDATE agent_threads SET created_at = clock_timestamp(), read_at = clock_timestamp() WHERE thread_id = %s",
                (thread_id,),
            )
            announce_change(connection, thread_id)

    def side_questions(self, parent_thread_id: str) -> list[str]:
        """The user's side questions of *parent_thread_id*, oldest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT side.thread_id FROM thread_side_questions side"
                " JOIN agent_threads owner ON owner.thread_id = side.thread_id"
                " WHERE side.parent_thread_id = %s AND owner.user_id = %s ORDER BY side.created_at",
                (parent_thread_id, self._user_id),
            ).fetchall()
        return [row[0] for row in rows]

    def side_question_created_at(self, thread_id: str) -> datetime | None:
        """When the side question was registered; None for any other thread."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT created_at FROM thread_side_questions WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        return None if row is None else row[0]

    def adopt(self, thread_id: str) -> bool:
        """Make the user the owner of a session nobody owns; False when somebody does."""
        with self._pool.connection() as connection, connection.transaction():
            inserted = connection.execute(
                "INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)"
                " ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id",
                (thread_id, self._user_id),
            ).fetchone()
            if inserted is None:
                return False
            connection.execute("INSERT INTO adopted_threads (thread_id) VALUES (%s)", (thread_id,))
            announce_change(connection, thread_id)
        return True

    def registered(self) -> set[str]:
        """The threads of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT thread_id FROM agent_threads").fetchall()
        return {row[0] for row in rows}

    def forget(self, thread_id: str) -> None:
        """Drop the user's ownership of the thread, and with it all that is recorded about the thread."""
        with self._pool.connection() as connection:
            connection.execute(
                "DELETE FROM agent_threads WHERE thread_id = %s AND user_id = %s", (thread_id, self._user_id)
            )
