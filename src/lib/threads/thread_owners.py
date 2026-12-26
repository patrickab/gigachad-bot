"""Which user owns which agent thread: the one authoritative record, the `agent_threads` table.

- Every thread created through gigachad is registered to its creator before its id reaches a browser
- Unknown and foreign threads raise the same `ThreadNotOwned` (HTTP 404), so a thread's existence never leaks
- The engine (`lib.threads.engine`) knows nothing of users; only this module writes `agent_threads`
- Routes reach it through the `owned_thread` dependency in `backend.routes.deps`
- Side questions (/btw forks, table `thread_side_questions`) and factory agent sessions (table
  `thread_factory_sessions`: imported earlier, or adopted and later found in the factory's record,
  `hide_factory_agents`) are owned like any thread but left out of `listed()`, which feeds every thread list;
  `owned()` still holds them, so ownership checks and reads by id work
- Spares (table `thread_spares`, `lib.threads.spare_threads`) are hidden the same way until a new thread takes one over
- Adopted threads (table `adopted_threads`, contract engine-choice): sessions the Pi engine listed that no user owned,
  registered by `adopt` to the owner login's user; listed like any thread
- Production runs several backend workers: a registration, an adoption, the hiding of a factory agent's thread and
  the archiving of an imported thread (`lib.threads.thread_imports`) each send a Postgres NOTIFY on `CHANGES_CHANNEL`
  (payload: the thread id) in their own
  transaction (`announce_change`); `thread_changes` listens, `backend.thread_feed` relays it to the owner's sockets
- Record of created threads: development and production keep separate databases but share one engine and one Pi
  agent dir, and the Pi engine writes the threads it creates like terminal sessions, so adoption (`lib.threads.factory_sessions`)
  cannot tell another backend's thread from a terminal session by its file. Every registration of a thread the app
  created (`register`, `register_side_question`) appends its id to `created_threads_path()`, one line per id, shared
  by every backend of the host user; adoption skips the ids in it (`created_thread_ids`). `adopt` is never recorded.
  Known gap: a thread created before the record existed, or through a genai-host no backend drove, has no line and is
  adopted like a terminal session
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import TYPE_CHECKING

from config import state_dir
from lib.storage.postgres_pool import listen

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from datetime import datetime
    from pathlib import Path
    from uuid import UUID

    from psycopg import Connection
    from psycopg_pool import ConnectionPool


# NOT EXISTS, not NOT IN: `is_listed` runs per engine event, and NOT IN scans both tables whole each time.
_HIDDEN = (
    " AND NOT EXISTS (SELECT 1 FROM thread_side_questions side WHERE side.thread_id = agent_threads.thread_id)"
    " AND NOT EXISTS (SELECT 1 FROM thread_factory_sessions factory WHERE factory.thread_id = agent_threads.thread_id)"
    " AND NOT EXISTS (SELECT 1 FROM thread_spares spare WHERE spare.thread_id = agent_threads.thread_id)"
)


# What `thread_factory_sessions` says of a session known by the factory's record alone, which names no role or caller.
_RECORDED_AGENT_ROLE = "unknown"
_RECORDED_AGENT_CALLER = ("factory", "agent-threads")

CHANGES_CHANNEL = "agent_threads"
CREATED_THREADS_FILE = "created-threads"
_CREATED_THREADS_FILE_MODE = 0o600


def created_threads_path() -> Path:
    """The record of every thread id a backend of this host created, in the state directory they all share."""
    return state_dir() / CREATED_THREADS_FILE


def created_thread_ids() -> set[str]:
    """The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read."""
    try:
        return set(created_threads_path().read_text().split())
    except FileNotFoundError:
        return set()


def _record_created(thread_id: str) -> None:
    """Append *thread_id* to the record in one `O_APPEND` write, so concurrent backends never interleave lines."""
    path = created_threads_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, _CREATED_THREADS_FILE_MODE)
    try:
        os.write(descriptor, f"{thread_id}\n".encode())
    finally:
        os.close(descriptor)


class ThreadNotOwned(LookupError):
    """The user does not own the thread, or no such thread is registered."""


def announce_change(connection: Connection, thread_id: str) -> None:
    """Tell every worker of the thread's new or changed entry in the lists once *connection*'s transaction commits."""
    connection.execute("SELECT pg_notify(%s, %s)", (CHANGES_CHANNEL, thread_id))


@asynccontextmanager
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]:
    """Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker."""
    async with listen(pool, CHANGES_CHANNEL) as thread_ids:
        yield thread_ids


def owner_of(pool: ConnectionPool, thread_id: str) -> UUID:
    """The user who owns the thread; `ThreadNotOwned` when nobody does."""
    with pool.connection() as connection:
        row = connection.execute("SELECT user_id FROM agent_threads WHERE thread_id = %s", (thread_id,)).fetchone()
    if row is None:
        raise ThreadNotOwned(thread_id)
    return row[0]


def side_questions_among(pool: ConnectionPool, thread_ids: list[str]) -> set[str]:
    """Those of *thread_ids* that are side questions, of any user."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id FROM thread_side_questions WHERE thread_id = ANY(%s)", (thread_ids,)
        ).fetchall()
    return {row[0] for row in rows}


class ThreadOwners:
    """One user's view of thread ownership."""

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
        """Every thread id the user owns, newest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id FROM agent_threads WHERE user_id = %s ORDER BY created_at DESC", (self._user_id,)
            ).fetchall()
        return [row[0] for row in rows]

    def listed(self) -> list[str]:
        """The user's threads that lists show, newest first: every owned thread but side questions and factory sessions."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT thread_id FROM agent_threads WHERE user_id = %s{_HIDDEN} ORDER BY created_at DESC",
                (self._user_id,),
            ).fetchall()
        return [row[0] for row in rows]

    def is_listed(self, thread_id: str) -> bool:
        """Whether the user owns the thread and lists show it (no side question or factory session)."""
        with self._pool.connection() as connection:
            row = connection.execute(
                f"SELECT 1 FROM agent_threads WHERE thread_id = %s AND user_id = %s{_HIDDEN}",
                (thread_id, self._user_id),
            ).fetchone()
        return row is not None

    def is_change_announced(self, thread_id: str) -> bool:
        """Whether a written change of the thread concerns the user's lists: owned and no side question.

        Unlike `is_listed` it holds for a factory agent's session, whose hiding drops it from the lists.
        """
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM agent_threads WHERE thread_id = %s AND user_id = %s"
                " AND NOT EXISTS (SELECT 1 FROM thread_side_questions side WHERE side.thread_id = agent_threads.thread_id)",
                (thread_id, self._user_id),
            ).fetchone()
        return row is not None

    def hide_factory_agents(self, session_files: Mapping[str, Path]) -> int:
        """Leave those of the factory agent sessions the user owns out of lists from now on; the number newly hidden.

        *session_files* maps each session id to its file.
        """
        with self._pool.connection() as connection, connection.transaction():
            hidden = connection.execute(
                "INSERT INTO thread_factory_sessions (thread_id, session_file, role, caller_kind, caller_id)"
                " SELECT thread_id, agent.session_file, %s, %s, %s"
                " FROM unnest(%s::text[], %s::text[]) AS agent(thread_id, session_file)"
                " JOIN agent_threads USING (thread_id) WHERE agent_threads.user_id = %s"
                " ON CONFLICT DO NOTHING RETURNING thread_id",
                (
                    _RECORDED_AGENT_ROLE,
                    *_RECORDED_AGENT_CALLER,
                    list(session_files),
                    [str(path) for path in session_files.values()],
                    self._user_id,
                ),
            ).fetchall()
            for (thread_id,) in hidden:
                announce_change(connection, thread_id)
        return len(hidden)

    def register_side_question(self, thread_id: str, parent_thread_id: str) -> None:
        """Record the user as owner of *thread_id*, a side question of *parent_thread_id* hidden from lists."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)
            connection.execute(
                "INSERT INTO thread_side_questions (thread_id, parent_thread_id) VALUES (%s, %s)"
                " ON CONFLICT (thread_id) DO NOTHING",
                (thread_id, parent_thread_id),
            )

    def register_spare(self, thread_id: str, place: tuple[object, ...]) -> None:
        """Record the user as owner of *thread_id*, a spare (`lib.threads.spare_threads`) hidden from lists until `reveal_spare`."""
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
            connection.execute("UPDATE agent_threads SET created_at = clock_timestamp() WHERE thread_id = %s", (thread_id,))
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
        """When the side question *thread_id* was registered, right after its fork was made; None for any other thread."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT created_at FROM thread_side_questions WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        return None if row is None else row[0]

    def adopt(self, thread_id: str) -> bool:
        """Register the user as owner of the unowned engine session *thread_id* and record the adoption.

        False, recording nothing, when anyone owns the thread already.
        """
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
        """Every registered thread id, of every user: an engine thread's own session file carries its id."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT thread_id FROM agent_threads").fetchall()
        return {row[0] for row in rows}

    def forget(self, thread_id: str) -> None:
        """Drop the user's ownership record after the thread is deleted."""
        with self._pool.connection() as connection:
            connection.execute(
                "DELETE FROM agent_threads WHERE thread_id = %s AND user_id = %s", (thread_id, self._user_id)
            )
