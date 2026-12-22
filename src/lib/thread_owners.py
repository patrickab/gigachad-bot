"""Which user owns which agent thread: the one authoritative record, the `agent_threads` table.

- Every thread created through gigachad is registered to its creator before its id reaches a browser
- Unknown and foreign threads raise the same `ThreadNotOwned` (HTTP 404), so a thread's existence never leaks
- The engine (`lib.engine`) knows nothing of users; only this module writes `agent_threads`
- Routes reach it through the `owned_thread` dependency in `backend.routes.deps`
- Side questions (/btw forks, table `thread_side_questions`) and imported factory agent sessions (table
  `thread_factory_sessions`) are owned like any thread but left out of `listed()`, which feeds every thread list;
  `owned()` still holds them, so ownership checks and reads by id work
- Adopted threads (table `adopted_threads`, contract engine-choice): sessions the Pi engine listed that no user owned,
  registered by `adopt` to the owner login's user; listed like any thread. `adopted()` lets the t3 import rules treat
  their files as terminal sessions again
- Record of created threads: development and production keep separate databases but share one engine and one Pi
  agent dir, and the Pi engine writes the threads it creates like terminal sessions, so adoption (`lib.factory_sessions`)
  cannot tell another backend's thread from a terminal session by its file. Every registration of a thread the app
  created (`register`, `register_side_question`, `mark_factory_session`) appends its id to `created_threads_path()`,
  one line per id, shared by every backend of the host user; adoption skips the ids in it (`created_thread_ids`).
  Never recorded: `adopt`, and `register_import`, because an import copy on t3 carries the terminal session's own id,
  which Pi must still adopt after a switch. Known gap: a thread created before the record existed, or through a
  pi-host no backend drove, has no line and is adopted like a terminal session
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg import Connection
    from psycopg_pool import ConnectionPool


_HIDDEN = (
    " AND thread_id NOT IN (SELECT thread_id FROM thread_side_questions)"
    " AND thread_id NOT IN (SELECT thread_id FROM thread_factory_sessions)"
)


CREATED_THREADS_FILE = "created-threads"
_CREATED_THREADS_FILE_MODE = 0o600


def created_threads_path() -> Path:
    """The record of every thread id a backend of this host created, in the state directory they all share."""
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "gigachad-bot" / CREATED_THREADS_FILE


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


class ThreadOwners:
    """One user's view of thread ownership."""

    def __init__(self, pool: ConnectionPool, user_id: UUID) -> None:
        self._pool = pool
        self._user_id = user_id

    def register(self, thread_id: str) -> None:
        """Record the user as the thread's owner; a no-op when they already own it."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)

    def register_import(self, thread_id: str) -> None:
        """Like `register` for the thread of an imported session file, whose id is not recorded as created by the app."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id, is_recorded=False)

    def _register(self, connection: Connection, thread_id: str, *, is_recorded: bool = True) -> None:
        inserted = connection.execute(
            "INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)"
            " ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id",
            (thread_id, self._user_id),
        ).fetchone()
        if inserted is not None and is_recorded:
            _record_created(thread_id)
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

    def register_side_question(self, thread_id: str, parent_thread_id: str) -> None:
        """Record the user as owner of *thread_id*, a side question of *parent_thread_id* hidden from lists."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)
            connection.execute(
                "INSERT INTO thread_side_questions (thread_id, parent_thread_id) VALUES (%s, %s)"
                " ON CONFLICT (thread_id) DO NOTHING",
                (thread_id, parent_thread_id),
            )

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

    def mark_factory_session(self, thread_id: str, session_file: str, role: str, caller_kind: str, caller_id: str) -> None:
        """Hide the user's *thread_id* from lists as the import of factory agent session *session_file*."""
        with self._pool.connection() as connection, connection.transaction():
            self._register(connection, thread_id)
            connection.execute(
                "INSERT INTO thread_factory_sessions (thread_id, session_file, role, caller_kind, caller_id)"
                " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (thread_id) DO NOTHING",
                (thread_id, session_file, role, caller_kind, caller_id),
            )

    def factory_session_files(self) -> set[str]:
        """Every factory session file already imported, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT session_file FROM thread_factory_sessions").fetchall()
        return {row[0] for row in rows}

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
        return True

    def adopted(self) -> set[str]:
        """Every adopted thread id, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT thread_id FROM adopted_threads").fetchall()
        return {row[0] for row in rows}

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
