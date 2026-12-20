"""UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.

- pi-host posts each part (`backend.routes.tool_server`); the browser reads a thread's parts (`backend.routes.threads`)
- Stored as the tool produced them, secrets already masked; never transcript items of the engine
- The only reader and writer of `thread_ui_parts`; rows go with their thread (`agent_threads`, `lib.thread_owners`)
- Production runs several backend workers: every added part is a Postgres NOTIFY on `CHANNEL` (payload: the thread
  id), which `changes()` listens to; `backend.routes.threads` relays it to sockets as `ui_parts_changed`
"""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import psycopg
from psycopg.types.json import Jsonb
from pydantic import JsonValue

from lib.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from datetime import datetime

    from psycopg_pool import ConnectionPool

CHANNEL = "thread_ui_parts"


@dataclass(frozen=True)
class UiPart:
    """One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one."""

    call_id: str
    tool: str
    tool_call_id: str | None
    at: datetime
    content: JsonValue


class ThreadUiParts:
    """The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`)."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def add(self, thread_id: str, part: UiPart) -> None:
        """Store the part for the thread; `ThreadNotOwned` when the thread is no registered agent thread."""
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_ui_parts (thread_id, call_id, tool, tool_call_id, at, content)"
                    " VALUES (%s, %s, %s, %s, %s, %s)",
                    (thread_id, part.call_id, part.tool, part.tool_call_id, part.at, Jsonb(part.content)),
                )
                connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, thread_id))
        except psycopg.errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc

    def parts(self, thread_id: str) -> list[UiPart]:
        """The thread's parts, oldest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT call_id, tool, tool_call_id, at, content FROM thread_ui_parts"
                " WHERE thread_id = %s ORDER BY at, seq",
                (thread_id,),
            ).fetchall()
        return [UiPart(*row) for row in rows]

    @asynccontextmanager
    async def changes(self) -> AsyncIterator[AsyncIterator[str]]:
        """Listen on one dedicated connection; yields the ids of threads that got a part, on any worker."""
        async with await psycopg.AsyncConnection.connect(self._pool.conninfo, autocommit=True) as connection:
            await connection.execute(f"LISTEN {CHANNEL}")
            # Closed before the connection: a suspended `notifies()` holds the connection's lock (see `lib.thread_secrets`).
            async with aclosing(connection.notifies()) as notifications:
                yield (notification.payload async for notification in notifications)
