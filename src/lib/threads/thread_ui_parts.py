"""UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.

- genai-host posts each part (`backend.routes.tool_server`); the browser reads a thread's parts (`backend.routes.threads`)
- Stored as the tool produced them, secrets already masked; never transcript items of the engine
  - Except NUL characters, which jsonb refuses: each is stored as U+FFFD
- The only reader and writer of `thread_ui_parts`; rows go with their thread (`agent_threads`, `lib.threads.thread_owners`)
  - Its column `tool_call_id` is unused, kept so that a rollback still works
- Production runs several backend workers: every added or restored part is a Postgres NOTIFY on `CHANNEL` (payload: the thread
  id), which `changes()` listens to; `backend.thread_feed` relays it to sockets as `ui_parts_changed`
- A part whose content object holds `contextPending: true` (`lib.threads.thread_shell`'s `!` runs) waits for the thread's
  next send: `take_pending_context` clears the mark in one UPDATE, so of several workers only one gets each part
- A plot (`PLOT_TOOL`) is a part `{title, script, figure}`; `parts()` leaves the figure out, since a thread reads all its
  parts at once and on every change, and `figure()` answers it
- A widget (`WIDGET_TOOL`) is one part per version, content `{widget, title, html}`; the newest one counts
- A script error of a shown widget (`WIDGET_ERROR_TOOL`) waits for the next send as well; each is kept once per version
"""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb
from pydantic import JsonValue

from lib.threads.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from psycopg_pool import ConnectionPool

CHANNEL = "thread_ui_parts"
PENDING_CONTEXT_KEY = "contextPending"
WIDGET_TOOL = "show_widget"
PLOT_TOOL = "show_plot"
WIDGET_ERROR_TOOL = "widget_error"
# A page failing in a loop must not fill the agent's context.
MAX_ERRORS_PER_WIDGET_VERSION = 3
MAX_WIDGET_ERROR_LENGTH = 500
_NUL = "\0"
_NUL_REPLACEMENT = "\ufffd"


@dataclass(frozen=True)
class UiPart:
    """One tool call's output for people."""

    call_id: str
    tool: str
    at: datetime
    content: JsonValue


def _without_nul(content: JsonValue) -> JsonValue:
    """The content with every NUL character replaced, in keys too."""
    match content:
        case str():
            return content.replace(_NUL, _NUL_REPLACEMENT)
        case list():
            return [_without_nul(item) for item in content]
        case dict():
            return {key.replace(_NUL, _NUL_REPLACEMENT): _without_nul(value) for key, value in content.items()}
        case _:
            return content


class ThreadUiParts:
    """The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`)."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def add(self, thread_id: str, part: UiPart) -> None:
        """Store the part for the thread; `ThreadNotOwned` when the thread is no registered agent thread."""
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_ui_parts (thread_id, call_id, tool, at, content) VALUES (%s, %s, %s, %s, %s)",
                    (thread_id, part.call_id, part.tool, part.at, Jsonb(_without_nul(part.content))),
                )
                connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, thread_id))
        except psycopg.errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc

    def parts(self, thread_id: str) -> list[UiPart]:
        """The thread's parts, oldest first, plots without their figures."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT call_id, tool, at, CASE WHEN tool = %s THEN content - 'figure' ELSE content END"
                " FROM thread_ui_parts WHERE thread_id = %s ORDER BY at, seq",
                (PLOT_TOOL, thread_id),
            ).fetchall()
        return [UiPart(*row) for row in rows]

    def figure(self, thread_id: str, call_id: str) -> JsonValue:
        """The Plotly figure of a plot the thread's agent showed, None when it has no such plot."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT content->'figure' FROM thread_ui_parts WHERE thread_id = %s AND call_id = %s AND tool = %s",
                (thread_id, call_id, PLOT_TOOL),
            ).fetchone()
        return row[0] if row else None

    def widget(self, thread_id: str, widget_id: str) -> UiPart | None:
        """The newest version of a widget the thread's agent showed, None when it has none."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT call_id, tool, at, content FROM thread_ui_parts"
                " WHERE thread_id = %s AND tool = %s AND content @> %s ORDER BY at DESC, seq DESC LIMIT 1",
                (thread_id, WIDGET_TOOL, Jsonb({"widget": widget_id})),
            ).fetchone()
        return UiPart(*row) if row else None

    def add_widget_error(self, thread_id: str, widget_id: str, message: str) -> bool:
        """Keep a script error of the widget's newest version for the next send; False when known, over the limit or no widget."""
        version = self.widget(thread_id, widget_id)
        if version is None or not isinstance(version.content, dict):
            return False
        text = message[:MAX_WIDGET_ERROR_LENGTH].replace(_NUL, _NUL_REPLACEMENT)  # as stored, to find it in `known`
        with self._pool.connection() as connection:
            known = connection.execute(
                "SELECT content->>'message' FROM thread_ui_parts WHERE thread_id = %s AND tool = %s AND content @> %s",
                (thread_id, WIDGET_ERROR_TOOL, Jsonb({"version": version.call_id})),
            ).fetchall()
        if len(known) >= MAX_ERRORS_PER_WIDGET_VERSION or (text,) in known:
            return False
        content: JsonValue = {
            "widget": widget_id,
            "title": version.content["title"],
            "version": version.call_id,
            "message": text,
            PENDING_CONTEXT_KEY: True,
        }
        self.add(thread_id, UiPart(str(uuid4()), WIDGET_ERROR_TOOL, datetime.now(UTC), content))
        return True

    def take_pending_context(self, thread_id: str) -> list[UiPart]:
        """Clear the thread's pending-context marks and answer those parts, oldest first; each part is taken once."""
        with self._pool.connection() as connection, connection.transaction():
            rows = connection.execute(
                "UPDATE thread_ui_parts SET content = jsonb_set(content, %s, 'false')"
                " WHERE thread_id = %s AND content @> %s"
                " RETURNING at, seq, call_id, tool, content",
                ([PENDING_CONTEXT_KEY], thread_id, Jsonb({PENDING_CONTEXT_KEY: True})),
            ).fetchall()
        oldest_first = sorted(rows, key=lambda row: (row[0], row[1]))
        return [UiPart(call_id, tool, at, content) for at, _, call_id, tool, content in oldest_first]

    def told_context(self, thread_id: str) -> list[UiPart]:
        """The parts that went to the agent with a send, newest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT call_id, tool, at, content FROM thread_ui_parts"
                " WHERE thread_id = %s AND content @> %s AND NOT content @> %s ORDER BY at DESC, seq DESC",
                # A `!!` run is never sent: its `context` is false.
                (thread_id, Jsonb({PENDING_CONTEXT_KEY: False}), Jsonb({"context": False})),
            ).fetchall()
        return [UiPart(*row) for row in rows]

    def restore_pending_context(self, thread_id: str, call_ids: list[str]) -> None:
        """Mark taken parts pending again, for a send that failed or was taken back."""
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                "UPDATE thread_ui_parts SET content = jsonb_set(content, %s, 'true')"
                " WHERE thread_id = %s AND call_id = ANY(%s)",
                ([PENDING_CONTEXT_KEY], thread_id, call_ids),
            )
            connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, thread_id))

    @asynccontextmanager
    async def changes(self) -> AsyncIterator[AsyncIterator[str]]:
        """Listen on one dedicated connection; yields the ids of threads that got a part, on any worker."""
        async with await psycopg.AsyncConnection.connect(self._pool.conninfo, autocommit=True) as connection:
            await connection.execute(f"LISTEN {CHANNEL}")
            # Closed before the connection: a suspended `notifies()` holds the connection's lock (see `lib.threads.thread_secrets`).
            async with aclosing(connection.notifies()) as notifications:
                yield (notification.payload async for notification in notifications)
