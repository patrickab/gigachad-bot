"""Tool-server status lines and notices of agent threads (contract thread-features-seams, "Backend HTTP").

- genai-host posts tool servers' `status` and `notice` items (`backend.routes.tool_server`); the browser reads a thread's
  lines (`backend.routes.threads`)
- A status line is the latest text per (thread, server, key); a null text removes it. Notices are never stored
- The only reader and writer of `thread_tool_status`; rows go with their thread (`agent_threads`, `lib.thread_owners`)
- Production runs several backend workers: every line change is a Postgres NOTIFY on `CHANGES_CHANNEL` (payload: the
  thread id), every notice one on `NOTICES_CHANNEL` (payload: the notice as JSON); `changes()` and `notices()` listen,
  `backend.routes.threads` relays them to sockets as `tool_status_changed` and `tool_notice`
- NOTIFY payloads are limited to 8000 bytes: a notice's text is cut to `MAX_NOTICE_TEXT_CHARS`, then further until the
  UTF-8 payload fits `MAX_NOTICE_PAYLOAD_BYTES`; a notice too large with no text at all raises `ValueError`
"""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from typing import TYPE_CHECKING, Literal

import psycopg
from pydantic import JsonValue

from lib.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from psycopg_pool import ConnectionPool

CHANGES_CHANNEL = "thread_tool_status"
NOTICES_CHANNEL = "thread_tool_notices"
MAX_NOTICE_TEXT_CHARS = 1000
MAX_NOTICE_PAYLOAD_BYTES = 7900

NoticeLevel = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class StatusLine:
    server: str
    key: str
    text: str
    at: datetime


@dataclass(frozen=True)
class ToolNotice:
    """A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`."""

    thread_id: str
    notice_id: str
    level: NoticeLevel
    text: str
    action: JsonValue
    at: datetime


class ThreadToolStatus:
    """Every thread's tool-server status lines and notices; callers check thread ownership themselves."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def set_line(self, thread_id: str, server: str, key: str, text: str | None, at: datetime) -> None:
        """Replace the line of (*server*, *key*), or remove it for a None *text*; `ThreadNotOwned` for no agent thread."""
        with self._pool.connection() as connection, connection.transaction():
            _require_thread(connection, thread_id)
            if text is None:
                connection.execute(
                    "DELETE FROM thread_tool_status WHERE thread_id = %s AND server = %s AND key = %s",
                    (thread_id, server, key),
                )
            else:
                connection.execute(
                    "INSERT INTO thread_tool_status (thread_id, server, key, text, at) VALUES (%s, %s, %s, %s, %s)"
                    " ON CONFLICT (thread_id, server, key) DO UPDATE SET text = excluded.text, at = excluded.at",
                    (thread_id, server, key, text, at),
                )
            connection.execute("SELECT pg_notify(%s, %s)", (CHANGES_CHANNEL, thread_id))

    def lines(self, thread_id: str) -> list[StatusLine]:
        """The thread's lines set now, by server and key."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT server, key, text, at FROM thread_tool_status WHERE thread_id = %s ORDER BY server, key",
                (thread_id,),
            ).fetchall()
        return [StatusLine(*row) for row in rows]

    def announce_notice(self, notice: ToolNotice) -> None:
        """Tell every worker of the notice without storing it; `ThreadNotOwned` for no agent thread."""
        payload = _fitting_payload(notice)
        with self._pool.connection() as connection, connection.transaction():
            _require_thread(connection, notice.thread_id)
            connection.execute("SELECT pg_notify(%s, %s)", (NOTICES_CHANNEL, payload))

    @asynccontextmanager
    async def changes(self) -> AsyncIterator[AsyncIterator[str]]:
        """Listen on one dedicated connection; yields the ids of threads whose lines changed, on any worker."""
        async with _listen(self._pool, CHANGES_CHANNEL) as payloads:
            yield payloads

    @asynccontextmanager
    async def notices(self) -> AsyncIterator[AsyncIterator[ToolNotice]]:
        """Listen on one dedicated connection; yields the notices announced on any worker."""
        async with _listen(self._pool, NOTICES_CHANNEL) as payloads:
            yield (_notice_of(payload) async for payload in payloads)


def _require_thread(connection: psycopg.Connection, thread_id: str) -> None:
    if connection.execute("SELECT 1 FROM agent_threads WHERE thread_id = %s", (thread_id,)).fetchone() is None:
        raise ThreadNotOwned(thread_id)


def _fitting_payload(notice: ToolNotice) -> str:
    """The notice as JSON within `MAX_NOTICE_PAYLOAD_BYTES`, its text cut as far as needed."""
    text = notice.text[:MAX_NOTICE_TEXT_CHARS]
    while True:
        payload = json.dumps({**asdict(notice), "text": text}, default=datetime.isoformat, ensure_ascii=False)
        if len(payload.encode()) <= MAX_NOTICE_PAYLOAD_BYTES:
            return payload
        if not text:
            raise ValueError(f"notice {notice.notice_id} exceeds {MAX_NOTICE_PAYLOAD_BYTES} bytes without its text")
        text = text[: len(text) // 2]


def _notice_of(payload: str) -> ToolNotice:
    fields = json.loads(payload)
    return ToolNotice(**{**fields, "at": datetime.fromisoformat(fields["at"])})


@asynccontextmanager
async def _listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]:
    async with await psycopg.AsyncConnection.connect(pool.conninfo, autocommit=True) as connection:
        await connection.execute(f"LISTEN {channel}")
        # Closed before the connection: a suspended `notifies()` holds the connection's lock (see `lib.thread_secrets`).
        async with aclosing(connection.notifies()) as notifications:
            yield (notification.payload async for notification in notifications)
