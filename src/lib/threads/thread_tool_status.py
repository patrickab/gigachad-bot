"""What tool servers tell the user in an agent thread: status lines, which stay until replaced, and passing notices."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from lib.storage.postgres_pool import listen
from lib.threads.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

CHANGES_CHANNEL = "thread_tool_status"
NOTICES_CHANNEL = "thread_tool_notices"
MAX_NOTICE_TEXT_CHARS = 1000
# PostgreSQL limits a NOTIFY payload to 8000 bytes.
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
    thread_id: str
    notice_id: str
    level: NoticeLevel
    text: str
    action: JsonValue  # harness-bridge's `NoticeAction`
    at: datetime


class ThreadToolStatus:
    """Status lines and notices of every thread; whether the user owns the thread is for the caller to check."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def set_line(self, thread_id: str, server: str, key: str, text: str | None, at: datetime) -> None:
        """Replace the line of (*server*, *key*), or remove it for a None *text*; `ThreadNotOwned` when no user owns the thread."""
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
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT server, key, text, at FROM thread_tool_status WHERE thread_id = %s ORDER BY server, key",
                (thread_id,),
            ).fetchall()
        return [StatusLine(*row) for row in rows]

    def announce_notice(self, notice: ToolNotice) -> None:
        """Pass the notice on to whoever follows `notices` now, a long text cut; `ThreadNotOwned` when no user owns the thread."""
        payload = _fitting_payload(notice)
        with self._pool.connection() as connection, connection.transaction():
            _require_thread(connection, notice.thread_id)
            connection.execute("SELECT pg_notify(%s, %s)", (NOTICES_CHANNEL, payload))

    def changes(self) -> AbstractAsyncContextManager[AsyncIterator[str]]:
        """The ids of threads whose lines change from now on, on any backend worker."""
        return listen(self._pool, CHANGES_CHANNEL)

    @asynccontextmanager
    async def notices(self) -> AsyncIterator[AsyncIterator[ToolNotice]]:
        """The notices announced from now on, on any backend worker."""
        async with listen(self._pool, NOTICES_CHANNEL) as payloads:
            yield (_notice_of(payload) async for payload in payloads)


def _require_thread(connection: Connection, thread_id: str) -> None:
    if connection.execute("SELECT 1 FROM agent_threads WHERE thread_id = %s", (thread_id,)).fetchone() is None:
        raise ThreadNotOwned(thread_id)


def _fitting_payload(notice: ToolNotice) -> str:
    """The notice as JSON of at most `MAX_NOTICE_PAYLOAD_BYTES`, its text cut as far as needed."""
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
