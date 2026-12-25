"""Token usage of the user's other hosts: each host copies the others' records, so the usage dashboard counts them all.

- Consumes `lib.usage_report`'s tables and the hosts of `lib.machines`; provides `changes_after` for
  `GET /api/threads/usage/changes` and `start()`/`stop()` for the backend lifespan
- A host asks each other one for the files that changed since the last change it holds (`usage_hosts`), in batches
- Records travel, not sums: `usage_daily` counts a request that sits on several hosts once, by `entry_key`
- A host that is off keeps counting with what it sent last. Only a host's own files are handed out, never copies
- Costs and parsing are the sending host's; days split at the reading host's midnight
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING
from uuid import UUID  # noqa: TC003 - Pydantic resolves it at runtime

import httpx
from pydantic import AwareDatetime, BaseModel, ValidationError

from lib import machines, usage_report

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

PULL_SECONDS = usage_report.REFRESH_SECONDS
_FILES_PER_BATCH = 500
_TIMEOUT_SECONDS = 60


class UsageFile(BaseModel):
    """One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone."""

    path: str
    records: list[tuple[str, AwareDatetime, str, str, str, str, int, int, int, int, int, float, str, float]]


class UsageChanges(BaseModel):
    """The files changed after change `after` up to `change`. `after` is 0 instead of the one asked for when the asking
    host's copy does not continue this feed: it then drops the copy and starts over."""

    feed: UUID
    after: int
    change: int
    is_last: bool
    files: list[UsageFile]


def changes_after(pool: ConnectionPool, feed: UUID | None, after: int) -> UsageChanges:
    """The next batch of this host's own files for a host whose copy reaches change *after* of *feed*."""
    with pool.connection() as connection, connection.transaction():
        # Files and records of one moment
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        [(own_feed,)] = connection.execute("SELECT id FROM usage_feed").fetchall()
        [(newest,)] = connection.execute("SELECT coalesce(max(change), 0) FROM usage_files WHERE host = ''").fetchall()
        if feed != own_feed or after > newest:
            after = 0
        files = connection.execute(
            "SELECT path, change FROM usage_files WHERE host = '' AND change > %s ORDER BY change LIMIT %s",
            (after, _FILES_PER_BATCH),
        ).fetchall()
        records: dict[str, list[tuple]] = {path: [] for path, _ in files}
        for path, *record in connection.execute(
            f"SELECT path, {usage_report.RECORD_COLUMNS} FROM usage_records WHERE host = '' AND path = ANY(%s)", (list(records),)
        ):
            records[path].append(tuple(record))
    change = files[-1][1] if files else after
    return UsageChanges(
        feed=own_feed,
        after=after,
        change=change,
        is_last=change >= newest,
        files=[UsageFile(path=path, records=rows) for path, rows in records.items()],
    )


def _position(pool: ConnectionPool, host: str) -> tuple[UUID | None, int]:
    """The feed and change this host's copy of *host* reaches."""
    with pool.connection() as connection:
        row = connection.execute("SELECT feed, change FROM usage_hosts WHERE host = %s", (host,)).fetchone()
    return row or (None, 0)


def store_changes(pool: ConnectionPool, host: str, position: tuple[UUID | None, int], changes: UsageChanges) -> bool:
    """Take a batch asked for at *position* over; False when another worker moved the copy on meanwhile."""
    with pool.connection() as connection, connection.transaction():
        usage_report.lock(connection)
        row = connection.execute("SELECT feed, change FROM usage_hosts WHERE host = %s", (host,)).fetchone()
        if (row or (None, 0)) != position:
            return False
        is_restart = changes.after != position[1]
        files = {file.path: file.records for file in changes.files}
        usage_report.replace_copies(connection, host, files, is_restart=is_restart)
        connection.execute(
            "INSERT INTO usage_hosts (host, feed, change) VALUES (%s, %s, %s)"
            " ON CONFLICT (host) DO UPDATE SET feed = EXCLUDED.feed, change = EXCLUDED.change",
            (host, changes.feed, changes.change),
        )
    return True


_last_failures: dict[str, str] = {}
"""The message of each host whose last pull failed."""


async def _pull(client: httpx.AsyncClient, pool: ConnectionPool, host: str) -> None:
    """Bring the copy of *host* up to date."""
    try:
        while True:
            position = await asyncio.to_thread(_position, pool, host)
            feed, after = position
            params: dict[str, str | int] = {"after": after}
            if feed is not None:
                params["feed"] = str(feed)
            answer = await client.get(f"https://{host}/api/threads/usage/changes", params=params)
            answer.raise_for_status()
            changes = await asyncio.to_thread(UsageChanges.model_validate_json, answer.content)
            is_level = changes.feed == feed and changes.after == after and not changes.files
            if is_level or not await asyncio.to_thread(store_changes, pool, host, position, changes) or changes.is_last:
                break
    except (httpx.HTTPError, ValidationError) as error:
        message = f"{type(error).__name__}: {error}"
        if _last_failures.get(host) != message:
            log.warning("The usage of %s was not read: %s", host, message)
        _last_failures[host] = message
        return
    _last_failures.pop(host, None)


async def _pull_forever(pool: ConnectionPool) -> None:
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        while True:
            try:
                for host in await machines.other_host_addresses():
                    await _pull(client, pool, host)
            except Exception:
                log.exception("The usage of the other hosts could not be read")
            await asyncio.sleep(PULL_SECONDS)


_tasks: list[asyncio.Task[None]] = []


def start(pool: ConnectionPool) -> None:
    """Follow the other hosts' usage for the backend's lifetime. It only reads from them, so the development backend may too."""
    _tasks.append(asyncio.create_task(_pull_forever(pool), name="usage-sync"))


async def stop() -> None:
    for task in _tasks:
        task.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
