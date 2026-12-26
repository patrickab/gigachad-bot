"""The process-wide PostgreSQL connection pool, and listening to a NOTIFY channel on a connection outside it."""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
import os
from typing import TYPE_CHECKING

import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from lib.storage.db_schema import database_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_postgres_pool: ConnectionPool | None = None


def get_postgres_pool() -> ConnectionPool:
    """Return the process-wide connection pool for Postgres storage."""
    global _postgres_pool
    if _postgres_pool is None:
        _postgres_pool = ConnectionPool(
            database_url(),
            # A few warm connections let a page load's burst of requests start without opening connections one by one.
            min_size=int(os.environ.get("GIGACHAD_PG_POOL_MIN_SIZE", "4")),
            max_size=int(os.environ.get("GIGACHAD_PG_POOL_MAX_SIZE", "10")),
            # A server-closed connection (dropped database, restart) is replaced instead of failing the request.
            check=ConnectionPool.check_connection,
        )
    return _postgres_pool


def close_postgres_pool() -> None:
    """Release database connections during backend shutdown."""
    global _postgres_pool
    if _postgres_pool is not None:
        _postgres_pool.close()
        _postgres_pool = None


@asynccontextmanager
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]:
    """Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on."""
    assert isinstance(pool.conninfo, str), "the app's pools are opened with a connection string"
    async with await psycopg.AsyncConnection.connect(pool.conninfo, autocommit=True) as connection:
        await connection.execute(sql.SQL("LISTEN {}").format(sql.Identifier(channel)))
        # Closed before the connection: a suspended `notifies()` holds the connection's lock (see `lib.threads.thread_secrets`).
        async with aclosing(connection.notifies()) as notifications:
            yield (notification.payload async for notification in notifications)
