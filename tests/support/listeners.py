"""The database connections that listen to a NOTIFY channel through `lib.storage.postgres_pool.listen`."""

import asyncio

from psycopg_pool import ConnectionPool

LISTENERS = "FROM pg_stat_activity WHERE datname = current_database() AND query = %s"
WAIT_SECONDS = 20
POLL_SECONDS = 0.02


def _listen_query(channel: str) -> str:
    return f'LISTEN "{channel}"'


def _listener_count(pool: ConnectionPool, channel: str) -> int:
    with pool.connection() as connection:
        return connection.execute(f"SELECT count(*) {LISTENERS}", (_listen_query(channel),)).fetchone()[0]


async def wait_until_listening(pool: ConnectionPool, channel: str) -> None:
    """Return once a connection listens to *channel*, `TimeoutError` when none does: what is sent before is lost."""
    async with asyncio.timeout(WAIT_SECONDS):
        while not await asyncio.to_thread(_listener_count, pool, channel):
            await asyncio.sleep(POLL_SECONDS)


async def terminate_listeners(pool: ConnectionPool, channel: str) -> None:
    """Cut every connection that listens to *channel* and return once they are gone."""
    with pool.connection() as connection:
        connection.execute(f"SELECT pg_terminate_backend(pid) {LISTENERS}", (_listen_query(channel),))
    async with asyncio.timeout(WAIT_SECONDS):
        while await asyncio.to_thread(_listener_count, pool, channel):
            await asyncio.sleep(POLL_SECONDS)
