"""The process-wide PostgreSQL connection pool, and listening to a NOTIFY channel on a connection outside it.

- Records slow statements and slow waits for a pooled connection as `db.query` and `db.wait` (`lib.foundation.perf`)
- A record names only the verb and the first table: never add the statement or its values
- COMMIT and the other transaction commands are only reachable through psycopg's private `_exec_command`
- The time of a COPY includes what the caller takes to feed or read it; `cursor.stream` and named cursors are not timed
"""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager, contextmanager
import os
import re
from time import perf_counter
from typing import TYPE_CHECKING, Self, cast

import psycopg
from psycopg import pq, sql
from psycopg_pool import ConnectionPool

from lib.foundation import perf
from lib.storage.db_schema import database_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Iterator

    from psycopg.abc import Params, PQGen, Query, QueryNoTemplate
    from psycopg.pq.abc import PGresult

SLOW_MILLISECONDS = 50
# Removed before the verb and table are read, so that no word of a value is taken for one.
COMMENTS_AND_STRINGS = re.compile(r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|(\$\w*\$).*?\1", re.DOTALL)
VERB = re.compile(r"[A-Za-z]+")
TABLE = re.compile(
    r"\b(?:FROM|JOIN|INTO|UPDATE|TABLE|COPY)\s+(?:ONLY\s+|IF\s+(?:NOT\s+)?EXISTS\s+)?"
    r'(?:"?\w+"?\.)?"?([A-Za-z_]\w*)\b"?(?!\.)',
    re.IGNORECASE,
)

_postgres_pool: ConnectionPool | None = None


def _statement_name(statement: Query) -> str:
    """The verb and the first table of *statement*, e.g. `SELECT documents`; empty for an empty statement."""
    if isinstance(statement, sql.Composable):
        text = statement.as_string()
    elif isinstance(statement, bytes):
        text = statement.decode(errors="replace")
    else:
        text = str(statement)
    code = COMMENTS_AND_STRINGS.sub(" ", text)
    verb = VERB.search(code)
    if verb is None:
        return ""
    table = TABLE.search(code)
    return f"{verb[0].upper()} {table[1]}" if table else verb[0].upper()


@contextmanager
def _record_if_slow(area: str, statement: Query | None = None) -> Iterator[None]:
    """Record the block as *area* when it is slow, named after *statement*, or `pool` without one."""
    started = perf_counter()
    outcome: perf.Outcome = "ok"
    try:
        yield
    except BaseException:
        outcome = "error"
        raise
    finally:
        milliseconds = (perf_counter() - started) * 1000
        if milliseconds >= SLOW_MILLISECONDS:
            name = "pool" if statement is None else _statement_name(statement)
            # The empty statement is the pool's own check, part of the `db.wait` around it.
            if name:
                perf.record(area, name, ms=milliseconds, outcome=outcome)


class _TimedCursor(psycopg.Cursor):
    def execute(
        self, query: Query, params: Params | None = None, *, prepare: bool | None = None, binary: bool | None = None,
    ) -> Self:
        with _record_if_slow("db.query", query):
            # The cast only picks the base class's overload that takes `params`; templates need Python 3.14.
            return super().execute(cast("QueryNoTemplate", query), params, prepare=prepare, binary=binary)

    def executemany(self, query: Query, params_seq: Iterable[Params], *, returning: bool = False) -> None:
        with _record_if_slow("db.query", query):
            super().executemany(query, params_seq, returning=returning)

    @contextmanager
    def copy(
        self, statement: Query, params: Params | None = None, *, writer: psycopg.copy.Writer | None = None,
    ) -> Iterator[psycopg.Copy]:
        with _record_if_slow("db.query", statement), super().copy(statement, params, writer=writer) as copy:
            yield copy


class _TimedConnection(psycopg.Connection):
    def _exec_command(self, command: QueryNoTemplate, result_format: pq.Format = pq.Format.TEXT) -> PQGen[PGresult | None]:
        """Time BEGIN, COMMIT, ROLLBACK and savepoints, which no cursor runs."""
        with _record_if_slow("db.query", command):
            return (yield from super()._exec_command(command, result_format))


class _TimedPool(ConnectionPool):
    def getconn(self, timeout: float | None = None) -> psycopg.Connection:
        with _record_if_slow("db.wait"):
            return super().getconn(timeout)


def get_postgres_pool() -> ConnectionPool:
    """Return the process-wide connection pool for Postgres storage."""
    global _postgres_pool
    if _postgres_pool is None:
        _postgres_pool = _TimedPool(
            database_url(),
            connection_class=_TimedConnection,
            kwargs={"cursor_factory": _TimedCursor},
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
