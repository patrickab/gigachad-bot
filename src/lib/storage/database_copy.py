"""Copies a PostgreSQL database under a new name on its own server.

- Provides `copy_database` for the live previews that work on real data (contract live-preview-database); consumes the
  client tools `pg_dump` and `pg_restore`, at least as new as the server, on `PATH`
- The dump is piped into the restore: no dump file on disk, and the source is only read
- Tables can be left out: they and all that depend on their rows exist empty, so every foreign key still holds
- The password reaches the tools in their environment, never in argv, and appears in no error
- A failure, or an exception raised into the call, ends both tools and drops the partial database. A process that is
  killed cannot: its partial database stays, and the tools, in its process group, may go on filling it.
  `DROP DATABASE … WITH (FORCE)` removes it and ends them, as they never create a database themselves
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import os
import shutil
import subprocess
import tempfile
from typing import IO

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from config import state_dir

CONNECT_TIMEOUT_SECONDS = 10
# Kept free beside the copy: restoring writes up to `max_wal_size` (1 GiB by default) of log as well.
RESERVE_BYTES = 2 * 1024**3
ERROR_TAIL_BYTES = 1500
# A named table is `schema.table`, or `table` where the search path finds it. The names come back quoted as SQL needs.
NAMED_TABLE = """
SELECT pg_class.oid
FROM pg_class JOIN pg_namespace ON pg_namespace.oid = relnamespace
WHERE relkind IN ('r', 'p') AND nspname NOT IN ('pg_catalog', 'information_schema')
    AND (nspname || '.' || relname = %(name)s OR relname = %(name)s AND pg_table_is_visible(pg_class.oid))
"""
# A table's rows need those of the tables it references. Its partitions and inheriting tables hold rows of its own.
WITH_DEPENDENT_TABLES = """
WITH RECURSIVE dependency (table_id, needed_id) AS (
    SELECT conrelid, confrelid FROM pg_constraint WHERE contype = 'f'
    UNION ALL
    SELECT inhrelid, inhparent FROM pg_inherits
), left_out (id) AS (
    SELECT unnest(%s::oid[])
    UNION
    SELECT table_id FROM left_out JOIN dependency ON needed_id = left_out.id
)
SELECT format('%%I.%%I', nspname, relname)
FROM left_out JOIN pg_class ON pg_class.oid = left_out.id JOIN pg_namespace ON pg_namespace.oid = relnamespace
ORDER BY 1
"""
COPIED_SIZE = """
SELECT current_database(), (pg_database_size(current_database()) - (
    SELECT coalesce(sum(pg_total_relation_size(name::regclass)), 0) FROM unnest(%s::text[]) AS name
))::bigint
"""


class DatabaseCopyError(RuntimeError):
    """A database could not be copied. The message is fit for the user."""


def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None:
    """Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

    - *without_rows* names tables (`table` or `schema.table`) that stay empty in the copy, with every table that
      references one of them by foreign key, directly or through others
    - Blocks until done. `DatabaseCopyError` leaves no database *name*, except when the copy is refused before
      anything is created (unknown table, too little free space, no connection): an earlier one then stays
    """
    try:
        source = make_conninfo(source_url, connect_timeout=CONNECT_TIMEOUT_SECONDS)
    except psycopg.Error:
        # libpq quotes the part it cannot parse, which may be the password.
        raise DatabaseCopyError("The source database's URL is not a valid PostgreSQL connection string") from None
    with _reading(source) as connection:
        left_out_tables = _left_out_tables(connection, without_rows)
        _check_copy_is_possible(connection, name, left_out_tables)
    try:
        _create_empty(source, name)
        _dump_into_restore(source, make_conninfo(source, dbname=name), left_out_tables)
    except BaseException as failure:
        _drop_partial(source, name, failure)
        raise


@contextmanager
def _reading(source: str) -> Iterator[psycopg.Connection]:
    try:
        with psycopg.connect(source) as connection:
            yield connection
    except psycopg.Error as exc:
        raise DatabaseCopyError(f"The source database could not be read: {exc}") from exc


def _left_out_tables(connection: psycopg.Connection, without_rows: Sequence[str]) -> list[str]:
    """The tables of *without_rows* and all that depend on their rows, each as `schema.table`, quoted where needed."""
    found = {name: connection.execute(NAMED_TABLE, {"name": name}).fetchone() for name in without_rows}
    unknown = [name for name, row in found.items() if row is None]
    if unknown:
        raise DatabaseCopyError(f"The source database has no such table to leave out: {', '.join(unknown)}")
    named_ids = [row[0] for row in found.values()]
    return [table for (table,) in connection.execute(WITH_DEPENDENT_TABLES, (named_ids,))]


def _check_copy_is_possible(connection: psycopg.Connection, name: str, left_out_tables: list[str]) -> None:
    """Refuse a copy onto the source itself and one the disk has no room for."""
    source_name, copied_bytes = connection.execute(COPIED_SIZE, (left_out_tables,)).fetchone()
    if name == source_name:
        raise DatabaseCopyError(f"The database {name} cannot be copied onto itself")
    # The server runs on this host and cannot report its free space itself.
    state = state_dir()
    state.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(state).free
    if copied_bytes + RESERVE_BYTES > free_bytes:
        raise DatabaseCopyError(
            f"Not enough free space to copy the database {source_name}: it needs {_gibibytes(copied_bytes)} plus "
            f"{_gibibytes(RESERVE_BYTES)} in reserve, {_gibibytes(free_bytes)} are free"
        )


def _gibibytes(size_bytes: int) -> str:
    return f"{size_bytes / 1024**3:.2f} GiB"


def _create_empty(source: str, name: str) -> None:
    try:
        _drop(source, name)
        with psycopg.connect(source, autocommit=True) as connection:
            # template0: what a server's template1 was given would collide with the same objects in the dump.
            connection.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name)))
    except psycopg.Error as exc:
        raise DatabaseCopyError(f"The database {name} could not be created: {exc}") from exc


def _drop(source: str, name: str) -> None:
    with psycopg.connect(source, autocommit=True) as connection:
        connection.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def _drop_partial(source: str, name: str, failure: BaseException) -> None:
    """Drop *name* after *failure*, which the error names too when the drop fails."""
    try:
        _drop(source, name)
    except psycopg.Error as exc:
        raise DatabaseCopyError(f"{failure}\nIts partial database {name} could not be dropped: {exc}") from failure


def _dump_into_restore(source: str, target: str, left_out_tables: list[str]) -> None:
    """Pipe `pg_dump` of *source* into `pg_restore` to *target*. Neither tool outlives the call."""
    exclusions = [f"--exclude-table-data={table}" for table in left_out_tables]
    dump_argv = ["pg_dump", "--format=custom", "--compress=none", *exclusions, *_connection_arguments(source)]
    restore_argv = ["pg_restore", "--exit-on-error", *_connection_arguments(target)]
    environment = _tool_environment(source)
    tools: list[subprocess.Popen] = []
    with tempfile.TemporaryFile() as dump_errors, tempfile.TemporaryFile() as restore_errors:
        try:
            dump = subprocess.Popen(
                dump_argv, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=dump_errors,
            )
            tools.append(dump)
            # Only the restore may hold the pipe's reading end, else a dump whose restore died would block forever.
            with dump.stdout:
                restore = subprocess.Popen(
                    restore_argv, env=environment, stdin=dump.stdout, stdout=subprocess.DEVNULL, stderr=restore_errors,
                )
            tools.append(restore)
            restore.wait()
            dump.wait()
        except OSError as exc:
            raise DatabaseCopyError(f"The database could not be copied: {exc}") from exc
        finally:
            for tool in tools:
                tool.kill()
                tool.wait()
        failures = [
            f"{tool.args[0]} ended with {tool.returncode}: {_tail(errors)}"
            for tool, errors in ((dump, dump_errors), (restore, restore_errors))
            if tool.returncode != 0
        ]
    if failures:
        raise DatabaseCopyError("\n".join(["The database could not be copied.", *failures]))


def _connection_arguments(conninfo: str) -> list[str]:
    """The tools' connection options for *conninfo*, without its password. They fail instead of asking for one."""
    parameters = conninfo_to_dict(conninfo)
    parameters.pop("password", None)
    return ["--no-password", f"--dbname={make_conninfo(**parameters)}"]


def _tool_environment(conninfo: str) -> dict[str, str]:
    password = conninfo_to_dict(conninfo).get("password")
    return {**os.environ, "PGPASSWORD": str(password)} if password else dict(os.environ)


def _tail(errors: IO[bytes]) -> str:
    """The end of what a tool wrote to its error output."""
    size = errors.seek(0, os.SEEK_END)
    errors.seek(max(0, size - ERROR_TAIL_BYTES))
    return errors.read().decode(errors="replace").strip() or "no output"
