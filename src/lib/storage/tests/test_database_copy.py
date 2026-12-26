"""`copy_database` makes a full copy on the source's server, and a failed one leaves no database and no password.

Every test copies a small source database of its own on the throwaway test server (`POSTGRES_TEST_DATABASE_URL`),
without one they skip. The real `pg_dump` and `pg_restore` run; a dump that dies is a script of that name on `PATH`.
"""

from collections.abc import Iterator
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import pytest

from lib.storage import database_copy
from lib.storage.database_copy import DatabaseCopyError, copy_database
from tests.support.database import database_url_fixture  # noqa: F401

BINARY = bytes(range(256)) * 400
ROWS = [(1, "größe\t\\N\n", BINARY), (2, None, b"")]
# The function finds no table under the empty search path of a restore: loading the rows of `child` fails.
UNRESTORABLE = """
CREATE TABLE parent (id int);
CREATE FUNCTION is_parent(int) RETURNS boolean LANGUAGE plpgsql AS 'BEGIN RETURN EXISTS (SELECT FROM parent WHERE id = $1); END';
CREATE TABLE child (id int CHECK (is_parent(id)));
INSERT INTO parent VALUES (1);
INSERT INTO child VALUES (1);
"""

# `Visit` references `file` through `link`; `note` references only the kept `item`.
REFERENCING = """
CREATE TABLE file (id int PRIMARY KEY);
CREATE TABLE link (id int PRIMARY KEY, file_id int NOT NULL REFERENCES file);
CREATE TABLE "Visit" (link_id int NOT NULL REFERENCES link);
CREATE TABLE note (item_id int NOT NULL REFERENCES item);
INSERT INTO file VALUES (1);
INSERT INTO link VALUES (1, 1);
INSERT INTO "Visit" VALUES (1);
INSERT INTO note VALUES (2);
"""
# One partition of `file`, whose rows are the partitioned table's.
PARTITIONED = """
CREATE TABLE file (id int PRIMARY KEY) PARTITION BY RANGE (id);
CREATE TABLE file_low PARTITION OF file FOR VALUES FROM (0) TO (10);
INSERT INTO file VALUES (1);
"""
FOREIGN_KEYS = """
SELECT conrelid::regclass::text, pg_get_constraintdef(oid), convalidated
FROM pg_constraint WHERE contype = 'f' ORDER BY 1, 2
"""


def _query(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url) as connection:
        return connection.execute(query).fetchall()


def _run(url: str, script: str) -> None:
    with psycopg.connect(url) as connection:
        connection.execute(script)


def _execute(url: str, statement: str, name: str) -> None:
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(sql.SQL(statement).format(sql.Identifier(name)))


def _exists(url: str, name: str) -> bool:
    with psycopg.connect(url) as connection:
        return connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is not None


def _rows(url: str) -> list[tuple]:
    return _query(url, "SELECT id, label, content FROM item ORDER BY id")


@pytest.fixture
def source_url(database_url, tmp_path, monkeypatch) -> Iterator[str]:
    """A database holding `ROWS`, on the test server."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    name = f"gigachad_copy_source_{uuid4().hex[:12]}"
    _execute(database_url, "CREATE DATABASE {}", name)
    url = make_conninfo(database_url, dbname=name)
    with psycopg.connect(url) as connection:
        connection.execute("CREATE TABLE item (id int PRIMARY KEY, label text, content bytea)")
        connection.cursor().executemany("INSERT INTO item VALUES (%s, %s, %s)", ROWS)
    yield url
    _execute(database_url, "DROP DATABASE IF EXISTS {} WITH (FORCE)", name)


@pytest.fixture
def copy_name(database_url) -> Iterator[str]:
    name = f"gigachad_copy_{uuid4().hex[:12]}"
    yield name
    _execute(database_url, "DROP DATABASE IF EXISTS {} WITH (FORCE)", name)


def _replace_pg_dump(tmp_path: Path, monkeypatch, script: str) -> None:
    """Put a shell *script* first on `PATH` as `pg_dump`."""
    executable = tmp_path / "bin" / "pg_dump"
    executable.parent.mkdir()
    executable.write_text(f"#!/bin/sh\n{script}\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{executable.parent}{os.pathsep}{os.environ['PATH']}")


def test_a_copy_holds_the_sources_content_replaces_an_earlier_one_and_leaves_the_source_unchanged(source_url, copy_name):
    _execute(source_url, "CREATE DATABASE {}", copy_name)

    copy_database(source_url, copy_name)

    assert _rows(make_conninfo(source_url, dbname=copy_name)) == ROWS
    assert _rows(source_url) == ROWS


@pytest.mark.parametrize("left_out", ["file", "public.file"])
def test_a_left_out_table_and_all_that_reference_it_are_empty_and_the_rest_is_complete(source_url, copy_name, left_out):
    _run(source_url, REFERENCING)

    copy_database(source_url, copy_name, [left_out])

    copy_url = make_conninfo(source_url, dbname=copy_name)
    for table in ("file", "link", '"Visit"'):
        assert _query(copy_url, f"SELECT * FROM {table}") == []
    assert _query(copy_url, "SELECT item_id FROM note") == [(2,)]
    assert _rows(copy_url) == ROWS
    foreign_keys = _query(copy_url, FOREIGN_KEYS)
    assert len(foreign_keys) == 3
    assert foreign_keys == _query(source_url, FOREIGN_KEYS)


def test_a_partitioned_table_is_left_out_with_its_partitions(source_url, copy_name):
    _run(source_url, PARTITIONED)

    copy_database(source_url, copy_name, ["file"])

    assert _query(make_conninfo(source_url, dbname=copy_name), "SELECT * FROM file") == []


@pytest.mark.parametrize("unknown", ["no_such_table", "other.item", "pg_class", "it*"])
def test_an_unknown_table_raises_naming_it_and_creates_no_database(source_url, copy_name, unknown):
    with pytest.raises(DatabaseCopyError) as raised:
        copy_database(source_url, copy_name, ["item", unknown])

    assert str(raised.value).endswith(f": {unknown}")
    assert not _exists(source_url, copy_name)


def test_a_left_out_table_needs_no_free_space(source_url, copy_name, monkeypatch):
    _run(source_url, "CREATE TABLE file AS SELECT repeat('x', 1000) AS content FROM generate_series(1, 4000)")
    [(source_bytes,)] = _query(source_url, "SELECT pg_database_size(current_database())")
    free_bytes = database_copy.RESERVE_BYTES + source_bytes - 1024**2
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free_bytes))

    with pytest.raises(DatabaseCopyError, match="Not enough free space"):
        copy_database(source_url, copy_name)
    copy_database(source_url, copy_name, ["file"])

    assert _exists(source_url, copy_name)


def test_a_failing_restore_raises_and_leaves_no_database(source_url, copy_name):
    _run(source_url, UNRESTORABLE)

    with pytest.raises(DatabaseCopyError, match="pg_restore ended with 1"):
        copy_database(source_url, copy_name)

    assert not _exists(source_url, copy_name)


def test_a_dump_that_dies_midway_raises_and_leaves_no_database(source_url, copy_name, tmp_path, monkeypatch):
    _replace_pg_dump(tmp_path, monkeypatch, f'{shutil.which("pg_dump")} "$@" | head -c {len(BINARY)}; kill -9 $$')

    with pytest.raises(DatabaseCopyError, match="pg_dump ended with -9"):
        copy_database(source_url, copy_name)

    assert not _exists(source_url, copy_name)


def test_too_little_free_space_raises_with_both_sizes_before_a_database_is_touched(source_url, copy_name, monkeypatch):
    _execute(source_url, "CREATE DATABASE {}", copy_name)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=database_copy.RESERVE_BYTES))

    with pytest.raises(DatabaseCopyError, match=r"it needs 0\.01 GiB plus .* 2\.00 GiB are free"):
        copy_database(source_url, copy_name)

    assert _exists(source_url, copy_name)


def test_a_copy_onto_the_source_is_refused(source_url):
    with pytest.raises(DatabaseCopyError, match="onto itself"):
        copy_database(source_url, conninfo_to_dict(source_url)["dbname"])

    assert _rows(source_url) == ROWS


def test_the_password_is_in_no_error_and_no_argument(source_url, copy_name, tmp_path, monkeypatch):
    password = "s3cret%zz"
    argv_file = tmp_path / "argv"
    _replace_pg_dump(tmp_path, monkeypatch, f'echo "$@" > {argv_file}; echo refused >&2; exit 1')
    source_password = conninfo_to_dict(source_url).get("password")
    errors = []
    for url in (
        source_url,
        make_conninfo(source_url, password=password, host="127.0.0.1", port=1),
        f"postgresql://dev:{password}@127.0.0.1/app",  # `%zz` is no valid escape, libpq quotes it
    ):
        with pytest.raises(DatabaseCopyError) as raised:
            copy_database(url, copy_name)
        errors.append(str(raised.value))

    assert "pg_dump ended with 1: refused" in errors[0]
    assert not any(password in error for error in errors)
    assert "--dbname=" in argv_file.read_text()
    if source_password:
        assert source_password not in argv_file.read_text() + errors[0]
