"""The schema steps a starting backend applies (`lib.storage.db_schema`), against an empty database of each test's own."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
import pytest

from lib.storage import db_schema
from lib.storage.db_schema import upgrade

GATE = "SELECT pg_advisory_xact_lock(1)"
WAITING_BACKENDS = """
SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'
"""


@pytest.fixture
def empty_database_url(worker_database_url: str | None) -> Iterator[str]:
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    name = f"schema_steps_{uuid4().hex}"
    with psycopg.connect(worker_database_url, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            yield make_conninfo(worker_database_url, dbname=name)
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def write_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, str], None]:
    """Writes a step file into the test's own schema folder, which replaces the shipped one."""
    monkeypatch.setattr(db_schema, "SCHEMA_DIRECTORY", tmp_path)

    def write(name: str, sql: str) -> None:
        (tmp_path / name).write_text(sql)

    return write


def _notes(url: str) -> list[str]:
    with psycopg.connect(url) as connection:
        return [text for (text,) in connection.execute("SELECT text FROM notes ORDER BY id")]


def _wait_for_waiting_backends(connection: psycopg.Connection, count: int) -> None:
    deadline = time.monotonic() + 10
    while connection.execute(WAITING_BACKENDS).fetchone()[0] < count:
        assert time.monotonic() < deadline, f"{count} upgrades never waited for a lock"
        time.sleep(0.01)


def test_steps_apply_in_order_and_only_once(empty_database_url: str, write_step: Callable[[str, str], None]):
    write_step("0002_first_note.sql", "INSERT INTO notes (text) VALUES ('second step')")
    write_step("0001_notes.sql", "CREATE TABLE notes (id serial, text text)")

    assert upgrade(empty_database_url) == ["0001_notes.sql", "0002_first_note.sql"]
    write_step("0003_next_note.sql", "INSERT INTO notes (text) VALUES ('third step')")
    assert upgrade(empty_database_url) == ["0003_next_note.sql"]
    assert upgrade(empty_database_url) == []

    assert _notes(empty_database_url) == ["second step", "third step"]


def test_a_failing_step_takes_back_the_steps_before_it(
    empty_database_url: str, write_step: Callable[[str, str], None]
):
    write_step("0001_notes.sql", "CREATE TABLE notes (id serial, text text)")
    upgrade(empty_database_url)
    write_step("0002_note.sql", "INSERT INTO notes (text) VALUES ('kept once')")
    write_step("0003_broken.sql", "INSERT INTO missing VALUES (1)")

    with pytest.raises(psycopg.errors.UndefinedTable):
        upgrade(empty_database_url)
    assert _notes(empty_database_url) == []

    write_step("0003_broken.sql", "INSERT INTO notes (text) VALUES ('repaired')")
    assert upgrade(empty_database_url) == ["0002_note.sql", "0003_broken.sql"]
    assert _notes(empty_database_url) == ["kept once", "repaired"]


def test_two_workers_starting_together_apply_a_step_once(
    empty_database_url: str, write_step: Callable[[str, str], None]
):
    write_step("0001_notes.sql", "CREATE TABLE notes (id serial, text text)")
    upgrade(empty_database_url)
    # The step waits at a gate the test holds, so the second worker starts while the first is inside it
    write_step("0002_note.sql", f"{GATE}; INSERT INTO notes (text) VALUES ('once')")

    with (
        ThreadPoolExecutor(2) as workers,
        psycopg.connect(empty_database_url, autocommit=True) as observer,
        psycopg.connect(empty_database_url) as gate,
    ):
        gate.execute(GATE)
        upgrades = [workers.submit(upgrade, empty_database_url) for _ in range(2)]
        _wait_for_waiting_backends(observer, 2)
        gate.rollback()
        applied = [step for finished in upgrades for step in finished.result(timeout=10)]

    assert applied == ["0002_note.sql"]
    assert _notes(empty_database_url) == ["once"]


def test_an_edited_applied_step_is_refused_before_anything_runs(
    empty_database_url: str, write_step: Callable[[str, str], None]
):
    write_step("0001_notes.sql", "CREATE TABLE notes (id serial, text text)")
    upgrade(empty_database_url)
    write_step("0001_notes.sql", "CREATE TABLE notes (id serial, text text, title text)")
    write_step("0002_note.sql", "INSERT INTO notes (text) VALUES ('never')")

    with pytest.raises(RuntimeError, match=r"0001_notes\.sql"):
        upgrade(empty_database_url)

    assert _notes(empty_database_url) == []
