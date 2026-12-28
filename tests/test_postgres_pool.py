"""The process-wide pool replaces terminated connections, stays small in a preview and records what is slow."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import psycopg
from psycopg import sql
from psycopg_pool import PoolTimeout
import pytest

from lib.foundation import perf
from lib.previews.preview_runtime import PreviewConfig, process_environment
from lib.storage import postgres_pool
from tests.support.database import database_url_fixture  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SLOW_SECONDS = 2 * postgres_pool.SLOW_MILLISECONDS / 1000
TRACE = "trace-of-a-request"


@pytest.fixture
def process_pool(database_url: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    monkeypatch.setenv("GIGACHAD_PG_POOL_MIN_SIZE", "2")
    monkeypatch.setattr(postgres_pool, "_postgres_pool", None)
    yield postgres_pool.get_postgres_pool()
    postgres_pool.close_postgres_pool()


def test_query_succeeds_after_every_pooled_backend_is_terminated(process_pool, database_url: str) -> None:
    process_pool.wait()
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )

    with process_pool.connection() as connection:
        assert connection.execute("SELECT 1").fetchone() == (1,)


@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[perf.PerfRecord]]:
    """Records performance under `TRACE`. Calling it stops the recording and answers what was written."""
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path))
    perf.start_recording("backend", "dev")

    def read() -> list[perf.PerfRecord]:
        perf.stop_recording()
        return [json.loads(line) for file in tmp_path.glob("raw/*/*.jsonl") for line in file.read_text().splitlines()]

    with perf.action(TRACE):
        yield read
    perf.stop_recording()


def test_a_slow_statement_is_recorded_without_its_values_and_a_fast_one_is_not(process_pool, recorded) -> None:
    with process_pool.connection() as connection:
        connection.execute("CREATE TEMPORARY TABLE notes (body text)")
        connection.execute("INSERT INTO notes VALUES ('fast')")
        connection.execute("SELECT 'from secret', pg_sleep(%s) FROM notes WHERE body <> %s", (SLOW_SECONDS, "secret"))
        connection.cursor().executemany(
            sql.SQL("UPDATE {} SET body = %s WHERE pg_sleep(%s) IS NOT NULL").format(sql.Identifier("notes")),
            [("secret", SLOW_SECONDS)],
        )

    records = [(entry["area"], entry["name"], entry["outcome"], entry["trace"]) for entry in recorded()]
    assert records == [("db.query", "SELECT notes", "ok", TRACE), ("db.query", "UPDATE notes", "ok", TRACE)]


def test_a_slow_statement_that_fails_is_recorded_as_an_error(process_pool, recorded) -> None:
    with pytest.raises(psycopg.errors.DivisionByZero), process_pool.connection() as connection:
        # `random` keeps the planner from failing on the division before the sleep.
        connection.execute("SELECT pg_sleep(%s), 1 / (random() * 0)::int", (SLOW_SECONDS,))

    assert [(entry["name"], entry["outcome"]) for entry in recorded()] == [("SELECT", "error")]


def test_a_slow_commit_is_recorded(process_pool, recorded) -> None:
    with process_pool.connection() as connection:
        connection.execute("CREATE TABLE slow_to_commit (id int)")
        connection.execute(
            f"CREATE FUNCTION linger() RETURNS trigger LANGUAGE plpgsql AS "
            f"'BEGIN PERFORM pg_sleep({SLOW_SECONDS}); RETURN NULL; END'"
        )
        connection.execute(
            "CREATE CONSTRAINT TRIGGER linger_at_commit AFTER INSERT ON slow_to_commit "
            "DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION linger()"
        )

    with process_pool.connection() as connection, connection.transaction():
        connection.execute("INSERT INTO slow_to_commit VALUES (1)")

    assert [entry["name"] for entry in recorded()] == ["COMMIT"]


def test_waiting_for_a_connection_of_an_exhausted_pool_is_recorded(process_pool, recorded) -> None:
    held = [process_pool.getconn() for _ in range(process_pool.max_size)]
    with pytest.raises(PoolTimeout):
        process_pool.getconn(timeout=SLOW_SECONDS)
    for connection in held:
        process_pool.putconn(connection)

    waits = [(entry["name"], entry["outcome"], entry["trace"]) for entry in recorded() if entry["area"] == "db.wait"]
    assert ("pool", "error", TRACE) in waits


def test_a_previews_backend_keeps_one_connection_and_opens_at_most_three(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task, review, workspace and app slot previews all start their processes with `process_environment`."""
    backend = {"name": "backend", "argv": ["true"], "ready_url": "http://127.0.0.1/"}
    config = PreviewConfig.model_validate({
        "processes": [backend], "url": "http://127.0.0.1/", "env": {"GIGACHAD_DATABASE_URL": "{database_url}"},
    })
    values = {"database_url": database_url, "data_dir": str(tmp_path)}
    for name, value in process_environment(config, values).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(postgres_pool, "_postgres_pool", None)

    pool = postgres_pool.get_postgres_pool()
    try:
        assert (pool.min_size, pool.max_size) == (1, 3)
    finally:
        postgres_pool.close_postgres_pool()
