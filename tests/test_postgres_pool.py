"""The process-wide pool replaces connections the server terminated."""

from __future__ import annotations

import psycopg
import pytest

from lib import postgres_pool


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
