"""The process-wide pool replaces connections the server terminated and stays small in a preview."""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
import pytest

from lib.previews.preview_runtime import PreviewConfig, process_environment
from lib.storage import postgres_pool
from tests.support.database import database_url_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path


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
