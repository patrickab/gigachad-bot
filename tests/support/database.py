"""The PostgreSQL databases of the tests that need one, their users and stores. Without a database server these tests skip."""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from uuid import UUID, uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool
import pytest

from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.db_schema import upgrade
from lib.storage.postgres_data_store import PostgresDataStore


def create_user(pool: ConnectionPool, login: str | None = None) -> UUID:
    login = login or f"test-{uuid4()}@example.test"
    with pool.connection() as connection, connection.transaction():
        return connection.execute(
            "INSERT INTO users (tailscale_login) VALUES (%s) RETURNING id", (login,)
        ).fetchone()[0]


def create_device(pool: ConnectionPool, user_id: UUID) -> UUID:
    device_id = uuid4()
    with pool.connection() as connection, connection.transaction():
        connection.execute("INSERT INTO devices (id, user_id) VALUES (%s, %s)", (device_id, user_id))
    return device_id


def create_user_and_device(pool: ConnectionPool, login: str = "alice@example.test") -> tuple[UUID, UUID]:
    user_id = create_user(pool, login)
    return user_id, create_device(pool, user_id)


def make_asset_store(pool: ConnectionPool, login: str = "alice@example.test") -> tuple[AssetStore, UUID]:
    """A new user's asset store and the id of their device."""
    user_id, device_id = create_user_and_device(pool, login)
    return AssetStore(UserScope(pool, user_id, device_id)), device_id


def execute_sql(url: str, script: str) -> None:
    with psycopg.connect(url) as connection:
        connection.execute(script)


def query_rows(url: str, query: str | sql.Composed, parameters: tuple = ()) -> list[tuple]:
    with psycopg.connect(url) as connection:
        return connection.execute(query, parameters).fetchall()


def database_exists(server_url: str, name: str) -> bool:
    return bool(query_rows(server_url, "SELECT 1 FROM pg_database WHERE datname = %s", (name,)))


def _execute_on_database(server_url: str, statement: str, name: str) -> None:
    """Run *statement*, whose `{}` stands for the database *name*, outside a transaction."""
    with psycopg.connect(server_url, autocommit=True) as connection:
        connection.execute(sql.SQL(statement).format(sql.Identifier(name)))


def create_database(server_url: str, name: str) -> str:
    """Create an empty database and return its URL."""
    _execute_on_database(server_url, "CREATE DATABASE {}", name)
    return make_conninfo(server_url, dbname=name)


def drop_database(server_url: str, name: str) -> None:
    """Drop the database if it exists, also while it is in use."""
    _execute_on_database(server_url, "DROP DATABASE IF EXISTS {} WITH (FORCE)", name)


@contextmanager
def throwaway_database(server_url: str, prefix: str) -> Iterator[str]:
    """URL of a new empty database named after *prefix*, dropped afterwards."""
    name = f"{prefix}_{uuid4().hex[:12]}"
    url = create_database(server_url, name)
    try:
        yield url
    finally:
        drop_database(server_url, name)


def _required_server_url(worker_database_url: str | None) -> str:
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    return worker_database_url


@pytest.fixture(name="empty_database_url")
def empty_database_url_fixture(worker_database_url: str | None) -> Iterator[str]:
    """A database of the test's own without any table."""
    with throwaway_database(_required_server_url(worker_database_url), "gigachad_empty") as url:
        yield url


@pytest.fixture(name="database_url", scope="module")
def database_url_fixture(worker_database_url: str | None) -> str:
    url = _required_server_url(worker_database_url)
    upgrade(url)
    return url


@pytest.fixture(name="postgres_pool", scope="module")
def postgres_pool_fixture(database_url: str):
    pool = ConnectionPool(database_url, min_size=1, max_size=4)
    yield pool
    pool.close()


@pytest.fixture(name="pool")
def usage_pool_fixture(postgres_pool: ConnectionPool) -> ConnectionPool:
    """`postgres_pool` with the usage tables emptied, which belong to no user."""
    with postgres_pool.connection() as connection:
        connection.execute("TRUNCATE usage_files, usage_records, usage_daily, usage_hosts")
    return postgres_pool


@pytest.fixture(name="clean_database")
def clean_database_fixture(postgres_pool: ConnectionPool) -> None:
    """Empties every table that holds users' data."""
    with postgres_pool.connection() as connection:
        # They all cascade from `users`. A TRUNCATE takes longer for the few rows a test leaves.
        connection.execute("DELETE FROM users")


@pytest.fixture(name="data_store")
def data_store_fixture(postgres_pool: ConnectionPool, clean_database: None) -> PostgresDataStore:
    """A new user's document store in an emptied database."""
    return PostgresDataStore(UserScope(postgres_pool, create_user(postgres_pool)))


@pytest.fixture(name="asset_store")
def asset_store_fixture(postgres_pool: ConnectionPool, clean_database: None) -> AssetStore:
    """alice's asset store in an emptied database."""
    return make_asset_store(postgres_pool)[0]


class CountingConnection:
    """A connection that counts its statements in `statements`, and what reads return in `<table> rows` and `<table> bytes`."""

    def __init__(self, connection, counts):
        self._connection, self._counts = connection, counts

    def execute(self, query, params=None, **kwargs):
        cursor = self._connection.execute(query, params, **kwargs)
        self._counts["statements"] += 1
        result = cursor.pgresult
        if query.lstrip().startswith("SELECT") and result is not None and (table := re.search(r"\bFROM (\w+)", query)):
            self._counts[f"{table[1]} rows"] += result.ntuples
            self._counts[f"{table[1]} bytes"] += sum(
                len(result.get_value(row, column) or b"") for row in range(result.ntuples) for column in range(result.nfields)
            )
        return cursor

    def __getattr__(self, name):
        return getattr(self._connection, name)


@dataclass(frozen=True)
class CountingScope(UserScope):
    """A user scope whose connections are `CountingConnection`s."""

    counts: Counter = field(default_factory=Counter)

    @contextmanager
    def connection(self):
        with self.pool.connection() as connection:
            yield CountingConnection(connection, self.counts)
