"""The PostgreSQL database of the tests that need one, its users and its stores. Without a database these tests skip."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from uuid import UUID, uuid4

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


@pytest.fixture(name="database_url", scope="module")
def database_url_fixture(worker_database_url: str | None) -> str:
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    upgrade(worker_database_url)
    return worker_database_url


@pytest.fixture(name="postgres_pool", scope="module")
def postgres_pool_fixture(database_url: str):
    pool = ConnectionPool(database_url, min_size=1, max_size=4)
    yield pool
    pool.close()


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
