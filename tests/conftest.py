"""Fixtures and helpers of the whole suite, kept to the few app modules most tests need.

- pytest loads this file for every test, so the import graph that picks the tests a change affects (`affected-tests` of
  repo-map) counts every module it reaches as reaching all of them
- An import inside a function counts as well, and so does a re-export
- Other shared helpers and fixtures live in `tests/support/`, imported by the tests that use them
"""

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import fcntl
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import time
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg_pool import ConnectionPool
import pytest

from lib import engine, repository_index
from lib.asset_store import AssetStore
from lib.changes import UserScope
from lib.db_schema import upgrade
from lib.postgres_data_store import PostgresDataStore
from lib.process_owner import OWNER_VARIABLE, reap_orphans
from tests.support.repositories import MemoryRepositoryStore

SRC = Path(__file__).resolve().parents[1] / "src"
requires_proc = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="reads processes from /proc (Linux)")


@pytest.hookimpl(wrapper=True)
def pytest_collection() -> Iterator[None]:
    """Collect without the garbage collector, and keep what stays loaded out of its later runs.

    Collecting only adds modules and test items that live to the end, yet each collector run visits all of them. That is
    a quarter of the CPU time of collecting, in every xdist worker.
    """
    gc.disable()
    try:
        return (yield)
    finally:
        gc.freeze()
        gc.enable()


@pytest.fixture(autouse=True)
def repository_store() -> Iterator[MemoryRepositoryStore]:
    """Pi's start folders in memory, so route tests never need the database for them."""
    store = MemoryRepositoryStore()
    repository_index.use(store)
    yield store
    repository_index.use(None)


@pytest.fixture(autouse=True)
def idle_all_threads_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """An all-threads engine stream that stays silent, so no thread socket's summary watch reaches genai-host."""

    async def silent_events() -> AsyncIterator[engine.Event]:
        await asyncio.Event().wait()
        yield {}

    async def open_silent_events(cursor: engine.Cursor | None = None) -> AsyncIterator[engine.Event]:
        return silent_events()

    monkeypatch.setattr(engine, "open_all_events", open_silent_events)


@pytest.fixture
def scratch_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One folder for all scratch folders of a test: `mktemp` lists every folder made before to number the next one."""
    return tmp_path_factory.mktemp("scratch")


@pytest.fixture(autouse=True)
def scratch_state_home(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch state home, so registering threads never appends to the real record of created threads."""
    state_home = scratch_root / "state-home"
    state_home.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    return state_home


@pytest.fixture(autouse=True)
def scratch_pi_agent_dir(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync)."""
    agent_dir = scratch_root / "pi-agent"
    agent_dir.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    return agent_dir


@pytest.fixture(autouse=True)
def scratch_memory_store(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch memory store, so no test reads the user's `~/.pi/memory_store`."""
    store_root = scratch_root / "memory-store"
    store_root.mkdir()
    monkeypatch.setenv("MEMORY_STORE_ROOT", str(store_root))
    return store_root


def create_user(pool: ConnectionPool, login: str | None = None) -> UUID:
    """Insert a user (a unique throwaway login by default) and return its id."""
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


def git(directory, *args: str) -> str:
    """Run git in *directory* with a fixed committer identity; returns stripped stdout."""
    return subprocess.run(
        ["git", "-C", str(directory), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def make_asset_store(pool: ConnectionPool, login: str = "alice@example.test") -> tuple[AssetStore, UUID]:
    """Register *login* with one device; return that user's asset store and the device id."""
    user_id, device_id = create_user_and_device(pool, login)
    return AssetStore(UserScope(pool, user_id, device_id)), device_id


@pytest.fixture(scope="session")
def _test_database_url() -> Iterator[str | None]:
    """`POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a database of the worker's own on the same server
    (`<name>_<worker>`, dropped at the end): workers truncate and listen on it, so they must never share one."""
    url = os.environ.get("POSTGRES_TEST_DATABASE_URL")
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not url or not worker:
        yield url
        return
    name = f"{conninfo_to_dict(url)['dbname']}_{worker}"
    admin = make_conninfo(url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as connection:
        connection.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        connection.execute(f'CREATE DATABASE "{name}"')
    try:
        yield make_conninfo(url, dbname=name)
    finally:
        with psycopg.connect(admin, autocommit=True) as connection:
            connection.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="module")
def database_url(_test_database_url: str | None) -> str:
    if not _test_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    upgrade(_test_database_url)
    return _test_database_url


@pytest.fixture(scope="module")
def postgres_pool(database_url: str):
    pool = ConnectionPool(database_url, min_size=1, max_size=4)
    yield pool
    pool.close()


@pytest.fixture
def clean_database(postgres_pool: ConnectionPool) -> None:
    """Empty every user-owned table. Modules that want it for every test apply it with
    ``pytestmark = pytest.mark.usefixtures("clean_database")``.

    Each of these tables cascades from `users`. A DELETE of the few rows a test leaves takes 1 ms, a TRUNCATE 14 ms.
    """
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM users")


@pytest.fixture
def data_store(postgres_pool: ConnectionPool, clean_database: None) -> PostgresDataStore:
    """A new user's document store in an emptied database."""
    return PostgresDataStore(UserScope(postgres_pool, create_user(postgres_pool)))


@pytest.fixture
def asset_store(postgres_pool: ConnectionPool, clean_database: None) -> AssetStore:
    """alice's asset store in an emptied database."""
    return make_asset_store(postgres_pool)[0]


def is_running(pid: int) -> bool:
    """Whether *pid* runs, a zombie waiting for its parent does not."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] != "Z"


def still_running(pids: list[int], seconds: float) -> list[int]:
    """The *pids* that still run after waiting up to *seconds* for all of them to end."""
    deadline = time.monotonic() + seconds
    while (running := [pid for pid in pids if is_running(pid)]) and time.monotonic() < deadline:
        time.sleep(0.1)
    return running


@pytest.fixture
def reaper_lock() -> Iterator[None]:
    """Held by a test that orphans marked processes or runs `reap_orphans`: the sweep is machine-wide, so a test suite
    running beside this one (another factory task, another xdist worker) would take or spare the wrong processes. Not in
    the temp dir: each run of `factory/gates.sh` has one of its own."""
    with open("/tmp/gigachad-test-reaper.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@pytest.fixture
def backend_process(reaper_lock: None):
    """`start(script, env=None)` runs *script* from `src` as an unmarked backend-like parent, killed and reaped at teardown."""
    started: list[subprocess.Popen] = []

    def start(script: str, env: Mapping[str, str] | None = None) -> tuple[subprocess.Popen, Any]:
        environment = {name: value for name, value in (env or os.environ).items() if name != OWNER_VARIABLE}
        process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", textwrap.dedent(script)], cwd=SRC, env=environment, stdout=subprocess.PIPE, text=True
        )
        started.append(process)
        line = process.stdout.readline()
        assert line, f"the backend exited with {process.wait()} before it printed"
        return process, json.loads(line)

    yield start
    for process in started:
        process.kill()
        process.wait()
    reap_orphans()


class CountingConnection:
    """A connection counting its statements, and the rows and bytes each table's reads return."""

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
    """A user scope counting the statements its connections run, in `counts["statements"]`."""

    counts: Counter = field(default_factory=Counter)

    @contextmanager
    def connection(self):
        with self.pool.connection() as connection:
            yield CountingConnection(connection, self.counts)
