"""Thread ownership: one owner per thread, foreign and unknown threads refused alike, and the `owned_thread` route guard."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
from typing import Annotated

from fastapi import APIRouter, Depends
import psycopg
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import owned_thread
from lib.threads.thread_owners import CHANGES_CHANNEL, ThreadNotOwned, ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


def test_owner_registers_and_requires_while_another_user_is_refused(pool):
    alice = ThreadOwners(pool, create_user(pool))
    bob = ThreadOwners(pool, create_user(pool))

    alice.register("thread-1")
    alice.register("thread-1")
    alice.require("thread-1")

    with pytest.raises(ThreadNotOwned):
        bob.register("thread-1")
    with pytest.raises(ThreadNotOwned):
        bob.require("thread-1")
    with pytest.raises(ThreadNotOwned):
        alice.require("unknown")
    assert alice.owned() == ["thread-1"]
    assert bob.owned() == []


def test_owned_lists_newest_first_and_forget_drops_the_thread(pool):
    alice = ThreadOwners(pool, create_user(pool))
    for thread_id in ("first", "second", "third"):
        alice.register(thread_id)

    assert alice.owned() == ["third", "second", "first"]

    alice.forget("second")
    assert alice.owned() == ["third", "first"]
    with pytest.raises(ThreadNotOwned):
        alice.require("second")


def test_of_two_adoptions_at_the_same_time_exactly_one_succeeds(pool):
    owners = ThreadOwners(pool, create_user(pool))
    both_ready = threading.Barrier(2, timeout=10)

    def adopt() -> bool:
        both_ready.wait()
        return owners.adopt("terminal")

    with ThreadPoolExecutor(max_workers=2) as workers:
        adoptions = [workers.submit(adopt) for _ in range(2)]
        results = [adoption.result() for adoption in adoptions]

    with pool.connection() as connection:
        records = connection.execute("SELECT thread_id FROM adopted_threads").fetchall()
    assert sorted(results) == [False, True]
    assert owners.owned() == ["terminal"]
    assert records == [("terminal",)]


class _PoolOfOneConnection:
    """Lends out one open connection, so its transaction encloses those of the code under test."""

    def __init__(self, connection: psycopg.Connection) -> None:
        self._connection = connection

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        yield self._connection


@pytest.mark.parametrize("write", [ThreadOwners.register, ThreadOwners.adopt], ids=["register", "adopt"])
def test_a_new_thread_reaches_a_listener_on_another_connection_once_committed(
    pool, database_url, write: Callable[[ThreadOwners, str], object]
):
    alice = create_user(pool)
    with psycopg.connect(database_url, autocommit=True) as listener:
        listener.execute(f"LISTEN {CHANGES_CHANNEL}")

        with pool.connection() as connection, connection.transaction(force_rollback=True):
            write(ThreadOwners(_PoolOfOneConnection(connection), alice), "rolled-back")
        write(ThreadOwners(pool, alice), "committed")

        # Notifications come in commit order: the committed thread being first means the other was never announced.
        announced = [notification.payload for notification in listener.notifies(timeout=5, stop_after=1)]
    assert announced == ["committed"]


def _thread_client(identity: RequestIdentity):
    router = APIRouter()

    @router.get("/threads/{thread_id}")
    def read_thread(thread_id: Annotated[str, Depends(owned_thread)]) -> dict[str, str]:
        return {"threadId": thread_id}

    return route_client(router, overrides={get_request_identity: identity})


@pytest.mark.parametrize(
    ("thread_id", "has_host_access", "status"),
    [("mine", True, 200), ("theirs", True, 404), ("unknown", True, 404), ("mine", False, 403)],
)
def test_owned_thread_answers_only_the_owner(pool, thread_id, has_host_access, status):
    alice = create_user(pool)
    ThreadOwners(pool, alice).register("mine")
    ThreadOwners(pool, create_user(pool)).register("theirs")
    client = _thread_client(RequestIdentity(alice, "alice@example.test", None, has_host_access))

    response = client.get(f"/threads/{thread_id}")

    assert response.status_code == status
    if status == 200:
        assert response.json() == {"threadId": "mine"}
