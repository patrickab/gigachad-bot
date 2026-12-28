import asyncio
from collections.abc import AsyncIterator, Iterable, Iterator
import threading
from uuid import UUID

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.requests import HTTPConnection

from backend import thread_feed
from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib.model_access import genai_host
from lib.threads import engine
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import (
    SESSION,
    THREAD_ID,
    TOKEN,
    FakeEngine,
    idle_all_threads_events_fixture,  # noqa: F401
    repository_store_fixture,  # noqa: F401
)

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
USER_HEADER = "x-test-user"
OPEN_TIMEOUT_SECONDS = 5
# Turns of the event loop in which a request that waits for nothing would have answered.
REQUEST_LOOP_TURNS = 10


def _event(cursor: str, thread_id: str, event_type: str = "session.deleted") -> engine.Event:
    return {"cursor": cursor, "session": thread_id, "at": "2026-12-20T10:00:00Z", "type": event_type}


class FakeAllEvents:
    """`engine.open_all_events`: each open is a stream the test feeds events or a failure to, from its own thread."""

    def __init__(self) -> None:
        self.opened_cursors: list[engine.Cursor | None] = []
        self._streams: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[engine.Event | Exception]]] = []
        self._opened = threading.Condition()
        self._is_next_open_held = False
        self._is_open_held = threading.Event()
        self._held_open_released = asyncio.Event()

    async def open(self, cursor: engine.Cursor | None = None) -> AsyncIterator[engine.Event]:
        if self._is_next_open_held:
            self._is_next_open_held = False
            self._is_open_held.set()
            await self._held_open_released.wait()
        queue: asyncio.Queue[engine.Event | Exception] = asyncio.Queue()
        with self._opened:
            self.opened_cursors.append(cursor)
            self._streams.append((asyncio.get_running_loop(), queue))
            self._opened.notify_all()
        return self._stream(queue)

    @staticmethod
    async def _stream(queue: asyncio.Queue[engine.Event | Exception]) -> AsyncIterator[engine.Event]:
        while True:
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            yield item

    def wait_for_opens(self, count: int) -> None:
        with self._opened:
            assert self._opened.wait_for(lambda: len(self._streams) >= count, OPEN_TIMEOUT_SECONDS)

    def push(self, item: engine.Event | Exception, stream: int = -1) -> None:
        """Feed the latest stream, or the *stream*th opened."""
        loop, queue = self._streams[stream]
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def fail_and_hold_reconnect(self, stream: int) -> None:
        """Break the *stream*th off and return once its reader waits in its reconnect for `release_reconnect`."""
        self._is_next_open_held = True
        self.push(engine.EngineUnavailable("the engine went away"), stream)
        assert self._is_open_held.wait(OPEN_TIMEOUT_SECONDS)

    def release_reconnect(self) -> None:
        """Let the held reconnect succeed; called on the event loop."""
        self._held_open_released.set()


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def all_events(monkeypatch) -> FakeAllEvents:
    fake = FakeAllEvents()
    monkeypatch.setattr(engine, "open_all_events", fake.open)
    return fake


def _owner(pool, *thread_ids: str) -> UUID:
    user_id = create_user(pool)
    for thread_id in thread_ids:
        ThreadOwners(pool, user_id).register(thread_id)
    return user_id


def _identity_from_header(connection: HTTPConnection) -> RequestIdentity:
    user_id = UUID(connection.headers[USER_HEADER])
    return RequestIdentity(user_id, f"{user_id}@example.test", None, has_host_access=True)


@pytest.fixture
def client() -> Iterator[TestClient]:
    """One client whose sockets share one event loop, as in the server; each socket's user comes from a header."""
    app = FastAPI()
    app.include_router(threads.router)
    app.dependency_overrides[get_request_identity] = _identity_from_header
    with TestClient(app) as shared_loop_client:
        yield shared_loop_client


def _connect(client: TestClient, user_id: UUID):
    return client.websocket_connect(SOCKET, headers={"origin": ORIGIN, USER_HEADER: str(user_id)})


def _wait_until_served(socket) -> None:
    """Return once the socket is among the receivers of announcements."""
    socket.send_json({"type": "subscribe", "threadId": "nobody's"})
    assert socket.receive_json()["type"] == "error"


def test_an_unsubscribed_owned_threads_summary_change_reaches_only_its_owner(pool, all_events, client):
    alice, bob = _owner(pool, "alice-thread"), _owner(pool, "bob-thread")

    with _connect(client, alice) as alice_socket, _connect(client, bob) as bob_socket:
        _wait_until_served(alice_socket)
        _wait_until_served(bob_socket)
        all_events.wait_for_opens(1)
        all_events.push(_event("c1", "alice-thread", "turn.started"))
        all_events.push(_event("c2", "alice-thread", "session.updated"))
        all_events.push(_event("c3", "bob-thread"))

        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["alice-thread"]}
        # Events are handled in order: bob's first frame being his own thread's means alice's never reached him
        assert bob_socket.receive_json() == {"type": "threads_changed", "threadIds": ["bob-thread"]}


def test_a_changed_thread_is_announced_to_every_socket_of_its_owner_only(pool, all_events, client):
    alice, bob = _owner(pool, "alice-thread"), _owner(pool, "bob-thread")

    with _connect(client, alice) as first_tab, _connect(client, alice) as second_tab, _connect(client, bob) as bob_socket:
        for socket in (first_tab, second_tab, bob_socket):
            _wait_until_served(socket)
        client.portal.call(thread_feed.announce_changed, alice, "alice-thread")
        client.portal.call(thread_feed.announce_changed, bob, "bob-thread")

        alice_frame = {"type": "threads_changed", "threadIds": ["alice-thread"]}
        assert [first_tab.receive_json(), second_tab.receive_json()] == [alice_frame, alice_frame]
        # Bob's first frame being his own thread's means alice's never reached him
        assert bob_socket.receive_json() == {"type": "threads_changed", "threadIds": ["bob-thread"]}


DIALOG_REQUESTED: engine.Event = {
    **_event("c1", "alice-thread", "dialog.requested"),
    "request": {
        "requestId": "dialog-1",
        "session": "alice-thread",
        "title": "Continue?",
        "message": None,
        "timeoutMs": None,
        "kind": "confirm",
    },
}
DIALOG_ENDED: engine.Event = {
    **_event("c2", "alice-thread", "dialog.ended"),
    "requestId": "dialog-1",
    "outcome": "answered",
}


@pytest.mark.parametrize("dialog_event", [DIALOG_REQUESTED, DIALOG_ENDED], ids=lambda event: event["type"])
def test_a_dialog_event_announces_its_thread_to_the_owner(pool, all_events, client, dialog_event):
    alice = _owner(pool, "alice-thread", "alice-other")

    with _connect(client, alice) as alice_socket:
        _wait_until_served(alice_socket)
        all_events.wait_for_opens(1)
        all_events.push(dialog_event)
        # Frames are in order: a dialog event that is not announced fails on this one instead of blocking
        all_events.push(_event("c3", "alice-other"))

        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["alice-thread"]}


def test_a_list_read_on_the_watchs_reconnect_answers_the_state_after_the_drop(
    pool, all_events, client, monkeypatch, tmp_path
):
    token_file = tmp_path / "genai-host.token"
    token_file.write_text(TOKEN)
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    fake = FakeEngine({"getSession": SESSION, "pendingDialogs": []})
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(fake.handle))
    monkeypatch.setattr(engine, "DIRECTORY_RETRY_SECONDS", 0)
    monkeypatch.setattr(thread_feed, "CHANGES_LISTEN_RETRY_SECONDS", 0)
    alice = _owner(pool, THREAD_ID)

    list_threads = engine.list_threads

    async def list_until_the_directory_reconnects(thread_ids: Iterable[str]) -> list[engine.ThreadSummary]:
        listing = asyncio.create_task(list_threads(thread_ids))
        for _ in range(REQUEST_LOOP_TURNS):
            await asyncio.sleep(0)
        all_events.release_reconnect()
        return await listing

    def listed_statuses() -> list[str]:
        response = client.get("/api/threads", headers={USER_HEADER: str(alice)})
        return [thread["status"] for thread in response.json()]

    client.portal.call(engine.start_directory)
    try:
        all_events.wait_for_opens(1)
        directory_stream, watch_stream = 0, 1
        with _connect(client, alice) as alice_socket:
            _wait_until_served(alice_socket)
            all_events.wait_for_opens(2)
            assert listed_statuses() == ["running"]

            all_events.fail_and_hold_reconnect(directory_stream)
            fake.answers["getSession"] = {**SESSION, "status": "idle"}
            all_events.push(engine.EngineUnavailable("the engine went away"), watch_stream)

            assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": [THREAD_ID]}
            monkeypatch.setattr(engine, "list_threads", list_until_the_directory_reconnects)
            assert listed_statuses() == ["idle"]
    finally:
        client.portal.call(engine.stop_directory)


def test_an_unresumable_stream_announces_each_owners_threads_once(pool, all_events, client):
    alice, bob = _owner(pool, "alice-old", "alice-new"), _owner(pool, "bob-thread")

    with _connect(client, alice) as alice_socket, _connect(client, bob) as bob_socket:
        _wait_until_served(alice_socket)
        _wait_until_served(bob_socket)
        all_events.wait_for_opens(1)
        all_events.push(_event("c1", "alice-old", "turn.started"))
        all_events.push(engine.EngineRejected(410, "too old", "cursor_expired"))
        all_events.wait_for_opens(2)
        all_events.push(_event("c9", "alice-old"))

        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["alice-new", "alice-old"]}
        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["alice-old"]}
        assert bob_socket.receive_json() == {"type": "threads_changed", "threadIds": ["bob-thread"]}
    assert all_events.opened_cursors == [None, None]
