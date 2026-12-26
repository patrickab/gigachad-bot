"""`threads_changed` for threads no socket subscribed to: from the faked all-threads engine stream and from routes."""

import asyncio
from collections.abc import AsyncIterator, Iterator
import threading
from uuid import UUID

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
import pytest

from backend import thread_feed
from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
USER_HEADER = "x-test-user"
OPEN_TIMEOUT_SECONDS = 5


def _event(cursor: str, thread_id: str, event_type: str = "session.deleted") -> engine.Event:
    return {"cursor": cursor, "session": thread_id, "at": "2026-12-20T10:00:00Z", "type": event_type}


class FakeAllEvents:
    """`engine.open_all_events`: each open is a stream the test feeds events or a failure to, from its own thread."""

    def __init__(self) -> None:
        self.opened_cursors: list[engine.Cursor | None] = []
        self._streams: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[engine.Event | Exception]]] = []
        self._opened = threading.Condition()

    async def open(self, cursor: engine.Cursor | None = None) -> AsyncIterator[engine.Event]:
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

    def push(self, item: engine.Event | Exception) -> None:
        """Feed the latest stream."""
        loop, queue = self._streams[-1]
        loop.call_soon_threadsafe(queue.put_nowait, item)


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


def _identity_from_header(websocket: WebSocket) -> RequestIdentity:
    user_id = UUID(websocket.headers[USER_HEADER])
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
    """Return once the socket's server side handles frames, so it is among the receivers of announcements."""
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
        # Events are handled in order: bob's first frame being his own thread's means alice's never reached him.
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
        # Bob's first frame being his own thread's means alice's never reached him.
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
        # Frames are in order: a dialog event that is not announced fails on this one instead of blocking.
        all_events.push(_event("c3", "alice-other"))

        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["alice-thread"]}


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
