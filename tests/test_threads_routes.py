"""`/api/threads` over a faked `lib.engine`: ownership on HTTP and socket, registration, error mapping, event relay."""

import base64
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user, route_client

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"


def _summary(thread_id: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=None,
        cwd="/home/me/git/app",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="sonnet"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="idle",
        archived=False,
        pinned=False,
    )


class FakeEngine:
    """The `lib.engine` functions the tests reach; `events` streams `event_frames` then raises `events_failure`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.event_frames: list[engine.Event] = []
        self.events_failure: Exception | None = None
        self.interrupt_failure: Exception | None = None

    async def create_thread(self, cwd, model, role=None, title=None) -> engine.ThreadSummary:
        self.calls.append(("create_thread", (cwd, model, role, title)))
        return _summary("created")

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self.calls.append(("get_thread", (thread_id,)))
        return _summary(thread_id)

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        return [_summary(thread_id) for thread_id in thread_ids]

    async def send(self, thread_id, text, images, mode) -> None:
        self.calls.append(("send", (thread_id, text, images, mode)))

    async def interrupt(self, thread_id: str) -> None:
        if self.interrupt_failure is not None:
            raise self.interrupt_failure

    async def events(self, thread_id: str, cursor: str | None) -> AsyncIterator[engine.Event]:
        for event in self.event_frames:
            yield event
        if self.events_failure is not None:
            raise self.events_failure


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("create_thread", "get_thread", "list_threads", "send", "interrupt", "events"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


def _client(user_id: UUID):
    identity = RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


@pytest.fixture
def alice(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("mine")
    return user_id


@pytest.fixture
def bob(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("theirs")
    return user_id


@pytest.mark.parametrize("thread_id", ["theirs", "unknown"])
@pytest.mark.parametrize(
    ("method", "path", "body"),
    [("GET", "", None), ("GET", "/items", None), ("POST", "/send", {"text": "hi", "mode": "prompt"}), ("DELETE", "", None)],
)
def test_a_foreign_or_unknown_thread_answers_404_without_reaching_the_engine(fake, alice, bob, thread_id, method, path, body):
    response = _client(alice).request(method, f"/api/threads/{thread_id}{path}", json=body)

    assert response.status_code == 404
    assert fake.calls == []


@pytest.mark.parametrize("thread_id", ["theirs", "unknown"])
def test_a_subscribe_to_a_foreign_or_unknown_thread_answers_an_error_frame(fake, alice, bob, thread_id):
    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": thread_id})

        assert socket.receive_json() == {"type": "error", "threadId": thread_id, "status": 404, "message": "Thread not found"}


def test_create_registers_the_creator_and_tells_only_the_creators_sockets(fake, pool, alice, bob):
    model = {"harness": "pi", "model": "sonnet", "thinking": None}
    alice_client, bob_client = _client(alice), _client(bob)

    with (
        alice_client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as alice_socket,
        bob_client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as bob_socket,
    ):
        response = alice_client.post("/api/threads", json={"cwd": "/home/me/git/app", "model": model})
        assert response.json()["threadId"] == "created"
        assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["created"]}
        # The socket's frames are in order: an error frame first means no `threads_changed` reached bob.
        bob_socket.send_json({"type": "subscribe", "threadId": "created"})
        assert bob_socket.receive_json()["type"] == "error"

    assert ThreadOwners(pool, alice).owned() == ["created", "mine"]


def test_the_list_holds_only_owned_threads(fake, alice, bob):
    response = _client(alice).get("/api/threads")

    assert [summary["threadId"] for summary in response.json()] == ["mine"]


def test_send_decodes_base64_images_and_passes_the_mode(fake, alice):
    body = {"text": "look", "images": [{"mimeType": "image/png", "data": base64.b64encode(b"png").decode()}], "mode": "steer"}

    response = _client(alice).post("/api/threads/mine/send", json=body)

    assert response.status_code == 204
    assert fake.calls == [("send", ("mine", "look", [engine.ImageRef(mime_type="image/png", data=b"png")], "steer"))]


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (engine.EngineUnavailable("engine down"), 503),
        (engine.CapabilityUnsupported(409, "no steering", "steer"), 409),
        (engine.EngineRejected(400, "bad input", "invalid_input"), 400),
        (engine.ThreadNotFound("lost"), 404),
    ],
)
def test_engine_errors_map_to_their_status(fake, alice, failure, status):
    fake.interrupt_failure = failure

    response = _client(alice).post("/api/threads/mine/interrupt")

    assert response.status_code == status


def test_events_reach_the_subscriber_and_an_expired_cursor_becomes_resync(fake, alice):
    event = {"cursor": "c8", "session": "mine", "at": "2026-11-19T10:06:00Z", "type": "turn.started", "turn": "t2"}
    fake.event_frames = [event]
    fake.events_failure = engine.EngineRejected(410, "too old", "cursor_expired")

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine", "cursor": "c7"})

        assert socket.receive_json() == {"type": "event", "threadId": "mine", "event": event}
        assert socket.receive_json() == {"type": "resync", "threadId": "mine"}
