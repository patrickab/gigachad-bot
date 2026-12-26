"""`WS /api/threads/{id}/browser`: the backend's relay between the Browser panel and genai-host's browser stream."""

from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import queue
import threading
from uuid import UUID

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import ServerConnection, serve

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from backend.routes.deps import FOREIGN_THREAD
from backend.websocket_origin import POLICY_VIOLATION
from lib.model_access import genai_host
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
USER_HEADER = "x-test-user"
TOKEN = "full-genai-host-token"
TIMEOUT_SECONDS = 5
FRAME = json.dumps({"type": "frame", "seq": 7, "data": "/9j/", "metadata": {"deviceWidth": 1440, "deviceHeight": 900}})
ACK = json.dumps({"type": "ack", "seq": 7})
UPSTREAM_CLOSE_CODE = 1012
UPSTREAM_CLOSE_REASON = "browser restarted"


@dataclass
class FakeBrowserStream:
    """genai-host's `/browser/stream`: sends one frame, records what it receives and closes with a known code."""

    requests: list[tuple[str, str | None]] = field(default_factory=list)
    received: queue.Queue[str] = field(default_factory=queue.Queue)

    def handle(self, connection: ServerConnection) -> None:
        self.requests.append((connection.request.path, connection.request.headers.get("Authorization")))
        connection.send(FRAME)
        self.received.put(connection.recv(timeout=TIMEOUT_SECONDS))
        connection.close(UPSTREAM_CLOSE_CODE, UPSTREAM_CLOSE_REASON)


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def fake_genai_host(tmp_path, monkeypatch) -> Iterator[FakeBrowserStream]:
    token_file = tmp_path / "genai-host.token"
    token_file.write_text(TOKEN)
    fake = FakeBrowserStream()
    with serve(fake.handle, "127.0.0.1", 0) as server:
        host, port = server.socket.getsockname()
        monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", f"http://{host}:{port}")
        monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        yield fake
        server.shutdown()
    serving.join(TIMEOUT_SECONDS)


def _identity_from_header(websocket: WebSocket) -> RequestIdentity:
    user_id = UUID(websocket.headers[USER_HEADER])
    return RequestIdentity(user_id, f"{user_id}@example.test", None, has_host_access=True)


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(threads.router)
    app.dependency_overrides[get_request_identity] = _identity_from_header
    with TestClient(app) as test_client:
        yield test_client


def _owner(pool, thread_id: str) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register(thread_id)
    return user_id


def _connect(client: TestClient, user_id: UUID, thread_id: str):
    return client.websocket_connect(f"/api/threads/{thread_id}/browser", headers={"origin": ORIGIN, USER_HEADER: str(user_id)})


def test_a_thread_that_is_not_the_logins_closes_with_4404_without_contacting_genai_host(pool, client, monkeypatch):
    _owner(pool, "alice-thread")
    bob = create_user(pool)
    opened: list[str] = []

    async def record_open(thread_id: str):
        opened.append(thread_id)
        raise AssertionError("genai-host was contacted")

    monkeypatch.setattr(genai_host, "open_browser_stream", record_open)
    with _connect(client, bob, "alice-thread") as socket, pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_text()
    assert closed.value.code == threads.THREAD_NOT_OWNED_CLOSE_CODE
    assert opened == []


def test_a_previews_socket_of_a_foreign_thread_closes_with_1008_without_contacting_genai_host(
    pool, client, monkeypatch, tmp_path
):
    alice = _owner(pool, "alice-thread")
    own_threads = tmp_path / "own-threads.json"
    own_threads.write_text("[]")
    monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", str(own_threads))
    opened: list[str] = []

    async def record_open(thread_id: str):
        opened.append(thread_id)
        raise AssertionError("genai-host was contacted")

    monkeypatch.setattr(genai_host, "open_browser_stream", record_open)
    with _connect(client, alice, "alice-thread") as socket, pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_text()
    assert (closed.value.code, closed.value.reason) == (POLICY_VIOLATION, FOREIGN_THREAD)
    assert opened == []


@pytest.mark.parametrize("is_preview", [False, True], ids=["no switch", "preview's own thread"])
def test_an_owned_threads_frames_pass_both_ways_unchanged(pool, client, fake_genai_host, monkeypatch, tmp_path, is_preview):
    alice = _owner(pool, "alice-thread")
    if is_preview:
        own_threads = tmp_path / "own-threads.json"
        own_threads.write_text(json.dumps(["alice-thread"]))
        monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", str(own_threads))
    with _connect(client, alice, "alice-thread") as socket:
        assert socket.receive_text() == FRAME
        socket.send_text(ACK)
        assert fake_genai_host.received.get(timeout=TIMEOUT_SECONDS) == ACK
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_text()
    assert (closed.value.code, closed.value.reason) == (UPSTREAM_CLOSE_CODE, UPSTREAM_CLOSE_REASON)
    assert fake_genai_host.requests == [("/browser/stream?session=alice-thread", f"Bearer {TOKEN}")]
