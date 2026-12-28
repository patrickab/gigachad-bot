"""Tests of the canvas socket: the batches one login's subscriptions get, and what it refuses."""

import json
from uuid import UUID, uuid4

import pytest
from starlette.websockets import WebSocketDisconnect

from backend import websocket_origin
from backend.routes.canvases import router
from backend.routes.deps import get_user_scope
from backend.sync import CHANNEL, ChangeBroker
from backend.websocket_origin import POLICY_VIOLATION, KnownHostMiddleware
from lib.content.canvas_store import CanvasMutation, CanvasMutationStore
from lib.storage.changes import UserScope
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.listeners import wait_until_listening
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

EMPTY = {"version": 1, "frames": [], "strokes": [], "attachments": [], "texts": []}


@pytest.fixture(autouse=True)
def trusted_origins(monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])


def _canvas(scope: UserScope, key: str) -> None:
    with scope.connection() as connection:
        connection.execute(
            "INSERT INTO documents (user_id, key, content) VALUES (%s, %s, %s)",
            (scope.user_id, key, json.dumps(EMPTY).encode()),
        )


def _draw(scope: UserScope, key: str) -> UUID:
    mutation = CanvasMutation(uuid4(), "upsert", "text", str(uuid4()), {"text": "ink", "width": 1, "height": 1})
    CanvasMutationStore(scope).apply(key, [mutation])
    return mutation.mutation_id


def _subscribe(subscription_id: int, key: str, since_revision: int) -> dict:
    return {"type": "subscribe", "id": subscription_id, "canvasKey": key, "sinceRevision": since_revision}


def _received(frame: dict) -> tuple[int, int, str]:
    batch = frame["batch"]
    return frame["id"], batch["revision"], batch["mutations"][0]["mutationId"]


def test_only_an_allowed_origin_is_served_on_a_known_host(postgres_pool):
    alice = UserScope(postgres_pool, create_user(postgres_pool, "alice@example.test"))
    _canvas(alice, "notes/board.canvas")
    client = route_client(router, overrides={get_user_scope: alice})
    client.app.add_middleware(KnownHostMiddleware)
    url = "ws://localhost/api/canvases/ws"

    with client:
        with client.websocket_connect(url, headers={"origin": "http://localhost:2999"}) as socket:
            socket.send_json(_subscribe(1, "notes/board.canvas", 0))
            assert socket.receive_json() == {"type": "subscribed", "id": 1}

        with (
            pytest.raises(WebSocketDisconnect) as refusal,
            client.websocket_connect(url, headers={"origin": "https://foreign.example"}),
        ):
            pass
        assert refusal.value.code == POLICY_VIOLATION


def test_a_subscription_below_the_kept_log_is_told_to_resync(postgres_pool):
    alice = UserScope(postgres_pool, create_user(postgres_pool, "alice@example.test"))
    _canvas(alice, "notes/board.canvas")
    _draw(alice, "notes/board.canvas")
    _draw(alice, "notes/board.canvas")
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM canvas_mutations WHERE revision = 1")

    client = route_client(router, overrides={get_user_scope: alice})
    with client, client.websocket_connect("/api/canvases/ws", headers={"origin": "http://localhost:2999"}) as socket:
        socket.send_json(_subscribe(1, "notes/board.canvas", 0))
        assert socket.receive_json() == {"type": "subscribed", "id": 1}
        assert socket.receive_json() == {"type": "resync", "id": 1}


def test_subscriptions_get_every_batch_once_and_a_refused_canvas_leaves_the_others_running(
    postgres_pool, monkeypatch
):
    alice = UserScope(postgres_pool, create_user(postgres_pool, "alice@example.test"))
    bob = UserScope(postgres_pool, create_user(postgres_pool, "bob@example.test"))
    _canvas(alice, "notes/board.canvas")
    _canvas(bob, "notes/private.canvas")
    _draw(alice, "notes/board.canvas")
    seen_already_then_missed = _draw(alice, "notes/board.canvas")

    broker = ChangeBroker()
    monkeypatch.setattr("backend.routes.canvases.get_change_broker", lambda: broker)
    client = route_client(router, overrides={get_user_scope: alice})
    with client:
        client.portal.call(broker.start, postgres_pool)
        try:
            client.portal.call(wait_until_listening, postgres_pool, CHANNEL)
            with client.websocket_connect("/api/canvases/ws", headers={"origin": "http://localhost:2999"}) as socket:
                socket.send_json(_subscribe(1, "notes/board.canvas", 1))
                assert socket.receive_json() == {"type": "subscribed", "id": 1}
                assert _received(socket.receive_json()) == (1, 2, str(seen_already_then_missed))

                socket.send_json(_subscribe(2, "notes/private.canvas", 0))
                refusal = socket.receive_json()
                assert (refusal["type"], refusal["id"], refusal["status"]) == ("error", 2, 404)

                live = _draw(alice, "notes/board.canvas")
                assert _received(socket.receive_json()) == (1, 3, str(live))
        finally:
            client.portal.call(broker.stop)
