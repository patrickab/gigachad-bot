from uuid import UUID

import pytest

from backend.identity import get_request_identity
from backend.routes import threads, tool_server
from lib.threads import engine
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.genai_host import AUTHORIZED, genai_host_token_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import (
    idle_all_threads_events_fixture,  # noqa: F401
    repository_store_fixture,  # noqa: F401
    silent_events,
    thread_owner,
)

pytestmark = pytest.mark.usefixtures("clean_database", "genai_host_token")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
TERMINAL = {"kind": "toolServer", "server": "gigachad"}


def _status(key: str, text: str | None, at: str = "2026-11-19T10:00:00Z", server: str = "gigachad") -> dict:
    item = {"type": "status", "origin": {"kind": "toolServer", "server": server}, "key": key, "text": text}
    return {"at": at, "item": item}


NOTICE = {
    "at": "2026-11-19T10:00:00Z",
    "item": {
        "type": "notice",
        "origin": TERMINAL,
        "level": "warning",
        "text": "process exited",
        "action": {"label": "Open", "kind": "url", "url": "https://example.test"},
    },
}


@pytest.fixture
def alice(pool) -> UUID:
    return thread_owner(pool, "mine", "other")


def _client(user_id: UUID):
    return route_client(threads.router, overrides={get_request_identity: request_identity(user_id=user_id)})


def _post_item(thread_id: str, body: dict) -> int:
    client = route_client(tool_server.router)
    return client.post(f"/api/internal/tools/threads/{thread_id}/items", json=body, headers=AUTHORIZED).status_code


def _lines(user_id: UUID, thread_id: str = "mine") -> list[dict]:
    return _client(user_id).get(f"/api/threads/{thread_id}/tool-status").json()["lines"]


def test_a_status_item_replaces_its_line_and_a_null_text_removes_it(alice):
    assert _post_item("mine", _status("agent-proc", "1 running")) == 204
    assert _post_item("mine", _status("agent-proc", "2 running", at="2026-11-19T10:01:00Z")) == 204
    assert _post_item("mine", _status("agent-proc", "9 running", server="other-server")) == 204
    assert _post_item("mine", _status("build", "ok")) == 204
    assert _post_item("other", _status("agent-proc", "5 running")) == 204
    assert _post_item("mine", _status("build", None)) == 204

    assert _lines(alice) == [
        {"server": "gigachad", "key": "agent-proc", "text": "2 running", "at": "2026-11-19T10:01:00Z"},
        {"server": "other-server", "key": "agent-proc", "text": "9 running", "at": "2026-11-19T10:00:00Z"},
    ]


@pytest.mark.parametrize("body", [_status("agent-proc", "1 running"), _status("agent-proc", None), NOTICE])
def test_an_item_for_a_thread_that_is_no_gigachad_thread_answers_404(alice, body):
    assert _post_item("unknown", body) == 404


def test_status_changes_and_notices_reach_the_subscribed_sockets_and_notices_are_not_stored(alice, monkeypatch):
    monkeypatch.setattr(engine, "events", silent_events)

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})
        # Its answer proves "mine" is subscribed and the relays listen.
        assert socket.receive_json()["type"] == "subscribed"

        _post_item("other", NOTICE)
        _post_item("mine", _status("agent-proc", "1 running"))
        assert socket.receive_json() == {"type": "tool_status_changed", "threadId": "mine"}

        _post_item("mine", NOTICE)
        frame = socket.receive_json()

    notice = frame["notice"]
    assert (frame["type"], frame["threadId"]) == ("tool_notice", "mine")
    assert {key: value for key, value in notice.items() if key != "id"} == {
        "level": "warning",
        "text": "process exited",
        "action": {"label": "Open", "kind": "url", "url": "https://example.test"},
        "at": "2026-11-19T10:00:00Z",
    }
    assert notice["id"]
    assert [line["key"] for line in _lines(alice)] == ["agent-proc"]
