"""UI-only parts of agent threads: posted by genai-host, read by the owner, gone with the thread, announced to sockets."""

import asyncio
from collections.abc import AsyncIterator
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads, tool_server
from lib.threads import engine, thread_shell
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_ui_parts import ThreadUiParts
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

GENAI_HOST_TOKEN = "genai-host-full-token"
AUTHORIZED = {"Authorization": f"Bearer {GENAI_HOST_TOKEN}"}
ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
# As an older genai-host sends it: its `toolCallId` is ignored.
OLDER_PART = {
    "session": "mine",
    "role": "coding",
    "tool": "terminal",
    "callId": "call-1",
    "toolCallId": "toolu_1",
    "at": "2025-01-01T10:00:00Z",
    "content": {"lines": ["building", "done"]},
}
NEWER_PART = {**OLDER_PART, "callId": "call-2", "at": "2025-01-01T10:05:00Z", "content": "exit 0"}
NEWER_PART.pop("toolCallId")


@pytest.fixture(autouse=True)
def genai_host_token(tmp_path, monkeypatch) -> None:
    path = tmp_path / "genai-host.token"
    path.write_text(GENAI_HOST_TOKEN)
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def alice(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("mine")
    ThreadOwners(pool, user_id).register("other")
    return user_id


@pytest.fixture
def bob(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("theirs")
    return user_id


def _client(user_id: UUID):
    identity = RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def _post_part(thread_id: str, part: dict, headers: dict[str, str] = AUTHORIZED) -> int:
    client = route_client(tool_server.router)
    return client.post(f"/api/internal/tools/threads/{thread_id}/ui-parts", json=part, headers=headers).status_code


def test_parts_posted_with_genai_hosts_token_are_listed_for_the_owner_oldest_first(alice):
    assert _post_part("mine", NEWER_PART) == 204
    assert _post_part("mine", OLDER_PART) == 204
    assert _post_part("other", OLDER_PART) == 204

    parts = _client(alice).get("/api/threads/mine/ui-parts").json()["parts"]

    assert parts == [
        {
            "callId": "call-1",
            "tool": "terminal",
            "at": "2025-01-01T10:00:00Z",
            "content": {"lines": ["building", "done"]},
        },
        {"callId": "call-2", "tool": "terminal", "at": "2025-01-01T10:05:00Z", "content": "exit 0"},
    ]


def test_a_part_is_refused_without_genai_hosts_token_or_for_an_unknown_thread(alice):
    assert _post_part("mine", OLDER_PART, headers={"Authorization": "Bearer wrong"}) == 401
    assert _post_part("unknown", OLDER_PART) == 404
    assert _client(alice).get("/api/threads/mine/ui-parts").json() == {"parts": []}


def test_a_part_with_nul_characters_is_stored_without_them(alice):
    content = {"fi\0les": ["a.txt\0b.txt", {"deep\0": "\0"}], "count": 2, "note": None}

    assert _post_part("mine", OLDER_PART | {"content": content}) == 204

    [part] = _client(alice).get("/api/threads/mine/ui-parts").json()["parts"]
    assert part["content"] == {"fi\ufffdles": ["a.txt\ufffdb.txt", {"deep\ufffd": "\ufffd"}], "count": 2, "note": None}


def _widget_part(call_id: str, minute: int, html: str) -> dict:
    content = {"widget": "w1", "title": "Costs", "html": html}
    at = f"2025-01-01T10:0{minute}:00Z"
    return {"session": "s", "role": "", "tool": "show_widget", "callId": call_id, "at": at, "content": content}


def test_a_widget_answers_its_newest_version_to_genai_host_and_as_a_sandboxed_page(alice):
    _post_part("mine", _widget_part("v2", 2, "<p>new</p>"))
    _post_part("mine", _widget_part("v1", 1, "<p>old</p>"))
    internal = route_client(tool_server.router)

    assert internal.get("/api/internal/tools/threads/mine/widgets/w1", headers=AUTHORIZED).json() == {
        "widget": "w1", "title": "Costs", "html": "<p>new</p>",
    }
    assert internal.get("/api/internal/tools/threads/other/widgets/w1", headers=AUTHORIZED).status_code == 404

    page = _client(alice).get("/api/threads/mine/widgets/w1/page")
    assert page.text == "<p>new</p>"
    policy = page.headers["content-security-policy"]
    assert policy.startswith("sandbox allow-scripts;")
    assert "allow-same-origin" not in policy
    assert _client(alice).get("/api/threads/mine/widgets/nope/page").status_code == 404


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        pytest.param("GET", "/ui-parts", None, id="another-users-parts"),
        pytest.param("GET", "/widgets/w1/page", None, id="another-users-widget-page"),
        pytest.param("POST", "/widgets/w1/errors", {"message": "x"}, id="error-for-another-users-widget"),
    ],
)
def test_another_users_parts_and_widgets_are_not_found_and_take_no_error(pool, alice, bob, method, path, body):
    assert _post_part("theirs", _widget_part("v1", 1, "<p>private</p>")) == 204

    assert _client(alice).request(method, f"/api/threads/theirs{path}", json=body).status_code == 404
    assert ThreadUiParts(pool).take_pending_context("theirs") == []


def test_parts_are_gone_with_the_thread(pool, alice, monkeypatch):
    async def deleted(thread_id: str) -> None:
        return None

    monkeypatch.setattr(engine, "require_deletable", deleted)
    monkeypatch.setattr(engine, "delete_thread", deleted)
    _post_part("mine", OLDER_PART)
    client = _client(alice)

    assert client.delete("/api/threads/mine").status_code == 204

    with pool.connection() as connection:
        assert connection.execute("SELECT count(*) FROM thread_ui_parts").fetchone() == (0,)


async def _endless_events(thread_id: str, cursor: str | None) -> AsyncIterator[engine.Event]:
    async def silent_stream() -> AsyncIterator[engine.Event]:
        await asyncio.Event().wait()
        yield {}

    return silent_stream()


def test_a_posted_part_reaches_the_sockets_subscribed_to_the_thread_as_ui_parts_changed(alice, bob, monkeypatch):
    monkeypatch.setattr(engine, "events", _endless_events)

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})
        # Its answer proves "mine" is subscribed and the relays listen.
        assert socket.receive_json()["type"] == "subscribed"

        _post_part("other", OLDER_PART)
        _post_part("mine", OLDER_PART)

        assert socket.receive_json() == {"type": "ui_parts_changed", "threadId": "mine"}


def test_a_widgets_script_error_goes_to_the_agent_once_per_version(pool, alice):
    _post_part("mine", _widget_part("v1", 1, "<p>old</p>"))
    client = _client(alice)
    ui_parts = ThreadUiParts(pool)
    report = {"message": "x is not defined"}

    assert client.post("/api/threads/mine/widgets/w1/errors", json=report).status_code == 204
    client.post("/api/threads/mine/widgets/w1/errors", json=report)
    message = thread_shell.with_context(ui_parts.take_pending_context("mine"), "go on")

    assert message.count("x is not defined") == 1
    assert message.startswith('Script error in widget w1 ("Costs")')
    assert message.endswith("go on")
    client.post("/api/threads/mine/widgets/w1/errors", json=report)
    assert ui_parts.take_pending_context("mine") == []

    _post_part("mine", _widget_part("v2", 2, "<p>new</p>"))
    for number in range(5):
        client.post("/api/threads/mine/widgets/w1/errors", json={"message": f"error {number}"})
    assert len(ui_parts.take_pending_context("mine")) == 3


def test_a_plots_figure_is_read_apart_from_the_parts(alice, bob) -> None:
    figure = {"data": [{"y": [1, 2]}], "layout": {}}
    plot = {**OLDER_PART, "tool": "show_plot", "content": {"title": "Sine", "script": None, "figure": figure}}
    assert _post_part("mine", plot) == 204

    client = _client(alice)
    (part,) = client.get("/api/threads/mine/ui-parts").json()["parts"]
    assert part["content"] == {"title": "Sine", "script": None}
    assert client.get("/api/threads/mine/plots/call-1").json() == figure
    assert client.get("/api/threads/other/plots/call-1").status_code == 404
    assert _client(bob).get("/api/threads/mine/plots/call-1").status_code == 404
