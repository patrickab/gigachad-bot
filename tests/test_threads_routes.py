"""`/api/threads` over a faked engine: ownership on HTTP and socket, registration, error mapping, event relay."""

import base64
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
import io
from pathlib import Path
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import quote
from uuid import UUID

from fastapi.routing import APIRoute
from PIL import Image
import psycopg
import pytest
from starlette import status
from starlette.websockets import WebSocketDisconnect

from backend import sync, thread_feed
from backend.identity import get_request_identity
from backend.routes import deps, threads
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.storage.changes import UserScope
from lib.threads import engine, thread_sends, thread_shell, thread_tool_status, user_threads
from lib.threads.session_log import Decision, SessionLogs, SessionReport
from lib.threads.thread_configs import AgentRef, Deviations, ThreadAgent, ThreadConfig, ThreadConfigs
from lib.threads.thread_imports import ImportedThread
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_ui_parts import WIDGET_TOOL, ThreadUiParts, UiPart
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.genai_host import genai_host_token_fixture, serve_genai_host  # noqa: F401
from tests.support.git import git
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.thread_imports import record_import
from tests.support.threads import (  # noqa: F401
    idle_all_threads_events_fixture,
    install_engine,
    repository_store_fixture,
    thread_owner,
    thread_summary,
)

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
CONTEXT_BREAKDOWN = {
    "usedTokens": 900,
    "windowTokens": 200000,
    "systemPrompt": {"tokens": 300, "estimated": False},
    "contextFiles": [{"path": "AGENTS.md", "tokens": 100, "estimated": True}],
    "builtinTools": {"tokens": 200, "estimated": False, "tools": [{"name": "bash", "tokens": 120, "estimated": False}]},
    "mcpServers": [
        {"name": "gigachad", "tokens": 50, "estimated": True, "tools": [{"name": "search", "tokens": 50, "estimated": True}]}
    ],
    "conversation": {"tokens": 250, "estimated": False},
    "skills": [{"name": "review", "tokens": 40, "estimated": True}],
    "conversationParts": {
        "user": {"tokens": 50, "estimated": False},
        "assistant": {"tokens": 60, "estimated": False},
        "thinking": {"tokens": 30, "estimated": False},
        "toolCalls": {"tokens": 20, "estimated": False},
        "toolResults": {"tokens": 90, "estimated": False},
    },
    "compactionReserveTokens": 16000,
}


REVIEWER = ThreadAgent(id="library:pr-review", version="3f2a", name="PR review")
REVIEWER_ISSUES = [{"kind": "sign_in", "login": "linear", "text": "Sign in to Linear"}]


EXTENSION_COMMAND = "reload"


class FakeEngine:
    """The engine functions the tests reach, recording their calls and raising the failure a test sets."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.event_frames: list[engine.Event] = []
        self.events_failure: Exception | None = None
        self.connect_failure: Exception | None = None
        self.on_events_connect: Callable[[], None] = lambda: None
        self.interrupt_failure: Exception | None = None
        self.create_failure: Exception | None = None
        self.resolve_failure: Exception | None = None
        self.waiting_text = "later"
        self.sent_keys: set[str] = set()
        self.sent_turn_failure: Exception | None = None

    async def create_thread(self, cwd, model, role=None, title=None, agent=None) -> engine.ThreadSummary:
        self.calls.append(("create_thread", (cwd, model, role, title, agent)))
        if self.create_failure is not None:
            raise self.create_failure
        return thread_summary("created")

    async def resolve(self, cwd, role, deviations=None, agent: AgentRef | None = None) -> engine.Resolution:
        if self.resolve_failure is not None:
            raise self.resolve_failure
        resolution = {"harness": "pi", "model": "sonnet", "thinking": None, "serverTools": {}, "layers": [], "version": "v"}
        if agent is None:
            return engine.Resolution.model_validate(resolution | {"provenance": []})
        assert agent.id == REVIEWER.id
        source = {"place": "agent", "id": REVIEWER.id, "version": REVIEWER.version}
        resolved_agent = {
            "agent": REVIEWER.model_dump(), "issues": REVIEWER_ISSUES, "provenance": [{"field": "model", "from": source}]
        }
        return engine.Resolution.model_validate(resolution | resolved_agent)

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self.calls.append(("get_thread", (thread_id,)))
        return thread_summary(thread_id)

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        return [thread_summary(thread_id) for thread_id in thread_ids]

    async def send(self, thread_id, text, images, mode) -> None:
        self.calls.append(("send", (thread_id, text, images, mode)))

    async def send_once(self, thread_id, text, images, message_key) -> engine.SentOnce:
        self.calls.append(("send_once", (thread_id, text, images, message_key)))
        self.sent_keys.add(message_key)
        return engine.SentOnce(turn="t1", is_repeat=False)

    async def sent_turn(self, thread_id, message_key) -> str | None:
        if self.sent_turn_failure is not None:
            raise self.sent_turn_failure
        return "t1" if message_key in self.sent_keys else None

    async def list_sessions(self) -> list[engine.ThreadSummary]:
        return []

    async def command(self, thread_id: str, name: str, args: str) -> str | None:
        return None if name == EXTENSION_COMMAND else "t1"

    async def interrupt(self, thread_id: str) -> None:
        self.calls.append(("interrupt", (thread_id,)))
        if self.interrupt_failure is not None:
            raise self.interrupt_failure

    async def set_archived(self, thread_id: str, archived: bool) -> None:
        self.calls.append(("set_archived", (thread_id, archived)))

    async def require_deletable(self, thread_id: str) -> None:
        self.calls.append(("require_deletable", (thread_id,)))

    async def delete_thread(self, thread_id: str) -> None:
        self.calls.append(("delete_thread", (thread_id,)))

    async def checkpoints(self, thread_id: str) -> list[engine.Checkpoint]:
        self.calls.append(("checkpoints", (thread_id,)))
        return [engine.Checkpoint(id="cp-1", turn="t1", at="2026-11-19T10:06:00Z")]

    async def fork(self, thread_id: str, checkpoint_id: str) -> engine.ThreadSummary:
        self.calls.append(("fork", (thread_id, checkpoint_id)))
        return thread_summary("forked", parent_thread_id=thread_id)

    async def thread_usage(self, thread_id: str) -> engine.TokenUsage:
        self.calls.append(("thread_usage", (thread_id,)))
        return engine.TokenUsage(input_tokens=5)

    async def context_usage(self, thread_id: str) -> dict[str, int]:
        self.calls.append(("context_usage", (thread_id,)))
        return {"tokens": 7}

    async def pending_messages(self, thread_id: str) -> list[engine.PendingMessage]:
        self.calls.append(("pending_messages", (thread_id,)))
        text = f"later\n\n{thread_sends.MERGE_FOLLOWS}"
        return [engine.PendingMessage(id="p1", delivery="queue", text=text, at="2026-11-19T10:06:00Z")]

    async def take_back_pending(self, thread_id: str, message_id: str) -> engine.TakenBackMessage:
        self.calls.append(("take_back_pending", (thread_id, message_id)))
        text = f"{self.waiting_text}\n\n{thread_sends.MERGE_FOLLOWS}"
        return engine.TakenBackMessage(text=text, images=[engine.MessageImage(mime_type="image/png", data="AQID")])

    async def steer_pending(self, thread_id: str, message_id: str) -> None:
        self.calls.append(("steer_pending", (thread_id, message_id)))

    async def remove_turn(self, thread_id: str, turn: str, restore_files: bool) -> list[str]:
        self.calls.append(("remove_turn", (thread_id, turn, restore_files)))
        return [turn, "t3"]

    async def context_breakdown(self, thread_id: str) -> engine.ContextBreakdown:
        self.calls.append(("context_breakdown", (thread_id,)))
        return engine.ContextBreakdown.model_validate(CONTEXT_BREAKDOWN)

    async def image(self, image_id: str, mime_type: str) -> bytes:
        self.calls.append(("image", (image_id, mime_type)))
        return b"png-bytes"

    async def events(self, thread_id: str, cursor: str | None) -> AsyncIterator[engine.Event]:
        self.on_events_connect()
        if self.connect_failure is not None:
            raise self.connect_failure
        return self._stream_events()

    async def _stream_events(self) -> AsyncIterator[engine.Event]:
        for event in self.event_frames:
            yield event
        if self.events_failure is not None:
            raise self.events_failure


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    install_engine(monkeypatch, fake)
    return fake


def _client(user_id: UUID, overrides: dict[Callable[..., Any], Any] | None = None):
    identity = request_identity(user_id=user_id)
    return route_client(threads.router, overrides={get_request_identity: identity, **(overrides or {})})


@pytest.fixture
def alice(pool) -> UUID:
    return thread_owner(pool, "mine")


@pytest.fixture
def bob(pool) -> UUID:
    return thread_owner(pool, "theirs")


# With valid bodies: a route without the ownership check gets as far as its effect.
THREAD_ROUTES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "", None),
    ("GET", "/items", None),
    ("GET", "/tool-outputs/call-1", None),
    ("POST", "/send", {"text": "hi", "mode": "prompt"}),
    ("DELETE", "", None),
    ("GET", "/checkpoints", None),
    ("POST", "/fork", {"checkpointId": "cp-1"}),
    ("GET", "/usage", None),
    ("GET", "/context-usage", None),
    ("GET", "/pending", None),
    ("POST", "/pending/p1/take-back", None),
    ("POST", "/pending/p1/steer", None),
    ("POST", "/remove-turn", {"turn": "t2"}),
    ("GET", "/context-breakdown", None),
    ("GET", "/tool-status", None),
    ("GET", "/images/img-1?mime=image/png", None),
    ("GET", "/history", None),
    ("GET", "/subagents", None),
    ("GET", "/subagents/one/report", None),
    ("POST", "/shell", {"command": "ls", "context": False}),
    ("POST", "/interrupt", None),
    ("PUT", "/model", {"model": {"harness": "pi", "model": "sonnet"}}),
    ("GET", "/configuration", None),
    ("PUT", "/pin", {"pinned": True}),
    ("PUT", "/title", {"title": "A name"}),
    ("POST", "/archive", {"archived": False}),
    ("GET", "/commands", None),
    ("POST", "/command", {"name": "compact"}),
    ("POST", "/dialogs/d1", {"answer": True}),
    ("GET", "/secrets", None),
    ("POST", "/secrets/r1", {"value": "hunter2"}),
    ("GET", "/log", None),
    ("POST", "/log/seen", {"until": "2026-01-02T10:00:00Z"}),
    ("POST", "/log/reject", {"code": "D1", "askedAt": "2026-01-02T10:00:00Z"}),
    ("GET", "/ui-parts", None),
    ("GET", "/plots/call-1", None),
    ("GET", "/widgets/w1/page", None),
    ("POST", "/widgets/w1/errors", {"message": "boom"}),
    ("POST", "/side-questions", None),
    ("GET", "/side-questions", None),
]


@pytest.mark.parametrize("thread_id", ["theirs", "unknown"])
@pytest.mark.parametrize(("method", "path", "body"), THREAD_ROUTES)
def test_a_foreign_or_unknown_thread_answers_404_without_reaching_the_engine(
    fake, alice, bob, genai_host_token, monkeypatch, thread_id, method, path, body
):
    run_shell = AsyncMock()
    genai_host = serve_genai_host(monkeypatch, (200, {"result": None}))
    monkeypatch.setattr(thread_shell, "run_shell", run_shell)
    stores = MagicMock()
    store_dependencies = (
        deps.get_pool,
        deps.get_thread_configs,
        deps.get_thread_imports,
        deps.get_thread_secrets,
        deps.get_thread_tool_status,
        deps.get_thread_ui_parts,
    )
    client = _client(alice, dict.fromkeys(store_dependencies, stores))

    response = client.request(method, f"/api/threads/{thread_id}{path}", json=body)

    # The detail too: some routes answer another 404 of their own, after reading a store.
    assert (response.status_code, response.json()) == (404, {"detail": "Thread not found"})
    assert fake.calls == []
    assert genai_host.requests == []
    assert run_shell.mock_calls == []
    assert stores.mock_calls == []


def test_every_route_of_a_thread_is_in_the_404_table():
    def is_in_table(route: APIRoute) -> bool:
        return any(
            method in route.methods and route.path_regex.fullmatch(f"/unknown{path.partition('?')[0]}")
            for method, path, _ in THREAD_ROUTES
        )

    thread_routes = [route for route in threads.http_router.routes if "{thread_id}" in route.path]

    assert thread_routes
    assert [f"{route.methods} {route.path}" for route in thread_routes if not is_in_table(route)] == []


@pytest.mark.parametrize("thread_id", ["theirs", "unknown"])
def test_a_subscribe_to_a_foreign_or_unknown_thread_answers_an_error_frame(fake, alice, bob, thread_id):
    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": thread_id})

        assert socket.receive_json() == {"type": "error", "threadId": thread_id, "status": 404, "message": "Thread not found"}


def _subscribed(thread_id: str, *, resumed: bool = False) -> dict[str, Any]:
    return {"type": "subscribed", "threadId": thread_id, "resumed": resumed}


@pytest.mark.parametrize(("cursor", "resumed"), [(None, False), ("c7", True)])
def test_subscribed_comes_once_the_event_socket_is_connected_and_before_the_first_event(fake, alice, cursor, resumed):
    event = {"cursor": "c8", "session": "mine", "at": "2026-11-19T10:06:00Z", "type": "turn.started", "turn": "t2"}
    fake.event_frames = [event]
    # A frame posted while connecting marks where the connect lies among the socket's frames
    fake.on_events_connect = lambda: thread_feed.announce_changed(alice, "connecting")

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine", "cursor": cursor})

        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["connecting"]}
        assert socket.receive_json() == _subscribed("mine", resumed=resumed)
        assert socket.receive_json() == {"type": "event", "threadId": "mine", "event": event}


def test_a_subscribe_that_cannot_connect_gets_an_error_and_no_subscribed(fake, alice):
    fake.connect_failure = engine.EngineUnavailable("engine down")

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})

        frame = socket.receive_json()
        assert (frame["type"], frame["threadId"], frame["status"]) == ("error", "mine", 503)
        # Frames are in order: the next answer proves no `subscribed` followed the error.
        _wait_until_served(socket)


def test_a_read_only_imports_subscribe_is_answered_with_subscribed(fake, pool, alice, tmp_path):
    record_import(pool, ImportedThread("mine", "pi", tmp_path / "old.jsonl", False, None))
    fake.connect_failure = engine.ThreadNotFound("no engine thread")

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})

        assert socket.receive_json() == _subscribed("mine")


def _wait_until_served(socket) -> None:
    """Return once the socket's server side handles frames: by then it hears what is announced through Postgres."""
    socket.send_json({"type": "subscribe", "threadId": "unknown"})
    assert socket.receive_json()["type"] == "error"


def test_create_registers_the_creator_and_tells_only_the_creators_sockets(fake, pool, alice, bob):
    model = {"harness": "pi", "model": "sonnet", "thinking": None}
    alice_client, bob_client = _client(alice), _client(bob)

    with alice_client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as alice_socket:
        # Each client has its own event loop: alice's must be the one that relays before bob's socket opens.
        _wait_until_served(alice_socket)
        with bob_client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as bob_socket:
            response = alice_client.post("/api/threads", json={"cwd": "/home/me/git/app", "model": model})
            assert response.json()["threadId"] == "created"
            assert alice_socket.receive_json() == {"type": "threads_changed", "threadIds": ["created"]}
            # The socket's frames are in order: an error frame first means no `threads_changed` reached bob.
            bob_socket.send_json({"type": "subscribe", "threadId": "created"})
            assert bob_socket.receive_json()["type"] == "error"

    assert ThreadOwners(pool, alice).owned() == ["created", "mine"]


def test_a_start_the_engine_refuses_leaves_no_thread_owner_or_record_behind(fake, pool, alice):
    fake.create_failure = engine.EngineRejected(400, "bad role")
    client = _client(alice)

    response = client.post("/api/threads", json={"cwd": "/home/me/git/app"})

    assert response.status_code == 400
    assert [summary["threadId"] for summary in client.get("/api/threads").json()] == ["mine"]
    assert ThreadOwners(pool, alice).owned() == ["mine"]
    assert ThreadConfigs(pool).get("created") is None


def test_a_start_with_an_agent_fixes_its_version_and_every_summary_names_it(fake, alice):
    client = _client(alice)

    started = client.post("/api/threads", json={"cwd": "/home/me/git/app", "agent": REVIEWER.id}).json()
    forked = client.post("/api/threads/created/fork", json={"checkpointId": "cp-1"}).json()

    created_with = [arguments[-1] for name, arguments in fake.calls if name == "create_thread"]
    agent_by_listed_id = {summary["threadId"]: summary["agent"] for summary in client.get("/api/threads").json()}
    agent = REVIEWER.model_dump()
    assert created_with == [REVIEWER]
    assert (started["agent"], forked["agent"]) == (agent, agent)
    assert client.get("/api/threads/created").json()["agent"] == agent
    assert agent_by_listed_id == {"created": agent, "forked": agent, "mine": None}


def test_a_summary_names_the_role_of_its_record_only_when_it_is_not_coding(fake, pool, alice):
    for thread_id, role in (("chat", "workbench-latex"), ("coder", engine.CODING_ROLE)):
        ThreadOwners(pool, alice).register(thread_id)
        ThreadConfigs(pool).create(thread_id, ThreadConfig(role=role, deviations=Deviations()))
    client = _client(alice)

    listed = {summary["threadId"]: summary["role"] for summary in client.get("/api/threads").json()}
    single = {thread_id: client.get(f"/api/threads/{thread_id}").json()["role"] for thread_id in listed}

    expected = {"chat": "workbench-latex", "coder": None, "mine": None}
    assert listed == expected
    assert single == expected


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (engine.ThreadNotFound("unknown agent own:gone"), 404),
        (engine.EngineRejected(400, "agent own:broken: prompt x does not exist", "invalid_input"), 400),
    ],
    ids=["unknown", "invalid"],
)
def test_an_agent_genai_host_refuses_leaves_no_thread(fake, pool, alice, failure, status):
    fake.resolve_failure = failure

    response = _client(alice).post("/api/threads", json={"cwd": "/home/me/git/app", "agent": "own:refused"})

    assert (response.status_code, response.json()["detail"]) == (status, str(failure))
    assert fake.calls == []
    assert ThreadOwners(pool, alice).owned() == ["mine"]


def test_the_defaults_with_an_agent_name_it_as_the_models_place(fake, alice):
    defaults = _client(alice).get("/api/threads/defaults", params={"cwd": "/home/me/git/app", "agent": REVIEWER.id})

    assert defaults.json()["modelPlace"] == "agent"


def test_the_configuration_of_a_thread_with_an_agent_carries_its_issues(fake, alice):
    client = _client(alice)
    client.post("/api/threads", json={"cwd": "/home/me/git/app", "agent": REVIEWER.id})

    configuration = client.get("/api/threads/created/configuration").json()

    assert (configuration["agent"], configuration["issues"]) == (REVIEWER.model_dump(), REVIEWER_ISSUES)


def test_archiving_and_deleting_reach_the_engine_and_announce_the_thread(fake, pool, alice):
    client = _client(alice)

    with client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        _wait_until_served(socket)
        assert client.post("/api/threads/mine/archive", json={"archived": True}).status_code == 204
        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["mine"]}
        assert client.delete("/api/threads/mine").status_code == 204
        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["mine"]}

    assert fake.calls == [
        ("set_archived", ("mine", True)), ("require_deletable", ("mine",)), ("delete_thread", ("mine",))
    ]
    assert ThreadOwners(pool, alice).owned() == []
    assert client.get("/api/threads").json() == []


@pytest.mark.parametrize(
    ("path", "answer", "engine_call"),
    [
        ("checkpoints", [{"id": "cp-1", "turn": "t1", "at": "2026-11-19T10:06:00Z"}], "checkpoints"),
        ("context-usage", {"tokens": 7}, "context_usage"),
        (
            "usage",
            {"inputTokens": 5, "outputTokens": 0, "cacheReadTokens": 0, "cacheWriteTokens": 0, "costUsd": None},
            "thread_usage",
        ),
        ("pending", [{"id": "p1", "delivery": "queue", "text": "later", "at": "2026-11-19T10:06:00Z"}], "pending_messages"),
        ("context-breakdown", CONTEXT_BREAKDOWN, "context_breakdown"),
    ],
    ids=["checkpoints", "context-usage", "usage", "pending-without-the-merge-note", "context-breakdown"],
)
def test_a_read_route_passes_the_engine_answer_through(fake, alice, path, answer, engine_call):
    response = _client(alice).get(f"/api/threads/mine/{path}")

    assert response.json() == answer
    assert fake.calls == [(engine_call, ("mine",))]


def test_an_owned_threads_image_is_served_as_its_mime_without_sniffing(fake, alice):
    response = _client(alice).get("/api/threads/mine/images/img-1", params={"mime": "image/png"})

    assert (response.status_code, response.content) == (200, b"png-bytes")
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "immutable" in response.headers["cache-control"]


def test_a_thumbnail_is_a_small_webp_and_bytes_that_are_no_image_stay_as_they_are(fake, alice, monkeypatch):
    buffer = io.BytesIO()
    Image.effect_noise((2000, 1000), 50).save(buffer, format="PNG")

    async def image(_image_id: str, _mime: str) -> bytes:
        return buffer.getvalue()

    client, params = _client(alice), {"mime": "image/png", "thumbnail": True}
    untouched = client.get("/api/threads/mine/images/img-1", params=params)
    monkeypatch.setattr(engine, "image", image)
    small = client.get("/api/threads/mine/images/img-1", params=params)

    assert (untouched.content, untouched.headers["content-type"]) == (b"png-bytes", "image/png")
    assert small.headers["content-type"] == "image/webp"
    assert Image.open(io.BytesIO(small.content)).size == (640, 320)
    assert "immutable" in small.headers["cache-control"]


def test_an_svg_image_is_sandboxed_so_it_runs_no_script_on_this_origin(fake, alice):
    response = _client(alice).get("/api/threads/mine/images/img-1", params={"mime": "image/svg+xml"})

    assert response.headers["content-security-policy"] == "sandbox"


PANEL_FRAME = Path(__file__).parents[1] / "src/frontend/components/content/HtmlFrame.tsx"


def _directives(policy: str) -> dict[str, set[str]]:
    """The sources of each directive of a content security policy."""
    directives = (directive.split() for directive in policy.split(";") if directive.strip())
    return {name: set(sources) for name, *sources in directives}


def test_a_widget_page_allows_the_same_as_the_panels_frame(pool, alice):
    widget = UiPart("c1", WIDGET_TOOL, datetime.now(UTC), {"widget": "w1", "html": "<p>Hi</p>"})
    ThreadUiParts(pool).add("mine", widget)
    frame_source = PANEL_FRAME.read_text(encoding="utf-8")
    policy_lines = re.search(r"const CONTENT_SECURITY_POLICY = \[(.*?)\]\.join\(\"; \"\)", frame_source, re.DOTALL)
    sandbox = re.search(r'sandbox="([^"]*)"', frame_source)
    referrer_policy = re.search(r'referrerPolicy="([^"]*)"', frame_source)
    assert policy_lines and sandbox and referrer_policy
    frame_policy = "; ".join(re.findall(r'"([^"]*)"', policy_lines[1]))

    page = _client(alice).get("/api/threads/mine/widgets/w1/page")

    assert page.text == "<p>Hi</p>"
    assert _directives(page.headers["content-security-policy"]) == _directives(f"sandbox {sandbox[1]}; {frame_policy}")
    assert page.headers["referrer-policy"] == referrer_policy[1]


def test_an_image_id_holding_a_slash_reaches_the_engine(fake, alice):
    image_id = '["mine","turn/0",0]'
    response = _client(alice).get(f"/api/threads/mine/images/{quote(image_id, safe='')}", params={"mime": "image/png"})

    assert response.status_code == 200
    assert fake.calls[-1] == ("image", (image_id, "image/png"))


@pytest.mark.parametrize("query", ["", "?mime=text/html"])
def test_an_image_without_an_image_mime_answers_422(fake, alice, query):
    response = _client(alice).get(f"/api/threads/mine/images/img-1{query}")

    assert response.status_code == 422
    assert fake.calls == []


def test_fork_registers_the_new_thread_to_the_requester_and_announces_it(fake, pool, alice):
    client = _client(alice)

    with client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        _wait_until_served(socket)
        response = client.post("/api/threads/mine/fork", json={"checkpointId": "cp-1"})
        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["forked"]}

    assert (response.json()["threadId"], response.json()["parentThreadId"]) == ("forked", "mine")
    assert fake.calls == [("fork", ("mine", "cp-1"))]
    assert ThreadOwners(pool, alice).owned() == ["forked", "mine"]


_LISTENERS = "FROM pg_stat_activity WHERE datname = current_database() AND query = %s"


def test_a_socket_is_closed_to_re_read_once_a_lost_listen_stands_again(fake, alice, pool, monkeypatch):
    monkeypatch.setattr(sync, "RETRY_SECONDS", 0.1)
    listen_query = (f'LISTEN "{thread_tool_status.CHANGES_CHANNEL}"',)

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        # The first LISTEN of every relay stands by now and closed nothing: this answer is the first frame.
        _wait_until_served(socket)
        with pool.connection() as connection:
            dropped = connection.execute(f"SELECT pg_terminate_backend(pid) {_LISTENERS}", listen_query).fetchall()
        assert dropped == [(True,)]

        with pytest.raises(WebSocketDisconnect) as disconnect:
            socket.receive_json()
        with pool.connection() as connection:
            assert connection.execute(f"SELECT count(*) {_LISTENERS}", listen_query).fetchone() == (1,)

    assert disconnect.value.code == status.WS_1012_SERVICE_RESTART


def test_a_waiting_message_is_taken_back_as_it_was_typed_or_steered(fake, alice):
    client = _client(alice)

    taken = client.post("/api/threads/mine/pending/p1/take-back")
    steered = client.post("/api/threads/mine/pending/p2/steer")

    assert taken.json() == {"text": "later", "images": [{"mimeType": "image/png", "data": "AQID"}]}
    assert steered.status_code == 204
    assert fake.calls == [("take_back_pending", ("mine", "p1")), ("steer_pending", ("mine", "p2"))]


def test_the_waiting_messages_of_an_event_come_without_the_merge_note(fake, alice):
    message = {"id": "p1", "delivery": "queue", "at": "2026-11-19T10:06:00Z"}
    noted = message | {"text": f"later\n\n{thread_sends.MERGE_FOLLOWS}"}
    fake.event_frames = [{"cursor": "c1", "session": "mine", "type": "pending.updated", "pending": [noted]}]

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})
        assert socket.receive_json() == _subscribed("mine")
        frame = socket.receive_json()

    assert frame["event"]["pending"] == [message | {"text": "later"}]


def test_a_removal_restores_files_by_default_answers_the_dropped_turns_and_announces_the_thread(fake, alice):
    client = _client(alice)

    with client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        response = client.post("/api/threads/mine/remove-turn", json={"turn": "t2"})
        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["mine"]}

    assert response.json() == {"droppedTurns": ["t2", "t3"]}
    assert fake.calls == [("remove_turn", ("mine", "t2", True))]


def test_an_opened_thread_that_started_a_wave_is_marked_as_supervisor(fake, alice, monkeypatch):
    monkeypatch.setattr(user_threads, "supervisor_session_ids", lambda: {"mine"})
    assert _client(alice).get("/api/threads/mine").json()["isSupervisor"] is True


def test_the_list_answers_only_the_named_threads_and_leaves_out_foreign_ones(fake, pool, alice, bob):
    ThreadOwners(pool, alice).register("second")
    client = _client(alice)

    def listed(*thread_ids: str) -> list[str]:
        return [summary["threadId"] for summary in client.get("/api/threads", params={"threadId": thread_ids}).json()]

    assert sorted(listed()) == ["mine", "second"]
    assert listed("second", "theirs", "gone") == ["second"]


def test_listing_threads_leaves_a_repository_unmounted_that_the_user_removed(fake, pool, alice, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    repository = tmp_path / "app"
    repository.mkdir()
    git(repository, "init", "-q")

    async def list_threads(thread_ids) -> list[engine.ThreadSummary]:
        return [thread_summary(thread_id, cwd=str(repository)) for thread_id in thread_ids]

    def mounts() -> list[str]:
        return PostgresFileRootRepository(UserScope(pool, alice)).load()

    monkeypatch.setattr(engine, "list_threads", list_threads)
    client = _client(alice)
    assert client.get("/api/threads").status_code == 200
    assert mounts() == [str(repository)]

    FileRoots(repository=PostgresFileRootRepository(UserScope(pool, alice))).remove_root(str(repository))

    assert client.get("/api/threads").status_code == 200
    assert mounts() == []


def test_send_decodes_base64_images_and_passes_the_mode(fake, alice):
    body = {"text": "look", "images": [{"mimeType": "image/png", "data": base64.b64encode(b"png").decode()}], "mode": "steer"}

    response = _client(alice).post("/api/threads/mine/send", json=body)

    assert response.status_code == 204
    assert fake.calls == [("send", ("mine", "look", [engine.ImageRef(mime_type="image/png", data=b"png")], "steer"))]


def test_a_keyed_prompt_is_sent_once_and_its_repeat_answers_the_same(fake, alice):
    body = {"text": "go", "message_key": "k" * 100}

    first, repeat = (_client(alice).post("/api/threads/mine/send", json=body) for _ in range(2))

    assert (first.status_code, first.content) == (repeat.status_code, repeat.content) == (204, b"")
    assert fake.calls == [("send_once", ("mine", "go", [], "k" * 100))]


ANSWER = "D1 Ship it? → O1 Yes"


def _ask_decision(pool, thread_id: str) -> None:
    decision = Decision(code="D1", question="Ship it?", background="Tests pass.", options=["Yes", "No"])
    SessionLogs(pool).add(thread_id, SessionReport(status="Blocked", decisions=[decision]))


def _reject_decision(pool) -> None:
    logs = SessionLogs(pool)
    logs.reject("mine", "D1", logs.decisions("mine")[0].asked_at)


def _answer_of_decision(user_id: UUID) -> str:
    return _client(user_id).get("/api/threads/mine/log").json()["decisions"][0]["answer"]


@pytest.mark.parametrize("sent_before", [False, True], ids=["first request", "repeat of a request that failed late"])
def test_a_sent_message_answers_the_decision_it_names(fake, pool, alice, sent_before):
    _ask_decision(pool, "mine")
    if sent_before:
        fake.sent_keys.add("key-1")

    response = _client(alice).post("/api/threads/mine/send", json={"text": ANSWER, "message_key": "key-1"})

    assert response.status_code == 204
    assert _answer_of_decision(alice) == "O1 Yes"


@pytest.mark.parametrize(("name", "answer"), [("skill:review", "O1 Yes"), (EXTENSION_COMMAND, "")])
def test_a_command_that_starts_a_turn_answers_the_decision_in_its_arguments(fake, pool, alice, name, answer):
    _ask_decision(pool, "mine")

    response = _client(alice).post("/api/threads/mine/command", json={"name": name, "args": f"look again\n\n{ANSWER}"})

    assert response.status_code == 204
    assert _answer_of_decision(alice) == answer


def test_a_rejected_decision_is_closed_and_told_to_the_agent_once(fake, pool, alice):
    _ask_decision(pool, "mine")
    client = _client(alice)

    asked_at = client.get("/api/threads/mine/log").json()["decisions"][0]["askedAt"]
    rejected = client.post("/api/threads/mine/log/reject", json={"code": "D1", "askedAt": asked_at})
    for text in ("go on", "and then?"):
        client.post("/api/threads/mine/send", json={"text": text})

    assert rejected.status_code == 204
    assert _answer_of_decision(alice) == "Rejected"
    first, second = [arguments[1] for name, arguments in fake.calls if name == "send"]
    assert first.startswith("go on\n\n<agent-notice>The user rejected D1:")
    assert second == "and then?"


def test_a_rejection_is_told_anew_when_its_message_was_taken_back(fake, pool, alice):
    _ask_decision(pool, "mine")
    logs = SessionLogs(pool)
    _reject_decision(pool)
    fake.waiting_text = f"later\n\n{thread_sends._rejection_notice(logs.take_untold_rejections('mine', ''))}"

    taken = _client(alice).post("/api/threads/mine/pending/p1/take-back")

    assert taken.json()["text"] == "later"
    assert logs.take_untold_rejections("mine", "") == ["D1"]


def test_a_rejection_leaves_another_question_asked_under_its_code_open(pool, alice):
    _ask_decision(pool, "mine")
    logs = SessionLogs(pool)
    seen_at = logs.decisions("mine")[0].asked_at
    reworded = Decision(code="D1", question="Ship it on Monday?", background="Tests pass.")
    logs.add("mine", SessionReport(status="Blocked", decisions=[reworded]))

    logs.reject("mine", "D1", seen_at)

    assert logs.decisions("mine")[0].answered_at is None
    assert logs.take_untold_rejections("mine", "") == []


def _sent_texts(fake) -> list[str]:
    return [arguments[1] for name, arguments in fake.calls if name == "send"]


def test_a_rejection_is_told_anew_after_a_refused_send(fake, pool, alice, monkeypatch):
    _ask_decision(pool, "mine")
    _reject_decision(pool)

    async def refused(*_: object) -> None:
        raise engine.EngineRejected(400, "bad input", "invalid_input")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "send", refused)
        assert _client(alice).post("/api/threads/mine/send", json={"text": "go on"}).status_code == 400
    _client(alice).post("/api/threads/mine/send", json={"text": "go on"})

    assert "The user rejected D1" in _sent_texts(fake)[-1]


def test_a_rejection_is_told_anew_when_a_turn_was_removed(fake, pool, alice):
    _ask_decision(pool, "mine")
    _reject_decision(pool)
    client = _client(alice)

    client.post("/api/threads/mine/send", json={"text": "go on"})
    client.post("/api/threads/mine/remove-turn", json={"turn": "t2"})
    client.post("/api/threads/mine/send", json={"text": "go on, but smaller"})

    assert "The user rejected D1" in _sent_texts(fake)[-1]


def test_a_message_that_answers_a_rejected_decision_does_not_reject_it(fake, pool, alice):
    _ask_decision(pool, "mine")
    _reject_decision(pool)

    _client(alice).post("/api/threads/mine/send", json={"text": ANSWER})

    assert _sent_texts(fake) == [ANSWER]
    assert _answer_of_decision(alice) == "O1 Yes"


def test_a_delivered_message_is_answered_as_sent_although_its_decision_cannot_be_settled(fake, pool, alice, monkeypatch):
    _ask_decision(pool, "mine")

    def lost_connection(*_: object) -> None:
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(SessionLogs, "note_message", lost_connection)

    response = _client(alice).post("/api/threads/mine/send", json={"text": ANSWER})

    assert response.status_code == 204
    assert _answer_of_decision(alice) == ""


def test_taking_a_waiting_message_back_opens_the_decision_it_answered(fake, pool, alice):
    _ask_decision(pool, "mine")
    fake.waiting_text = ANSWER
    _client(alice).post("/api/threads/mine/send", json={"text": ANSWER, "mode": "steer"})

    _client(alice).post("/api/threads/mine/pending/p1/take-back")

    assert _answer_of_decision(alice) == ""


@pytest.mark.parametrize(
    ("mode", "message_key"), [("steer", "key-1"), ("followUp", "key-1"), ("prompt", ""), ("prompt", "k" * 101)]
)
def test_a_key_of_another_mode_or_length_is_refused(fake, alice, mode, message_key):
    body = {"text": "go", "mode": mode, "message_key": message_key}

    response = _client(alice).post("/api/threads/mine/send", json=body)

    assert (response.status_code, fake.calls) == (422, [])


def test_an_engine_without_keyed_sends_refuses_the_message_as_outdated(fake, alice):
    fake.sent_turn_failure = engine.EngineOutdated("no such operation")

    response = _client(alice).post("/api/threads/mine/send", json={"text": "go", "message_key": "key-1"})

    assert (response.status_code, response.json()["detail"]["code"], fake.calls) == (503, "engine_outdated", [])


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


@pytest.mark.parametrize(
    "refusal",
    [engine.EngineRejected(410, "too old", "cursor_expired"), engine.EngineRejected(400, "bad cursor", "invalid_input")],
)
def test_events_reach_the_subscriber_and_a_refused_cursor_becomes_resync(fake, alice, refusal):
    event = {"cursor": "c8", "session": "mine", "at": "2026-11-19T10:06:00Z", "type": "turn.started", "turn": "t2"}
    fake.event_frames = [event]
    fake.events_failure = refusal

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine", "cursor": "c7"})

        assert socket.receive_json() == _subscribed("mine", resumed=True)
        assert socket.receive_json() == {"type": "event", "threadId": "mine", "event": event}
        assert socket.receive_json() == {"type": "resync", "threadId": "mine"}


def test_an_event_stream_that_just_ends_is_an_error_the_subscriber_can_retry(fake, alice):
    event = {"cursor": "c8", "session": "mine", "at": "2026-11-19T10:06:00Z", "type": "turn.started", "turn": "t2"}
    fake.event_frames = [event]

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})

        assert socket.receive_json() == _subscribed("mine")
        assert socket.receive_json()["type"] == "event"
        frame = socket.receive_json()
        assert (frame["type"], frame["threadId"], frame["status"]) == ("error", "mine", 503)


def test_a_database_failure_while_reading_the_waiting_messages_is_an_error_the_subscriber_can_retry(fake, alice, monkeypatch):
    def fail(*_args: object) -> None:
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(ThreadUiParts, "told_context", fail)
    messages = [{"id": "p1", "delivery": "queue", "at": "2026-11-19T10:06:00Z", "text": text} for text in ("later", "Ran `ls`")]
    # Only the second may hold `!` output, so only that one needs the database.
    fake.event_frames = [
        {"cursor": "c1", "session": "mine", "type": "pending.updated", "pending": [message]} for message in messages
    ]

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})

        assert socket.receive_json() == _subscribed("mine")
        assert socket.receive_json()["event"]["pending"] == [messages[0]]
        frame = socket.receive_json()
        assert (frame["type"], frame["threadId"], frame["status"]) == ("error", "mine", 503)


def test_long_tool_outputs_are_sent_shortened_and_read_whole_on_their_own(fake, alice, monkeypatch):
    output = "x" * (engine.MAX_INLINE_OUTPUT_CHARS + 1)
    call: engine.Item = {"id": "c", "type": "tool_call", "callId": "call/1", "name": "bash", "input": {}}
    result: engine.Item = {"id": "r", "type": "tool_result", "callId": "call/1", "output": output, "isError": False}

    async def items(_thread_id: str) -> list[engine.Item]:
        return [call, result]

    monkeypatch.setattr(engine, "items", items)
    fake.event_frames = [{"type": "item.added", "item": item} for item in (call, result)]
    client = _client(alice)

    read = client.get("/api/threads/mine/items").json()["items"][1]
    with client.websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine", "cursor": None})
        assert socket.receive_json() == _subscribed("mine")
        frames = [socket.receive_json(), socket.receive_json()]
    whole = client.get("/api/threads/mine/tool-outputs/call%2F1")

    assert read["outputChars"] == len(output) and len(read["output"]) < len(output)
    assert [frame["event"]["item"] for frame in frames] == [call, read]
    assert whole.json() == {"output": output}
    assert "immutable" in whole.headers["Cache-Control"]
    assert client.get("/api/threads/mine/tool-outputs/unknown").status_code == 404


def test_items_are_paged_from_the_end_at_turn_starts(fake, alice, monkeypatch):
    turn_size = 30
    stored: list[engine.Item] = [
        {"id": "s", "type": "status", "turn": "t0", "key": "mode", "text": "plan", "at": "2026-11-19T10:00:00Z"},
        {"id": "b", "type": "tool_call", "turn": "t0", "callId": "b", "name": "browser", "input": {}},
        *({"id": f"i{n}", "type": "assistant", "turn": f"t{n // turn_size}", "text": ""} for n in range(turn_size * 10)),
    ]

    async def items(_thread_id: str) -> list[engine.Item]:
        return stored

    monkeypatch.setattr(engine, "items", items)
    client = _client(alice)

    newest = client.get("/api/threads/mine/items").json()
    oldest = client.get("/api/threads/mine/items", params={"before": newest["earlier"]["before"]}).json()

    # 200 items back lies inside turn 3, whose start is item 90
    assert newest["earlier"] == {"before": "i90", "toolNames": ["browser"]}
    assert newest["items"] == [stored[0], *stored[92:]]
    assert oldest == {"items": stored[:92], "earlier": None}
    assert client.get("/api/threads/mine/items", params={"before": "gone"}).status_code == 404

    def read(**params: str) -> dict:
        return client.get("/api/threads/mine/items", params=params).json()

    # A reload reaches back to the item loaded first, however many came since; a removed one leaves the newest page
    assert read(since="i30") == {"items": [stored[0], *stored[32:]], "earlier": {"before": "i30", "toolNames": ["browser"]}}
    assert read(since="i270") == read(since="gone") == newest
    assert read(whole="true") == {"items": stored, "earlier": None}
    assert read(before="i270", whole="true") == {"items": stored[:272], "earlier": None}
