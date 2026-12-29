"""Tests of the decision routes: listing decisions, overruling one and delivering that to its decider."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.identity import get_request_identity
from backend.routes import threads
from backend.routes.decisions import router
from lib.factory_client import factory_cli
from lib.threads import engine
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.factory_workspaces import workspace_answer
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import (
    idle_all_threads_events_fixture,  # noqa: F401
    install_engine,
    repository_store_fixture,  # noqa: F401
    thread_summary,
)

SESSION = "session-1"
ORIGIN = "http://localhost:2999"
FACTORY_DECISIONS = [
    {
        "at": "2025-01-02T09:00:00.000Z",
        "card": {"title": "Approved wave", "text": "\n  Ship it as planned\nmore", "answers": "wave:3f2a:rejected"},
    },
    {"at": "2025-01-03T09:00:00.000Z", "card": {"title": "Merged", "text": ""}},
    {"at": "2025-01-04T09:00:00.000Z", "onBehalf": {"what": "Kept the old API", "alternative": "A new endpoint"}},
]
WORKSPACE = workspace_answer(repo="/repo", path="/worktree")


class FakeFactory:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        self.calls.append((action, params))
        if action == "decisions.list":
            return {"decisions": FACTORY_DECISIONS if params["origin"] == SESSION else []}
        if action == "workspaces.get":
            return WORKSPACE
        return {}


class FakeEngine:
    """An engine whose threads are all idle."""

    def __init__(self) -> None:
        self.session_by_thread: dict[str, str | None] = {}
        self.injected: list[tuple[str, str, str]] = []
        self.refusal: Exception | None = None

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return thread_summary(thread_id, cwd="/worktree", harness_session_id=self.session_by_thread[thread_id])

    async def list_sessions(self) -> list[engine.ThreadSummary]:
        return [await self.get_thread(thread_id) for thread_id in self.session_by_thread]

    async def inject(self, thread_id: str, text: str, summary: str, outcome: str = "info") -> str:
        if self.refusal is not None:
            raise self.refusal
        self.injected.append((thread_id, text, summary))
        return "turn-1"


@pytest.fixture
def fake_engine(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    install_engine(monkeypatch, fake)
    return fake


@pytest.fixture
def owners(client, postgres_pool, tmp_path, monkeypatch) -> ThreadOwners:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    return ThreadOwners(postgres_pool, create_user(postgres_pool))


@pytest.fixture
def factory(monkeypatch) -> FakeFactory:
    fake = FakeFactory()
    monkeypatch.setattr(factory_cli, "factory_call", fake)
    return fake


@pytest.fixture
def client(pool, clean_database, monkeypatch, factory, fake_engine):
    with pool.connection() as connection:
        connection.execute("TRUNCATE decision_overrules")
    monkeypatch.setattr("lib.threads.decisions.get_postgres_pool", lambda: pool)
    return route_client(router, threads.router, overrides={get_request_identity: request_identity()})


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", f"/decided?origin={SESSION}", None),
        ("POST", "/decided/overrule", {"id": "factory:x", "correction": "Use files", "session": SESSION}),
    ],
)
def test_a_login_without_host_access_is_refused_before_anything_is_read_or_written(monkeypatch, factory, method, path, body):
    pool = MagicMock()
    monkeypatch.setattr("lib.threads.decisions.get_postgres_pool", lambda: pool)
    outsider = route_client(router, overrides={get_request_identity: request_identity(has_host_access=False)})

    response = outsider.request(method, f"/api/decisions{path}", json=body)

    assert response.status_code == 403
    assert pool.mock_calls == []
    assert factory.calls == []


def test_every_change_of_the_decided_list_reaches_a_socket_without_subscriptions(client):
    with client.websocket_connect("/api/threads/ws", headers={"origin": ORIGIN}) as socket:
        # Answered once the socket handles frames, so its LISTENs stand.
        socket.send_json({"type": "subscribe", "threadId": "nobody's"})
        assert socket.receive_json()["type"] == "error"

        assert client.post("/api/decisions/decided/overrule", json=OVERRULE).status_code == 200
        # The stored correction, then its delivery.
        assert [socket.receive_json(), socket.receive_json()] == [{"type": "decided_changed"}] * 2


def test_decided_lists_the_sessions_factory_decisions_newest_first(client):
    entries = client.get("/api/decisions/decided", params={"origin": SESSION}).json()["entries"]
    assert [(e["id"], e["what"], e["alternative"], e["decidedBy"], e["session"], e["overrule"]) for e in entries] == [
        ("factory:2025-01-04T09:00:00.000Z", "Kept the old API", "A new endpoint", "supervisor", SESSION, None),
        ("factory:2025-01-03T09:00:00.000Z", "Merged", None, "supervisor", SESSION, None),
        ("factory:wave:3f2a:rejected", "Approved wave: Ship it as planned", None, "supervisor", SESSION, None),
    ]


def test_a_factory_entry_is_overruled_once_by_its_factory_id(client):
    overrule = {"id": "factory:wave:3f2a:rejected", "correction": "Reject it", "session": SESSION}

    overruled = client.post("/api/decisions/decided/overrule", json=overrule).json()

    assert overruled["what"] == "Approved wave: Ship it as planned"
    assert overruled["overrule"]["delivery"] == "pending"
    entries = client.get("/api/decisions/decided", params={"origin": SESSION}).json()["entries"]
    assert [e["overrule"] is not None for e in entries] == [False, False, True]
    assert client.post("/api/decisions/decided/overrule", json=overrule).status_code == 409


OVERRULE = {"id": "factory:2025-01-04T09:00:00.000Z", "correction": "Use the new one", "session": SESSION}
OVERRULE_TEXT = 'The owner overrules your decision "Kept the old API": Use the new one'
OVERRULE_SUMMARY = "You overruled: Kept the old API"


def _overrule_delivery(client) -> tuple[str, str | None]:
    assert client.post("/api/decisions/decided/overrule", json=OVERRULE).status_code == 200
    entries = client.get("/api/decisions/decided", params={"origin": SESSION}).json()["entries"]
    [overrule] = [entry["overrule"] for entry in entries if entry["id"] == OVERRULE["id"]]
    return overrule["delivery"], overrule["deliveryError"]


@pytest.mark.parametrize(
    ("session_by_thread", "receiver"),
    [
        ({"thread-1": "session-0", "thread-2": SESSION}, "thread-2"),
        ({"thread-1": "session-0", SESSION: None}, SESSION),
        ({SESSION: "session-0", "thread-2": SESSION}, "thread-2"),
    ],
)
def test_an_overrule_reaches_the_thread_of_the_deciding_session_once(client, owners, fake_engine, session_by_thread, receiver):
    fake_engine.session_by_thread = session_by_thread
    for thread_id in session_by_thread:
        owners.register(thread_id)

    assert _overrule_delivery(client) == ("sent", None)
    assert client.post("/api/decisions/decided/overrule", json=OVERRULE).status_code == 409
    assert fake_engine.injected == [(receiver, OVERRULE_TEXT, OVERRULE_SUMMARY)]


def test_an_overrule_the_engine_refuses_is_stored_as_failed_with_its_reason(client, owners, fake_engine):
    fake_engine.session_by_thread = {"thread-1": SESSION}
    fake_engine.refusal = engine.EngineRejected(409, "The session is open elsewhere", "conflict")
    owners.register("thread-1")

    assert _overrule_delivery(client) == ("failed", "The session is open elsewhere")


def test_an_overrule_of_a_terminal_session_the_engine_lists_stays_pending(client, fake_engine):
    fake_engine.session_by_thread = {SESSION: SESSION}

    assert _overrule_delivery(client) == ("pending", None)
    assert fake_engine.injected == []


def test_an_overrule_tells_an_agent_in_a_new_worktree_so_until_it_was_told(client, owners, fake_engine, postgres_pool):
    fake_engine.session_by_thread = {"thread-1": SESSION}
    owners.register("thread-1")
    with postgres_pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target, continuation_untold)"
            " VALUES ('thread-1', 'ws-1', true, 'work', '/repo', 'ws/work', 'master', true)"
        )

    assert _overrule_delivery(client) == ("sent", None)
    client.post("/api/decisions/decided/overrule", json=OVERRULE | {"id": "factory:2025-01-03T09:00:00.000Z"})

    texts = [text for _, text, _ in fake_engine.injected]
    assert "You now work in `/worktree`" in texts[0] and texts[0].endswith(f"\n\n{OVERRULE_TEXT}")
    assert texts[1] == 'The owner overrules your decision "Merged": Use the new one'


def test_overrule_of_an_unknown_entry_is_404(client):
    assert client.post("/api/decisions/decided/overrule", json=OVERRULE | {"id": "factory:nope"}).status_code == 404


def test_overrule_refuses_an_empty_correction(client):
    body = {"id": "factory:wave:3f2a:rejected", "correction": " ", "session": SESSION}
    assert client.post("/api/decisions/decided/overrule", json=body).status_code == 422
