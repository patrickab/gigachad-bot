"""Decision asks and "Decided for you" over `/api/decisions` (contract decision-asks-api), with a fake factory and engine."""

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
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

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
WORKSPACE = {
    "id": "ws-1",
    "repo": "/repo",
    "title": "work",
    "branch": "ws/work",
    "target": "master",
    "path": "/worktree",
    "state": "open",
    "behind": 0,
    "conflict": None,
    "lastLand": None,
    "review": None,
}


class FakeFactory:
    """`factory_call` answering `decisions.list` and taking messages, or refusing them with `refusal`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.refusal: str | None = None

    async def __call__(self, action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        self.calls.append((action, params))
        if action == "decisions.list":
            return {"decisions": FACTORY_DECISIONS if params["origin"] == SESSION else []}
        if action == "workspaces.get":
            return WORKSPACE
        if self.refusal is not None:
            raise factory_cli.FactoryCallError("not_found", self.refusal)
        return {}

    @property
    def messages(self) -> list[tuple[str, dict[str, Any]]]:
        return [call for call in self.calls if call[0] != "decisions.list"]


class FakeEngine:
    """The engine's idle threads by id with their harness session id, taking injected texts or refusing them with `refusal`."""

    def __init__(self) -> None:
        self.session_by_thread: dict[str, str | None] = {}
        self.injected: list[tuple[str, str, str]] = []
        self.refusal: Exception | None = None

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return engine.ThreadSummary(
            thread_id=thread_id,
            title=None,
            cwd="/worktree",
            harness="pi",
            model=engine.ModelRef(harness="pi", model="anthropic/opus"),
            created_at="2025-01-01T10:00:00Z",
            updated_at="2025-01-01T10:00:00Z",
            status="idle",
            archived=False,
            pinned=False,
            harness_session_id=self.session_by_thread[thread_id],
        )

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
    for name in ("get_thread", "list_sessions", "inject"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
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
def client(postgres_pool, clean_database, monkeypatch, factory, fake_engine):
    with postgres_pool.connection() as connection:
        connection.execute("TRUNCATE decision_asks, decided_entries, decision_overrules")
    monkeypatch.setattr("lib.threads.decision_asks.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return route_client(router, threads.router, overrides={get_request_identity: request_identity()})


def _ask(**changes: Any) -> dict[str, Any]:
    ask = {
        "question": "Which store?",
        "problem": "We need a store.",
        "implications": "Either way works.",
        "options": [
            {"label": "Postgres", "implications": "shared", "recommended": True},
            {"label": "Files", "implications": "local", "recommended": False},
        ],
        "default": "Postgres",
        "asker": {"session": None, "wave": None, "task": "task-1"},
    }
    return ask | changes


def _options(*recommended: bool, labels: tuple[str, ...] = ("A", "B")) -> list[dict[str, Any]]:
    return [{"label": label, "implications": "", "recommended": flag} for label, flag in zip(labels, recommended, strict=True)]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/asks", _ask()),
        ("GET", "/asks", None),
        ("GET", "/asks/00000000-0000-0000-0000-000000000000", None),
        ("POST", "/asks/00000000-0000-0000-0000-000000000000/answer", {"option": 0}),
        ("POST", "/decided", {"what": "Used Postgres", "decidedBy": "pi", "decider": {"task": "t"}}),
        ("GET", f"/decided?origin={SESSION}", None),
        ("POST", "/decided/overrule", {"id": "factory:x", "correction": "Use files", "decider": {"task": "t"}}),
    ],
)
def test_a_login_without_host_access_is_refused_before_anything_is_read_or_written(monkeypatch, factory, method, path, body):
    pool = MagicMock()
    monkeypatch.setattr("lib.threads.decision_asks.get_postgres_pool", lambda: pool)
    outsider = route_client(router, overrides={get_request_identity: request_identity(has_host_access=False)})

    response = outsider.request(method, f"/api/decisions{path}", json=body)

    assert response.status_code == 403
    assert pool.mock_calls == []
    assert factory.calls == []


@pytest.mark.parametrize(
    "malformed",
    [
        {"question": "Which\nstore?"},
        {"options": _options(True, labels=("A",)), "default": None},
        {"options": _options(False, False), "default": None},
        {"options": _options(True, True), "default": None},
        {"options": _options(True, False, labels=("A", "A")), "default": None},
        {"default": "Neither"},
        {"asker": {"session": None, "wave": None, "task": None}},
    ],
)
def test_create_refuses_a_malformed_ask(client, malformed):
    assert client.post("/api/decisions/asks", json=_ask(**malformed)).status_code == 422
    assert client.get("/api/decisions/asks").json() == {"asks": []}


def test_a_created_ask_is_open_until_answered_once(client, factory):
    created = client.post("/api/decisions/asks", json=_ask())
    assert created.status_code == 201
    ask = created.json()
    assert (ask["answer"], ask["delivery"], ask["deliveryError"]) == (None, None, None)
    assert client.get("/api/decisions/asks").json() == {"asks": [ask]}

    answered = client.post(f"/api/decisions/asks/{ask['id']}/answer", json={"option": 1}).json()
    assert (answered["answer"]["option"], answered["answer"]["text"]) == (1, "Files")
    assert client.get("/api/decisions/asks").json() == {"asks": []}
    assert client.get(f"/api/decisions/asks/{ask['id']}").json() == answered

    assert client.post(f"/api/decisions/asks/{ask['id']}/answer", json={"text": "Neither"}).status_code == 409
    assert factory.messages == [("tasks.message", {"id": "task-1", "text": f"Decision {ask['id']} answered: Which store? -> Files"})]


@pytest.mark.parametrize("body", [{"option": 2}, {"option": 0, "text": "both"}, {}, {"text": " "}])
def test_an_answer_that_does_not_fit_is_refused(client, body):
    ask = client.post("/api/decisions/asks", json=_ask()).json()
    assert client.post(f"/api/decisions/asks/{ask['id']}/answer", json=body).status_code == 422
    assert client.get(f"/api/decisions/asks/{ask['id']}").json()["answer"] is None


def test_every_change_of_the_lists_reaches_a_socket_without_subscriptions(client):
    with client.websocket_connect("/api/threads/ws", headers={"origin": ORIGIN}) as socket:
        # Answered once the socket handles frames, so its LISTENs stand.
        socket.send_json({"type": "subscribe", "threadId": "nobody's"})
        assert socket.receive_json()["type"] == "error"

        ask = client.post("/api/decisions/asks", json=_ask()).json()
        assert socket.receive_json() == {"type": "asks_changed"}

        answer_path = f"/api/decisions/asks/{ask['id']}/answer"
        assert client.post(answer_path, json={"option": 0}).status_code == 200
        assert socket.receive_json() == {"type": "asks_changed"}
        assert client.post(answer_path, json={"option": 1}).status_code == 409

        decided = {"what": "Used Postgres", "decidedBy": "pi", "decider": {"task": "task-1"}}
        entry = client.post("/api/decisions/decided", json=decided).json()
        # Frames are in order: the refused answer announced nothing.
        assert socket.receive_json() == {"type": "decided_changed"}

        overrule = {"id": entry["id"], "correction": "Use files", "decider": entry["decider"]}
        assert client.post("/api/decisions/decided/overrule", json=overrule).status_code == 200
        # The stored correction, then its delivery.
        assert [socket.receive_json(), socket.receive_json()] == [{"type": "decided_changed"}] * 2


def test_unknown_ask_is_404(client):
    assert client.get("/api/decisions/asks/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.post("/api/decisions/asks/nope/answer", json={"option": 0}).status_code == 404


@pytest.mark.parametrize(
    ("asker", "refusal", "message", "delivery", "error"),
    [
        ({"task": "task-1", "wave": "wave-1"}, None, ("tasks.message", "task-1"), "sent", None),
        ({"wave": "wave-1", "session": SESSION}, None, ("waves.message", "wave-1"), "sent", None),
        ({"session": SESSION}, None, None, "pending", None),
        ({"task": "task-1"}, "no task matches", ("tasks.message", "task-1"), "failed", "no task matches"),
    ],
)
def test_an_answer_is_delivered_to_its_asker(client, factory, asker, refusal, message, delivery, error):
    factory.refusal = refusal
    ask = client.post("/api/decisions/asks", json=_ask(asker=asker)).json()

    answered = client.post(f"/api/decisions/asks/{ask['id']}/answer", json={"text": "Use SQLite"}).json()

    assert (answered["answer"]["option"], answered["answer"]["text"]) == (None, "Use SQLite")
    assert (answered["delivery"], answered["deliveryError"]) == (delivery, error)
    assert [(action, params["id"]) for action, params in factory.messages] == ([message] if message else [])
    assert client.get(f"/api/decisions/asks/{ask['id']}").json() == answered


def test_decided_merges_recorded_and_factory_entries_newest_first(client):
    decider = {"session": None, "wave": "wave-1", "task": None}
    recorded = client.post("/api/decisions/decided", json={"what": "Used Postgres", "decidedBy": "orchestrator", "decider": decider})
    assert recorded.status_code == 201
    entry = recorded.json()
    assert entry["id"].startswith("recorded:")
    assert (entry["alternative"], entry["overrule"]) == (None, None)

    assert client.get("/api/decisions/decided").json() == {"entries": [entry]}
    entries = client.get("/api/decisions/decided", params={"origin": SESSION}).json()["entries"]
    factory_decider = {"session": SESSION, "wave": None, "task": None}
    assert [(e["id"], e["what"], e["alternative"], e["decidedBy"], e["decider"]) for e in entries] == [
        (entry["id"], "Used Postgres", None, "orchestrator", decider),
        ("factory:2025-01-04T09:00:00.000Z", "Kept the old API", "A new endpoint", "supervisor", factory_decider),
        ("factory:2025-01-03T09:00:00.000Z", "Merged", None, "supervisor", factory_decider),
        ("factory:wave:3f2a:rejected", "Approved wave: Ship it as planned", None, "supervisor", factory_decider),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"what": "", "decidedBy": "supervisor", "decider": {"task": "t"}},
        {"what": "a\nb", "decidedBy": "supervisor", "decider": {"task": "t"}},
        {"what": "a", "decidedBy": "", "decider": {"task": "t"}},
        {"what": "a", "decidedBy": "supervisor", "decider": {}},
    ],
)
def test_record_refuses_a_malformed_entry(client, body):
    assert client.post("/api/decisions/decided", json=body).status_code == 422


@pytest.mark.parametrize(
    ("decider", "refusal", "message", "delivery", "error"),
    [
        ({"task": "task-1"}, None, ("tasks.message", "task-1"), "sent", None),
        ({"wave": "wave-1"}, None, ("waves.message", "wave-1"), "sent", None),
        ({"session": "other"}, None, None, "pending", None),
        ({"wave": "wave-1"}, "no wave matches", ("waves.message", "wave-1"), "failed", "no wave matches"),
    ],
)
def test_a_recorded_entry_is_overruled_once_and_delivered(client, factory, decider, refusal, message, delivery, error):
    factory.refusal = refusal
    entry = client.post("/api/decisions/decided", json={"what": "Used Postgres", "decidedBy": "pi", "decider": decider}).json()
    overrule = {"id": entry["id"], "correction": "Use files", "decider": entry["decider"]}

    overruled = client.post("/api/decisions/decided/overrule", json=overrule).json()

    assert (overruled["overrule"]["correction"], overruled["overrule"]["delivery"]) == ("Use files", delivery)
    assert overruled["overrule"]["deliveryError"] == error
    sent = [(action, params["id"], params["text"]) for action, params in factory.messages]
    expected_text = 'The owner overrules your decision "Used Postgres": Use files'
    assert sent == ([(*message, expected_text)] if message else [])
    assert client.get("/api/decisions/decided").json() == {"entries": [overruled]}
    assert client.post("/api/decisions/decided/overrule", json=overrule).status_code == 409


def test_a_factory_entry_is_overruled_once_by_its_factory_id(client, factory):
    overrule = {"id": "factory:wave:3f2a:rejected", "correction": "Reject it", "decider": {"session": SESSION}}

    overruled = client.post("/api/decisions/decided/overrule", json=overrule).json()

    assert overruled["what"] == "Approved wave: Ship it as planned"
    assert overruled["overrule"]["delivery"] == "pending"
    assert factory.messages == []
    entries = client.get("/api/decisions/decided", params={"origin": SESSION}).json()["entries"]
    assert [e["overrule"] is not None for e in entries] == [False, False, True]
    assert client.post("/api/decisions/decided/overrule", json=overrule).status_code == 409


OVERRULE = {"id": "factory:2025-01-04T09:00:00.000Z", "correction": "Use the new one", "decider": {"session": SESSION}}
OVERRULE_TEXT = 'The owner overrules your decision "Kept the old API": Use the new one'
OVERRULE_SUMMARY = "You overruled: Kept the old API"


def _overrule_delivery(client) -> tuple[str, str | None]:
    """Overrule the session's decision; the stored delivery and its error."""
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


def test_an_answer_reaches_the_thread_of_the_asking_session(client, owners, fake_engine):
    fake_engine.session_by_thread = {"thread-1": SESSION}
    owners.register("thread-1")
    ask = client.post("/api/decisions/asks", json=_ask(asker={"session": SESSION})).json()

    answered = client.post(f"/api/decisions/asks/{ask['id']}/answer", json={"option": 1}).json()

    assert answered["delivery"] == "sent"
    text = f"Decision {ask['id']} answered: Which store? -> Files"
    assert fake_engine.injected == [("thread-1", text, "You answered: Which store?")]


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


@pytest.mark.parametrize(
    "body",
    [
        {"id": "recorded:00000000-0000-0000-0000-000000000000", "correction": "x", "decider": {"task": "t"}},
        {"id": "recorded:nope", "correction": "x", "decider": {"task": "t"}},
    ],
)
def test_overrule_of_an_unknown_recorded_entry_is_404(client, body):
    assert client.post("/api/decisions/decided/overrule", json=body).status_code == 404


def test_overrule_refuses_an_empty_correction(client):
    body = {"id": "factory:wave:3f2a:rejected", "correction": " ", "decider": {"session": SESSION}}
    assert client.post("/api/decisions/decided/overrule", json=body).status_code == 422
