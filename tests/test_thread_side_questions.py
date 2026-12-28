"""/btw side questions (contract thread-tab-parts): hidden forks owned by the user, left out of every thread list.

Their items leave out what the fork inherited from its parent. Deleting the parent deletes them.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib.threads import engine, thread_workspaces
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

PARENT = "parent"
SIDE_QUESTION = "side-question"
LOST_SIDE_QUESTION = "lost-side-question"
FACTORY_SESSION = "factory-session"


def _summary(thread_id: str, parent_thread_id: str | None = None) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=None,
        cwd="/repo",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="anthropic/sonnet"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="idle",
        archived=False,
        pinned=False,
        parent_thread_id=parent_thread_id,
    )


def _item(kind: str, text: str, at: datetime) -> engine.Item:
    timestamp = at.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {"id": text, "turn": "t1", "at": timestamp, "type": kind, "text": text}


class FakeEngine:
    """Forks into `SIDE_QUESTION`; `search` hits every thread it is asked about; `LOST_SIDE_QUESTION` is unknown to it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.deleted: set[str] = set()

    async def checkpoints(self, thread_id: str) -> list[engine.Checkpoint]:
        return [
            engine.Checkpoint(id="cp-1", turn="t1", at="2026-11-19T10:01:00Z"),
            engine.Checkpoint(id="cp-2", turn="t2", at="2026-11-19T10:02:00Z"),
        ]

    async def fork(self, thread_id: str, checkpoint_id: str) -> engine.ThreadSummary:
        self.calls.append(("fork", (thread_id, checkpoint_id)))
        return _summary(SIDE_QUESTION, thread_id)

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id)

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        return [_summary(thread_id) for thread_id in thread_ids]

    async def search_threads(self, thread_ids, query: str) -> list[engine.ThreadSearchResult]:
        return [engine.ThreadSearchResult(thread_id=thread_id, hits=[]) for thread_id in thread_ids]

    async def require_deletable(self, thread_id: str) -> None:
        if thread_id in self.deleted:
            raise engine.ThreadNotFound(thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        if thread_id == LOST_SIDE_QUESTION or thread_id in self.deleted:
            raise engine.ThreadNotFound(thread_id)
        self.deleted.add(thread_id)


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("checkpoints", "fork", "get_thread", "list_threads", "search_threads", "require_deletable", "delete_thread"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def user(postgres_pool, monkeypatch) -> UUID:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    user_id = create_user(postgres_pool)
    ThreadOwners(postgres_pool, user_id).register(PARENT)
    return user_id


@pytest.fixture
def client(user):
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def test_a_side_question_is_owned_readable_by_id_and_absent_from_every_list(fake, client, postgres_pool, user):
    created = client.post(f"/api/threads/{PARENT}/side-questions").json()

    listed_ids = [thread["threadId"] for thread in client.get("/api/threads").json()]
    searched_ids = [result["threadId"] for result in client.get("/api/threads/search", params={"q": "x"}).json()]
    side_question_ids = [thread["threadId"] for thread in client.get(f"/api/threads/{PARENT}/side-questions").json()]

    assert (created["threadId"], created["parentThreadId"]) == (SIDE_QUESTION, PARENT)
    assert fake.calls == [("fork", (PARENT, "cp-2"))]
    assert SIDE_QUESTION in ThreadOwners(postgres_pool, user).owned()
    assert client.get(f"/api/threads/{SIDE_QUESTION}").json()["threadId"] == SIDE_QUESTION
    assert listed_ids == [PARENT]
    assert searched_ids == [PARENT]
    assert side_question_ids == [SIDE_QUESTION]


def test_a_side_question_of_a_reading_thread_without_a_checkpoint_is_reading_too(fake, client, monkeypatch):
    async def no_checkpoints(thread_id: str) -> list[engine.Checkpoint]:
        return []

    async def reading_parent(thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id).model_copy(update={"is_read_only": True})

    async def create_thread(cwd: Path, deviations, role: str, agent=None) -> engine.ThreadSummary:
        return _summary(SIDE_QUESTION)

    async def move_thread(thread_id: str, folder: Path, *, read_only: bool = False) -> engine.ThreadSummary:
        return _summary(thread_id).model_copy(update={"cwd": str(folder), "is_read_only": read_only})

    monkeypatch.setattr(engine, "checkpoints", no_checkpoints)
    monkeypatch.setattr(engine, "get_thread", reading_parent)
    monkeypatch.setattr(engine, "create_thread", create_thread)
    monkeypatch.setattr(engine, "move_thread", move_thread)

    created = client.post(f"/api/threads/{PARENT}/side-questions").json()

    assert (created["threadId"], created["cwd"], created["isReadOnly"]) == (SIDE_QUESTION, "/repo", True)


def test_only_a_side_questions_items_leave_out_what_its_fork_inherited(fake, client, monkeypatch):
    client.post(f"/api/threads/{PARENT}/side-questions")
    now = datetime.now(UTC)
    inherited = [
        _item("user", "parent question", now - timedelta(hours=1)),
        _item("assistant", "parent answer", now - timedelta(minutes=59)),
    ]
    own = [
        _item("user", "side question", now + timedelta(seconds=1)),
        _item("assistant", "side answer", now + timedelta(seconds=2)),
    ]

    async def items(thread_id: str) -> list[engine.Item]:
        return inherited + own

    monkeypatch.setattr(engine, "items", items)

    assert client.get(f"/api/threads/{SIDE_QUESTION}/items").json() == {"items": own, "earlier": None}
    assert client.get(f"/api/threads/{PARENT}/items").json() == {"items": inherited + own, "earlier": None}


def test_deleting_a_thread_deletes_its_side_questions_also_one_the_engine_lost(fake, client, postgres_pool, user):
    owners = ThreadOwners(postgres_pool, user)
    owners.register("other")
    owners.register_side_question(LOST_SIDE_QUESTION, PARENT)
    owners.register_side_question(SIDE_QUESTION, PARENT)
    owners.register_side_question("others-side-question", "other")

    response = client.delete(f"/api/threads/{PARENT}")

    assert response.status_code == 204
    assert fake.deleted == {PARENT, SIDE_QUESTION}
    assert set(owners.owned()) == {"other", "others-side-question"}


def test_a_question_without_a_parent_is_deleted_once(fake, client, postgres_pool, user):
    """One about a factory task is registered as its own parent."""
    owners = ThreadOwners(postgres_pool, user)
    owners.register_side_question(SIDE_QUESTION, SIDE_QUESTION)

    response = client.delete(f"/api/threads/{SIDE_QUESTION}")

    assert response.status_code == 204
    assert fake.deleted == {SIDE_QUESTION}
    assert SIDE_QUESTION not in owners.owned()


@pytest.mark.parametrize(
    ("check_error", "delete_error", "status"),
    [
        (engine.EngineOutdated("no method"), None, 204),
        (engine.ThreadNotFound(PARENT), engine.ThreadNotFound(PARENT), 404),
    ],
    ids=["engine too old for the check", "thread the engine lost"],
)
def test_a_deletion_the_engine_cannot_check_goes_on_as_without_the_check(
    fake, client, postgres_pool, user, monkeypatch, check_error, delete_error, status
):
    owners = ThreadOwners(postgres_pool, user)
    owners.register_side_question(SIDE_QUESTION, PARENT)
    released = []

    async def release(pool, thread_id: str) -> None:
        released.append(thread_id)

    async def check(thread_id: str) -> None:
        raise check_error

    async def delete(thread_id: str) -> None:
        if thread_id == PARENT and delete_error is not None:
            raise delete_error
        await fake.delete_thread(thread_id)

    monkeypatch.setattr(thread_workspaces, "release_opened", release)
    monkeypatch.setattr(engine, "require_deletable", check)
    monkeypatch.setattr(engine, "delete_thread", delete)

    response = client.delete(f"/api/threads/{PARENT}")

    assert (response.status_code, released) == (status, [PARENT])
    assert SIDE_QUESTION in fake.deleted
    assert (PARENT in owners.owned()) == (delete_error is not None)


def test_a_refused_workspace_release_deletes_neither_the_thread_nor_its_side_questions(
    fake, client, postgres_pool, user, monkeypatch
):
    owners = ThreadOwners(postgres_pool, user)
    owners.register_side_question(SIDE_QUESTION, PARENT)

    async def refuse_release(pool, thread_id: str) -> None:
        raise thread_workspaces.WorkspaceEnded("in use")

    monkeypatch.setattr(thread_workspaces, "release_opened", refuse_release)

    response = client.delete(f"/api/threads/{PARENT}")

    assert response.status_code == 409
    assert fake.deleted == set()
    assert set(owners.owned()) == {PARENT, SIDE_QUESTION}


def test_a_held_side_question_refuses_the_deletion_before_anything_changes(
    fake, client, postgres_pool, user, monkeypatch
):
    owners = ThreadOwners(postgres_pool, user)
    owners.register_side_question(SIDE_QUESTION, PARENT)
    owners.register_side_question("held-side-question", PARENT)
    released = []

    async def release(pool, thread_id: str) -> None:
        released.append(thread_id)

    async def check(thread_id: str) -> None:
        if thread_id == "held-side-question":
            raise engine.EngineRejected(409, "open in a terminal", "conflict")

    monkeypatch.setattr(thread_workspaces, "release_opened", release)
    monkeypatch.setattr(engine, "require_deletable", check)

    response = client.delete(f"/api/threads/{PARENT}")

    assert (response.status_code, released, fake.deleted) == (409, [], set())
    assert set(owners.owned()) == {PARENT, SIDE_QUESTION, "held-side-question"}


def test_only_an_ordinary_thread_is_listed(postgres_pool, user):
    owners = ThreadOwners(postgres_pool, user)
    owners.register_side_question(SIDE_QUESTION, PARENT)
    owners.register(FACTORY_SESSION)
    with postgres_pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_factory_sessions (thread_id, session_file, role, caller_kind, caller_id)"
            " VALUES (%s, '/sessions/factory.jsonl', 'coder', 'task', 'task-1')",
            (FACTORY_SESSION,),
        )

    is_listed = {thread_id: owners.is_listed(thread_id) for thread_id in owners.owned()}

    assert owners.listed() == [PARENT]
    assert is_listed == {PARENT: True, SIDE_QUESTION: False, FACTORY_SESSION: False}


def test_another_users_side_questions_stay_hidden(fake, client, postgres_pool, user):
    client.post(f"/api/threads/{PARENT}/side-questions")
    stranger = create_user(postgres_pool)

    assert ThreadOwners(postgres_pool, stranger).side_questions(PARENT) == []
