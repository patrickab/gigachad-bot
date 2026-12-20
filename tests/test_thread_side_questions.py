"""/btw side questions (contract thread-tab-parts): hidden forks owned by the user, left out of every thread list."""

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user, route_client

pytestmark = pytest.mark.usefixtures("clean_database")

PARENT = "parent"
SIDE_QUESTION = "side-question"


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


class FakeEngine:
    """Forks into `SIDE_QUESTION`; `search` hits every thread it is asked about."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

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


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("checkpoints", "fork", "get_thread", "list_threads", "search_threads"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def user(postgres_pool, monkeypatch) -> UUID:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    user_id = create_user(postgres_pool)
    ThreadOwners(postgres_pool, user_id).register(PARENT)
    return user_id


@pytest.fixture
def client(user, tmp_path: Path):
    session_file = tmp_path / "sessions" / "--repo--" / "old.jsonl"
    session_file.parent.mkdir(parents=True)
    header = {"type": "session", "version": 3, "id": "old-session", "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    session_file.write_text(json.dumps(header) + "\n")
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    overrides = {get_request_identity: identity, threads.interactive_session_roots: (session_file.parent.parent,)}
    return route_client(threads.router, overrides=overrides)


def test_a_side_question_is_owned_readable_by_id_and_absent_from_every_list(fake, client, postgres_pool, user):
    created = client.post(f"/api/threads/{PARENT}/side-questions").json()

    listed_ids = [thread["threadId"] for thread in client.get("/api/threads").json()]
    searched_ids = [result["threadId"] for result in client.get("/api/threads/search", params={"q": "x"}).json()]
    importable_ids = [session["sessionId"] for session in client.get("/api/threads/importable").json()]
    side_question_ids = [thread["threadId"] for thread in client.get(f"/api/threads/{PARENT}/side-questions").json()]

    assert (created["threadId"], created["parentThreadId"]) == (SIDE_QUESTION, PARENT)
    assert fake.calls == [("fork", (PARENT, "cp-2"))]
    assert SIDE_QUESTION in ThreadOwners(postgres_pool, user).owned()
    assert client.get(f"/api/threads/{SIDE_QUESTION}").json()["threadId"] == SIDE_QUESTION
    assert listed_ids == [PARENT]
    assert searched_ids == [PARENT]
    assert importable_ids == ["old-session"]
    assert side_question_ids == [SIDE_QUESTION]


def test_another_users_side_questions_stay_hidden(fake, client, postgres_pool, user):
    client.post(f"/api/threads/{PARENT}/side-questions")
    stranger = create_user(postgres_pool)

    assert ThreadOwners(postgres_pool, stranger).side_questions(PARENT) == []
