"""A silent or faked engine and an in-memory repository store for tests that reach the agent threads.

A test module that reaches `lib.threads.engine` or `lib.threads.repository_index`, also through the backend or a helper,
imports both fixtures, which then apply to all its tests: without them its requests are refused and it needs the database.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator
import json

import httpx
import pytest

from lib.threads import engine, repository_index
from lib.threads.repository_index import Repository

TOKEN = "secret-token"
THREAD_ID = "thread-1"
SESSION = {
    "id": THREAD_ID,
    "harness": "pi",
    "model": "claude-sonnet",
    "thinking": "high",
    "workspace": "/home/me/git/app",
    "title": "Fix the tests",
    "createdAt": "2026-11-19T10:00:00.000Z",
    "updatedAt": "2026-11-19T10:05:00.000Z",
    "status": "running",
    "archived": False,
    "pinned": True,
    "parent": "thread-0",
    "harnessSessionId": "pi-session-1",
}


class FakeEngine:
    """Answers `POST /engine/call` per method, once `handle` is genai-host's transport, and keeps the calls.

    answers : dict[str, object]
        tuple -> a refusal, `(status, body)`
        function -> called with the arguments for the answer
        any other value -> the `result`
    """

    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, list]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert (request.method, request.url.path) == ("POST", "/engine/call")
        body = json.loads(request.content)
        self.calls.append((body["method"], body["args"]))
        answer = self.answers[body["method"]]
        answer = answer(body["args"]) if callable(answer) else answer
        if isinstance(answer, tuple):
            status, error = answer
            return httpx.Response(status, json=error)
        return httpx.Response(200, json={"result": answer})

    def args_of(self, method: str) -> list[list]:
        return [args for name, args in self.calls if name == method]


class MemoryRepositoryStore:
    def __init__(self) -> None:
        self.repositories: list[Repository] = []

    def load(self) -> list[Repository]:
        return list(self.repositories)

    def replace(self, repositories: list[Repository]) -> tuple[int, int]:
        old, new = {r.name for r in self.repositories}, {r.name for r in repositories}
        self.repositories = list(repositories)
        return len(new - old), len(old - new)

    def add(self, repository: Repository) -> None:
        self.repositories = [r for r in self.repositories if r.name != repository.name] + [repository]


@pytest.fixture(name="repository_store", autouse=True)
def repository_store_fixture() -> Iterator[MemoryRepositoryStore]:
    store = MemoryRepositoryStore()
    repository_index.use(store)
    yield store
    repository_index.use(None)


@pytest.fixture(name="idle_all_threads_events", autouse=True)
def idle_all_threads_events_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """An all-threads engine stream that stays silent."""

    async def silent_events() -> AsyncIterator[engine.Event]:
        await asyncio.Event().wait()
        yield {}

    async def open_silent_events(cursor: engine.Cursor | None = None) -> AsyncIterator[engine.Event]:
        return silent_events()

    monkeypatch.setattr(engine, "open_all_events", open_silent_events)
