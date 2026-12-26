"""Stubs that give tests of the backend and the thread modules a silent or faked engine and an in-memory store (package threads).

- `FakeEngine` answers genai-host's engine route in a test that hands `handle` to genai-host's transport
- Both fixtures apply to every test of a module that imports them
- A test module imports both when it reaches `lib.threads.engine` or `lib.threads.repository_index`, also through the backend
  or a helper: without them its genai-host requests are refused (`tests/__init__.py`) and it needs the database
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
    """Answers `POST /engine/call` per method: a value is the `result`, a `(status, body)` tuple a refusal. Calls are kept."""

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
    """`repository_index.RepositoryStore` in a list."""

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
    """Pi's start folders in memory, so route tests never need the database for them."""
    store = MemoryRepositoryStore()
    repository_index.use(store)
    yield store
    repository_index.use(None)


@pytest.fixture(name="idle_all_threads_events", autouse=True)
def idle_all_threads_events_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """An all-threads engine stream that stays silent, so no thread socket's summary watch reaches genai-host."""

    async def silent_events() -> AsyncIterator[engine.Event]:
        await asyncio.Event().wait()
        yield {}

    async def open_silent_events(cursor: engine.Cursor | None = None) -> AsyncIterator[engine.Event]:
        return silent_events()

    monkeypatch.setattr(engine, "open_all_events", open_silent_events)
