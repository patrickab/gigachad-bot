"""`/api/threads` for imported threads, the engine faked: continuable ones from the engine, read-only ones from files."""

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib.threads import engine
from lib.threads.thread_imports import ImportedThread, ThreadImports
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.thread_imports import record_import
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

CONTINUED = "engine-thread"
READ_ONLY = "pi-import:old"
READ_ONLY_ARCHIVED = "pi-import:archived"


def _session_lines(session_id: str, *entries: dict[str, Any]) -> str:
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    return "".join(json.dumps(line) + "\n" for line in (header, *entries))


def _user_message(entry_id: str, text: str, parent_id: str | None = None) -> dict[str, Any]:
    return {"type": "message", "id": entry_id, "parentId": parent_id, "message": {"role": "user", "content": text}}


def _summary(thread_id: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title="continued",
        cwd="/repo",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="anthropic/sonnet"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="idle",
        archived=False,
        pinned=False,
    )


class FakeEngine:
    """The engine holds only `CONTINUED`, its transcript three items."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        self.calls.append(("list_threads", (list(thread_ids),)))
        return [_summary(thread_id) for thread_id in thread_ids if thread_id == CONTINUED]

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self.calls.append(("get_thread", (thread_id,)))
        return _summary(thread_id)

    async def items(self, thread_id: str) -> list[engine.Item]:
        return [{"id": item_id, "type": "assistant", "text": item_id} for item_id in ("p1", "p2", "own")]

    async def send(self, thread_id, text, images, mode) -> None:
        self.calls.append(("send", (thread_id, text)))

    async def set_archived(self, thread_id: str, archived: bool) -> None:
        self.calls.append(("set_archived", (thread_id, archived)))

    async def require_deletable(self, thread_id: str) -> None:
        self.calls.append(("require_deletable", (thread_id,)))

    async def delete_thread(self, thread_id: str) -> None:
        self.calls.append(("delete_thread", (thread_id,)))


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("list_threads", "get_thread", "items", "send", "set_archived", "require_deletable", "delete_thread"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def user(postgres_pool, monkeypatch, tmp_path: Path) -> UUID:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    user_id = create_user(postgres_pool)
    owners = ThreadOwners(postgres_pool, user_id)

    continued_file = tmp_path / "continued.jsonl"
    continued_file.write_text(_session_lines("continued-session", _user_message("u1", "before the import")))
    read_only_file = tmp_path / "old.jsonl"
    read_only_file.write_text(
        _session_lines(
            "old-session",
            {"type": "model_change", "id": "m1", "parentId": None, "provider": "anthropic", "modelId": "opus"},
            {"type": "thinking_level_change", "id": "t1", "parentId": "m1", "thinkingLevel": "high"},
            {"type": "session_info", "id": "s1", "parentId": "t1", "timestamp": "2026-01-02T09:00:00Z", "name": "Old"},
            _user_message("u1", "before the import", parent_id="s1"),
        )
    )
    archived_file = tmp_path / "archived.jsonl"
    archived_file.write_text(_session_lines("archived-session"))

    for thread_id, path, history_end in (
        (CONTINUED, continued_file, "p2"),
        (READ_ONLY, read_only_file, None),
        (READ_ONLY_ARCHIVED, archived_file, None),
    ):
        owners.register(thread_id)
        continuable = thread_id == CONTINUED
        archived = thread_id == READ_ONLY_ARCHIVED
        record_import(postgres_pool, ImportedThread(thread_id, "pi", path, continuable, history_end, archived=archived))
    return user_id


@pytest.fixture
def client(user):
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def test_a_continuable_import_carries_imported_and_answers_the_engines_whole_transcript(fake, client, tmp_path):
    summary = client.get(f"/api/threads/{CONTINUED}").json()
    items = client.get(f"/api/threads/{CONTINUED}/items").json()
    history = client.get(f"/api/threads/{CONTINUED}/history").json()

    assert summary["imported"] == {"source": "pi", "path": str(tmp_path / "continued.jsonl"), "continuable": True}
    assert [item["id"] for item in items["items"]] == ["p1", "p2", "own"]
    assert history == {"items": [], "complete": True, "after": None}


def test_a_read_only_imports_history_answers_its_files_items_with_history_ids(fake, client):
    response = client.get(f"/api/threads/{READ_ONLY}/history")

    assert response.status_code == 200
    assert response.json() == {
        "items": [{"itemId": "history:u1", "kind": "user", "text": "before the import", "images": [], "contextLabels": []}],
        "complete": True,
        "after": None,
    }


def test_a_read_only_import_is_listed_and_fetched_from_its_file(fake, client, tmp_path):
    listed = client.get("/api/threads").json()
    fetched = client.get(f"/api/threads/{READ_ONLY}").json()

    assert [summary["threadId"] for summary in listed] == [READ_ONLY_ARCHIVED, READ_ONLY, CONTINUED]
    assert fake.calls[0] == ("list_threads", ([CONTINUED],))
    assert fetched == {
        "threadId": READ_ONLY,
        "title": "Old",
        "cwd": "/repo",
        "harness": "pi",
        "model": {"harness": "pi", "model": "anthropic/opus", "thinking": "high"},
        "role": None,
        "agent": None,
        "createdAt": "2026-01-01T10:00:00Z",
        "updatedAt": "2026-01-02T09:00:00Z",
        "status": "idle",
        "archived": False,
        "pinned": False,
        "isReadOnly": False,
        "parentThreadId": None,
        "harnessSessionId": None,
        "imported": {"source": "pi", "path": str(tmp_path / "old.jsonl"), "continuable": False},
        "isSupervisor": False,
    }
    assert client.get(f"/api/threads/{READ_ONLY}/items").json() == {"items": [], "earlier": None}


@pytest.mark.parametrize(("archived", "expected"), [("true", [READ_ONLY_ARCHIVED]), ("false", [READ_ONLY, CONTINUED])])
def test_read_only_imports_honour_the_archived_filter(fake, client, archived, expected):
    listed = client.get("/api/threads", params={"archived": archived}).json()

    assert [summary["threadId"] for summary in listed] == expected


def test_a_read_only_import_answers_409_on_send_without_reaching_the_engine(fake, client):
    response = client.post(f"/api/threads/{READ_ONLY}/send", json={"text": "hi", "mode": "prompt"})

    assert response.status_code == 409
    assert response.json() == {"detail": "read-only imported thread"}
    assert fake.calls == []


def test_a_read_only_import_is_archived_in_its_record_and_deleted_without_the_engine(fake, client, user, postgres_pool):
    imports = ThreadImports(postgres_pool)

    assert client.post(f"/api/threads/{READ_ONLY}/archive", json={"archived": True}).status_code == 204
    archived_record = imports.by_thread(READ_ONLY)
    assert archived_record is not None and archived_record.archived

    assert client.delete(f"/api/threads/{READ_ONLY}").status_code == 204
    assert client.get(f"/api/threads/{READ_ONLY}").status_code == 404
    assert [name for name, _ in fake.calls if name in ("set_archived", "require_deletable", "delete_thread")] == []
