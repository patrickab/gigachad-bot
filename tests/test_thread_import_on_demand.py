"""On-demand import of interactive Pi and OMP session files (contract pi-tab-threads, "Old interactive sessions").

`/api/threads/importable` and `/api/threads/import` over a faked `lib.engine` and session roots in a temp dir.
"""

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine, pi_session_files
from lib.thread_imports import ImportedThread, ThreadImports
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user, route_client

pytestmark = pytest.mark.usefixtures("clean_database")

ENGINE_THREAD = "engine-thread"
# Terminal Pi and OMP keep a session under its cwd directory; the engine's Pi instance writes its threads flat into a root
CWD_DIR = "--repo--"


def _write_session(
    path: Path,
    session_id: str,
    *entries: dict[str, Any],
    title_line: str | None = None,
    imported_from: str | None = None,
) -> Path:
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    if imported_from is not None:
        header["importedFrom"] = imported_from
    lines = [] if title_line is None else [{"type": "title", "v": 1, "title": title_line}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in (*lines, header, *entries)))
    return path


def _summary(thread_id: str) -> engine.ThreadSummary:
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
    )


class FakeEngine:
    """Imports every file as `ENGINE_THREAD`, or refuses every one when `refuses` is set."""

    def __init__(self) -> None:
        self.refuses = False
        self.imported_files: list[Path] = []

    async def import_session(self, file: Path) -> engine.ThreadSummary:
        if self.refuses:
            raise engine.EngineRejected(422, "cwd does not exist", "invalid")
        self.imported_files.append(file)
        return _summary(ENGINE_THREAD)

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id)

    async def items(self, thread_id: str) -> list[engine.Item]:
        return [{"id": "projected", "type": "assistant", "text": "old"}]

    async def set_archived(self, thread_id: str, archived: bool) -> None:
        pass


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("import_session", "get_thread", "items", "set_archived"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, ...]:
    return (tmp_path / "sessions", tmp_path / "sessions-archive", tmp_path / "omp")


@pytest.fixture
def user(postgres_pool, monkeypatch, tmp_path: Path) -> UUID:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return create_user(postgres_pool)


@pytest.fixture
def client(user, roots):
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    overrides = {get_request_identity: identity, threads.interactive_session_roots: roots}
    return route_client(threads.router, overrides=overrides)


def test_importable_lists_only_unrecorded_interactive_files(fake, client, roots, postgres_pool, user, tmp_path):
    live, archive, omp = roots
    _write_session(live / CWD_DIR / "a_live.jsonl", "live")
    _write_session(archive / CWD_DIR / "b_archived.jsonl", "archived")
    _write_session(omp / CWD_DIR / "c_omp.jsonl", "omp", title_line="OMP title")
    recorded_file = _write_session(live / CWD_DIR / "d_recorded.jsonl", "recorded")
    _write_session(tmp_path / "factory" / "e_factory.jsonl", "factory")
    # The engine's own file of a thread (archived ones included) is that thread, never a session to import
    _write_session(live / CWD_DIR / "f_engine.jsonl", "done")
    _write_session(live / CWD_DIR / "g_other_user.jsonl", "foreign")
    # The engine's copy of an imported session outlives its thread and may be another backend's: never listed
    _write_session(live / CWD_DIR / "h_engine_copy.jsonl", "copy", imported_from=str(live / CWD_DIR / "a_live.jsonl"))
    _write_session(live / "i_engine_thread.jsonl", "flat")
    ThreadOwners(postgres_pool, create_user(postgres_pool)).register("foreign")
    ThreadOwners(postgres_pool, user).register("done")
    ThreadImports(postgres_pool).record(ImportedThread("done", "pi", recorded_file, True, None))

    listed = {session["sessionId"]: session for session in client.get("/api/threads/importable").json()}
    archived_only = client.get("/api/threads/importable", params={"archived": True}).json()

    assert set(listed) == {"live", "archived", "omp"}
    assert listed["omp"]["source"] == "omp" and listed["omp"]["title"] == "OMP title"
    assert [session["sessionId"] for session in archived_only] == ["archived"]
    assert client.post("/api/threads/import", json={"sessionId": "factory"}).status_code == 404
    factory_roots = (Path.home() / ".pi" / "agent" / "factory", Path.home() / ".pi" / "memory_store")
    assert not set(factory_roots) & set(pi_session_files.INTERACTIVE_SESSION_ROOTS)


def test_import_returns_the_existing_thread_for_an_imported_path(fake, client, roots, postgres_pool):
    _write_session(roots[0] / CWD_DIR / "live.jsonl", "live")

    first = client.post("/api/threads/import", json={"sessionId": "live"})
    second = client.post("/api/threads/import", json={"sessionId": "live"})

    assert first.status_code == second.status_code == 200
    assert first.json()["threadId"] == second.json()["threadId"] == ENGINE_THREAD
    assert ThreadImports(postgres_pool).by_thread(ENGINE_THREAD).native_session_id() == "live"
    assert len(fake.imported_files) == 1
    assert client.get("/api/threads/importable").json() == []


def test_an_omp_file_is_imported_through_its_pi_translation(fake, client, roots, postgres_pool):
    omp_file = _write_session(
        roots[2] / CWD_DIR / "omp.jsonl",
        "omp",
        {"type": "model_change", "id": "m1", "parentId": None, "model": "anthropic/opus"},
        {"type": "credential_pin", "id": "c1", "parentId": "m1"},
        {"type": "message", "id": "u1", "parentId": "c1", "message": {"role": "user", "content": "hi"}},
        title_line="OMP title",
    )

    summary = client.post("/api/threads/import", json={"sessionId": "omp"}).json()

    translated = [json.loads(line) for line in fake.imported_files[0].read_text().splitlines()]
    assert fake.imported_files[0] != omp_file
    assert translated[0] == {"type": "session", "version": 3, "id": "omp", "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    assert [(entry["id"], entry["parentId"]) for entry in translated[1:]] == [("m1", None), ("u1", "m1")]
    assert (translated[1]["provider"], translated[1]["modelId"]) == ("anthropic", "opus")
    assert summary["imported"] == {"source": "omp", "path": str(omp_file), "continuable": True}
    assert ThreadImports(postgres_pool).by_path(omp_file).history_end_item_id == "projected"


def test_an_engine_refusal_yields_the_read_only_pi_import_thread(fake, client, roots, postgres_pool):
    fake.refuses = True
    session_file = _write_session(roots[1] / "old.jsonl", "old")

    response = client.post("/api/threads/import", json={"sessionId": "old"})

    assert response.status_code == 200
    summary = response.json()
    assert summary["threadId"] == "pi-import:old"
    assert summary["imported"] == {"source": "pi", "path": str(session_file), "continuable": False}
    assert summary["archived"] is True
    assert ThreadImports(postgres_pool).by_thread("pi-import:old").native_session_id() == "old"
    assert [thread["threadId"] for thread in client.get("/api/threads").json()] == ["pi-import:old"]
