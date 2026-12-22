"""The backend on either agent engine, told apart by the harness catalog alone (contract engine-choice).

An engine whose catalog declares `importSessions` (t3) gets today's import sweep; one without it (Pi) gets adoption,
hidden import originals and whole transcripts. The engine client and its catalog are faked.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib import engine, factory_sessions, thread_imports, thread_owners
from lib.thread_imports import ImportedThread, ThreadImports
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user, route_client

if TYPE_CHECKING:
    from uuid import UUID

pytestmark = pytest.mark.usefixtures("clean_database", "owner_login")

OWNER_LOGIN = "owner@example.test"
LONG_AGO = "2026-01-01T10:00:00.000Z"
LATER = "2026-01-02T10:00:00.000Z"
IMPORTING_CATALOG = ["importSessions", "resyncSessions"]
LISTING_CATALOG = ["steer"]
SOURCES = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def owner_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
    monkeypatch.setattr(factory_sessions, "_warned_owner_problem", None)
    monkeypatch.setattr(factory_sessions, "_warned_catalog_problem", None)
    monkeypatch.setattr(factory_sessions, "_warned_record_problem", None)


@pytest.fixture
def owner_id(postgres_pool) -> UUID:
    return create_user(postgres_pool, OWNER_LOGIN)


@pytest.fixture
def owners(postgres_pool, owner_id: UUID) -> ThreadOwners:
    return ThreadOwners(postgres_pool, owner_id)


def _summary(thread_id: str, created_at: str = LONG_AGO) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=thread_id,
        cwd="/repo",
        harness="pi-bare",
        model=engine.ModelRef(harness="pi-bare", model="anthropic/sonnet"),
        created_at=created_at,
        updated_at=created_at,
        status="idle",
        archived=False,
        pinned=False,
    )


def _session_file(path: Path, session_id: str, *entry_times: str) -> Path:
    """A quiet Pi session file, working in its own folder, with one user message per entry time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": LONG_AGO, "cwd": str(path.parent)}
    entries = [
        {"type": "message", "id": f"e{index}", "parentId": None, "timestamp": at, "message": {"role": "user", "content": "hi"}}
        for index, at in enumerate(entry_times)
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in (header, *entries)))
    quiet = time.time() - factory_sessions.QUIET_SECONDS - 60
    os.utime(path, (quiet, quiet))
    return path


class FakeEngine:
    """Answers its catalog of one harness with `capabilities` (unreadable when None), lists `sessions` and records
    which session work it was asked for."""

    def __init__(self) -> None:
        self.capabilities: list[str] | None = LISTING_CATALOG
        self.sessions: list[engine.ThreadSummary] = []
        self.calls: list[str] = []
        self.searched_thread_ids: list[str] = []

    async def harnesses(self) -> list[engine.Harness]:
        if self.capabilities is None:
            raise engine.EngineUnavailable("pi-host is down")
        return [engine.Harness(id="pi-bare", label="Pi", capabilities=self.capabilities, models=[])]

    async def list_sessions(self) -> list[engine.ThreadSummary]:
        self.calls.append("list_sessions")
        return self.sessions

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        return [_summary(thread_id) for thread_id in thread_ids]

    async def search_threads(self, thread_ids, query: str) -> list[engine.ThreadSearchResult]:
        self.searched_thread_ids = list(thread_ids)
        return []

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id)

    async def items(self, thread_id: str) -> list[engine.Item]:
        return [{"id": item_id, "type": "assistant", "text": item_id} for item_id in ("p1", "p2", "own")]

    async def import_session(self, file: Path) -> engine.ThreadSummary:
        self.calls.append("import_session")
        return _summary(f"import-of-{file.stem}")

    async def resync_thread(self, thread_id: str) -> int:
        self.calls.append("resync_thread")
        return 0


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = FakeEngine()
    for name in (
        "harnesses",
        "list_sessions",
        "list_threads",
        "search_threads",
        "get_thread",
        "items",
        "import_session",
        "resync_thread",
    ):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    monkeypatch.setattr(engine, "_session_handling", None)
    return fake


def _read_catalog(fake: FakeEngine, capabilities: list[str]) -> None:
    """The catalog *capabilities* as the backend knows it after a sweep read it."""
    fake.capabilities = capabilities
    asyncio.run(engine.read_session_handling())


@pytest.fixture
def client(owner_id: UUID, postgres_pool, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    identity = RequestIdentity(owner_id, OWNER_LOGIN, None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def _record_continuable_import(postgres_pool, owners: ThreadOwners, thread_id: str, original: Path, history_end=None):
    owners.register(thread_id)
    imported = ImportedThread(thread_id, "pi", original, True, history_end, synced_last_entry=LONG_AGO)
    ThreadImports(postgres_pool).record(imported)


async def test_an_unowned_settled_terminal_session_is_adopted_once_and_a_fresh_one_is_left_to_its_creator(
    postgres_pool, owners, fake, tmp_path
) -> None:
    sessions_root = tmp_path / "sessions"
    for session_id in ("terminal", "theirs", "being-created"):
        _session_file(sessions_root / "--repo--" / f"2026-01-01T10-00-00-000Z_{session_id}.jsonl", session_id, LONG_AGO)
    other_user = ThreadOwners(postgres_pool, create_user(postgres_pool, "other@example.test"))
    other_user.register("theirs")
    just_now = datetime.now(UTC).isoformat()
    fake.sessions = [_summary("terminal"), _summary("theirs"), _summary("being-created", created_at=just_now)]

    first = await factory_sessions.sweep(postgres_pool, tmp_path)
    again = await factory_sessions.sweep(postgres_pool, tmp_path, is_import_enabled=False)
    other_user.register("being-created")

    assert (first, again) == (1, 0)
    assert owners.listed() == ["terminal"]
    assert owners.adopted() == {"terminal"}
    assert other_user.listed() == ["being-created", "theirs"]


def _record_created_by_another_backend(*thread_ids: str) -> None:
    """The shared record of app-created thread ids, as a backend with its own database appended to it."""
    record = thread_owners.created_threads_path()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("".join(f"{thread_id}\n" for thread_id in thread_ids))


async def test_a_nested_session_another_backend_created_is_not_adopted_but_a_terminal_one_is(
    postgres_pool, owners, fake, tmp_path
) -> None:
    """The Pi engine writes the threads it creates nested under `--<cwd>--/` like terminal Pi: only the record of
    created ids tells them apart."""
    nested_root = tmp_path / "sessions" / "--repo--"
    _session_file(nested_root / "2026-01-01T10-00-00-000Z_created-elsewhere.jsonl", "created-elsewhere", LONG_AGO)
    _session_file(nested_root / "2026-01-01T10-00-00-000Z_terminal.jsonl", "terminal", LONG_AGO)
    _record_created_by_another_backend("created-elsewhere")
    fake.sessions = [_summary("created-elsewhere"), _summary("terminal")]

    adopted = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert adopted == 1
    assert owners.adopted() == {"terminal"}


async def test_an_unowned_engine_thread_is_not_adopted_unless_it_is_a_terminal_session_file(
    postgres_pool, owners, fake, tmp_path
) -> None:
    """t3 writes its threads flat into the session root; the engine also lists sessions with no file here at all."""
    _session_file(tmp_path / "sessions" / "2026-01-01T10-00-00-000Z_t3-made.jsonl", "t3-made", LONG_AGO)
    fake.sessions = [_summary("t3-made"), _summary("unknown-to-disk")]

    adopted = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert adopted == 0
    assert owners.adopted() == set()


async def test_an_unreadable_record_of_created_threads_adopts_nothing(postgres_pool, owners, fake, tmp_path) -> None:
    _session_file(tmp_path / "sessions" / "--repo--" / "2026-01-01T10-00-00-000Z_terminal.jsonl", "terminal", LONG_AGO)
    thread_owners.created_threads_path().mkdir(parents=True)
    fake.sessions = [_summary("terminal")]

    adopted = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert adopted == 0
    assert owners.adopted() == set()


async def test_an_imported_terminal_session_is_not_recorded_as_created_so_the_pi_engine_adopts_it_later(
    postgres_pool, owners, fake, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An import copy's id is the terminal session's own id: recording it would hide the session from adoption."""
    _session_file(tmp_path / "sessions" / "--repo--" / "2026-01-01T10-00-00-000Z_terminal.jsonl", "terminal", LONG_AGO)

    async def import_under_the_sessions_own_id(file: Path) -> engine.ThreadSummary:
        return _summary("terminal")

    monkeypatch.setattr(engine, "import_session", import_under_the_sessions_own_id)
    fake.capabilities = IMPORTING_CATALOG
    imported = await factory_sessions.sweep(postgres_pool, tmp_path)
    owners.register("created")
    owners.forget("terminal")  # as in the database of a backend that did not import it
    fake.capabilities = LISTING_CATALOG
    fake.sessions = [_summary("terminal")]
    adopted = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert (imported, adopted) == (1, 1)
    assert thread_owners.created_thread_ids() == {"created"}
    assert owners.adopted() == {"terminal"}


def test_every_registration_of_a_new_thread_is_recorded_once_and_an_adoption_is_not(postgres_pool, owners) -> None:
    owners.register_import("imported")
    owners.register("created")
    owners.register("created")
    owners.register_side_question("side-question", "created")
    owners.adopt("adopted")

    record = thread_owners.created_threads_path()

    assert record.read_text().splitlines() == ["created", "side-question"]
    assert record.stat().st_mode & 0o777 == 0o600


def _sessions_to_import_and_resync(postgres_pool, owners: ThreadOwners, agent_dir: Path) -> None:
    """A quiet factory session, a quiet terminal session and an import whose original got a later entry."""
    factory_session = agent_dir / "factory" / "waves" / "w1" / "sessions" / "2026-01-01T10-00-00-000Z_coder.jsonl"
    _session_file(factory_session, "coder", LONG_AGO)
    _session_file(agent_dir / "sessions" / "--repo--" / "2026-01-01T10-00-00-000Z_terminal.jsonl", "terminal", LONG_AGO)
    original = _session_file(agent_dir / "original.jsonl", "original", LONG_AGO, LATER)
    _record_continuable_import(postgres_pool, owners, "copy", original)


@pytest.mark.parametrize(
    ("capabilities", "expected_calls"),
    [
        (LISTING_CATALOG, ["list_sessions"]),
        (IMPORTING_CATALOG, ["import_session", "import_session", "resync_thread"]),
        (None, []),
    ],
    ids=["lists-sessions-itself", "imports-sessions", "catalog-unreadable"],
)
async def test_the_catalog_decides_between_adoption_and_import(
    postgres_pool, owners, fake, tmp_path, capabilities, expected_calls
) -> None:
    _sessions_to_import_and_resync(postgres_pool, owners, tmp_path)
    fake.capabilities = capabilities
    fake.sessions = [_summary("terminal")]

    await factory_sessions.sweep(postgres_pool, tmp_path)

    assert fake.calls == expected_calls
    assert ("terminal" in owners.adopted()) is (capabilities == LISTING_CATALOG)


@pytest.mark.parametrize(("capabilities", "is_offered"), [(IMPORTING_CATALOG, True), (LISTING_CATALOG, False)])
def test_an_adopted_sessions_file_is_offered_for_import_where_the_engine_imports(
    postgres_pool, owners, fake, tmp_path, capabilities, is_offered
) -> None:
    _read_catalog(fake, capabilities)
    terminal_file = tmp_path / "sessions" / "--repo--" / "2026-01-01T10-00-00-000Z_terminal.jsonl"
    session_file = _session_file(terminal_file, "terminal", LONG_AGO)
    owners.adopt("terminal")

    offered = thread_imports.importable_sessions([tmp_path / "sessions"], ThreadImports(postgres_pool), owners)

    assert ([listing.path for listing in offered] == [session_file]) is is_offered


def _record_synced_and_continued_imports(postgres_pool, owners: ThreadOwners, fake: FakeEngine, tmp_path: Path) -> None:
    """Two continuable imports of a listing engine, only the second's original got an entry after its sync."""
    _read_catalog(fake, LISTING_CATALOG)
    synced = _session_file(tmp_path / "synced.jsonl", "synced-original", LONG_AGO)
    continued = _session_file(tmp_path / "continued.jsonl", "continued-original", LONG_AGO, LATER)
    _record_continuable_import(postgres_pool, owners, "synced-copy", synced)
    _record_continuable_import(postgres_pool, owners, "continued-copy", continued)
    owners.adopt("synced-original")
    owners.adopt("continued-original")


def test_an_import_original_is_hidden_unless_continued_after_the_last_sync(postgres_pool, owners, fake, client, tmp_path):
    _record_synced_and_continued_imports(postgres_pool, owners, fake, tmp_path)

    listed = [summary["threadId"] for summary in client.get("/api/threads").json()]

    assert sorted(listed) == ["continued-copy", "continued-original", "synced-copy"]


def test_search_leaves_out_the_same_import_originals_as_the_list(postgres_pool, owners, fake, client, tmp_path):
    _record_synced_and_continued_imports(postgres_pool, owners, fake, tmp_path)

    client.get("/api/threads/search", params={"q": "hi"})

    assert sorted(fake.searched_thread_ids) == ["continued-copy", "continued-original", "synced-copy"]


@pytest.mark.parametrize(
    ("capabilities", "item_ids", "history_ids"),
    [(LISTING_CATALOG, ["p1", "p2", "own"], []), (IMPORTING_CATALOG, ["own"], ["history:e0"])],
)
def test_an_engine_threads_transcript_carries_history_items_only_where_the_engine_imports(
    postgres_pool, owners, fake, client, tmp_path, capabilities, item_ids, history_ids
):
    _read_catalog(fake, capabilities)
    original = _session_file(tmp_path / "original.jsonl", "original", LONG_AGO)
    _record_continuable_import(postgres_pool, owners, "copy", original, history_end="p2")

    items = client.get("/api/threads/copy/items").json()["items"]
    history = client.get("/api/threads/copy/history").json()["items"]

    assert [item["id"] for item in items] == item_ids
    assert [item["itemId"] for item in history] == history_ids


@pytest.mark.usefixtures("fake")
def test_nothing_in_the_backend_reads_the_engine_setting() -> None:
    backend_sources = [SOURCES / "config.py", *(SOURCES / "backend").rglob("*.py"), *(SOURCES / "lib").rglob("*.py")]
    readers = [path for path in backend_sources if "GIGACHAD_ENGINE" in path.read_text(errors="replace")]

    assert readers == []
