"""The backend on the Pi engine, which lists sessions on disk itself (contract engine-choice).

The session sweep adopts settled terminal sessions, the owner's open pages hear of threads other workers registered, and
lists leave out import originals their import shows. The engine client is faked.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
from typing import TYPE_CHECKING

import psycopg
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib.threads import engine, factory_sessions, thread_owners
from lib.threads.thread_imports import ImportedThread
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.thread_imports import record_import
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path
    from uuid import UUID

    from psycopg_pool import ConnectionPool

pytestmark = pytest.mark.usefixtures("clean_database", "owner_login")

OWNER_LOGIN = "owner@example.test"
LONG_AGO = "2026-01-01T10:00:00.000Z"
LATER = "2026-01-02T10:00:00.000Z"


@pytest.fixture
def owner_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
    monkeypatch.setattr(factory_sessions, "_warned_owner_problem", None)
    monkeypatch.setattr(factory_sessions, "_warned_record_problem", None)


@pytest.fixture
def owner_id(postgres_pool) -> UUID:
    return create_user(postgres_pool, OWNER_LOGIN)


@pytest.fixture
def owners(postgres_pool, owner_id: UUID) -> ThreadOwners:
    return ThreadOwners(postgres_pool, owner_id)


def _summary(thread_id: str, created_at: str = LONG_AGO, updated_at: str | None = None) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=thread_id,
        cwd="/repo",
        harness="pi-bare",
        model=engine.ModelRef(harness="pi-bare", model="anthropic/sonnet"),
        created_at=created_at,
        updated_at=updated_at or created_at,
        status="idle",
        archived=False,
        pinned=False,
    )


def _session_file(path: Path, session_id: str, *entry_times: str) -> Path:
    """A Pi session file, working in its own folder, with one user message per entry time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": LONG_AGO, "cwd": str(path.parent)}
    entries = [
        {"type": "message", "id": f"e{index}", "parentId": None, "timestamp": at, "message": {"role": "user", "content": "hi"}}
        for index, at in enumerate(entry_times)
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in (header, *entries)))
    return path


def _terminal_session(agent_dir: Path, session_id: str) -> Path:
    """A session a user ran in a terminal: nested under its cwd directory in the live session root."""
    return _session_file(agent_dir / "sessions" / "--repo--" / f"2026-01-01T10-00-00-000Z_{session_id}.jsonl", session_id, LONG_AGO)


def _adopted(pool: ConnectionPool) -> set[str]:
    with pool.connection() as connection:
        return {row[0] for row in connection.execute("SELECT thread_id FROM adopted_threads").fetchall()}


class FakeEngine:
    """Knows `sessions`, serves those in `moved_thread_ids` under another thread id and records every call."""

    def __init__(self) -> None:
        self.sessions: list[engine.ThreadSummary] = []
        self.moved_thread_ids: dict[str, str] = {}
        self.calls: list[str] = []
        self.searched_thread_ids: list[str] = []

    async def harnesses(self) -> list[engine.Harness]:
        self.calls.append("harnesses")
        return [engine.Harness(id="pi-bare", label="Pi", capabilities=["steer"], models=[])]

    async def list_sessions(self) -> list[engine.ThreadSummary]:
        self.calls.append("list_sessions")
        return self.sessions

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self.calls.append(f"get_thread {thread_id}")
        if thread_id in self.moved_thread_ids:
            return _summary(self.moved_thread_ids[thread_id])
        for session in self.sessions:
            if session.thread_id == thread_id:
                return session
        raise engine.ThreadNotFound(thread_id)

    async def list_threads(self, thread_ids) -> list[engine.ThreadSummary]:
        return [_summary(thread_id) for thread_id in thread_ids]

    async def search_threads(self, thread_ids, query: str) -> list[engine.ThreadSearchResult]:
        self.searched_thread_ids = list(thread_ids)
        return []


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("harnesses", "list_sessions", "get_thread", "list_threads", "search_threads"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def client(owner_id: UUID, postgres_pool, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    identity = RequestIdentity(owner_id, OWNER_LOGIN, None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


async def test_an_unowned_settled_terminal_session_is_adopted_once_and_a_fresh_one_is_left_to_its_creator(
    postgres_pool, owners, fake, scratch_pi_agent_dir
) -> None:
    for session_id in ("terminal", "theirs", "being-created"):
        _terminal_session(scratch_pi_agent_dir, session_id)
    other_user = ThreadOwners(postgres_pool, create_user(postgres_pool, "other@example.test"))
    other_user.register("theirs")
    just_now = datetime.now(UTC).isoformat()
    fake.sessions = [_summary("terminal"), _summary("theirs"), _summary("being-created", created_at=just_now)]

    first = await factory_sessions.sweep(postgres_pool)
    again = await factory_sessions.sweep(postgres_pool)
    other_user.register("being-created")

    assert (first, again) == (1, 0)
    assert owners.listed() == ["terminal"]
    assert _adopted(postgres_pool) == {"terminal"}
    assert other_user.listed() == ["being-created", "theirs"]
    assert "harnesses" not in fake.calls


@pytest.mark.parametrize("configured_login", [None, OWNER_LOGIN])
async def test_until_the_owner_resolves_the_sweep_adopts_nothing_and_warns_once(
    postgres_pool, fake, scratch_pi_agent_dir, caplog, monkeypatch: pytest.MonkeyPatch, configured_login
) -> None:
    """A configured login without a user row yet, or no login at all: nothing is adopted, one warning per reason."""
    if configured_login is None:
        monkeypatch.delenv("GIGACHAD_SESSION_OWNER_LOGIN")
    create_user(postgres_pool)
    _terminal_session(scratch_pi_agent_dir, "terminal")
    fake.sessions = [_summary("terminal")]

    with caplog.at_level("WARNING", logger=factory_sessions.log.name):
        unresolved = [await factory_sessions.sweep(postgres_pool) for _ in range(2)]
        warnings_while_unresolved = _sweep_warnings(caplog)
        monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
        owners = ThreadOwners(postgres_pool, create_user(postgres_pool, OWNER_LOGIN))
        resolved = await factory_sessions.sweep(postgres_pool)
        monkeypatch.delenv("GIGACHAD_SESSION_OWNER_LOGIN")
        unresolved_again = [await factory_sessions.sweep(postgres_pool) for _ in range(2)]

    assert (unresolved, resolved, unresolved_again) == ([0, 0], 1, [0, 0])
    assert owners.listed() == ["terminal"]
    assert (warnings_while_unresolved, _sweep_warnings(caplog)) == (1, 2)


def _sweep_warnings(caplog: pytest.LogCaptureFixture) -> int:
    return sum(1 for record in caplog.records if record.name == factory_sessions.log.name)


def _record_created_by_another_backend(*thread_ids: str) -> None:
    """The shared record of app-created thread ids, as a backend with its own database appended to it."""
    record = thread_owners.created_threads_path()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("".join(f"{thread_id}\n" for thread_id in thread_ids))


async def test_a_nested_session_another_backend_created_is_not_adopted_but_a_terminal_one_is(
    postgres_pool, owners, fake, scratch_pi_agent_dir
) -> None:
    """The Pi engine writes the threads it creates nested under `--<cwd>--/` like terminal Pi: only the record of
    created ids tells them apart."""
    _terminal_session(scratch_pi_agent_dir, "created-elsewhere")
    _terminal_session(scratch_pi_agent_dir, "terminal")
    _record_created_by_another_backend("created-elsewhere")
    fake.sessions = [_summary("created-elsewhere"), _summary("terminal")]

    adopted = await factory_sessions.sweep(postgres_pool)

    assert adopted == 1
    assert _adopted(postgres_pool) == {"terminal"}


async def test_an_unowned_engine_thread_is_not_adopted_unless_it_is_a_terminal_session_file(
    postgres_pool, owners, fake, scratch_pi_agent_dir
) -> None:
    """An earlier engine wrote its threads flat into the session root; the engine also lists sessions with no file here."""
    _session_file(scratch_pi_agent_dir / "sessions" / "2026-01-01T10-00-00-000Z_flat.jsonl", "flat", LONG_AGO)
    fake.sessions = [_summary("flat"), _summary("unknown-to-disk")]

    adopted = await factory_sessions.sweep(postgres_pool)

    assert adopted == 0
    assert _adopted(postgres_pool) == set()


async def test_a_sweep_with_no_session_left_to_adopt_makes_no_engine_call(postgres_pool, owners, fake, scratch_pi_agent_dir) -> None:
    for session_id in ("registered", "created-elsewhere"):
        _terminal_session(scratch_pi_agent_dir, session_id)
    owners.register("registered")
    _record_created_by_another_backend("created-elsewhere")
    fake.sessions = [_summary("registered"), _summary("created-elsewhere"), _summary("unknown-to-disk")]

    adopted = await factory_sessions.sweep(postgres_pool)

    assert (adopted, fake.calls) == (0, [])


async def test_known_sessions_are_adopted_newest_first_past_an_unknown_and_a_moved_one(
    postgres_pool, owners, database_url, fake, scratch_pi_agent_dir
) -> None:
    """A session moved from the retired engine is served under its old thread id, never under its file's."""
    for session_id in ("oldest", "unknown", "newest", "moved", "middle"):
        _terminal_session(scratch_pi_agent_dir, session_id)
    fake.sessions = [
        _summary("oldest"),
        _summary("newest", updated_at="2026-01-03T10:00:00.000Z"),
        _summary("middle", updated_at=LATER),
    ]
    fake.moved_thread_ids = {"moved": "retired-engine-thread"}

    with psycopg.connect(database_url, autocommit=True) as listener:
        listener.execute(f"LISTEN {thread_owners.CHANGES_CHANNEL}")
        adopted = await factory_sessions.sweep(postgres_pool)
        announced = [notification.payload for notification in listener.notifies(timeout=5, stop_after=3)]

    assert adopted == 3
    assert announced == ["newest", "middle", "oldest"]
    assert _adopted(postgres_pool) == {"newest", "middle", "oldest"}


def test_the_owners_open_socket_hears_of_a_thread_another_worker_registered(owners, client) -> None:
    with client.websocket_connect("/api/threads/ws", headers={"origin": "http://localhost:2999"}) as socket:
        # Frames are handled in order: the refusal proves the socket is served and its relays listen.
        socket.send_json({"type": "subscribe", "threadId": "unknown"})
        assert socket.receive_json()["type"] == "error"

        # Written to the database alone, as another worker's route does: nothing in this process announces it.
        owners.register_side_question("hidden", "parent")
        owners.register("registered-elsewhere")

        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["registered-elsewhere"]}


def _record_factory_agents(agent_dir: Path, *thread_ids: str) -> None:
    """The factory's record of its agents' threads (contract factory-agent-threads)."""
    record = agent_dir / "factory" / "agent-threads"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("".join(f"{thread_id}\n" for thread_id in thread_ids))


async def test_a_terminal_session_is_adopted_and_one_in_the_factorys_record_is_not(
    postgres_pool, owners, fake, scratch_pi_agent_dir
) -> None:
    _terminal_session(scratch_pi_agent_dir, "terminal")
    _terminal_session(scratch_pi_agent_dir, "agent")
    _record_factory_agents(scratch_pi_agent_dir, "agent", "", "agent", "unknown")
    fake.sessions = [_summary("terminal"), _summary("agent")]

    adopted = await factory_sessions.sweep(postgres_pool)

    assert adopted == 1
    assert _adopted(postgres_pool) == {"terminal"}


def test_a_session_adopted_before_it_was_in_the_factorys_record_leaves_the_lists_and_open_pages_but_stays_owned(
    postgres_pool, owners, fake, client, scratch_pi_agent_dir
) -> None:
    _terminal_session(scratch_pi_agent_dir, "terminal")
    _terminal_session(scratch_pi_agent_dir, "agent")
    fake.sessions = [_summary("terminal"), _summary("agent")]
    asyncio.run(factory_sessions.sweep(postgres_pool))
    _record_factory_agents(scratch_pi_agent_dir, "agent")

    with client.websocket_connect("/api/threads/ws", headers={"origin": "http://localhost:2999"}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "unknown"})
        assert socket.receive_json()["type"] == "error"
        asyncio.run(factory_sessions.sweep(postgres_pool))
        assert socket.receive_json() == {"type": "threads_changed", "threadIds": ["agent"]}

    assert [summary["threadId"] for summary in client.get("/api/threads").json()] == ["terminal"]
    assert not owners.is_listed("agent")
    owners.require("agent")
    assert client.get("/api/threads/agent").json()["threadId"] == "agent"


@pytest.mark.parametrize("record_path", ["created", "factory agents"])
async def test_an_unreadable_record_adopts_nothing(postgres_pool, owners, fake, scratch_pi_agent_dir, record_path) -> None:
    _terminal_session(scratch_pi_agent_dir, "terminal")
    unreadable = {
        "created": thread_owners.created_threads_path(),
        "factory agents": scratch_pi_agent_dir / "factory" / "agent-threads",
    }[record_path]
    unreadable.mkdir(parents=True)
    fake.sessions = [_summary("terminal")]

    adopted = await factory_sessions.sweep(postgres_pool)

    assert adopted == 0
    assert _adopted(postgres_pool) == set()


def test_every_registration_of_a_new_thread_is_recorded_once_and_an_adoption_is_not(postgres_pool, owners) -> None:
    owners.register("created")
    owners.register("created")
    owners.register_side_question("side-question", "created")
    owners.adopt("adopted")

    record = thread_owners.created_threads_path()

    assert record.read_text().splitlines() == ["created", "side-question"]
    assert record.stat().st_mode & 0o777 == 0o600


def _record_continuable_import(postgres_pool, owners: ThreadOwners, thread_id: str, original: Path) -> None:
    owners.register(thread_id)
    record_import(postgres_pool, ImportedThread(thread_id, "pi", original, True, None, synced_last_entry=LONG_AGO))


def _record_synced_and_continued_imports(postgres_pool, owners: ThreadOwners, tmp_path: Path) -> None:
    """Two continuable imports whose originals were adopted, only the second's original got an entry after its sync."""
    synced = _session_file(tmp_path / "2026-01-01T10-00-00-000Z_synced-original.jsonl", "synced-original", LONG_AGO)
    continued = _session_file(tmp_path / "2026-01-01T10-00-00-000Z_continued-original.jsonl", "continued-original", LONG_AGO, LATER)
    _record_continuable_import(postgres_pool, owners, "synced-copy", synced)
    _record_continuable_import(postgres_pool, owners, "continued-copy", continued)
    owners.adopt("synced-original")
    owners.adopt("continued-original")


def test_an_import_original_is_hidden_unless_continued_after_the_last_sync(postgres_pool, owners, fake, client, tmp_path):
    _record_synced_and_continued_imports(postgres_pool, owners, tmp_path)

    listed = [summary["threadId"] for summary in client.get("/api/threads").json()]

    assert sorted(listed) == ["continued-copy", "continued-original", "synced-copy"]


def test_search_leaves_out_the_same_import_originals_as_the_list(postgres_pool, owners, fake, client, tmp_path):
    _record_synced_and_continued_imports(postgres_pool, owners, tmp_path)

    client.get("/api/threads/search", params={"q": "hi"})

    assert sorted(fake.searched_thread_ids) == ["continued-copy", "continued-original", "synced-copy"]
