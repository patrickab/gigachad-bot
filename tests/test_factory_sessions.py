"""The session sweep: each quiet new factory session once, hidden from lists; each quiet new terminal session once, listed.

All of it for the user of the configured owner login only.
Also the resync of imports whose original file got quiet new entries, against a stubbed engine.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from lib import engine, factory_sessions
from lib.thread_imports import ImportedThread, ThreadImports
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("clean_database", "owner_login", "importing_catalog")

OWNER_LOGIN = "owner@example.test"


@pytest.fixture
def owner_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configures `OWNER_LOGIN` as the sweep's owner, with no owner problem warned about yet."""
    monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
    monkeypatch.setattr(factory_sessions, "_warned_owner_problem", None)


@pytest.fixture
def importing_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """An engine whose harness imports and resyncs sessions (t3), the catalog the import sweep runs on."""
    harness = engine.Harness(id="pi", label="Pi", capabilities=["importSessions", "resyncSessions"], models=[])

    async def harnesses() -> list[engine.Harness]:
        return [harness]

    monkeypatch.setattr(engine, "harnesses", harnesses)
    monkeypatch.setattr(engine, "_session_handling", None)


def _create_owner(postgres_pool) -> ThreadOwners:
    return ThreadOwners(postgres_pool, create_user(postgres_pool, OWNER_LOGIN))


def _session(path: Path, session_id: str, cwd: Path, *, quiet: bool = True, imported_from: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "session", "version": 3, "id": session_id, "cwd": str(cwd), "timestamp": "2026-12-20T10:00:00Z"}
    if imported_from:
        header["importedFrom"] = imported_from
    path.write_text(json.dumps(header) + "\n")
    if quiet:
        old = time.time() - factory_sessions.QUIET_SECONDS - 60
        os.utime(path, (old, old))
    return path


@pytest.fixture
def imported(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fakes the engine's import: records each imported file, answers a new thread per file."""
    files: list[str] = []

    async def import_session(file: Path) -> SimpleNamespace:
        files.append(str(file))
        return SimpleNamespace(thread_id=f"thread-{len(files)}", model=engine.ModelRef(harness="pi", model="sonnet"))

    async def items(thread_id: str) -> list:
        return []

    async def get_thread(thread_id: str) -> SimpleNamespace:
        return SimpleNamespace(thread_id=thread_id, status="idle")

    async def resync_thread(thread_id: str) -> int:
        return 0

    monkeypatch.setattr(engine, "import_session", import_session)
    monkeypatch.setattr(engine, "items", items)
    monkeypatch.setattr(engine, "get_thread", get_thread)
    monkeypatch.setattr(engine, "resync_thread", resync_thread)
    return files


class _EngineCopy:
    """Fakes the engine's resync: records each call, answers `appended` or raises `refusal`, then lists `items`."""

    def __init__(self) -> None:
        self.resynced: list[str] = []
        self.appended = 0
        self.refusal: Exception | None = None
        self.items: list[dict] = []

    async def resync_thread(self, thread_id: str) -> int:
        self.resynced.append(thread_id)
        if self.refusal is not None:
            raise self.refusal
        return self.appended

    async def list_items(self, thread_id: str) -> list[dict]:
        return self.items


@pytest.fixture
def engine_copy(monkeypatch: pytest.MonkeyPatch, imported: list[str]) -> _EngineCopy:
    copy = _EngineCopy()
    monkeypatch.setattr(engine, "resync_thread", copy.resync_thread)
    monkeypatch.setattr(engine, "items", copy.list_items)
    return copy


async def test_a_quiet_new_session_is_imported_once_and_hidden(postgres_pool, tmp_path, imported) -> None:
    owners = _create_owner(postgres_pool)
    owners.mark_factory_session("earlier", "/old/session.jsonl", "coder", "task", "t0")
    sessions = tmp_path / "factory" / "waves" / "w1" / "sessions"
    done = _session(sessions / "2026-12-20T10-00-00-000Z_s1.jsonl", "s1", tmp_path)
    running = _session(sessions / "2026-12-20T11-00-00-000Z_s2.jsonl", "s2", tmp_path, quiet=False)
    registry = tmp_path / "factory" / "agents" / "t1.jsonl"
    registry.parent.mkdir(parents=True)
    record = {"role": "coder", "caller": {"kind": "task", "id": "t1"}, "session": {"dir": str(sessions), "id": "s1"}}
    registry.write_text(json.dumps(record) + "\n")

    first = await factory_sessions.sweep(postgres_pool, tmp_path)
    again = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert (first, again) == (1, 0)
    assert imported == [str(done)]
    assert str(running) not in owners.factory_session_files()  # still being written
    assert owners.owned() == ["thread-1", "earlier"]
    assert owners.listed() == []
    with postgres_pool.connection() as connection:
        row = connection.execute(
            "SELECT role, caller_kind, caller_id FROM thread_factory_sessions WHERE thread_id = 'thread-1'"
        ).fetchone()
    assert row == ("coder", "task", "t1")


async def test_a_session_outside_the_registry_gets_its_role_from_its_path(postgres_pool, tmp_path, imported) -> None:
    owners = _create_owner(postgres_pool)
    owners.mark_factory_session("earlier", "/old/session.jsonl", "coder", "task", "t0")
    _session(tmp_path / "factory-old-1128" / "scouts" / "task-1" / "2026-11-01T10-00-00-000Z_s9.jsonl", "s9", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 1
    with postgres_pool.connection() as connection:
        (role,) = connection.execute("SELECT role FROM thread_factory_sessions WHERE thread_id = 'thread-1'").fetchone()
    assert role == "scout"


def _factory_owner(postgres_pool) -> ThreadOwners:
    owners = _create_owner(postgres_pool)
    owners.mark_factory_session("earlier", "/old/session.jsonl", "coder", "task", "t0")
    return owners


async def test_a_quiet_terminal_session_is_imported_once_as_a_listed_thread(postgres_pool, tmp_path, imported) -> None:
    owners = _factory_owner(postgres_pool)
    terminal = tmp_path / "sessions" / "--home-repo--"
    done = _session(terminal / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)
    _session(terminal / "2026-12-20T11-00-00-000Z_t2.jsonl", "t2", tmp_path, quiet=False)

    first = await factory_sessions.sweep(postgres_pool, tmp_path)
    again = await factory_sessions.sweep(postgres_pool, tmp_path)

    assert (first, again) == (1, 0)
    assert imported == [str(done)]
    assert owners.listed() == ["thread-1"]
    assert ThreadImports(postgres_pool).by_path(done).thread_id == "thread-1"


async def test_with_several_users_only_the_owner_login_s_user_gets_the_sessions(
    postgres_pool, tmp_path, imported
) -> None:
    others = [ThreadOwners(postgres_pool, create_user(postgres_pool)) for _ in range(2)]
    owners = _create_owner(postgres_pool)
    others.append(ThreadOwners(postgres_pool, create_user(postgres_pool)))
    done = _session(tmp_path / "sessions" / "--home-repo--" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 1
    assert imported == [str(done)]
    assert owners.listed() == ["thread-1"]
    assert [other.owned() for other in others] == [[], [], []]


@pytest.mark.parametrize("configured_login", [None, OWNER_LOGIN])
async def test_until_the_owner_resolves_the_sweep_imports_nothing_and_warns_once(
    postgres_pool, tmp_path, imported, caplog, monkeypatch, configured_login
) -> None:
    if configured_login is None:
        monkeypatch.delenv("GIGACHAD_SESSION_OWNER_LOGIN")
    create_user(postgres_pool)
    _session(tmp_path / "sessions" / "--home-repo--" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)

    with caplog.at_level("WARNING", logger=factory_sessions.log.name):
        unresolved = [await factory_sessions.sweep(postgres_pool, tmp_path) for _ in range(2)]
        warnings_while_unresolved = _sweep_warnings(caplog)
        monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
        owners = _create_owner(postgres_pool)
        resolved = await factory_sessions.sweep(postgres_pool, tmp_path)
        monkeypatch.delenv("GIGACHAD_SESSION_OWNER_LOGIN")
        unresolved_again = [await factory_sessions.sweep(postgres_pool, tmp_path) for _ in range(2)]

    assert (unresolved, resolved, unresolved_again) == ([0, 0], 1, [0, 0])
    assert owners.listed() == ["thread-1"]
    assert (warnings_while_unresolved, _sweep_warnings(caplog)) == (1, 2)


def _sweep_warnings(caplog: pytest.LogCaptureFixture) -> int:
    return sum(1 for record in caplog.records if record.name == factory_sessions.log.name)


async def test_sessions_that_are_threads_already_are_not_imported_as_listed_threads(
    postgres_pool, tmp_path, imported
) -> None:
    owners = _factory_owner(postgres_pool)
    terminal = tmp_path / "sessions" / "--home-repo--"
    clicked = _session(terminal / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)
    owners.register("clicked")
    ThreadImports(postgres_pool).record(ImportedThread("clicked", "pi", clicked, True, None))
    _session(terminal / "2026-12-20T10-00-00-000Z_t2.jsonl", "t2", tmp_path, imported_from="/elsewhere/t2.jsonl")
    factory = _session(tmp_path / "factory" / "sessions" / "repo" / "2026-12-20T10-00-00-000Z_f1.jsonl", "f1", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 1
    assert imported == [str(factory)]
    assert owners.listed() == ["clicked"]


def _append_entry(path: Path, timestamp: str, *, quiet: bool) -> None:
    with path.open("a") as file:
        file.write(json.dumps({"type": "message", "id": timestamp, "timestamp": timestamp}) + "\n")
    modified = time.time() - factory_sessions.QUIET_SECONDS - 60 if quiet else time.time()
    os.utime(path, (modified, modified))


async def test_an_import_whose_original_file_got_quiet_new_entries_is_announced_once(
    postgres_pool, tmp_path, imported
) -> None:
    owners = _factory_owner(postgres_pool)
    original = _session(tmp_path / "elsewhere" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)
    owners.register("followed")
    ThreadImports(postgres_pool).record(ImportedThread("followed", "pi", original, True, None))
    announced: list[str] = []

    async def sweep() -> list[str]:
        announced.clear()
        await factory_sessions.sweep(postgres_pool, tmp_path, lambda user_id, thread_id: announced.append(thread_id))
        return list(announced)

    first_sight = await sweep()
    unchanged = await sweep()
    _append_entry(original, "2026-12-21T10:00:00Z", quiet=False)
    still_written = await sweep()
    _append_entry(original, "2026-12-21T10:05:00Z", quiet=True)
    quiet_with_new_entries = await sweep()
    seen_already = await sweep()

    assert (first_sight, unchanged, still_written) == ([], [], [])
    assert quiet_with_new_entries == ["followed"]
    assert seen_already == []


def _followed_import(postgres_pool, tmp_path) -> Path:
    """A listed import whose engine copy holds its original file's one entry."""
    owners = _factory_owner(postgres_pool)
    original = _session(tmp_path / "elsewhere" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)
    _append_entry(original, "2026-12-21T10:00:00Z", quiet=True)
    owners.register("followed")
    synced = ImportedThread("followed", "pi", original, True, "item-1", synced_last_entry="2026-12-21T10:00:00Z")
    ThreadImports(postgres_pool).record(synced)
    return original


async def test_an_import_whose_original_got_quiet_new_entries_is_resynced_once(
    postgres_pool, tmp_path, engine_copy
) -> None:
    original = _followed_import(postgres_pool, tmp_path)
    _append_entry(original, "2026-12-21T11:00:00Z", quiet=True)
    engine_copy.appended = 1
    engine_copy.items = [{"id": "item-1"}, {"id": "item-2"}]

    await factory_sessions.sweep(postgres_pool, tmp_path)
    await factory_sessions.sweep(postgres_pool, tmp_path)

    assert engine_copy.resynced == ["followed"]
    record = ThreadImports(postgres_pool).by_thread("followed")
    assert (record.history_end_item_id, record.synced_last_entry) == ("item-2", "2026-12-21T11:00:00Z")


async def test_a_conflict_refusal_only_advances_the_marker_and_is_not_retried(
    postgres_pool, tmp_path, engine_copy
) -> None:
    original = _followed_import(postgres_pool, tmp_path)
    _append_entry(original, "2026-12-21T11:00:00Z", quiet=True)
    engine_copy.refusal = engine.EngineRejected(409, "thread diverged", "conflict")
    before = ThreadImports(postgres_pool).by_thread("followed")

    await factory_sessions.sweep(postgres_pool, tmp_path)
    await factory_sessions.sweep(postgres_pool, tmp_path)

    assert engine_copy.resynced == ["followed"]
    after = ThreadImports(postgres_pool).by_thread("followed")
    assert after == dataclasses.replace(before, synced_last_entry="2026-12-21T11:00:00Z")


async def test_an_import_whose_original_has_no_new_entries_is_not_resynced(
    postgres_pool, tmp_path, imported, engine_copy
) -> None:
    _followed_import(postgres_pool, tmp_path)
    terminal = _session(tmp_path / "sessions" / "--home-repo--" / "2026-12-20T10-00-00-000Z_t2.jsonl", "t2", tmp_path)
    _append_entry(terminal, "2026-12-21T09:00:00Z", quiet=True)

    await factory_sessions.sweep(postgres_pool, tmp_path)  # imports the terminal session
    await factory_sessions.sweep(postgres_pool, tmp_path)

    assert imported == [str(terminal)]
    assert engine_copy.resynced == []


async def test_nothing_is_imported_before_any_factory_thread_has_an_owner(postgres_pool, tmp_path, imported) -> None:
    _session(tmp_path / "factory" / "sessions" / "repo" / "2026-12-20T10-00-00-000Z_s1.jsonl", "s1", tmp_path)

    _session(tmp_path / "sessions" / "--home-repo--" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 0
    assert imported == []
