"""The session sweep: each quiet new factory session once, hidden from lists; each quiet new terminal session once, listed."""

from __future__ import annotations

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

pytestmark = pytest.mark.usefixtures("clean_database")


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
        return SimpleNamespace(thread_id=f"thread-{len(files)}")

    async def items(thread_id: str) -> list:
        return []

    monkeypatch.setattr(engine, "import_session", import_session)
    monkeypatch.setattr(engine, "items", items)
    return files


async def test_a_quiet_new_session_is_imported_once_and_hidden(postgres_pool, tmp_path, imported) -> None:
    owners = ThreadOwners(postgres_pool, create_user(postgres_pool))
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
    owners = ThreadOwners(postgres_pool, create_user(postgres_pool))
    owners.mark_factory_session("earlier", "/old/session.jsonl", "coder", "task", "t0")
    _session(tmp_path / "factory-old-1128" / "scouts" / "task-1" / "2026-11-01T10-00-00-000Z_s9.jsonl", "s9", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 1
    with postgres_pool.connection() as connection:
        (role,) = connection.execute("SELECT role FROM thread_factory_sessions WHERE thread_id = 'thread-1'").fetchone()
    assert role == "scout"


def _factory_owner(postgres_pool) -> ThreadOwners:
    owners = ThreadOwners(postgres_pool, create_user(postgres_pool))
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


async def test_nothing_is_imported_before_any_factory_thread_has_an_owner(postgres_pool, tmp_path, imported) -> None:
    _session(tmp_path / "factory" / "sessions" / "repo" / "2026-12-20T10-00-00-000Z_s1.jsonl", "s1", tmp_path)

    _session(tmp_path / "sessions" / "--home-repo--" / "2026-12-20T10-00-00-000Z_t1.jsonl", "t1", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 0
    assert imported == []
