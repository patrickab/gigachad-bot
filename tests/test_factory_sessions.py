"""Factory agent sessions: the sweep imports each quiet new one once, hidden from lists, owned like the earlier ones."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from lib import engine, factory_sessions
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("clean_database")


def _session(path: Path, session_id: str, cwd: Path, *, quiet: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "session", "version": 3, "id": session_id, "cwd": str(cwd)}) + "\n")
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


async def test_nothing_is_imported_before_any_factory_thread_has_an_owner(postgres_pool, tmp_path, imported) -> None:
    _session(tmp_path / "factory" / "sessions" / "repo" / "2026-12-20T10-00-00-000Z_s1.jsonl", "s1", tmp_path)

    assert await factory_sessions.sweep(postgres_pool, tmp_path) == 0
    assert imported == []
