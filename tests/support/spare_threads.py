"""Fixtures for tests that start threads and their spares on a faked engine, which numbers its threads from `thread-1`.

`start` needs `user`, `fake` and `slots` imported beside it, and the fixtures of `tests.support.database`.
"""

import asyncio
from pathlib import Path
from uuid import UUID

import pytest

from lib.threads import engine, spare_threads
from tests.support.database import create_user

OPUS = engine.ModelRef(harness="pi", model="anthropic/opus")


class FakeEngine:
    def __init__(self) -> None:
        self.models: dict[str, engine.ModelRef] = {}
        self.cwds: dict[str, str] = {}
        self.processes: list[str] = []
        self.create_failures: list[Exception] = []
        self.command_failures: list[Exception] = []
        self.worktree = False
        self.created = 0

    async def resolve(self, _cwd, _role, _deviations=None, _agent=None) -> engine.Resolution:
        return engine.Resolution(
            harness="pi", model="anthropic/opus", thinking=None, server_tools={}, provenance=[], layers=[], version="v",
            worktree=self.worktree,
        )

    async def create_thread(self, cwd, deviations, role=engine.CODING_ROLE, title=None, agent=None) -> engine.ThreadSummary:
        if self.create_failures:
            raise self.create_failures.pop(0)
        self.created += 1
        thread_id = f"thread-{self.created}"
        self.cwds[thread_id] = str(cwd)
        self.models[thread_id] = engine.ModelRef(harness="pi", model=deviations.model or "anthropic/opus")
        return await self.get_thread(thread_id)

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        if thread_id not in self.cwds:
            raise engine.ThreadNotFound(thread_id)
        return engine.ThreadSummary(
            thread_id=thread_id, title=None, cwd=self.cwds[thread_id], harness="pi", model=self.models[thread_id],
            created_at="2026-11-19T10:00:00Z", updated_at="2026-11-19T10:00:00Z", status="idle", archived=False, pinned=False,
        )

    async def commands(self, thread_id: str) -> list[engine.HarnessCommand]:
        await self.get_thread(thread_id)
        if self.command_failures:
            raise self.command_failures.pop(0)
        self.processes.append(thread_id)
        return []

    async def set_model(self, thread_id: str, model: engine.ModelRef) -> None:
        self.models[thread_id] = model

    async def require_deletable(self, thread_id: str) -> None:
        await self.get_thread(thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        if self.cwds.pop(thread_id, None) is None:
            raise engine.ThreadNotFound(thread_id)


@pytest.fixture(name="fake")
def fake_fixture(monkeypatch, tmp_path) -> FakeEngine:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    fake = FakeEngine()
    for name in ("resolve", "create_thread", "get_thread", "commands", "set_model", "require_deletable", "delete_thread"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture(name="slots")
def slots_fixture(monkeypatch) -> None:
    """A machine with room for two spares."""

    class Machine:
        agent_slots = 20

    monkeypatch.setattr(spare_threads, "machine_settings", Machine)


@pytest.fixture(name="user")
def user_fixture(postgres_pool) -> UUID:
    return create_user(postgres_pool)


@pytest.fixture(name="start")
def start_fixture(postgres_pool, user, fake, slots):
    def run(cwd: str = "/repo", model: engine.ModelRef | None = OPUS) -> engine.ThreadSummary:
        return asyncio.run(
            spare_threads.start_thread(
                postgres_pool, user, Path(cwd), role=engine.CODING_ROLE, model=model, agent=None, title=None, branch=None
            )
        )

    return run
