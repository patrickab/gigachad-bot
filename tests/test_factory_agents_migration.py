"""The one-time migration of the factory's old record of its agents, through the session sweep; removed with it.

Contract factory-agent-visibility. The engine client is faked; `lib.threads.factory_agents_migration` names what goes with it.
"""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING

import pytest

from config import FACTORY_SANDBOX_VARIABLE
from lib.threads import engine, factory_agents_migration, factory_sessions
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("clean_database")

OWNER_LOGIN = "owner@example.test"
LONG_AGO = "2026-01-01T10:00:00.000Z"
HOUR_SECONDS = 60 * 60


class FakeEngine:
    """Knows `sessions`, all listed; setting one in `failures` hidden raises its error."""

    def __init__(self) -> None:
        self.sessions = {"terminal", "agent", "other-agent"}
        self.failures: dict[str, Exception] = {}
        self.hidden: list[str] = []

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        self._require(thread_id)
        return engine.ThreadSummary(
            thread_id=thread_id,
            title=None,
            cwd="/repo",
            harness="pi-bare",
            model=engine.ModelRef(harness="pi-bare", model="anthropic/sonnet"),
            created_at=LONG_AGO,
            updated_at=LONG_AGO,
            status="idle",
            archived=False,
            pinned=False,
        )

    async def set_visibility(self, thread_id: str, visibility: engine.Visibility) -> None:
        if thread_id in self.failures:
            raise self.failures[thread_id]
        self._require(thread_id)
        assert visibility == "hidden"
        self.hidden.append(thread_id)

    def _require(self, thread_id: str) -> None:
        if thread_id not in self.sessions:
            raise engine.ThreadNotFound(thread_id)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    """The faked engine, beside a process that has not swept yet."""
    fake = FakeEngine()
    monkeypatch.setattr(engine, "get_thread", fake.get_thread)
    monkeypatch.setattr(engine, "set_visibility", fake.set_visibility)
    monkeypatch.setattr(factory_sessions, "_hidden_ids", set())
    monkeypatch.setattr(factory_agents_migration, "_done_ids", set())
    monkeypatch.setattr(factory_agents_migration, "_warned_problem", None)
    return fake


@pytest.fixture
def owners(postgres_pool, monkeypatch: pytest.MonkeyPatch) -> ThreadOwners:
    monkeypatch.setenv("GIGACHAD_SESSION_OWNER_LOGIN", OWNER_LOGIN)
    return ThreadOwners(postgres_pool, create_user(postgres_pool, OWNER_LOGIN))


@pytest.fixture(autouse=True)
def session_files(scratch_pi_agent_dir: Path) -> None:
    """A session of the user and two of factory agents, on disk like any terminal session."""
    folder = scratch_pi_agent_dir / "sessions" / "--repo--"
    folder.mkdir(parents=True)
    for session_id in ("terminal", "agent", "other-agent"):
        header = {"type": "session", "version": 3, "id": session_id, "timestamp": LONG_AGO, "cwd": str(folder)}
        (folder / f"2026-01-01T10-00-00-000Z_{session_id}.jsonl").write_text(json.dumps(header) + "\n")


def _record(agent_dir: Path, *lines: str, hours_ago: float) -> Path:
    """The factory's record, last written to *hours_ago*."""
    record = agent_dir / "factory" / "agent-threads"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("".join(f"{line}\n" for line in lines))
    written_at = time.time() - hours_ago * HOUR_SECONDS
    os.utime(record, (written_at, written_at))
    return record


async def test_every_recorded_session_is_hidden_and_a_quiet_record_removed(postgres_pool, owners, fake, scratch_pi_agent_dir) -> None:
    record = _record(scratch_pi_agent_dir, "agent", "", "vanished", "agent", "other-agent", hours_ago=25)

    await factory_sessions.sweep(postgres_pool)

    assert sorted(fake.hidden) == ["agent", "other-agent"]
    assert not record.exists()
    assert owners.owned() == ["terminal"]


async def test_a_record_written_to_lately_stays_and_its_sessions_are_set_once(
    postgres_pool, owners, fake, scratch_pi_agent_dir
) -> None:
    record = _record(scratch_pi_agent_dir, "agent", "other-agent", hours_ago=23)

    for _ in range(2):
        await factory_sessions.sweep(postgres_pool)

    assert sorted(fake.hidden) == ["agent", "other-agent"]
    assert record.exists()
    assert owners.owned() == ["terminal"]


@pytest.mark.parametrize(
    "failures",
    [
        pytest.param(dict.fromkeys(("agent", "other-agent"), engine.EngineOutdated("old service")), id="outdated engine"),
        pytest.param({"agent": engine.EngineRejected(409, "busy", "conflict")}, id="one failing session"),
    ],
)
async def test_what_the_engine_cannot_hide_yet_is_left_to_a_later_round(
    postgres_pool, owners, fake, scratch_pi_agent_dir, failures
) -> None:
    record = _record(scratch_pi_agent_dir, "agent", "other-agent", hours_ago=25)
    fake.failures = failures

    await factory_sessions.sweep(postgres_pool)
    is_kept_meanwhile = record.exists()
    owned_meanwhile = owners.owned()
    fake.failures = {}
    await factory_sessions.sweep(postgres_pool)

    assert is_kept_meanwhile
    assert owned_meanwhile == ["terminal"]
    assert sorted(fake.hidden) == ["agent", "other-agent"]
    assert not record.exists()


async def test_it_runs_without_an_owner(postgres_pool, fake, scratch_pi_agent_dir, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIGACHAD_SESSION_OWNER_LOGIN", raising=False)
    record = _record(scratch_pi_agent_dir, "agent", hours_ago=25)

    await factory_sessions.sweep(postgres_pool)

    assert fake.hidden == ["agent"]
    assert not record.exists()


async def test_a_preview_only_leaves_the_recorded_sessions_out(
    postgres_pool, owners, fake, scratch_pi_agent_dir, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(FACTORY_SANDBOX_VARIABLE, "{}")
    record = _record(scratch_pi_agent_dir, "agent", "other-agent", hours_ago=25)

    await factory_sessions.sweep(postgres_pool)

    assert fake.hidden == []
    assert record.exists()
    assert owners.owned() == ["terminal"]
