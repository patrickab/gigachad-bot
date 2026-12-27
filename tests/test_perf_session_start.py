"""The `session` rows the backend records when a thread starts, on the fake engine of `test_spare_threads`."""

import asyncio
from collections.abc import Callable, Iterator
import json
from pathlib import Path

import pytest

from lib.foundation import perf
from lib.threads import engine, spare_threads, thread_workspaces
from tests import test_spare_threads
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

# Assigned, not imported: ruff takes a parameter named like an imported fixture for a redefinition
fake, slots, start, user = (
    test_spare_threads.fake, test_spare_threads.slots, test_spare_threads.start, test_spare_threads.user
)

pytestmark = pytest.mark.usefixtures("clean_database")


@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], list[dict]]]:
    """Record into a folder of the test's own; the call stops and answers the `detail` of the rows of a name."""
    directory = tmp_path / "perf"
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(directory))
    perf.start_recording("backend", "dev")

    def details(name: str) -> list[dict]:
        perf.stop_recording()
        lines = [line for path in directory.glob("raw/*/*.jsonl") for line in path.read_text().splitlines()]
        records = [json.loads(line) for line in lines]
        return [record.get("detail", {}) for record in records if (record["area"], record["name"]) == ("session", name)]

    yield details
    perf.stop_recording()


def _prepare_spare(pool) -> None:
    asyncio.run(spare_threads.keep(pool))


def _start_titled(pool, user_id) -> None:
    asyncio.run(
        spare_threads.start_thread(
            pool, user_id, Path("/repo"), role=engine.CODING_ROLE, model=test_spare_threads.OPUS, agent=None, title="t", branch=None
        )
    )


def test_a_start_without_a_spare_says_none(start, recorded):
    thread_id = start().thread_id
    assert recorded("start") == [{"spare": "none", "thread": thread_id}]


def test_a_claimed_spare_is_recorded_as_used(start, recorded, postgres_pool):
    start()
    _prepare_spare(postgres_pool)
    thread_id = start().thread_id
    assert recorded("start")[-1] == {"spare": "used", "thread": thread_id}


def test_a_titled_start_takes_no_spare(fake, recorded, postgres_pool, user):
    _start_titled(postgres_pool, user)
    assert [detail["spare"] for detail in recorded("start")] == ["titled"]


def test_a_start_in_a_preview_says_preview(start, recorded, monkeypatch):
    monkeypatch.setattr(spare_threads, "is_preview", lambda: True)
    start()
    assert [detail["spare"] for detail in recorded("start")] == ["preview"]


def _change_instructions(folder: Path, fake) -> None:
    (folder / "AGENTS.md").write_text("new")


def _ask_for_a_worktree(folder: Path, fake) -> None:
    fake.worktree = True


def _lose_the_spare(folder: Path, fake) -> None:
    del fake.cwds["thread-2"]


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [(_change_instructions, "outdated"), (_ask_for_a_worktree, "changed"), (_lose_the_spare, "failed")],
)
def test_a_refused_spare_says_why(start, fake, recorded, postgres_pool, monkeypatch, tmp_path, spoil, reason):
    async def open_workspace(*_args):
        return None

    monkeypatch.setattr(thread_workspaces, "open_workspace", open_workspace)
    start(str(tmp_path))
    _prepare_spare(postgres_pool)
    spoil(tmp_path, fake)

    start(str(tmp_path))

    assert recorded("start")[-1]["spare"] == reason


@pytest.mark.parametrize("name", ["worktree_open", "session_create"])
def test_the_steps_of_a_spare_are_marked(start, fake, recorded, postgres_pool, monkeypatch, name):
    async def open_workspace(*_args):
        return None

    monkeypatch.setattr(thread_workspaces, "open_workspace", open_workspace)
    fake.worktree = True
    start()
    _prepare_spare(postgres_pool)

    assert [detail.get("for_spare", False) for detail in recorded(name)] == [False, True]
