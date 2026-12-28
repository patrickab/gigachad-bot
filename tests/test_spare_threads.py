"""Spare threads (`lib.threads.spare_threads`): hidden while they wait, claimed once, replaced when they no longer fit."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import subprocess
from typing import cast
from uuid import UUID

import pytest

from lib.factory_client.factory_cli import FactoryCallError
from lib.factory_client.factory_workspaces import FactoryBusy, WorkspaceTargets
from lib.threads import engine, spare_threads, thread_workspaces
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_workspaces import ThreadWorkspace
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

OPUS = engine.ModelRef(harness="pi", model="anthropic/opus")
SONNET = engine.ModelRef(harness="pi", model="anthropic/sonnet")
CLAUDE = engine.ModelRef(harness="claude", model="opus")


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


@pytest.fixture
def fake(monkeypatch, tmp_path) -> FakeEngine:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    fake = FakeEngine()
    for name in ("resolve", "create_thread", "get_thread", "commands", "set_model", "require_deletable", "delete_thread"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def slots(monkeypatch) -> None:
    class Machine:
        agent_slots = 20

    monkeypatch.setattr(spare_threads, "machine_settings", Machine)


@pytest.fixture
def user(postgres_pool) -> UUID:
    return create_user(postgres_pool)


@pytest.fixture
def start(postgres_pool, user, fake, slots):
    def run(cwd: str = "/repo", model: engine.ModelRef | None = OPUS) -> engine.ThreadSummary:
        return asyncio.run(
            spare_threads.start_thread(
                postgres_pool, user, Path(cwd), role=engine.CODING_ROLE, model=model, agent=None, title=None, branch=None
            )
        )

    return run


def _keep(pool) -> None:
    asyncio.run(spare_threads.keep(pool))


def test_the_next_start_takes_the_hidden_spare_over(start, fake, postgres_pool, user):
    owners = ThreadOwners(postgres_pool, user)
    first = start().thread_id
    _keep(postgres_pool)
    assert owners.listed() == [first]
    assert fake.processes == ["thread-1", "thread-2"]

    claimed = start().thread_id

    assert claimed == "thread-2"
    assert fake.created == 2
    assert owners.listed() == [claimed, first]
    assert fake.processes == ["thread-1", "thread-2"]


@pytest.mark.parametrize("failure", [None, engine.EngineUnavailable("slow")])
def test_a_start_without_a_spare_answers_before_its_process_is_up(
    fake, postgres_pool, user, slots, monkeypatch, failure
):
    asked: list[str] = []

    async def scenario() -> None:
        is_process_up = asyncio.Event()

        async def commands(thread_id: str) -> list[engine.HarnessCommand]:
            asked.append(thread_id)
            await is_process_up.wait()
            if failure:
                raise failure
            return []

        monkeypatch.setattr(engine, "commands", commands)
        thread = await spare_threads.start_thread(
            postgres_pool, user, Path("/repo"), role=engine.CODING_ROLE, model=OPUS, agent=None, title=None, branch=None
        )
        early_starts = asyncio.all_tasks() - {asyncio.current_task()}
        assert not any(task.done() for task in early_starts)
        is_process_up.set()
        await asyncio.gather(*early_starts)
        assert ThreadOwners(postgres_pool, user).listed() == [thread.thread_id]

    asyncio.run(scenario())
    assert asked == ["thread-1"]


def test_a_spare_is_claimed_once(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    assert [start().thread_id, start().thread_id] == ["thread-2", "thread-3"]


def test_a_claim_takes_the_asked_model(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)

    claimed = start(model=SONNET)

    assert (claimed.thread_id, claimed.model) == ("thread-2", SONNET)
    config = ThreadConfigs(postgres_pool).get("thread-2")
    assert config is not None and config.deviations.model == SONNET.model


@pytest.mark.parametrize(("cwd", "model"), [("/other", OPUS), ("/repo", None), ("/repo", CLAUDE)])
def test_a_spare_that_does_not_fit_is_left(start, fake, postgres_pool, cwd, model):
    start()
    _keep(postgres_pool)
    assert start(cwd, model).thread_id == "thread-3"


def test_a_spare_the_engine_lost_is_replaced(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    del fake.cwds["thread-2"]

    _keep(postgres_pool)

    assert start().thread_id == "thread-3"


def test_the_upkeep_starts_the_process_again(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    _keep(postgres_pool)
    assert fake.processes == ["thread-1", "thread-2", "thread-2"]


def test_only_the_latest_places_within_the_limit_keep_one(start, fake, postgres_pool):
    for cwd in ("/a", "/b", "/c"):
        start(cwd)
    fake.processes.clear()
    _keep(postgres_pool)
    assert sorted(fake.cwds[thread_id] for thread_id in fake.processes) == ["/b", "/c"]


def test_a_place_left_for_a_day_loses_its_spare(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE thread_start_places SET last_used_at = now() - interval '25 hours'")

    _keep(postgres_pool)

    assert list(fake.cwds) == ["thread-1"]


def test_a_start_without_room_gives_the_spares_up(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    fake.create_failures = [FactoryBusy("busy", "every slot is in use")]

    started = start("/other")

    assert started.cwd == "/other"
    assert "thread-2" not in fake.cwds


def test_a_place_that_cannot_be_prepared_is_not_tried_again(start, fake, postgres_pool):
    start()
    fake.create_failures = [engine.EngineRejected(400, "no such folder", "invalid_input")]
    _keep(postgres_pool)
    _keep(postgres_pool)
    assert fake.processes == ["thread-1"]


def test_a_refused_start_keeps_the_spares(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    fake.create_failures = [FactoryCallError("refused", "the branch is gone")]

    with pytest.raises(FactoryCallError):
        start("/other")

    assert start().thread_id == "thread-2"


def test_a_folder_in_no_registered_repository_uses_its_spare(start, fake, postgres_pool, monkeypatch):
    async def open_workspace(*_args):
        return None

    async def workspace_targets(_cwd):
        return targets

    monkeypatch.setattr(thread_workspaces, "open_workspace", open_workspace)
    monkeypatch.setattr(thread_workspaces, "workspace_targets", workspace_targets)
    fake.worktree = True
    targets = WorkspaceTargets(current=None, branches=[], no_worktree="unconfigured")
    start()
    _keep(postgres_pool)
    assert start().thread_id == "thread-2"
    # Set up meanwhile, the next session gets a worktree, which the spare has not
    _keep(postgres_pool)
    targets = WorkspaceTargets(current="main", branches=["main"])
    assert start().thread_id == "thread-4"


@pytest.mark.parametrize(("no_worktree", "is_used"), [("off", False), ("unconfigured", True), (None, True)])
def test_a_spare_with_a_worktree_is_not_used_once_they_are_off(no_worktree, is_used):
    workspace = cast("ThreadWorkspace", object())
    targets = WorkspaceTargets(current=None, branches=["feature"], no_worktree=no_worktree)
    assert spare_threads._fits_worktrees(workspace, targets) is is_used


def test_a_spare_of_a_place_that_now_asks_for_a_worktree_is_not_used(start, fake, postgres_pool, monkeypatch):
    async def open_workspace(*_args):
        return None

    monkeypatch.setattr(thread_workspaces, "open_workspace", open_workspace)
    start()
    _keep(postgres_pool)
    fake.worktree = True
    assert start().thread_id == "thread-3"


def test_instructions_changed_in_the_folder_since_the_process_started_refuse_the_spare(start, fake, postgres_pool, tmp_path):
    (tmp_path / "AGENTS.md").write_text("old")
    start(str(tmp_path))
    _keep(postgres_pool)
    (tmp_path / "AGENTS.md").write_text("new")

    assert start(str(tmp_path)).thread_id == "thread-3"

    _keep(postgres_pool)
    assert "thread-2" not in fake.cwds
    assert start(str(tmp_path)).thread_id == "thread-4"


def test_a_process_that_does_not_start_leaves_one_spare_at_most(start, fake, postgres_pool):
    start("/a")
    start("/b")
    fake.command_failures = [engine.EngineUnavailable("slow")]

    _keep(postgres_pool)
    assert fake.processes == ["thread-1", "thread-2", "thread-4"]  # the other place still got its spare

    _keep(postgres_pool)
    assert "thread-3" not in fake.cwds
    assert len(fake.cwds) == 4


def test_an_unfinished_spare_counts_as_its_places_spare(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE thread_spares SET is_ready = false")
    _keep(postgres_pool)
    assert fake.created == 2


def test_a_place_that_cannot_be_noted_fails_nothing(start, fake, postgres_pool):
    with postgres_pool.connection() as connection:
        connection.execute("ALTER TABLE thread_start_places RENAME TO moved")
    try:
        assert start().thread_id == "thread-1"
        spare_threads.note_use(postgres_pool, "thread-1")
    finally:
        with postgres_pool.connection() as connection:
            connection.execute("ALTER TABLE moved RENAME TO thread_start_places")


def test_a_turn_without_room_for_its_worktree_gets_the_spares_place(start, fake, postgres_pool, monkeypatch):
    start()
    _keep(postgres_pool)
    failures = [FactoryBusy("busy", "every slot is in use")]

    @asynccontextmanager
    async def place_for_turn(_pool, _thread_id, _starter, _message_key):
        if failures:
            raise failures.pop()
        yield None

    async def take_a_turn() -> None:
        async with spare_threads.place_for_turn(postgres_pool, "thread-1", "message"):
            assert "thread-2" not in fake.cwds

    monkeypatch.setattr(thread_workspaces, "place_for_turn", place_for_turn)
    asyncio.run(take_a_turn())

    failures.append(FactoryBusy("busy", "every slot is in use"))
    with pytest.raises(FactoryBusy):  # no spare is left to give up
        asyncio.run(take_a_turn())


def _behind(path: Path) -> thread_workspaces.ThreadWorkspace:
    return thread_workspaces.ThreadWorkspace(
        id="ws", title="t", repo=str(path), branch="work", target="master", path=str(path), state="open", behind=1,
        conflict=None, last_land=None, review=None, follow_up=None,
    )


def _git(folder: Path, *args: str) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)


@pytest.mark.parametrize(("changed", "is_kept"), [("AGENTS.md", False), ("code.py", True)])
def test_a_spare_behind_its_target_is_synced_unless_the_target_changed_its_instructions(
    start, fake, postgres_pool, monkeypatch, tmp_path, changed, is_kept
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "master")
    (repo / "AGENTS.md").write_text("old")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "first")
    start(str(repo))
    _keep(postgres_pool)
    _git(repo, "branch", "work")
    (repo / changed).write_text("new")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "second")
    _git(repo, "checkout", "work")
    synced: list[str] = []

    async def workspace_of(_pool, thread_id):
        return _behind(repo) if thread_id == "thread-2" else None

    async def sync_workspace(workspace_id):
        synced.append(workspace_id)

    monkeypatch.setattr(thread_workspaces, "workspace_of", workspace_of)
    monkeypatch.setattr(spare_threads.factory_workspaces, "sync_workspace", sync_workspace)
    _keep(postgres_pool)

    assert ("thread-2" in fake.cwds) is is_kept
    assert synced == (["ws"] if is_kept else [])


def test_a_spare_in_a_subfolder_depends_on_the_instructions_above_it(start, fake, postgres_pool, tmp_path):
    folder = tmp_path / "sub"
    folder.mkdir()
    start(str(folder))
    _keep(postgres_pool)
    (tmp_path / "AGENTS.md").write_text("new")
    assert start(str(folder)).thread_id == "thread-3"
