"""Threads prepared ahead of use: who takes a spare over and when the upkeep replaces one, on a faked engine."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import pytest

from lib.factory_client.factory_cli import FactoryCallError
from lib.factory_client.factory_workspaces import FactoryBusy, WorkspaceTargets
from lib.threads import engine, spare_threads, thread_workspaces
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_workspaces import ThreadWorkspace
from lib.threads.workspace_follow_up_store import follow_up_lock
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.git import git
from tests.support.spare_threads import OPUS, fake_fixture, slots_fixture, start_fixture, user_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

SONNET = engine.ModelRef(harness="pi", model="anthropic/sonnet")
CLAUDE = engine.ModelRef(harness="claude", model="opus")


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

        async def start_process(thread_id: str) -> None:
            asked.append(thread_id)
            await is_process_up.wait()
            if failure:
                raise failure

        monkeypatch.setattr(engine, "start_process", start_process)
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


def test_a_claimed_spare_counts_as_read_from_its_claim(start, fake, postgres_pool, user):
    start()
    _keep(postgres_pool)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE agent_threads SET read_at = now() - interval '2 hours' WHERE thread_id = 'thread-2'")
        claimed_after = connection.execute("SELECT clock_timestamp()").fetchone()[0]

    assert start().thread_id == "thread-2"

    assert ThreadOwners(postgres_pool, user).read_times(["thread-2"])["thread-2"] >= claimed_after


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


def test_an_expected_start_takes_the_spare_prepared_for_it(start, fake, postgres_pool, user):
    place = {"role": engine.CODING_ROLE, "model": OPUS, "agent": None, "branch": None}
    asyncio.run(spare_threads.expect_start(postgres_pool, user, Path("/new"), **place))
    _keep(postgres_pool)

    assert start("/new").thread_id == "thread-1"
    assert fake.created == 1


def test_a_start_without_room_gives_the_spares_up(start, fake, postgres_pool):
    start()
    _keep(postgres_pool)
    fake.create_failures = [FactoryBusy("busy", "every slot is in use")]

    started = start("/other")

    assert started.cwd == "/other"
    assert "thread-2" not in fake.cwds


def test_a_start_without_room_takes_the_spare_still_being_prepared(fake, slots, postgres_pool, user, monkeypatch):
    place = {"role": engine.CODING_ROLE, "model": OPUS, "agent": None, "branch": None}

    async def scenario() -> str:
        is_preparing, is_process_up = asyncio.Event(), asyncio.Event()

        async def start_process(_thread_id: str) -> None:
            is_preparing.set()
            await is_process_up.wait()

        monkeypatch.setattr(engine, "start_process", start_process)
        await spare_threads.expect_start(postgres_pool, user, Path("/new"), **place)
        upkeep = asyncio.create_task(spare_threads.keep(postgres_pool))
        await is_preparing.wait()
        fake.create_failures = [FactoryBusy("busy", "every slot is in use")]
        started = asyncio.create_task(
            spare_threads.start_thread(postgres_pool, user, Path("/new"), title=None, **place)
        )
        while fake.create_failures:
            await asyncio.sleep(0.01)
        is_process_up.set()
        await upkeep
        return (await started).thread_id

    assert asyncio.run(scenario()) == "thread-1"
    assert fake.created == 1


def test_an_expected_start_is_prepared_soon_after_another_workers_round(fake, slots, postgres_pool, user, monkeypatch):
    place = {"role": engine.CODING_ROLE, "model": OPUS, "agent": None, "branch": None}
    monkeypatch.setattr(spare_threads, "UPKEEP_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(spare_threads, "_upkeep_due", asyncio.Event())
    refused = asyncio.Event()
    keep = spare_threads.keep

    async def observed_keep(pool) -> bool:
        has_run = await keep(pool)
        if not has_run:
            refused.set()
        return has_run

    monkeypatch.setattr(spare_threads, "keep", observed_keep)

    async def scenario() -> None:
        async with follow_up_lock(postgres_pool, spare_threads._UPKEEP_LOCK) as is_locked:
            assert is_locked
            await spare_threads.expect_start(postgres_pool, user, Path("/new"), **place)
            upkeep = asyncio.create_task(spare_threads.keep_forever(postgres_pool))
            await refused.wait()
        async with asyncio.timeout(10):
            while not fake.processes:
                await asyncio.sleep(0.01)
        upkeep.cancel()

    asyncio.run(scenario())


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
    # Set up meanwhile, so that the next thread gets a worktree, which the spare has not.
    _keep(postgres_pool)
    targets = WorkspaceTargets(current="main", branches=["main"])
    assert start().thread_id == "thread-4"


def test_the_upkeep_replaces_a_spare_that_no_longer_fits_the_worktree_setup(
    start, fake, postgres_pool, monkeypatch, tmp_path
):
    async def open_workspace(*_args):
        return None

    async def workspace_targets(_cwd):
        return targets

    async def reconciled_workspace_of(_pool, thread_id):
        return _behind(tmp_path).model_copy(update={"behind": 0}) if thread_id == "thread-2" else None

    monkeypatch.setattr(thread_workspaces, "open_workspace", open_workspace)
    monkeypatch.setattr(thread_workspaces, "workspace_targets", workspace_targets)
    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", reconciled_workspace_of)
    fake.worktree = True
    targets = WorkspaceTargets(current="main", branches=["main"])
    start(str(tmp_path))
    _keep(postgres_pool)
    targets = WorkspaceTargets(current=None, branches=[], no_worktree="off")

    _keep(postgres_pool)

    assert "thread-2" not in fake.cwds
    assert start(str(tmp_path)).thread_id == "thread-3"
    assert fake.created == 3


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
    fake.process_failures = [engine.EngineUnavailable("slow")]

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


@pytest.mark.parametrize(("changed", "is_kept"), [("AGENTS.md", False), ("code.py", True)])
def test_a_spare_behind_its_target_is_synced_unless_the_target_changed_its_instructions(
    start, fake, postgres_pool, monkeypatch, tmp_path, changed, is_kept
):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "master")
    (repo / "AGENTS.md").write_text("old")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "first")
    start(str(repo))
    _keep(postgres_pool)
    git(repo, "branch", "work")
    (repo / changed).write_text("new")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "second")
    git(repo, "checkout", "work")
    synced: list[str] = []

    async def reconciled_workspace_of(_pool, thread_id):
        return _behind(repo) if thread_id == "thread-2" else None

    async def sync_workspace(workspace_id):
        synced.append(workspace_id)

    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", reconciled_workspace_of)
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
