import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from lib.factory_client.generated_models import WorkspaceTargets
from lib.threads import child_sessions, engine, spare_threads, thread_sends, thread_workspaces, user_threads
from lib.threads.child_sessions import MAX_WORKING_CHILDREN, ChildRefused
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_secrets import ThreadSecrets
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import (  # noqa: F401
    idle_all_threads_events_fixture,
    install_engine,
    repository_store_fixture,
    thread_owner,
    thread_summary,
)

pytestmark = pytest.mark.usefixtures("clean_database")

PARENT = "parent"
SETTLED = (datetime.now(UTC) - timedelta(hours=1)).isoformat()


class Sessions:
    """An engine whose sessions run until `stop`; it records what the parent is woken with."""

    def __init__(self) -> None:
        self.threads = {PARENT: thread_summary(PARENT, title="Parent")}
        self.items_of: dict[str, list[engine.Item]] = {}
        self.outcomes: dict[str, engine.TurnOutcome] = {}
        self.sent: list[tuple[str, str]] = []
        self.wakes: list[tuple[str, str]] = []
        self.targets = WorkspaceTargets(current="main", branches=["main"])
        self.send_error: Exception | None = None
        self.with_subagents: set[str] = set()

    def stop(self, thread_id: str, answer: str, outcome: engine.TurnOutcome | None = None, updated_at: str = SETTLED) -> None:
        turn = self.items_of[thread_id][-1]["turn"]
        self.items_of[thread_id].append({"type": "assistant", "turn": turn, "text": answer})
        self.outcomes[turn] = outcome or engine.TurnOutcome("completed")
        status = "failed" if self.outcomes[turn].status == "failed" else "idle"
        self.threads[thread_id] = thread_summary(thread_id, status=status, updated_at=updated_at)

    def begin_turn(self, thread_id: str, text: str) -> str:
        turn = f"turn-{len(self.sent) + 1}"
        self.sent.append((thread_id, text))
        self.items_of.setdefault(thread_id, []).append({"type": "user", "turn": turn, "text": text})
        self.threads[thread_id] = thread_summary(thread_id, status="running")
        return turn

    async def threads_with_subagents(self):
        return self.with_subagents

    async def get_thread(self, thread_id):
        return self.threads[thread_id]

    async def list_threads(self, thread_ids):
        return [self.threads[thread_id] for thread_id in thread_ids if thread_id in self.threads]

    async def items(self, thread_id):
        return self.items_of[thread_id]

    async def latest_turn(self, thread_id):
        return self.items_of[thread_id][-1]["turn"]

    async def turn_outcome(self, thread_id, turn_id):
        if turn_id not in {item["turn"] for item in self.items_of[thread_id]}:
            raise engine.ThreadNotFound("Unknown turn")
        return self.outcomes.get(turn_id)


@pytest.fixture
def sessions(postgres_pool, monkeypatch) -> Sessions:
    fake = Sessions()
    install_engine(monkeypatch, fake)
    owner = thread_owner(postgres_pool, PARENT)

    async def start_thread(pool, user_id, cwd: Path, **_options):
        thread_id = f"child-{len(fake.threads)}"
        ThreadOwners(pool, owner).register(thread_id)
        fake.threads[thread_id] = thread_summary(thread_id)
        return fake.threads[thread_id]

    async def send(pool, thread_id, text, mode="prompt"):
        if fake.send_error is not None:
            raise fake.send_error
        return fake.begin_turn(thread_id, text)

    async def inject(pool, thread_id, text, summary):
        await asyncio.sleep(0.05)
        fake.wakes.append((thread_id, text))

    async def no_workspace(pool, thread_id):
        return None

    async def workspace_targets(folder):
        return fake.targets

    async def delete(pool, owners, imports, thread_id):
        del fake.threads[thread_id]
        owners.forget(thread_id)

    monkeypatch.setattr(thread_workspaces, "workspace_targets", workspace_targets)
    monkeypatch.setattr(user_threads, "delete", delete)
    monkeypatch.setattr(spare_threads, "start_thread", start_thread)
    monkeypatch.setattr(spare_threads, "inject", inject)
    monkeypatch.setattr(thread_sends, "send", send)
    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", no_workspace)
    return fake


async def test_children_that_stop_together_wake_their_parent_once_with_their_answers(postgres_pool, sessions):
    first = await child_sessions.start(postgres_pool, PARENT, "First", "Do it.", None)
    second = await child_sessions.start(postgres_pool, PARENT, "Second", "Do that.", None)
    await child_sessions.tick(postgres_pool)
    assert sessions.wakes == []

    sessions.stop(first, "First is done.")
    sessions.stop(second, "Second is done.")
    await child_sessions.tick(postgres_pool)
    await child_sessions.tick(postgres_pool)

    [(woken, text)] = sessions.wakes
    assert woken == PARENT
    assert "First is done." in text
    assert "Second is done." in text


async def test_overlapping_checks_wake_the_parent_once(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    sessions.stop(child, "Done.")

    await asyncio.gather(*(child_sessions.tick(postgres_pool) for _ in range(3)))

    assert len(sessions.wakes) == 1


async def test_a_child_that_lost_its_task_or_cannot_be_read_holds_no_sibling_back(postgres_pool, sessions):
    names = ["Rewound", "Unreadable", "Done"]
    rewound, unreadable, done = [await child_sessions.start(postgres_pool, PARENT, name, "Do it.", None) for name in names]
    for child in (rewound, unreadable, done):
        sessions.stop(child, f"Answer of {child}.")
    sessions.items_of[rewound] = []
    kept_items = sessions.items_of.pop(unreadable)

    await child_sessions.tick(postgres_pool)
    [(_, text)] = sessions.wakes
    assert "the user removed your message" in text
    assert f"Answer of {done}." in text

    sessions.items_of[unreadable] = kept_items
    await child_sessions.tick(postgres_pool)
    assert f"Answer of {unreadable}." in sessions.wakes[1][1]


async def test_a_deleted_child_still_wakes_its_parent(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    del sessions.threads[child]
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM agent_threads WHERE thread_id = %s", (child,))

    await child_sessions.tick(postgres_pool)
    await child_sessions.tick(postgres_pool)

    [(_, text)] = sessions.wakes
    assert "deleted by the user" in text
    assert await child_sessions.listed(postgres_pool, PARENT) == []


async def test_a_child_that_asks_the_user_for_a_secret_is_listed_as_waiting(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    ThreadSecrets(postgres_pool).open(child, "API_KEY", "To call the API.")

    [listed] = await child_sessions.listed(postgres_pool, PARENT)

    assert listed.status == "waiting"


async def test_a_child_that_never_got_its_task_is_deleted(postgres_pool, sessions):
    sessions.send_error = engine.EngineUnavailable("restarting")
    with pytest.raises(engine.EngineUnavailable):
        await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)

    assert list(sessions.threads) == [PARENT]


async def test_only_a_message_of_the_parent_makes_it_wait_again(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    sessions.stop(child, "Done.")
    await child_sessions.tick(postgres_pool)

    sessions.begin_turn(child, "The user asks something.")
    sessions.stop(child, "Answer to the user.")
    await child_sessions.tick(postgres_pool)
    assert len(sessions.wakes) == 1

    await child_sessions.message(postgres_pool, PARENT, child, "Go on.")
    sessions.stop(child, "Went on.")
    await child_sessions.tick(postgres_pool)
    assert "Went on." in sessions.wakes[-1][1]
    assert "Answer to the user." not in sessions.wakes[-1][1]


async def test_an_archived_parent_is_woken_once_it_is_unarchived(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    sessions.stop(child, "Done.")
    sessions.threads[PARENT] = thread_summary(PARENT, archived=True)
    await child_sessions.tick(postgres_pool)
    assert sessions.wakes == []

    sessions.threads[PARENT] = thread_summary(PARENT)
    await child_sessions.tick(postgres_pool)
    await child_sessions.tick(postgres_pool)
    assert len(sessions.wakes) == 1


async def test_a_message_does_not_replace_a_result_the_parent_was_not_told(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    await child_sessions.message(postgres_pool, PARENT, child, "While it works.")
    sessions.stop(child, "Which schema should I use?")
    with pytest.raises(ChildRefused):
        await child_sessions.message(postgres_pool, PARENT, child, "Also update the docs.")

    await child_sessions.tick(postgres_pool)
    assert "Which schema should I use?" in sessions.wakes[0][1]
    await child_sessions.message(postgres_pool, PARENT, child, "The new one.")


async def test_a_child_waiting_for_quota_is_no_result_yet(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    failure = engine.TurnOutcome("failed", "429 rate limit")

    sessions.stop(child, "Half.", failure, updated_at=datetime.now(UTC).isoformat())
    await child_sessions.tick(postgres_pool)
    sessions.stop(child, "Half.", failure)
    with postgres_pool.connection() as connection:
        connection.execute("INSERT INTO thread_limit_waits (thread_id, turn_id, provider) VALUES (%s, 't', 'anthropic')", (child,))
    await child_sessions.tick(postgres_pool)
    assert sessions.wakes == []

    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM thread_limit_waits")
    await child_sessions.tick(postgres_pool)
    assert "429 rate limit" in sessions.wakes[0][1]


@pytest.mark.parametrize(
    "targets", [None, WorkspaceTargets(current=None, branches=[]), WorkspaceTargets(current="main", branches=[], no_worktree="off")]
)
async def test_no_child_without_a_worktree_of_its_own(postgres_pool, sessions, targets):
    sessions.targets = targets
    with pytest.raises(ChildRefused):
        await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)


async def test_what_a_parent_may_not_do(postgres_pool, sessions):
    titles = [f"Child {number}" for number in range(MAX_WORKING_CHILDREN + 1)]
    starts = [child_sessions.start(postgres_pool, PARENT, title, "Do it.", None) for title in titles]
    answers = await asyncio.gather(*starts, return_exceptions=True)
    children = [answer for answer in answers if isinstance(answer, str)]
    assert len(children) == MAX_WORKING_CHILDREN
    assert sum(isinstance(answer, ChildRefused) for answer in answers) == 1
    with pytest.raises(ChildRefused):
        await child_sessions.start(postgres_pool, children[0], "Grandchild", "Do it.", None)
    with pytest.raises(ChildRefused):
        await child_sessions.message(postgres_pool, children[0], children[1], "Do it.")


async def test_a_child_the_user_archived_is_not_set_to_work_again(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    sessions.stop(child, "Done.")
    await child_sessions.tick(postgres_pool)
    sessions.threads[child] = thread_summary(child, archived=True)

    with pytest.raises(ChildRefused, match="archived"):
        await child_sessions.message(postgres_pool, PARENT, child, "More.")

    assert len(sessions.sent) == 1


async def test_a_child_whose_subagents_work_has_not_stopped(postgres_pool, sessions):
    child = await child_sessions.start(postgres_pool, PARENT, "Child", "Do it.", None)
    sessions.stop(child, "My subagents look into it.")
    sessions.with_subagents = {child}
    await child_sessions.tick(postgres_pool)
    assert sessions.wakes == []

    sessions.with_subagents = set()
    await child_sessions.tick(postgres_pool)
    assert len(sessions.wakes) == 1
