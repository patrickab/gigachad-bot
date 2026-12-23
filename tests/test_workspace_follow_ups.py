"""What the backend does by itself after Review and Merge (contract workspace-follow-ups), over a faked factory CLI and engine."""

import asyncio
from collections.abc import Callable
from datetime import timedelta
import json
from pathlib import Path
import time
from typing import Any
from uuid import UUID

from psycopg import OperationalError
from psycopg_pool import ConnectionPool
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import thread_workspace
from backend.routes.deps import is_foreign_thread
from lib import engine, factory_cli, thread_workspaces, workspace_follow_ups, workspace_preview
from lib.factory_cli import FactoryCallError
from lib.thread_owners import ThreadOwners
from lib.thread_ui_parts import ThreadUiParts
from tests.conftest import create_user
from tests.support.routes import route_client

pytestmark = pytest.mark.usefixtures("clean_database")

THREAD = "thread-1"
OTHER_THREAD = "thread-2"
TURN = "turn-1"
BRIEF = "The user wanted a form; plain HTML was deliberate."
GATE_FAILURE = "the gate pytest failed: fix the worktree, then land again\nE  assert {1} == {2}\n\nRerun only this: `pytest -k one`\n"
FIXED = engine.TurnOutcome("completed", None)


class FakeFactory:
    """The factory CLI over one open workspace per id; a review puts its workspace in state `reviewing`, a landing in
    `landing` until `fail_landing`."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.reviews: list[dict[str, Any]] = []
        self.review_refusal: FactoryCallError | None = None
        self.land_refusal: FactoryCallError | None = None
        self.views: dict[str, dict[str, Any]] = {}

    def view_of(self, workspace_id: str) -> dict[str, Any]:
        opened = {
            "id": workspace_id,
            "repo": "/repo",
            "title": "work",
            "branch": "ws/work",
            "target": "master",
            "path": "/worktree",
            "state": "open",
            "behind": 0,
            "conflict": None,
            "lastLand": None,
            "review": None,
        }
        return self.views.setdefault(workspace_id, opened)

    async def call(self, action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        self.calls.append(action)
        view = self.view_of(params["id"])
        await asyncio.sleep(0)  # a real call lets the other driver run
        if action == "workspaces.review":
            if self.review_refusal is not None:
                raise self.review_refusal
            self.reviews.append(params)
            brief = {"brief": params["brief"]} if "brief" in params else {}
            view |= {"state": "reviewing", "review": {"state": "running"} | brief}
        elif action == "workspaces.land":
            if self.land_refusal is not None:
                raise self.land_refusal
            view["state"] = "landing"
        elif action == "workspaces.sync":
            return {"conflict": None}
        return dict(view)

    @property
    def landing_count(self) -> int:
        return self.calls.count("workspaces.land")

    def fail_landing(self, reason: str = "gates", detail: str = GATE_FAILURE) -> None:
        view = self.view_of(f"ws-{THREAD}")
        assert view["state"] == "landing"
        view |= {"state": "open", "lastLand": {"ok": False, "reason": reason, "detail": detail}}


class FakeEngine:
    """Threads that take every message; `outcome` is how the turn of the last one ended, None while it runs."""

    def __init__(self) -> None:
        self.status: engine.ThreadStatus = "idle"
        self.sent: list[tuple[str, engine.SendMode]] = []
        self.texts: list[str] = []
        self.send_failure: Exception | None = None
        self.outcome: engine.TurnOutcome | None = None
        self.stuck_thread: str | None = None

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return engine.ThreadSummary(
            thread_id=thread_id,
            title=None,
            cwd="/worktree",
            harness="pi",
            model=engine.ModelRef(harness="pi", model="opus"),
            created_at="2026-11-19T10:00:00Z",
            updated_at="2026-11-19T10:00:00Z",
            status=self.status,
            archived=False,
            pinned=False,
        )

    async def send(self, thread_id: str, text: str, images: object = (), mode: engine.SendMode = "prompt") -> str:
        if thread_id == self.stuck_thread:
            await asyncio.Event().wait()
        if self.send_failure is not None:
            raise self.send_failure
        self.sent.append((thread_id, mode))
        self.texts.append(text)
        return TURN

    async def turn_outcome(self, thread_id: str, turn_id: str) -> engine.TurnOutcome | None:
        assert turn_id == TURN
        await asyncio.sleep(0)
        return self.outcome


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def factory(monkeypatch) -> FakeFactory:
    fake = FakeFactory()
    monkeypatch.setattr(factory_cli, "factory_call", fake.call)
    return fake


@pytest.fixture
def fake_engine(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("get_thread", "send", "turn_outcome"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def client(pool, factory, fake_engine, monkeypatch):
    """The user's two threads, each in a workspace of its own."""
    monkeypatch.setattr(workspace_preview, "status", lambda _workspace_id: None)
    monkeypatch.setattr(workspace_preview, "forget", lambda _workspace_id: None)
    user = create_user(pool)
    for thread_id in (THREAD, OTHER_THREAD):
        _bind_workspace(pool, user, thread_id)
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    return route_client(thread_workspace.router, overrides={get_request_identity: identity})


def _bind_workspace(pool: ConnectionPool, user: UUID, thread_id: str) -> None:
    ThreadOwners(pool, user).register(thread_id)
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
            " VALUES (%s, %s, true, 'work', '/repo', 'ws/work', 'master')",
            (thread_id, f"ws-{thread_id}"),
        )


def _click_review(client, thread_id: str = THREAD) -> dict[str, Any]:
    response = client.post(f"/api/threads/{thread_id}/workspace/review")
    assert response.status_code == 200, response.text
    return response.json()["workspace"]


def _workspace(client, thread_id: str = THREAD) -> dict[str, Any]:
    return client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]


def _advance(pool, rounds: int = 1) -> None:
    for _ in range(rounds):
        asyncio.run(workspace_follow_ups.advance(pool, is_foreign_thread))


def _notices(pool) -> list[Any]:
    return [part.content for part in ThreadUiParts(pool).parts(THREAD) if part.tool == thread_workspaces.NOTICE_TOOL]


def test_a_completed_brief_turn_starts_the_review_with_its_text(client, pool, factory, fake_engine):
    clicked = _click_review(client)
    _advance(pool, rounds=2)
    while_asked = _workspace(client)
    fake_engine.outcome = engine.TurnOutcome("completed", BRIEF)
    _advance(pool)
    reviewing = _workspace(client)

    for workspace in (clicked, while_asked):
        assert (workspace["state"], workspace["follow_up"]) == ("open", {"kind": "brief", "attempt": None})
    assert fake_engine.sent == [(THREAD, "prompt")]
    assert factory.reviews == [{"id": f"ws-{THREAD}", "brief": BRIEF}]
    assert (reviewing["state"], reviewing["follow_up"], reviewing["review"]["has_brief"]) == ("reviewing", None, True)


def _refuse_message(fake_engine: FakeEngine, _monkeypatch: pytest.MonkeyPatch) -> None:
    fake_engine.send_failure = engine.CapabilityUnsupported(409, "no queue", "queue")


def _end_turn(status: engine.TurnStatus, text: str | None) -> Callable[[FakeEngine, pytest.MonkeyPatch], None]:
    def arrange(fake_engine: FakeEngine, _monkeypatch: pytest.MonkeyPatch) -> None:
        fake_engine.outcome = engine.TurnOutcome(status, text)

    return arrange


def _exceed_time_limit(_fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace_follow_ups, "BRIEF_TIME_LIMIT", timedelta(0))


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_refuse_message, id="refused"),
        pytest.param(_end_turn("failed", "half a brief"), id="failed"),
        pytest.param(_end_turn("interrupted", "half a brief"), id="interrupted"),
        pytest.param(_end_turn("completed", None), id="empty"),
        pytest.param(_exceed_time_limit, id="overdue"),
    ],
)
def test_without_a_brief_the_review_starts_all_the_same(client, pool, factory, fake_engine, monkeypatch, arrange):
    arrange(fake_engine, monkeypatch)

    _click_review(client)
    _advance(pool, rounds=3)

    assert factory.reviews == [{"id": f"ws-{THREAD}"}]
    assert thread_workspaces.pending_follow_ups(pool) == {}


def test_a_running_thread_is_asked_after_its_turn(client, pool, fake_engine):
    fake_engine.status = "running"

    _click_review(client)
    _advance(pool)

    assert fake_engine.sent == [(THREAD, "followUp")]


def test_two_drivers_ask_once_and_start_one_review(client, pool, factory, fake_engine):
    fake_engine.outcome = engine.TurnOutcome("completed", BRIEF)
    _click_review(client)

    async def advance_twice_at_once() -> None:
        for _ in range(3):
            await asyncio.gather(*(workspace_follow_ups.advance(pool, is_foreign_thread) for _ in range(2)))

    asyncio.run(advance_twice_at_once())

    assert len(fake_engine.sent) == 1
    assert len(factory.reviews) == 1


def test_a_stuck_thread_holds_back_no_other_workspace(client, pool, factory, fake_engine, monkeypatch):
    monkeypatch.setattr(workspace_follow_ups, "POLL_SECONDS", 0.01)
    fake_engine.stuck_thread = THREAD
    fake_engine.outcome = engine.TurnOutcome("completed", BRIEF)
    _click_review(client, THREAD)
    _click_review(client, OTHER_THREAD)

    async def drive_until_the_other_is_done() -> None:
        workspace_follow_ups.start(pool, is_foreign_thread)
        async with asyncio.timeout(10):
            while OTHER_THREAD in await asyncio.to_thread(thread_workspaces.pending_follow_ups, pool):
                await asyncio.sleep(0.01)
        await workspace_follow_ups.stop()

    asyncio.run(drive_until_the_other_is_done())

    assert factory.reviews == [{"id": f"ws-{OTHER_THREAD}", "brief": BRIEF}]


async def _longest_pause_of_the_loop(until: asyncio.Task[None]) -> float:
    longest_pause_seconds = 0.0
    while not until.done():
        before = time.monotonic()
        await asyncio.sleep(0.01)
        longest_pause_seconds = max(longest_pause_seconds, time.monotonic() - before)
    return longest_pause_seconds


def test_more_follow_ups_than_pool_connections_block_neither_the_loop_nor_the_pool(pool, factory, monkeypatch):
    pool_timeout_seconds = 3.0
    monkeypatch.setattr(pool, "timeout", pool_timeout_seconds)
    user = create_user(pool)
    thread_ids = [f"thread-{index}" for index in range(pool.max_size * 3)]
    for thread_id in thread_ids:
        _bind_workspace(pool, user, thread_id)

    async def round_with_every_send_at_work() -> float:
        for thread_id in thread_ids:
            await thread_workspaces.request_review(pool, thread_id)
        every_send_is_at_work = asyncio.Barrier(len(thread_ids) + 1)
        sends_may_end = asyncio.Event()

        async def slow_send(*_args: object, **_options: object) -> str:
            await every_send_is_at_work.wait()
            await sends_may_end.wait()
            return TURN

        monkeypatch.setattr(engine, "send", slow_send)
        monkeypatch.setattr(engine, "get_thread", FakeEngine().get_thread)
        driver_round = asyncio.create_task(workspace_follow_ups.advance(pool, is_foreign_thread))
        pause = asyncio.create_task(_longest_pause_of_the_loop(driver_round))
        async with asyncio.timeout(20):
            await every_send_is_at_work.wait()
            free_connections = [await asyncio.to_thread(pool.getconn) for _ in range(pool.max_size - 1)]
            for connection in free_connections:
                pool.putconn(connection)
            sends_may_end.set()
            await driver_round
            return await pause

    longest_pause_seconds = asyncio.run(round_with_every_send_at_work())

    assert longest_pause_seconds < pool_timeout_seconds
    steps = {thread_id: follow_up.step for thread_id, follow_up in thread_workspaces.pending_follow_ups(pool).items()}
    assert steps == dict.fromkeys(thread_ids, "waiting")


def test_another_worker_takes_a_claimed_step_for_dead_only_once_its_worker_is(
    client, pool, factory, fake_engine, database_url
):
    fake_engine.stuck_thread = THREAD
    _click_review(client)

    async def reviews_while_and_after_the_first_worker_lives(other_worker_pool: ConnectionPool) -> tuple[int, int]:
        first_worker = asyncio.create_task(workspace_follow_ups.advance(pool, is_foreign_thread))
        async with asyncio.timeout(10):
            while thread_workspaces.pending_follow_ups(pool)[THREAD].step != "asking":
                await asyncio.sleep(0.01)
        await workspace_follow_ups.advance(other_worker_pool, is_foreign_thread)
        reviews_while_alive = len(factory.reviews)
        first_worker.cancel()
        await asyncio.wait([first_worker])
        await workspace_follow_ups.advance(other_worker_pool, is_foreign_thread)
        return reviews_while_alive, len(factory.reviews)

    with ConnectionPool(database_url, min_size=1, max_size=2) as other_worker_pool:
        assert asyncio.run(reviews_while_and_after_the_first_worker_lives(other_worker_pool)) == (0, 1)


def test_a_cancelled_wait_for_the_lock_leaves_it_free(pool, database_url):
    async def cancel_while_acquiring(own_pool: ConnectionPool) -> None:
        async def hold() -> None:
            async with thread_workspaces.follow_up_lock(own_pool, THREAD):
                pytest.fail("The lock was taken without a connection")

        only_connection = own_pool.getconn()
        holding = asyncio.create_task(hold())
        async with asyncio.timeout(10):
            while not own_pool.get_stats().get("requests_waiting"):
                await asyncio.sleep(0.01)
        holding.cancel()
        await asyncio.sleep(0)
        own_pool.putconn(only_connection)
        await asyncio.wait([holding])
        async with thread_workspaces.follow_up_lock(pool, THREAD) as is_locked:
            assert is_locked

    with ConnectionPool(database_url, min_size=1, max_size=1) as own_pool:
        asyncio.run(cancel_while_acquiring(own_pool))


def test_locks_freed_by_a_broken_connection_are_taken_again(pool, database_url):
    async def is_still_locked_after_the_connection_broke(own_pool: ConnectionPool) -> bool:
        async with thread_workspaces.follow_up_lock(own_pool, THREAD):
            with pool.connection() as connection:
                connection.execute("SELECT pg_terminate_backend(%s, 10000)", (lock_backend_pid,))
            # The first use of the broken connection fails, the next one replaces it.
            with pytest.raises(OperationalError):
                async with thread_workspaces.follow_up_lock(own_pool, OTHER_THREAD):
                    pass
            another_lock = thread_workspaces.follow_up_lock(pool, THREAD)
            async with thread_workspaces.follow_up_lock(own_pool, OTHER_THREAD), another_lock as is_locked_by_another:
                return not is_locked_by_another

    with ConnectionPool(database_url, min_size=1, max_size=1) as own_pool:
        # The pool's only connection, so the one the locks are taken on.
        with own_pool.connection() as connection:
            lock_backend_pid = connection.info.backend_pid
        assert asyncio.run(is_still_locked_after_the_connection_broke(own_pool))


@pytest.mark.parametrize(
    ("step", "review_count", "notice_count"), [("asking", 1, 0), ("starting", 0, 1)], ids=["asking", "starting"]
)
def test_a_step_its_worker_died_in_is_not_repeated(client, pool, factory, fake_engine, step, review_count, notice_count):
    _click_review(client)
    assert asyncio.run(thread_workspaces.move_follow_up(pool, THREAD, "requested", step))

    _advance(pool, rounds=2)

    assert fake_engine.sent == []
    assert (len(factory.reviews), len(_notices(pool))) == (review_count, notice_count)
    assert thread_workspaces.pending_follow_ups(pool) == {}


def test_a_refused_review_is_told_once(client, pool, factory, fake_engine):
    fake_engine.outcome = engine.TurnOutcome("completed", BRIEF)
    factory.review_refusal = FactoryCallError("refused", "workspace has conflicts")

    _click_review(client)
    _advance(pool, rounds=3)

    [notice] = _notices(pool)
    assert "workspace has conflicts" in notice
    assert _workspace(client)["follow_up"] is None


def test_a_preview_leaves_a_foreign_threads_follow_up_alone(client, pool, factory, fake_engine, monkeypatch, tmp_path: Path):
    _click_review(client)
    calls_before = list(factory.calls)
    own_threads = tmp_path / "own-threads.json"
    own_threads.write_text(json.dumps([OTHER_THREAD]))
    monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", str(own_threads))

    _advance(pool, rounds=2)

    assert (fake_engine.sent, factory.calls) == ([], calls_before)
    assert thread_workspaces.pending_follow_ups(pool)[THREAD].step == "requested"


@pytest.mark.parametrize("action", ["review", "land"])
def test_review_and_merge_are_refused_while_the_brief_is_pending(client, pool, factory, action):
    with pool.connection() as connection:
        connection.execute("INSERT INTO agent_threads (thread_id, user_id) SELECT 'fork', user_id FROM agent_threads LIMIT 1")
    asyncio.run(thread_workspaces.bind_to_parent(pool, "fork", THREAD))
    _click_review(client)

    for thread_id in (THREAD, "fork"):
        response = client.post(f"/api/threads/{thread_id}/workspace/{action}")
        assert response.status_code == 409
        assert "busy" in response.json()["detail"]
    assert set(factory.calls) == {"workspaces.get"}


def _click_merge(client) -> dict[str, Any]:
    response = client.post(f"/api/threads/{THREAD}/workspace/land")
    assert response.status_code == 200, response.text
    return response.json()["workspace"]


@pytest.mark.parametrize("reason", ["gates", "conflict"])
def test_a_failed_landing_is_fixed_by_the_agent_and_lands_again(client, pool, factory, fake_engine, reason):
    clicked = _click_merge(client)
    _advance(pool)
    factory.fail_landing(reason)
    failed = _workspace(client)
    _advance(pool)
    while_fixing = _workspace(client)
    _advance(pool)
    landings_while_fixing = factory.landing_count
    fake_engine.outcome = FIXED
    _advance(pool)

    assert (clicked["state"], clicked["follow_up"]) == ("landing", None)
    assert failed["follow_up"] == while_fixing["follow_up"] == {"kind": "fix", "attempt": 1}
    assert fake_engine.sent == [(THREAD, "prompt")]
    assert GATE_FAILURE in fake_engine.texts[0]
    assert (landings_while_fixing, factory.landing_count) == (1, 2)
    assert _workspace(client)["state"] == "landing"


def _fail_every_landing_of_a_click(client, pool, factory: FakeFactory) -> None:
    _click_merge(client)
    for _ in range(3):
        factory.fail_landing()
        _advance(pool, rounds=3)


def test_the_third_failure_of_a_click_is_told_and_a_new_click_counts_from_zero(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED

    _fail_every_landing_of_a_click(client, pool, factory)

    assert (len(fake_engine.sent), factory.landing_count) == (2, 3)
    [notice] = _notices(pool)
    assert GATE_FAILURE in notice
    assert _workspace(client)["follow_up"] is None

    _fail_every_landing_of_a_click(client, pool, factory)

    assert (len(fake_engine.sent), factory.landing_count, len(_notices(pool))) == (4, 6, 2)


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_refuse_message, id="refused"),
        pytest.param(_end_turn("failed", None), id="failed"),
        pytest.param(_end_turn("interrupted", "half a fix"), id="interrupted"),
    ],
)
def test_without_a_completed_fix_nothing_lands_and_the_failure_is_told(
    client, pool, factory, fake_engine, monkeypatch, arrange
):
    arrange(fake_engine, monkeypatch)

    _click_merge(client)
    factory.fail_landing()
    _advance(pool, rounds=3)

    assert factory.landing_count == 1
    [notice] = _notices(pool)
    assert GATE_FAILURE in notice
    assert thread_workspaces.pending_follow_ups(pool) == {}


@pytest.mark.parametrize("reason", ["empty", "moved", "failed"])
def test_a_landing_no_fix_can_help_is_not_sent(client, pool, factory, fake_engine, reason):
    _click_merge(client)
    factory.fail_landing(reason)
    shown = _workspace(client)["follow_up"]
    _advance(pool, rounds=2)

    assert (shown, fake_engine.sent, _notices(pool)) == (None, [], [])
    assert thread_workspaces.pending_follow_ups(pool) == {}


def test_a_fix_for_a_running_thread_is_queued_without_a_sync(client, pool, factory, fake_engine):
    fake_engine.status = "running"

    _click_merge(client)
    factory.fail_landing()
    _advance(pool, rounds=3)

    assert fake_engine.sent == [(THREAD, "followUp")]
    assert GATE_FAILURE in fake_engine.texts[0]
    assert "workspaces.sync" not in factory.calls


def test_the_landing_waits_until_the_thread_is_idle(client, pool, factory, fake_engine):
    _click_merge(client)
    factory.fail_landing()
    _advance(pool)
    fake_engine.outcome = FIXED
    fake_engine.status = "running"
    _advance(pool)
    landings_while_running = factory.landing_count
    fake_engine.status = "idle"
    _advance(pool)

    assert (landings_while_running, factory.landing_count) == (1, 2)


def test_two_drivers_send_one_fix_and_land_once(client, pool, factory, fake_engine):
    fake_engine.outcome = FIXED
    _click_merge(client)
    factory.fail_landing()

    async def advance_twice_at_once() -> None:
        for _ in range(3):
            await asyncio.gather(*(workspace_follow_ups.advance(pool, is_foreign_thread) for _ in range(2)))

    asyncio.run(advance_twice_at_once())

    assert (len(fake_engine.sent), factory.landing_count) == (1, 2)


def test_a_refused_merge_leaves_nothing_pending(client, pool, factory):
    factory.land_refusal = FactoryCallError("refused", "workspace is reviewing")

    response = client.post(f"/api/threads/{THREAD}/workspace/land")

    assert response.status_code == 409
    assert thread_workspaces.pending_follow_ups(pool) == {}


@pytest.mark.parametrize(
    ("step", "workspace_state", "pending_step", "notice_count"),
    [("asking", "open", None, 1), ("starting", "open", None, 1), ("starting", "landing", "landing", 0)],
    ids=["asking", "starting", "landing-started"],
)
def test_a_fix_step_its_worker_died_in_is_not_repeated(
    client, pool, factory, fake_engine, step, workspace_state, pending_step, notice_count
):
    _click_merge(client)
    factory.fail_landing()
    factory.view_of(f"ws-{THREAD}")["state"] = workspace_state
    assert asyncio.run(thread_workspaces.move_follow_up(pool, THREAD, "landing", step))

    _advance(pool, rounds=2)

    pending = thread_workspaces.pending_follow_ups(pool).get(THREAD)
    assert (fake_engine.sent, factory.landing_count, len(_notices(pool))) == ([], 1, notice_count)
    assert (pending and pending.step) == pending_step


def test_an_ended_workspace_has_no_follow_up(client, pool, factory, fake_engine):
    _click_review(client)
    factory.view_of(f"ws-{THREAD}")["state"] = "released"

    assert _workspace(client)["follow_up"] is None
    assert thread_workspaces.pending_follow_ups(pool) == {}


def test_a_merge_that_landed_meanwhile_is_not_sent_to_the_agent_for_a_fix(client, pool, factory, fake_engine, monkeypatch):
    _click_merge(client)
    factory.fail_landing()

    async def land_from_outside(thread_id: str) -> engine.ThreadSummary:
        landed = {"state": "landed", "path": None, "lastLand": {"ok": True, "commit": "c0ffee"}}
        factory.view_of(f"ws-{THREAD}").update(landed)
        return await fake_engine.get_thread(thread_id)

    monkeypatch.setattr(engine, "get_thread", land_from_outside)
    _advance(pool)

    assert fake_engine.sent == []
    assert "workspaces.open" not in factory.calls
    assert thread_workspaces.pending_follow_ups(pool) == {}
