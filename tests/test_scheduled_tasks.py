import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import islice
import subprocess
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from psycopg_pool import ConnectionPool, PoolTimeout
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import scheduled_tasks as task_routes
from backend.routes import tool_server
from lib.factory_client.factory_workspaces import FactoryBusy
from lib.foundation.cron import Cron, CronInvalid
from lib.threads import engine, scheduled_tasks, spare_threads, task_scheduler, thread_sends, user_threads
from lib.threads.scheduled_tasks import Schedule, ScheduledTask, ScheduledTasks, TaskDefinition, TaskRefused, next_run
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client

pytestmark = pytest.mark.usefixtures("clean_database")

THREAD = "thread-1"
NOW = datetime(2030, 1, 7, 12, tzinfo=UTC)


@pytest.fixture
def user(postgres_pool) -> UUID:
    return create_user(postgres_pool)


@pytest.fixture
def tasks(postgres_pool, user) -> ScheduledTasks:
    return ScheduledTasks(postgres_pool, user)


@pytest.fixture
def definition(tmp_path) -> TaskDefinition:
    return TaskDefinition(
        title="Report", prompt="Report.", schedule=Schedule(every_minutes=60, timezone="Europe/Berlin"), cwd=str(tmp_path)
    )


class FakeEngine:
    """Records sends; `status`, `archived`, `outcome` and `error` are what the engine answers next."""

    def __init__(self, pool, user: UUID) -> None:
        self.pool, self.user = pool, user
        self.sends: list[tuple[str, str, str]] = []
        self.status = "idle"
        self.archived = False
        self.outcome: engine.TurnOutcome | None = None
        self.error: Exception | None = None

    async def start_thread(self, pool, owners, configs, cwd, config, *, agent, title, workspace_owner, branch, spare_place=None):
        if self.error:
            raise self.error
        thread_id = str(uuid4())
        owners.register(thread_id)
        return SimpleNamespace(thread_id=thread_id)

    async def get_thread(self, thread_id):
        return SimpleNamespace(status=self.status, archived=self.archived, cwd="/")

    async def send(self, pool, thread_id, text, images=(), mode="prompt"):
        if self.error:
            raise self.error
        self.sends.append((thread_id, text, mode))
        return f"turn-{len(self.sends)}"

    async def start_process(self, thread_id):
        pass

    async def turn_outcome(self, thread_id, turn_id):
        return self.outcome


@pytest.fixture
def fake_engine(postgres_pool, user, monkeypatch) -> FakeEngine:
    fake = FakeEngine(postgres_pool, user)
    monkeypatch.setattr(user_threads, "start_in_resolved_place", fake.start_thread)
    monkeypatch.setattr(thread_sends, "send", fake.send)
    monkeypatch.setattr(engine, "get_thread", fake.get_thread)
    monkeypatch.setattr(engine, "turn_outcome", fake.turn_outcome)
    monkeypatch.setattr(engine, "start_process", fake.start_process)
    return fake


def tick(pool, *, fires_due: bool = True) -> None:
    """One pass of the scheduler, until the runs it began have reached their thread."""

    async def run() -> None:
        await task_scheduler.tick(pool, fires_due=fires_due)
        await asyncio.gather(*task_scheduler._starts)

    asyncio.run(run())


def make_due(pool, task: ScheduledTask, ago: timedelta = timedelta(minutes=1)) -> datetime:
    due_at = datetime.now(UTC) - ago
    with pool.connection() as connection:
        connection.execute("UPDATE scheduled_tasks SET next_run_at = %s WHERE id = %s", (due_at, task.id))
    return due_at


def test_cron_keeps_its_wall_time_across_daylight_saving():
    schedule = Schedule(cron="0 8 * * *", timezone="Europe/Berlin")
    winter = next_run(schedule, datetime(2030, 3, 29, 12, tzinfo=UTC), NOW)
    summer = next_run(schedule, datetime(2030, 3, 30, 12, tzinfo=UTC), NOW)
    assert (winter, summer) == (datetime(2030, 3, 30, 7, tzinfo=UTC), datetime(2030, 3, 31, 6, tzinfo=UTC))


def _local_slots(expression: str, after: datetime, count: int = 3) -> list[str]:
    zone = ZoneInfo("Europe/Berlin")
    slots = Cron.parse(expression).slots(after.replace(tzinfo=zone), zone)
    return [f"{slot.astimezone(zone):%a %m-%d %H:%M}" for slot in islice(slots, count)]


@pytest.mark.parametrize(
    ("expression", "after", "slots"),
    [
        ("*/30 9-10 * * mon-fri", datetime(2030, 1, 4, 10), ["Fri 01-04 10:30", "Mon 01-07 09:00", "Mon 01-07 09:30"]),
        ("0 0 13 * 5", datetime(2030, 1, 1), ["Fri 01-04 00:00", "Fri 01-11 00:00", "Sun 01-13 00:00"]),
        ("0 6 * * 7", datetime(2030, 1, 1), ["Sun 01-06 06:00", "Sun 01-13 06:00", "Sun 01-20 06:00"]),
        ("5/25 0 1 feb *", datetime(2030, 1, 1), ["Fri 02-01 00:05", "Fri 02-01 00:30", "Fri 02-01 00:55"]),
        # Skipped by the clocks on March 31, shown twice on October 27.
        ("30 2 * * *", datetime(2030, 3, 30), ["Sat 03-30 02:30", "Sun 03-31 03:30", "Mon 04-01 02:30"]),
        ("30 2 * * *", datetime(2030, 10, 26), ["Sat 10-26 02:30", "Sun 10-27 02:30", "Mon 10-28 02:30"]),
    ],
)
def test_cron_slots(expression, after, slots):
    assert _local_slots(expression, after) == slots


@pytest.mark.parametrize(
    "expression",
    ["* * * *", "60 * * * *", "0 24 * * *", "0 0 0 * *", "*/0 * * * *", "5-1 * * * *", "a * * * *", ", * * * *", "0 0 * * 8"],
)
def test_unreadable_cron_is_refused(expression):
    with pytest.raises(CronInvalid):
        Cron.parse(expression)


def test_interval_keeps_its_rhythm_after_missed_slots():
    schedule = Schedule(every_minutes=60, timezone="UTC")
    assert next_run(schedule, NOW + timedelta(hours=5, minutes=10), NOW) == NOW + timedelta(hours=6)


@pytest.mark.parametrize(
    ("cron", "text"), [("5 9 3 * *", "Monthly on day 3 at 09:05"), ("0 9 3,17 * *", "0 9 3,17 * *"), ("0 9 * * 1", "Mondays at 09:00")]
)
def test_schedule_in_words(cron, text):
    assert scheduled_tasks.schedule_text(Schedule(cron=cron, timezone="UTC")) == text


def test_every_other_week_keeps_its_weeks_and_wall_time():
    schedule = Schedule(cron="0 9 * * 0", biweekly=True, timezone="Europe/Berlin")
    due_at = datetime(2030, 3, 24, 8, tzinfo=UTC)
    # The clocks change on March 31, in the week between.
    assert next_run(schedule, due_at, due_at) == datetime(2030, 4, 7, 7, tzinfo=UTC)
    missed_two = datetime(2030, 4, 22, 12, tzinfo=UTC)
    assert next_run(schedule, missed_two, due_at) == datetime(2030, 5, 5, 7, tzinfo=UTC)


def test_every_other_week_keeps_its_weeks_when_a_clock_change_moves_a_run_past_midnight():
    zone = ZoneInfo("America/Nuuk")
    schedule = Schedule(cron="30 23 * * 6", biweekly=True, timezone=zone.key)
    days, slot = [], datetime(2030, 3, 16, 23, 30, tzinfo=zone)
    for _ in range(2):
        slot = next_run(schedule, slot, slot)
        days.append(slot.astimezone(zone).date().isoformat())
    assert days == ["2030-03-31", "2030-04-13"]


def test_every_other_week_starts_with_the_next_such_day_and_then_skips_one(postgres_pool, tasks, definition):
    weekday = datetime.now(UTC).isoweekday() % 7
    # Midnight of today's weekday has passed, so the first run is a whole week ahead.
    schedule = Schedule(cron=f"0 0 * * {weekday}", timezone="UTC")
    weekly = tasks.create(definition.model_copy(update={"schedule": schedule}))
    biweekly = tasks.create(definition.model_copy(update={"schedule": schedule.model_copy(update={"biweekly": True})}))
    assert biweekly.schedule.biweekly and biweekly.schedule_text.startswith("Every other ")
    assert biweekly.next_run_at == weekly.next_run_at
    padded_schedule = biweekly.schedule.model_copy(update={"cron": f"00 00 * * {weekday}"})
    padded = tasks.create(definition.model_copy(update={"schedule": padded_schedule}))
    assert padded.schedule == biweekly.schedule
    tasks.delete(padded.id)
    tasks.delete(weekly.id)
    due_at = weekly.next_run_at - timedelta(days=7)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE scheduled_tasks SET next_run_at = %s WHERE id = %s", (due_at, biweekly.id))
    claimed = scheduled_tasks.claim_due(postgres_pool)
    assert tasks.get(biweekly.id).next_run_at == due_at + timedelta(days=14)
    scheduled_tasks.return_claim(postgres_pool, claimed)
    assert tasks.get(biweekly.id).next_run_at == due_at


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ({"cron": "* * * * *"}, "at least 5 minutes apart"),
        ({"cron": "0,1 8 * * *"}, "at least 5 minutes apart"),
        ({"cron": "nonsense"}, "Invalid cron"),
        ({"cron": "0 0 30 2 *"}, "never comes due"),
        ({"every_minutes": 1}, "interval must be"),
        ({"run_at": datetime(2001, 1, 1)}, "in the past"),
        ({"cron": "0 8 * * *", "every_minutes": 60}, "exactly one"),
        ({}, "exactly one"),
        ({"cron": "0 8 * * 1-5", "biweekly": True}, "one weekday and time"),
        ({"every_minutes": 60, "biweekly": True}, "one weekday and time"),
        ({"cron": "0 8 * * *", "timezone": "Mars/Base"}, "Unknown timezone"),
        ({"cron": "0 8 * * *", "timezone": "Europe"}, "Unknown timezone"),
    ],
)
def test_schedules_that_cannot_run_as_meant_are_refused(tasks, definition, schedule, message):
    refused = definition.model_copy(update={"schedule": Schedule(**{"timezone": "UTC"} | schedule)})
    with pytest.raises(TaskRefused, match=message):
        tasks.create(refused)


def test_single_time_without_offset_is_local_to_the_timezone(tasks, definition):
    schedule = Schedule(run_at=datetime(2090, 1, 1, 8), timezone="Europe/Berlin")
    task = tasks.create(definition.model_copy(update={"schedule": schedule}))
    assert task.next_run_at == datetime(2090, 1, 1, 7, tzinfo=UTC)


def test_new_schedule_keeps_a_pause_but_restarts_a_single_run_that_is_over(postgres_pool, tasks, definition):
    daily = definition.model_copy(update={"schedule": Schedule(cron="0 8 * * *", timezone="UTC")})
    paused = tasks.create(definition, enabled=False)
    changed = tasks.replace(paused.id, daily)
    assert (paused.enabled, paused.next_run_at, changed.enabled, changed.next_run_at) == (False, None, False, None)

    single = Schedule(run_at=datetime.now(UTC) + timedelta(hours=1), timezone="UTC")
    over = tasks.create(definition.model_copy(update={"schedule": single}))
    with postgres_pool.connection() as connection:
        connection.execute(
            "UPDATE scheduled_tasks SET run_at = now() - interval '1 hour', next_run_at = NULL, enabled = false WHERE id = %s",
            (over.id,),
        )
    restarted = tasks.replace(over.id, daily)
    assert restarted.enabled and restarted.next_run_at is not None


def test_missed_slots_become_one_run_claimed_once(postgres_pool, tasks, definition):
    task = tasks.create(definition)
    due_at = make_due(postgres_pool, task, timedelta(hours=5, minutes=1))
    claimed = scheduled_tasks.claim_due(postgres_pool)
    assert claimed is not None and claimed.due_at == due_at
    assert scheduled_tasks.claim_due(postgres_pool) is None
    assert tasks.get(task.id).next_run_at == due_at + timedelta(hours=6)


def test_run_in_a_new_session_is_followed_to_its_end(postgres_pool, user, tasks, definition, fake_engine):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    tick(postgres_pool)
    ((thread_id, text, mode),) = fake_engine.sends
    assert text.startswith('Report.\n\n(Scheduled task "Report", due ') and mode == "followUp"
    last_run = tasks.get(task.id).last_run
    assert (last_run.status, last_run.thread_id) == ("running", thread_id)

    # The next slot waits for the run under way.
    make_due(postgres_pool, task)
    tick(postgres_pool)
    assert len(fake_engine.sends) == 1

    fake_engine.outcome = engine.TurnOutcome(status="completed")
    tick(postgres_pool)
    assert tasks.get(task.id).last_run.status == "completed"
    tick(postgres_pool)
    assert len(fake_engine.sends) == 2


def test_preview_follows_runs_but_starts_none(postgres_pool, tasks, definition, fake_engine):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    tick(postgres_pool, fires_due=False)
    assert fake_engine.sends == []

    tick(postgres_pool)
    fake_engine.outcome = engine.TurnOutcome(status="completed")
    tick(postgres_pool, fires_due=False)
    assert tasks.get(task.id).last_run.status == "completed"


def test_session_at_work_gets_the_prompt_after_its_turn(postgres_pool, user, tasks, definition, fake_engine):
    ThreadOwners(postgres_pool, user).register(THREAD)
    make_due(postgres_pool, tasks.create(definition.model_copy(update={"cwd": None, "thread_id": THREAD})))
    fake_engine.status = "running"
    tick(postgres_pool)
    assert [(thread_id, mode) for thread_id, _, mode in fake_engine.sends] == [(THREAD, "followUp")]


def test_archived_session_pauses_its_task(postgres_pool, user, tasks, definition, fake_engine):
    ThreadOwners(postgres_pool, user).register(THREAD)
    task = tasks.create(definition.model_copy(update={"cwd": None, "thread_id": THREAD}))
    make_due(postgres_pool, task)
    fake_engine.archived = True
    tick(postgres_pool)
    paused = tasks.get(task.id)
    assert (paused.enabled, paused.next_run_at, paused.last_run.error) == (False, None, "The session is archived")


def test_single_run_waits_for_an_unreachable_engine_and_then_ends_its_task(postgres_pool, tasks, definition, fake_engine):
    schedule = Schedule(run_at=datetime.now(UTC) + timedelta(hours=1), timezone="UTC")
    task = tasks.create(definition.model_copy(update={"schedule": schedule}))
    due_at = make_due(postgres_pool, task)
    fake_engine.error = engine.EngineUnreached("down")
    tick(postgres_pool)
    waiting = tasks.get(task.id)
    assert (waiting.next_run_at, waiting.enabled, waiting.last_run) == (due_at, True, None)

    fake_engine.error = None
    tick(postgres_pool)
    done = tasks.get(task.id)
    assert (done.next_run_at, done.enabled, done.last_run.status) == (None, False, "running")


def test_unreachable_engine_has_each_due_task_claimed_once_per_pass(postgres_pool, tasks, definition, fake_engine, monkeypatch):
    for _ in range(3):
        make_due(postgres_pool, tasks.create(definition))
    fake_engine.error = engine.EngineUnreached("down")
    claims = []
    claim_due = scheduled_tasks.claim_due

    def counted(pool):
        # Ends the pass of a scheduler that claims what it just returned.
        claims.append(claim_due(pool) if len(claims) < 20 else None)
        return claims[-1]

    monkeypatch.setattr(scheduled_tasks, "claim_due", counted)
    tick(postgres_pool)
    assert len(claims) == 4
    assert all(task.last_run is None and task.next_run_at < datetime.now(UTC) for task in tasks.listed())


def test_spare_threads_make_room_for_a_run(postgres_pool, tasks, definition, fake_engine, monkeypatch):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    fake_engine.error = FactoryBusy("workspaces.open", "no free slot")

    async def give_up_all(_pool):
        fake_engine.error = None
        return True

    monkeypatch.setattr(spare_threads, "_give_up_all", give_up_all)
    tick(postgres_pool)
    assert tasks.get(task.id).last_run.status == "running"


def test_failed_start_keeps_its_reason_and_the_schedule(postgres_pool, tasks, definition, fake_engine):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    fake_engine.error = RuntimeError("no worktree free")
    tick(postgres_pool)
    failed = tasks.get(task.id)
    assert (failed.last_run.status, failed.last_run.error, failed.enabled) == ("failed", "no worktree free", True)


@pytest.mark.parametrize("is_manual", [False, True], ids=["due", "manual"])
def test_start_without_its_lock_sends_nothing(postgres_pool, tasks, definition, fake_engine, monkeypatch, is_manual):
    task = tasks.create(definition)
    due_at = make_due(postgres_pool, task)
    run = tasks.claim_now(task.id) if is_manual else scheduled_tasks.claim_due(postgres_pool)
    getconn = postgres_pool.getconn

    def fail_once(timeout=None):
        monkeypatch.setattr(postgres_pool, "getconn", getconn)
        raise PoolTimeout("no connection free")

    async def start() -> None:
        # The start's first connection is the one for its lock.
        monkeypatch.setattr(postgres_pool, "getconn", fail_once)
        task_scheduler.begin(postgres_pool, run, is_manual=is_manual)
        await asyncio.gather(*task_scheduler._starts)

    asyncio.run(start())
    assert fake_engine.sends == []
    after = tasks.get(task.id)
    if is_manual:
        assert (after.last_run.status, after.last_run.error) == ("failed", "no connection free")
    else:
        assert (after.last_run, after.next_run_at) == (None, due_at)
        assert scheduled_tasks.claim_due(postgres_pool) is not None


def test_start_lost_with_its_worker_is_failed_not_repeated(postgres_pool, tasks, definition, fake_engine):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    scheduled_tasks.claim_due(postgres_pool)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE scheduled_task_runs SET started_at = now() - interval '1 hour'")
    tick(postgres_pool)
    assert tasks.get(task.id).last_run.status == "failed"
    assert fake_engine.sends == []


@pytest.fixture
def other_worker_pool(database_url) -> Iterator[ConnectionPool]:
    """Database sessions of their own, as another backend worker has them."""
    with ConnectionPool(database_url, min_size=1, max_size=2) as pool:
        yield pool


@pytest.mark.parametrize(
    ("does_worker_die", "start_count", "status"), [(False, 1, "starting"), (True, 2, "running")], ids=["alive", "dead"]
)
def test_only_a_start_whose_worker_died_makes_way_for_the_next(
    postgres_pool, other_worker_pool, tasks, definition, fake_engine, monkeypatch, does_worker_die, start_count, status
):
    task = tasks.create(definition)
    make_due(postgres_pool, task)
    start_thread = fake_engine.start_thread
    starts = []

    async def scenario() -> None:
        is_starting, may_finish = asyncio.Event(), asyncio.Event()

        async def slow_first_start(*args, **kwargs):
            starts.append(args)
            if len(starts) == 1:
                is_starting.set()
                await may_finish.wait()
            return await start_thread(*args, **kwargs)

        monkeypatch.setattr(user_threads, "start_in_resolved_place", slow_first_start)
        await task_scheduler.tick(other_worker_pool)
        await is_starting.wait()
        (first_start,) = task_scheduler._starts
        with postgres_pool.connection() as connection:
            connection.execute("UPDATE scheduled_task_runs SET started_at = now() - interval '1 hour'")
        make_due(postgres_pool, task)
        if does_worker_die:
            first_start.cancel()
            await asyncio.wait([first_start])

        await task_scheduler.tick(postgres_pool)
        await asyncio.gather(*(task_scheduler._starts - {first_start}))

        assert (len(starts), tasks.get(task.id).last_run.status) == (start_count, status)
        may_finish.set()
        await asyncio.wait([first_start])

    asyncio.run(scenario())


def test_folder_in_a_linked_worktree_becomes_the_main_checkouts(tmp_path):
    main, worktree = tmp_path.resolve() / "main", tmp_path.resolve() / "worktree"
    (main / "docs").mkdir(parents=True)
    (main / "docs" / "a.md").write_text("a")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.test")
    for command in (("init", "-q"), ("add", "."), (*identity, "commit", "-qm", "a"), ("worktree", "add", "-q", str(worktree))):
        subprocess.run(["git", "-C", str(main), *command], check=True)
    assert tool_server._lasting_folder(str(worktree / "docs")) == str(main / "docs")
    assert tool_server._lasting_folder(str(main / "docs")) == str(main / "docs")
    assert tool_server._lasting_folder(str(tmp_path)) == str(tmp_path)
    assert tool_server._lasting_folder("docs") == "docs"


def body_of(definition: TaskDefinition) -> dict[str, Any]:
    return definition.model_dump(mode="json", by_alias=True)


def test_view_manages_only_the_users_own_tasks(postgres_pool, user, definition, fake_engine, monkeypatch):
    monkeypatch.setattr("backend.routes.scheduled_tasks.get_pool", lambda: postgres_pool)

    def client_of(user_id: UUID):
        identity = RequestIdentity(user_id, "me@example.test", None, True)
        return route_client(task_routes.router, overrides={get_request_identity: identity})

    with client_of(user) as client:
        created = client.post("/api/scheduled-tasks", json=body_of(definition)).json()
        path = f"/api/scheduled-tasks/{created['id']}"
        assert created["scheduleText"] == "Every hour"
        assert client.put(f"{path}/enabled", json={"enabled": False}).json()["nextRunAt"] is None
        renamed = definition.model_copy(update={"title": "Renamed"})
        changed = client.put(path, json=body_of(renamed)).json()
        assert (changed["title"], changed["enabled"]) == ("Renamed", False)
        assert client.post(f"{path}/run").json()["lastRun"]["finishedAt"] is None
        assert client.post(f"{path}/run").status_code == 409
        assert len(client.get(f"{path}/runs").json()) == 1

        stranger = client_of(create_user(postgres_pool))
        assert stranger.get("/api/scheduled-tasks").json() == []
        assert stranger.delete(path).status_code == stranger.put(path, json=body_of(definition)).status_code == 404

        assert client.delete(path).status_code == 204
        assert client.get("/api/scheduled-tasks").json() == []


def test_agent_schedules_for_its_user(postgres_pool, user, tasks, tmp_path, fake_engine, monkeypatch):
    token_file = tmp_path / "token"
    token_file.write_text("token")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(tool_server, "get_postgres_pool", lambda: postgres_pool)
    ThreadOwners(postgres_pool, user).register(THREAD)
    path = f"/api/internal/tools/threads/{THREAD}/scheduled-tasks"
    schedule = {"cron": "0 8 * * 1", "timezone": "Europe/Berlin"}
    with route_client(tool_server.router) as client:
        client.headers["Authorization"] = "Bearer token"
        created = client.post(path, json={"title": "Weekly", "prompt": "Go.", "schedule": schedule}).json()
        assert (created["cwd"], created["threadId"]) == ("/", None)
        changed = client.post(f"{path}/{created['id']}", json={"target": "this_session", "enabled": False}).json()
        assert (changed["cwd"], changed["threadId"], changed["enabled"]) == (None, THREAD, False)
        assert changed["schedule"]["cron"] == "0 8 * * 1"
        refused = client.post(path, json={"title": "a", "prompt": "b", "schedule": schedule | {"cron": "* * * * *"}})
        assert (refused.status_code, refused.json()["detail"]) == (422, "Runs must be at least 5 minutes apart")
        paused = client.post(path, json={"title": "a", "prompt": "b", "schedule": schedule, "enabled": False}).json()
        assert (paused["enabled"], paused["nextRunAt"]) == (False, None)
        elsewhere = {"cwd": str(tmp_path), "target": "new_sessions"}
        assert client.post(f"{path}/{paused['id']}", json=elsewhere).json()["cwd"] == str(tmp_path)
        repeated = client.post(f"{path}/{paused['id']}", json={"target": "new_sessions", "title": "c"}).json()
        assert (repeated["title"], repeated["cwd"]) == ("c", str(tmp_path))
        moved = client.post(f"{path}/{paused['id']}", json={"schedule": {"cron": "0 9 * * 1"}}).json()["schedule"]
        assert (moved["cron"], moved["timezone"]) == ("0 9 * * 1", "Europe/Berlin")
        biweekly = {"schedule": {"cron": "0 9 * * 1", "biweekly": True}}
        assert client.post(f"{path}/{paused['id']}", json=biweekly).json()["scheduleText"] == "Every other Monday at 09:00"
        assert client.post(f"{path}/{paused['id']}/delete").status_code == 204
        too_long = {"title": "a" * 201}
        assert client.post(path, json={"prompt": "b", "schedule": schedule} | too_long).status_code == 422
        assert client.post(f"{path}/{created['id']}", json=too_long).status_code == 422
        assert client.get(path.replace(THREAD, "terminal-session")).status_code == 404
        assert client.post(f"{path}/{created['id']}/delete").status_code == 204
    assert tasks.listed() == []
