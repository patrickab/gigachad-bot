"""Scheduled tasks: prompts that go to an agent thread on a cron schedule, at an interval or once.

- Provides `ScheduledTasks`, one user's tasks, for their view (`backend.routes.scheduled_tasks`) and for the agents' tools
  (`backend.routes.tool_server`), and the claims `lib.threads.task_scheduler` starts runs from. It never talks to the engine
- Each run starts a new thread in the task's folder, or goes to the one thread the task names
- A claim records the run and moves `next_run_at` on in one transaction, before anything is sent: whatever happens
  afterwards, no worker starts the same slot again
- A slot that passed while the machine was off, or while the task's last run was still going, is caught up by one late
  run, however many were missed
- Cron times are wall times of the task's timezone, across daylight saving
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import islice, pairwise
from pathlib import Path
import re
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import Field

from lib.foundation.cron import Cron, CronInvalid
from lib.model_access.genai_host import ContractModel
from lib.threads.engine import ModelRef
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners

MIN_INTERVAL_MINUTES = 5
MAX_INTERVAL_MINUTES = 366 * 24 * 60
MAX_TASKS_PER_USER = 50
TITLE_MAX_LENGTH = 200
PROMPT_MAX_LENGTH = 50_000
RUNS_KEPT = 50
# Enough occurrences to meet every spacing a cron expression of minutes and hours has.
_CRON_OCCURRENCES_CHECKED = 100
_MINUTES_PER_DAY = 24 * 60
# A clock time on every day, on weekdays or on one weekday, which has plain words.
_CLOCK_CRON = re.compile(r"(\d{1,2}) (\d{1,2}) \* \* (\*|1-5|[0-6])")
_MONTH_CRON = re.compile(r"(\d{1,2}) (\d{1,2}) (\d{1,2}) \* \*")
_CLOCK_DAYS = {
    "*": "Every day", "1-5": "Weekdays", "0": "Sundays", "1": "Mondays", "2": "Tuesdays", "3": "Wednesdays",
    "4": "Thursdays", "5": "Fridays", "6": "Saturdays",
}

RunStatus = Literal["starting", "running", "completed", "interrupted", "failed"]


class TaskRefused(ValueError):
    """The task cannot be as asked; the message says why."""


class TaskNotFound(LookupError):
    """The user has no such task."""


class TaskRunning(Exception):
    """The task's last run has not ended yet."""


class Schedule(ContractModel):
    """Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

    `biweekly` skips every other week of a `cron` that names one weekday and time.
    """

    cron: str | None = None
    biweekly: bool = False
    every_minutes: int | None = None
    run_at: datetime | None = None
    timezone: str


class TaskDefinition(ContractModel):
    """Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`."""

    title: str = Field(max_length=TITLE_MAX_LENGTH)
    prompt: str = Field(max_length=PROMPT_MAX_LENGTH)
    schedule: Schedule
    cwd: str | None = None
    thread_id: str | None = None
    model: ModelRef | None = None


class TaskRun(ContractModel):
    """`thread_id` is None until the run reached a thread."""

    id: UUID
    due_at: datetime
    started_at: datetime
    finished_at: datetime | None
    status: RunStatus
    thread_id: str | None
    error: str | None


class ScheduledTask(TaskDefinition):
    """`next_run_at` is None while the task is paused and once a single run is over."""

    id: UUID
    schedule_text: str
    enabled: bool
    next_run_at: datetime | None
    last_run: TaskRun | None


@dataclass(frozen=True)
class ClaimedRun:
    """A run recorded as `starting`, which only its claimer starts."""

    id: UUID
    task_id: UUID
    user_id: UUID
    due_at: datetime
    definition: TaskDefinition


def next_run(schedule: Schedule, after: datetime, anchor: datetime) -> datetime | None:
    """The first slot later than *after*, None when there is none; an interval and every other week count from *anchor*."""
    if schedule.run_at is not None:
        return schedule.run_at if schedule.run_at > after else None
    if schedule.every_minutes is not None:
        interval = timedelta(minutes=schedule.every_minutes)
        return anchor + ((after - anchor) // interval + 1) * interval
    slots = _cron_slots(schedule, after)
    if schedule.biweekly:
        zone = ZoneInfo(schedule.timezone)
        first_day = anchor.astimezone(zone).date()
        # By date, not by hours: a week with a clock change is an hour shorter or longer. Rounded to whole weeks: that
        # change can push a slot past midnight.
        return next((slot for slot in slots if ((slot.astimezone(zone).date() - first_day).days + 3) // 7 % 2 == 0), None)
    return next(slots, None)


def _cron_slots(schedule: Schedule, after: datetime) -> Iterator[datetime]:
    return Cron.parse(schedule.cron or "").slots(after, ZoneInfo(schedule.timezone))


def schedule_text(schedule: Schedule) -> str:
    """The schedule in words: `Weekdays at 08:00`, `Every 2 hours`, `Once`; a cron expression without plain ones as it is."""
    if schedule.run_at is not None:
        return "Once"
    if schedule.every_minutes is None:
        clock = _CLOCK_CRON.fullmatch(schedule.cron or "")
        if month := _MONTH_CRON.fullmatch(schedule.cron or ""):
            return f"Monthly on day {month[3]} at {month[2]:0>2}:{month[1]:0>2}"
        if clock is None:
            return schedule.cron or ""
        days = f"Every other {_CLOCK_DAYS[clock[3]].removesuffix('s')}" if schedule.biweekly else _CLOCK_DAYS[clock[3]]
        return f"{days} at {clock[2]:0>2}:{clock[1]:0>2}"
    for size, unit in ((_MINUTES_PER_DAY, "day"), (60, "hour"), (1, "minute")):
        count, rest = divmod(schedule.every_minutes, size)
        if rest == 0:
            return f"Every {unit}" if count == 1 else f"Every {count} {unit}s"
    raise AssertionError("every whole number of minutes is a multiple of one")


def _checked_schedule(schedule: Schedule) -> Schedule:
    """*schedule* with an absolute `run_at`; `TaskRefused` when it can never run as meant."""
    if sum(value is not None for value in (schedule.cron, schedule.every_minutes, schedule.run_at)) != 1:
        raise TaskRefused("Give exactly one of a cron expression, an interval and a single time")
    if schedule.biweekly:
        clock = _CLOCK_CRON.fullmatch(schedule.cron or "")
        if clock is None or not clock[3].isdigit():
            raise TaskRefused(
                "Every other week needs a cron expression of one weekday and time like 0 9 * * 1, the day a digit from 0 (Sunday) to 6"
            )
        # As the form writes it, so that saving the form unchanged is no new schedule, which would start anew.
        schedule = schedule.model_copy(update={"cron": f"{int(clock[1])} {int(clock[2])} * * {clock[3]}"})
    try:
        zone = ZoneInfo(schedule.timezone)
    # A name with a path in it is a ValueError, a folder of the zone database an OSError.
    except (KeyError, ValueError, OSError) as exc:
        raise TaskRefused(f"Unknown timezone {schedule.timezone!r}: use a name like Europe/Berlin") from exc
    if schedule.run_at is not None:
        run_at = schedule.run_at if schedule.run_at.tzinfo else schedule.run_at.replace(tzinfo=zone)
        return schedule.model_copy(update={"run_at": run_at.astimezone(UTC)})
    if schedule.every_minutes is not None:
        if not MIN_INTERVAL_MINUTES <= schedule.every_minutes <= MAX_INTERVAL_MINUTES:
            max_days = MAX_INTERVAL_MINUTES // _MINUTES_PER_DAY
            raise TaskRefused(f"The interval must be {MIN_INTERVAL_MINUTES} minutes to {max_days} days")
        return schedule
    try:
        slots = list(islice(_cron_slots(schedule, datetime.now(UTC)), _CRON_OCCURRENCES_CHECKED))
    except CronInvalid as exc:
        raise TaskRefused(f"Invalid cron expression {schedule.cron!r}: {exc}") from exc
    if any(later - earlier < timedelta(minutes=MIN_INTERVAL_MINUTES) for earlier, later in pairwise(slots)):
        raise TaskRefused(f"Runs must be at least {MIN_INTERVAL_MINUTES} minutes apart")
    return schedule


_TASK_COLUMNS = (
    "task.id, task.user_id, task.title, task.prompt, task.cron, task.biweekly,"
    " task.every_minutes, task.run_at, task.timezone, task.cwd,"
    " task.thread_id, task.model, task.enabled, task.next_run_at"
)
_RUN_COLUMNS = "id, due_at, started_at, finished_at, status, thread_id, error"
_IS_UNFINISHED = "status IN ('starting', 'running')"

_Row = dict[str, Any]


def _definition(row: _Row) -> TaskDefinition:
    return TaskDefinition(
        title=row["title"],
        prompt=row["prompt"],
        schedule=Schedule(
            cron=row["cron"], biweekly=row["biweekly"], every_minutes=row["every_minutes"], run_at=row["run_at"],
            timezone=row["timezone"],
        ),
        cwd=row["cwd"],
        thread_id=row["thread_id"],
        model=None if row["model"] is None else ModelRef.model_validate(row["model"]),
    )


def _columns(definition: TaskDefinition) -> _Row:
    model = definition.model
    return {
        "title": definition.title,
        "prompt": definition.prompt,
        "cron": definition.schedule.cron,
        "biweekly": definition.schedule.biweekly,
        "every_minutes": definition.schedule.every_minutes,
        "run_at": definition.schedule.run_at,
        "timezone": definition.schedule.timezone,
        "cwd": definition.cwd,
        "thread_id": definition.thread_id,
        "model": None if model is None else Jsonb(model.model_dump(by_alias=True)),
    }


class ScheduledTasks:
    """One user's scheduled tasks."""

    def __init__(self, pool: ConnectionPool, user_id: UUID) -> None:
        self._pool = pool
        self._user_id = user_id

    def listed(self) -> list[ScheduledTask]:
        """Every task, the next to run first, those that will not run last."""
        with self._pool.connection() as connection:
            return self._read(connection)

    def get(self, task_id: UUID) -> ScheduledTask:
        with self._pool.connection() as connection:
            return self._read_one(connection, task_id)

    def runs(self, task_id: UUID) -> list[TaskRun]:
        """The last `RUNS_KEPT` runs, newest first."""
        with self._pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            self._read_one(connection, task_id)
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM scheduled_task_runs WHERE task_id = %s ORDER BY started_at DESC LIMIT %s",
                (task_id, RUNS_KEPT),
            )
            return [TaskRun.model_validate(row) for row in cursor]

    def create(self, definition: TaskDefinition, *, enabled: bool = True) -> ScheduledTask:
        definition = self._checked(definition)
        first_run_at = _first_run(definition.schedule, datetime.now(UTC))
        columns = _columns(definition) | {
            "user_id": self._user_id, "enabled": enabled, "next_run_at": first_run_at if enabled else None,
        }
        with self._pool.connection() as connection, connection.transaction():
            # Concurrent creates of one user wait here for each other, so the limit holds.
            connection.execute("SELECT 1 FROM users WHERE id = %s FOR UPDATE", (self._user_id,))
            count = connection.execute("SELECT count(*) FROM scheduled_tasks WHERE user_id = %s", (self._user_id,)).fetchone()
            if count is not None and count[0] >= MAX_TASKS_PER_USER:
                raise TaskRefused(f"There are {MAX_TASKS_PER_USER} scheduled tasks already: delete one first")
            row = connection.execute(
                "INSERT INTO scheduled_tasks (user_id, title, prompt, cron, biweekly, every_minutes, run_at, timezone, cwd,"
                " thread_id, model, enabled, next_run_at)"
                " VALUES (%(user_id)s, %(title)s, %(prompt)s, %(cron)s, %(biweekly)s, %(every_minutes)s, %(run_at)s,"
                " %(timezone)s, %(cwd)s, %(thread_id)s, %(model)s, %(enabled)s, %(next_run_at)s) RETURNING id",
                columns,
            ).fetchone()
            assert row is not None
            return self._read_one(connection, row[0])

    def replace(self, task_id: UUID, definition: TaskDefinition) -> ScheduledTask:
        """Change the task to *definition*; a paused one stays paused, a single run that is over starts anew with a new time."""
        definition = self._checked(definition)
        with self._pool.connection() as connection, connection.transaction():
            current = self._locked(connection, task_id)
            columns = _columns(definition) | {"enabled": current.enabled, "next_run_at": current.next_run_at}
            if definition.schedule != current.schedule:
                now = datetime.now(UTC)
                is_over = current.schedule.run_at is not None and current.schedule.run_at <= now
                enabled = current.enabled or is_over
                columns |= {"enabled": enabled, "next_run_at": _first_run(definition.schedule, now) if enabled else None}
            connection.execute(
                "UPDATE scheduled_tasks SET title = %(title)s, prompt = %(prompt)s, cron = %(cron)s, biweekly = %(biweekly)s,"
                " every_minutes = %(every_minutes)s, run_at = %(run_at)s, timezone = %(timezone)s, cwd = %(cwd)s,"
                " thread_id = %(thread_id)s, model = %(model)s, enabled = %(enabled)s, next_run_at = %(next_run_at)s"
                " WHERE id = %(id)s",
                columns | {"id": task_id},
            )
            return self._read_one(connection, task_id)

    def set_enabled(self, task_id: UUID, *, enabled: bool) -> ScheduledTask:
        """Pause or resume the task; a resumed one goes on with its next slot from now."""
        with self._pool.connection() as connection, connection.transaction():
            current = self._locked(connection, task_id)
            if enabled != current.enabled:
                next_run_at = _first_run(current.schedule, datetime.now(UTC)) if enabled else None
                connection.execute(
                    "UPDATE scheduled_tasks SET enabled = %s, next_run_at = %s WHERE id = %s", (enabled, next_run_at, task_id)
                )
            return self._read_one(connection, task_id)

    def delete(self, task_id: UUID) -> None:
        """Remove the task and its runs' records; threads its runs started stay."""
        with self._pool.connection() as connection:
            deleted = connection.execute(
                "DELETE FROM scheduled_tasks WHERE id = %s AND user_id = %s RETURNING id", (task_id, self._user_id)
            ).fetchone()
        if deleted is None:
            raise TaskNotFound("Scheduled task not found")

    def claim_now(self, task_id: UUID) -> ClaimedRun:
        """Record a run asked for by hand, its schedule unchanged; `TaskRunning` while the last one goes on."""
        with self._pool.connection() as connection, connection.transaction():
            task = self._locked(connection, task_id)
            if task.last_run is not None and task.last_run.finished_at is None:
                raise TaskRunning("The last run has not ended yet")
            return _record_run(connection, self._user_id, task_id, datetime.now(UTC), task)

    def _checked(self, definition: TaskDefinition) -> TaskDefinition:
        title, prompt = definition.title.strip(), definition.prompt.strip()
        if not title or not prompt:
            raise TaskRefused("A task needs a title and a prompt")
        if (definition.cwd is None) == (definition.thread_id is None):
            raise TaskRefused("Give either a folder for new sessions or one session")
        if definition.cwd is not None and not (Path(definition.cwd).is_absolute() and Path(definition.cwd).is_dir()):
            raise TaskRefused(f"No such folder: {definition.cwd}")
        if definition.thread_id is not None:
            try:
                ThreadOwners(self._pool, self._user_id).require(definition.thread_id)
            except ThreadNotOwned as exc:
                raise TaskRefused("The session does not exist any more") from exc
        # A thread keeps its own model.
        model = None if definition.thread_id is not None else definition.model
        schedule = _checked_schedule(definition.schedule)
        return definition.model_copy(update={"title": title, "prompt": prompt, "schedule": schedule, "model": model})

    def _locked(self, connection: Connection, task_id: UUID) -> ScheduledTask:
        """The task, which no other transaction changes or claims until this one ends."""
        connection.execute("SELECT 1 FROM scheduled_tasks WHERE id = %s FOR UPDATE", (task_id,))
        return self._read_one(connection, task_id)

    def _read_one(self, connection: Connection, task_id: UUID) -> ScheduledTask:
        tasks = self._read(connection, task_id)
        if not tasks:
            raise TaskNotFound("Scheduled task not found")
        return tasks[0]

    def _read(self, connection: Connection, task_id: UUID | None = None) -> list[ScheduledTask]:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"SELECT {_TASK_COLUMNS}, to_jsonb(run) AS last_run FROM scheduled_tasks task"
                f" LEFT JOIN LATERAL (SELECT {_RUN_COLUMNS} FROM scheduled_task_runs WHERE task_id = task.id"
                " ORDER BY started_at DESC LIMIT 1) run ON true"
                " WHERE task.user_id = %s AND (%s::uuid IS NULL OR task.id = %s)"
                " ORDER BY task.next_run_at NULLS LAST, task.created_at DESC",
                (self._user_id, task_id, task_id),
            )
            return [_task(row) for row in cursor]


def _task(row: _Row) -> ScheduledTask:
    definition = _definition(row)
    return ScheduledTask(
        **dict(definition),
        id=row["id"],
        schedule_text=schedule_text(definition.schedule),
        enabled=row["enabled"],
        next_run_at=row["next_run_at"],
        last_run=None if row["last_run"] is None else TaskRun.model_validate(row["last_run"]),
    )


def _first_run(schedule: Schedule, now: datetime) -> datetime:
    # Every other week starts with the next slot, this week or next.
    first = next_run(schedule.model_copy(update={"biweekly": False}), now, now)
    if first is None:
        raise TaskRefused("The time is in the past" if schedule.run_at else "The schedule never comes due")
    return first


def _record_run(
    connection: Connection, user_id: UUID, task_id: UUID, due_at: datetime, definition: TaskDefinition
) -> ClaimedRun:
    row = connection.execute(
        "INSERT INTO scheduled_task_runs (task_id, due_at) VALUES (%s, %s) RETURNING id", (task_id, due_at)
    ).fetchone()
    assert row is not None
    connection.execute(
        "DELETE FROM scheduled_task_runs WHERE task_id = %s AND id NOT IN"
        " (SELECT id FROM scheduled_task_runs WHERE task_id = %s ORDER BY started_at DESC LIMIT %s)",
        (task_id, task_id, RUNS_KEPT),
    )
    return ClaimedRun(id=row[0], task_id=task_id, user_id=user_id, due_at=due_at, definition=definition)


# What `lib.threads.task_scheduler` does, for the tasks of every user.


def claim_due(pool: ConnectionPool) -> ClaimedRun | None:
    """Record the run of one due task and move the task to its next slot; None when nothing is due.

    A single run's task ends with it: not enabled, without a next run.
    """
    now = datetime.now(UTC)
    with _rows(pool) as (connection, cursor):
        row = cursor.execute(
            f"SELECT {_TASK_COLUMNS} FROM scheduled_tasks task WHERE enabled AND next_run_at <= %s"
            f" AND NOT EXISTS (SELECT 1 FROM scheduled_task_runs WHERE task_id = task.id AND {_IS_UNFINISHED})"
            " ORDER BY next_run_at LIMIT 1 FOR UPDATE SKIP LOCKED",
            (now,),
        ).fetchone()
        if row is None:
            return None
        definition = _definition(row)
        due_at = row["next_run_at"]
        next_run_at = None if definition.schedule.run_at else next_run(definition.schedule, now, due_at)
        connection.execute(
            "UPDATE scheduled_tasks SET next_run_at = %s, enabled = %s WHERE id = %s",
            (next_run_at, next_run_at is not None, row["id"]),
        )
        return _record_run(connection, row["user_id"], row["id"], due_at, definition)


def return_claim(pool: ConnectionPool, run: ClaimedRun) -> None:
    """Undo the claim of a slot whose run had no effect, so that it is due again; a slot the user changed since stays so."""
    schedule = run.definition.schedule
    with pool.connection() as connection, connection.transaction():
        connection.execute("DELETE FROM scheduled_task_runs WHERE id = %s", (run.id,))
        connection.execute(
            "UPDATE scheduled_tasks SET next_run_at = %s, enabled = true WHERE id = %s AND (enabled OR run_at IS NOT NULL)"
            " AND cron IS NOT DISTINCT FROM %s AND biweekly = %s AND every_minutes IS NOT DISTINCT FROM %s"
            " AND run_at IS NOT DISTINCT FROM %s",
            (run.due_at, run.task_id, schedule.cron, schedule.biweekly, schedule.every_minutes, schedule.run_at),
        )


def mark_running(pool: ConnectionPool, run_id: UUID, thread_id: str, turn_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE scheduled_task_runs SET status = 'running', thread_id = %s, turn_id = %s WHERE id = %s",
            (thread_id, turn_id, run_id),
        )


def finish(
    pool: ConnectionPool, run_id: UUID, status: RunStatus, error: str | None = None, *, thread_id: str | None = None
) -> None:
    """Record how an unfinished run ended; *thread_id* names a thread it reached without a turn."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE scheduled_task_runs SET status = %s, error = %s, finished_at = now(), thread_id = coalesce(thread_id, %s)"
            f" WHERE id = %s AND {_IS_UNFINISHED}",
            (status, error, thread_id, run_id),
        )


def pause(pool: ConnectionPool, task_id: UUID) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE scheduled_tasks SET enabled = false, next_run_at = NULL WHERE id = %s", (task_id,))


def fail_lost_starts(pool: ConnectionPool, older_than: timedelta) -> None:
    """End the runs whose worker died before it had sent the prompt: whether it arrived is unknown, so none is repeated."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE scheduled_task_runs SET status = 'failed', finished_at = now(), error = 'gigachad stopped while this run started'"
            " WHERE status = 'starting' AND started_at < now() - %s",
            (older_than,),
        )


def running(pool: ConnectionPool) -> list[tuple[UUID, str, str]]:
    """`(run, thread, turn)` of every run whose turn has not ended as far as known."""
    with pool.connection() as connection:
        return connection.execute(
            "SELECT id, thread_id, turn_id FROM scheduled_task_runs WHERE status = 'running'"
        ).fetchall()


@contextmanager
def _rows(pool: ConnectionPool) -> Iterator[tuple[Connection, Any]]:
    """A transaction and a cursor in it that answers rows as dicts."""
    with pool.connection() as connection, connection.transaction(), connection.cursor(row_factory=dict_row) as cursor:
        yield connection, cursor
