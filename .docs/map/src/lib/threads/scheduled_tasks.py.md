# `src/lib/threads/scheduled_tasks.py`

Stores users' scheduled agent prompts and their runs, and works out when each is next due.

A task sends a prompt on a cron schedule, at an interval or once, to a new thread in a folder or to an existing thread. This module starts nothing; `task_scheduler` does.

Consumes:
- The `scheduled_tasks` and `scheduled_task_runs` tables
- `Cron` for slots in the task's timezone
- `ThreadOwners` to check that a named thread is the user's

Provides:
- `ScheduledTasks`: one user's create, change, pause, delete and manual run
- `claim_due`: records the run of one due task of any user and moves the task on
- Recording how a claimed run started, ended or is given back

Invariants:
- A task with an unfinished run is not claimed again, by schedule or by hand

Facts:
- Missed slots are caught up by one late run
- A single-time task is disabled once claimed
- Limits: 50 tasks per user, 50 kept runs per task, runs at least 5 minutes apart
- Every other week counts from the anchor date rounded to whole weeks, so a clock change does not shift it
- `return_claim` leaves the task alone when its schedule changed since the claim
- A paused task stays paused when changed, unless it was a single run already past and its schedule changed

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/cron.py`](../foundation/cron.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/scheduled_tasks.py`](../../backend/routes/scheduled_tasks.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduledTask`](#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:97-104` |
| [`ScheduledTasks`](#interface-ScheduledTasks) | class | ×2 | ×5 |  | `src/lib/threads/scheduled_tasks.py:233-366` |
| [`TaskDefinition`](#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:74-82` |
| [`ClaimedRun`](#interface-ClaimedRun) | class | ×1 | ×8 | A run recorded as `starting`, which only its claimer starts. | `src/lib/threads/scheduled_tasks.py:108-115` |
| [`PROMPT_MAX_LENGTH`](#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×3 |  | `src/lib/threads/scheduled_tasks.py:33` |
| [`Schedule`](#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:61-71` |
| [`TITLE_MAX_LENGTH`](#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×2 |  | `src/lib/threads/scheduled_tasks.py:32` |
| [`TaskNotFound`](#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:53-54` |
| [`TaskRefused`](#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:49-50` |
| [`TaskRun`](#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:85-94` |
| [`TaskRunning`](#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:57-58` |
| [`MAX_INTERVAL_MINUTES`](#interface-MAX_INTERVAL_MINUTES) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:30` |
| [`MAX_TASKS_PER_USER`](#interface-MAX_TASKS_PER_USER) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:31` |
| [`MIN_INTERVAL_MINUTES`](#interface-MIN_INTERVAL_MINUTES) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:29` |
| [`RUNS_KEPT`](#interface-RUNS_KEPT) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:34` |
| [`RunStatus`](#interface-RunStatus) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:46` |
| [`claim_due`](#interface-claim_due) | function | ×0 | ×0 | Record the run of one due task of any user and move the task to its next slot; None when nothing is due. | `src/lib/threads/scheduled_tasks.py:404-426` |
| [`fail_lost_start`](#interface-fail_lost_start) | function | ×0 | ×0 | End the run because its worker died; one that has reached its thread meanwhile goes on. | `src/lib/threads/scheduled_tasks.py:476-483` |
| [`finish`](#interface-finish) | function | ×0 | ×0 | Record how an unfinished run ended; *thread_id* names a thread it reached without a turn. | `src/lib/threads/scheduled_tasks.py:450-459` |
| [`mark_running`](#interface-mark_running) | function | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:442-447` |
| [`next_run`](#interface-next_run) | function | ×0 | ×0 | The first slot later than *after*, None when there is none; an interval and every other week count from *anchor*. | `src/lib/threads/scheduled_tasks.py:118-132` |
| [`pause`](#interface-pause) | function | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:462-464` |
| [`return_claim`](#interface-return_claim) | function | ×0 | ×0 | Undo the claim of a run that had no effect, so that it is due again, unless the user changed the schedule since. | `src/lib/threads/scheduled_tasks.py:429-439` |
| [`running`](#interface-running) | function | ×0 | ×0 | `(run, thread, turn)` of every run whose turn is not known to have ended. | `src/lib/threads/scheduled_tasks.py:486-491` |
| [`schedule_text`](#interface-schedule_text) | function | ×0 | ×0 | The schedule in words: `Weekdays at 08:00`, `Every 2 hours`, `Once`; a cron expression without plain ones as it is. | `src/lib/threads/scheduled_tasks.py:139-155` |
| [`starts_older_than`](#interface-starts_older_than) | function | ×0 | ×0 | The runs claimed longer than *age* ago that have not reached their thread. | `src/lib/threads/scheduled_tasks.py:467-473` |

<a id="interface-ScheduledTask"></a>

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:97-104` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

<a id="interface-ScheduledTasks"></a>

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:233-366` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

<a id="interface-TaskDefinition"></a>

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:74-82` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

<a id="interface-ClaimedRun"></a>

**`ClaimedRun`** · `src/lib/threads/scheduled_tasks.py:108-115` · class · ×1 files · ×8 uses

```python
class ClaimedRun
```

A run recorded as `starting`, which only its claimer starts.

<a id="interface-PROMPT_MAX_LENGTH"></a>

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:33` · constant · ×1 files · ×3 uses

```python
PROMPT_MAX_LENGTH
```

<a id="interface-Schedule"></a>

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:61-71` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

<a id="interface-TITLE_MAX_LENGTH"></a>

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:32` · constant · ×1 files · ×2 uses

```python
TITLE_MAX_LENGTH
```

<a id="interface-TaskNotFound"></a>

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:53-54` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

<a id="interface-TaskRefused"></a>

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:49-50` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

<a id="interface-TaskRun"></a>

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:85-94` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

<a id="interface-TaskRunning"></a>

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:57-58` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

<a id="interface-MAX_INTERVAL_MINUTES"></a>

**`MAX_INTERVAL_MINUTES`** · `src/lib/threads/scheduled_tasks.py:30` · constant · ×0 files · ×0 uses

```python
MAX_INTERVAL_MINUTES
```

<a id="interface-MAX_TASKS_PER_USER"></a>

**`MAX_TASKS_PER_USER`** · `src/lib/threads/scheduled_tasks.py:31` · constant · ×0 files · ×0 uses

```python
MAX_TASKS_PER_USER
```

<a id="interface-MIN_INTERVAL_MINUTES"></a>

**`MIN_INTERVAL_MINUTES`** · `src/lib/threads/scheduled_tasks.py:29` · constant · ×0 files · ×0 uses

```python
MIN_INTERVAL_MINUTES
```

<a id="interface-RUNS_KEPT"></a>

**`RUNS_KEPT`** · `src/lib/threads/scheduled_tasks.py:34` · constant · ×0 files · ×0 uses

```python
RUNS_KEPT
```

<a id="interface-RunStatus"></a>

**`RunStatus`** · `src/lib/threads/scheduled_tasks.py:46` · constant · ×0 files · ×0 uses

```python
RunStatus
```

<a id="interface-claim_due"></a>

**`claim_due`** · `src/lib/threads/scheduled_tasks.py:404-426` · function · ×0 files · ×0 uses

```python
def claim_due(pool: ConnectionPool) -> ClaimedRun | None
```

Record the run of one due task of any user and move the task to its next slot; None when nothing is due.

A task with a single run is over with its claim: not enabled, without a next run.

<a id="interface-fail_lost_start"></a>

**`fail_lost_start`** · `src/lib/threads/scheduled_tasks.py:476-483` · function · ×0 files · ×0 uses

```python
def fail_lost_start(pool: ConnectionPool, run_id: UUID) -> None
```

End the run because its worker died; one that has reached its thread meanwhile goes on.

<a id="interface-finish"></a>

**`finish`** · `src/lib/threads/scheduled_tasks.py:450-459` · function · ×0 files · ×0 uses

```python
def finish(
    pool: ConnectionPool, run_id: UUID, status: RunStatus, error: str | None = None, *, thread_id: str | None = None
) -> None
```

Record how an unfinished run ended; *thread_id* names a thread it reached without a turn.

<a id="interface-mark_running"></a>

**`mark_running`** · `src/lib/threads/scheduled_tasks.py:442-447` · function · ×0 files · ×0 uses

```python
def mark_running(pool: ConnectionPool, run_id: UUID, thread_id: str, turn_id: str) -> None
```

<a id="interface-next_run"></a>

**`next_run`** · `src/lib/threads/scheduled_tasks.py:118-132` · function · ×0 files · ×0 uses

```python
def next_run(schedule: Schedule, after: datetime, anchor: datetime) -> datetime | None
```

The first slot later than *after*, None when there is none; an interval and every other week count from *anchor*.

<a id="interface-pause"></a>

**`pause`** · `src/lib/threads/scheduled_tasks.py:462-464` · function · ×0 files · ×0 uses

```python
def pause(pool: ConnectionPool, task_id: UUID) -> None
```

<a id="interface-return_claim"></a>

**`return_claim`** · `src/lib/threads/scheduled_tasks.py:429-439` · function · ×0 files · ×0 uses

```python
def return_claim(pool: ConnectionPool, run: ClaimedRun) -> None
```

Undo the claim of a run that had no effect, so that it is due again, unless the user changed the schedule since.

<a id="interface-running"></a>

**`running`** · `src/lib/threads/scheduled_tasks.py:486-491` · function · ×0 files · ×0 uses

```python
def running(pool: ConnectionPool) -> list[tuple[UUID, str, str]]
```

`(run, thread, turn)` of every run whose turn is not known to have ended.

<a id="interface-schedule_text"></a>

**`schedule_text`** · `src/lib/threads/scheduled_tasks.py:139-155` · function · ×0 files · ×0 uses

```python
def schedule_text(schedule: Schedule) -> str
```

The schedule in words: `Weekdays at 08:00`, `Every 2 hours`, `Once`; a cron expression without plain ones as it is.

<a id="interface-starts_older_than"></a>

**`starts_older_than`** · `src/lib/threads/scheduled_tasks.py:467-473` · function · ×0 files · ×0 uses

```python
def starts_older_than(pool: ConnectionPool, age: timedelta) -> list[UUID]
```

The runs claimed longer than *age* ago that have not reached their thread.
