# `src/lib/threads/scheduled_tasks.py`

Scheduled tasks: prompts that go to an agent thread on a cron schedule, at an interval or once.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/cron.py`](../foundation/cron.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/scheduled_tasks.py`](../../backend/routes/scheduled_tasks.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScheduledTask`](#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:103-110` |
| [`ScheduledTasks`](#interface-ScheduledTasks) | class | ×2 | ×5 | One user's scheduled tasks. | `src/lib/threads/scheduled_tasks.py:239-374` |
| [`TaskDefinition`](#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:80-88` |
| [`ClaimedRun`](#interface-ClaimedRun) | class | ×1 | ×5 | A run recorded as `starting`, which only its claimer starts. | `src/lib/threads/scheduled_tasks.py:114-121` |
| [`PROMPT_MAX_LENGTH`](#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:39` |
| [`Schedule`](#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:67-77` |
| [`TITLE_MAX_LENGTH`](#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:38` |
| [`TaskNotFound`](#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:59-60` |
| [`TaskRefused`](#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:55-56` |
| [`TaskRun`](#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:91-100` |
| [`TaskRunning`](#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:63-64` |
| [`MAX_INTERVAL_MINUTES`](#interface-MAX_INTERVAL_MINUTES) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:36` |
| [`MAX_TASKS_PER_USER`](#interface-MAX_TASKS_PER_USER) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:37` |
| [`MIN_INTERVAL_MINUTES`](#interface-MIN_INTERVAL_MINUTES) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:35` |
| [`RUNS_KEPT`](#interface-RUNS_KEPT) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:40` |
| [`RunStatus`](#interface-RunStatus) | constant | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:52` |
| [`claim_due`](#interface-claim_due) | function | ×0 | ×0 | Record the run of one due task and move the task to its next slot; None when nothing is due. | `src/lib/threads/scheduled_tasks.py:415-437` |
| [`fail_lost_starts`](#interface-fail_lost_starts) | function | ×0 | ×0 | End the runs whose worker died before it had sent the prompt: whether it arrived is unknown, so none is repeated. | `src/lib/threads/scheduled_tasks.py:478-485` |
| [`finish`](#interface-finish) | function | ×0 | ×0 | Record how an unfinished run ended; *thread_id* names a thread it reached without a turn. | `src/lib/threads/scheduled_tasks.py:461-470` |
| [`mark_running`](#interface-mark_running) | function | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:453-458` |
| [`next_run`](#interface-next_run) | function | ×0 | ×0 | The first slot later than *after*, None when there is none; an interval and every other week count from *anchor*. | `src/lib/threads/scheduled_tasks.py:124-138` |
| [`pause`](#interface-pause) | function | ×0 | ×0 |  | `src/lib/threads/scheduled_tasks.py:473-475` |
| [`return_claim`](#interface-return_claim) | function | ×0 | ×0 | Undo the claim of a slot whose run had no effect, so that it is due again; a slot the user changed since stays so. | `src/lib/threads/scheduled_tasks.py:440-450` |
| [`running`](#interface-running) | function | ×0 | ×0 | `(run, thread, turn)` of every run whose turn has not ended as far as known. | `src/lib/threads/scheduled_tasks.py:488-493` |
| [`schedule_text`](#interface-schedule_text) | function | ×0 | ×0 | The schedule in words: `Weekdays at 08:00`, `Every 2 hours`, `Once`; a cron expression without plain ones as it is. | `src/lib/threads/scheduled_tasks.py:145-161` |

<a id="interface-ScheduledTask"></a>

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:103-110` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

<a id="interface-ScheduledTasks"></a>

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:239-374` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

One user's scheduled tasks.

<a id="interface-TaskDefinition"></a>

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:80-88` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

<a id="interface-ClaimedRun"></a>

**`ClaimedRun`** · `src/lib/threads/scheduled_tasks.py:114-121` · class · ×1 files · ×5 uses

```python
class ClaimedRun
```

A run recorded as `starting`, which only its claimer starts.

<a id="interface-PROMPT_MAX_LENGTH"></a>

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:39` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LENGTH
```

<a id="interface-Schedule"></a>

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:67-77` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

<a id="interface-TITLE_MAX_LENGTH"></a>

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:38` · constant · ×1 files · ×1 uses

```python
TITLE_MAX_LENGTH
```

<a id="interface-TaskNotFound"></a>

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:59-60` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

<a id="interface-TaskRefused"></a>

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:55-56` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

<a id="interface-TaskRun"></a>

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:91-100` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

<a id="interface-TaskRunning"></a>

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:63-64` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

<a id="interface-MAX_INTERVAL_MINUTES"></a>

**`MAX_INTERVAL_MINUTES`** · `src/lib/threads/scheduled_tasks.py:36` · constant · ×0 files · ×0 uses

```python
MAX_INTERVAL_MINUTES
```

<a id="interface-MAX_TASKS_PER_USER"></a>

**`MAX_TASKS_PER_USER`** · `src/lib/threads/scheduled_tasks.py:37` · constant · ×0 files · ×0 uses

```python
MAX_TASKS_PER_USER
```

<a id="interface-MIN_INTERVAL_MINUTES"></a>

**`MIN_INTERVAL_MINUTES`** · `src/lib/threads/scheduled_tasks.py:35` · constant · ×0 files · ×0 uses

```python
MIN_INTERVAL_MINUTES
```

<a id="interface-RUNS_KEPT"></a>

**`RUNS_KEPT`** · `src/lib/threads/scheduled_tasks.py:40` · constant · ×0 files · ×0 uses

```python
RUNS_KEPT
```

<a id="interface-RunStatus"></a>

**`RunStatus`** · `src/lib/threads/scheduled_tasks.py:52` · constant · ×0 files · ×0 uses

```python
RunStatus
```

<a id="interface-claim_due"></a>

**`claim_due`** · `src/lib/threads/scheduled_tasks.py:415-437` · function · ×0 files · ×0 uses

```python
def claim_due(pool: ConnectionPool) -> ClaimedRun | None
```

Record the run of one due task and move the task to its next slot; None when nothing is due.

A single run's task ends with it: not enabled, without a next run.

<a id="interface-fail_lost_starts"></a>

**`fail_lost_starts`** · `src/lib/threads/scheduled_tasks.py:478-485` · function · ×0 files · ×0 uses

```python
def fail_lost_starts(pool: ConnectionPool, older_than: timedelta) -> None
```

End the runs whose worker died before it had sent the prompt: whether it arrived is unknown, so none is repeated.

<a id="interface-finish"></a>

**`finish`** · `src/lib/threads/scheduled_tasks.py:461-470` · function · ×0 files · ×0 uses

```python
def finish(
    pool: ConnectionPool, run_id: UUID, status: RunStatus, error: str | None = None, *, thread_id: str | None = None
) -> None
```

Record how an unfinished run ended; *thread_id* names a thread it reached without a turn.

<a id="interface-mark_running"></a>

**`mark_running`** · `src/lib/threads/scheduled_tasks.py:453-458` · function · ×0 files · ×0 uses

```python
def mark_running(pool: ConnectionPool, run_id: UUID, thread_id: str, turn_id: str) -> None
```

<a id="interface-next_run"></a>

**`next_run`** · `src/lib/threads/scheduled_tasks.py:124-138` · function · ×0 files · ×0 uses

```python
def next_run(schedule: Schedule, after: datetime, anchor: datetime) -> datetime | None
```

The first slot later than *after*, None when there is none; an interval and every other week count from *anchor*.

<a id="interface-pause"></a>

**`pause`** · `src/lib/threads/scheduled_tasks.py:473-475` · function · ×0 files · ×0 uses

```python
def pause(pool: ConnectionPool, task_id: UUID) -> None
```

<a id="interface-return_claim"></a>

**`return_claim`** · `src/lib/threads/scheduled_tasks.py:440-450` · function · ×0 files · ×0 uses

```python
def return_claim(pool: ConnectionPool, run: ClaimedRun) -> None
```

Undo the claim of a slot whose run had no effect, so that it is due again; a slot the user changed since stays so.

<a id="interface-running"></a>

**`running`** · `src/lib/threads/scheduled_tasks.py:488-493` · function · ×0 files · ×0 uses

```python
def running(pool: ConnectionPool) -> list[tuple[UUID, str, str]]
```

`(run, thread, turn)` of every run whose turn has not ended as far as known.

<a id="interface-schedule_text"></a>

**`schedule_text`** · `src/lib/threads/scheduled_tasks.py:145-161` · function · ×0 files · ×0 uses

```python
def schedule_text(schedule: Schedule) -> str
```

The schedule in words: `Weekdays at 08:00`, `Every 2 hours`, `Once`; a cron expression without plain ones as it is.
