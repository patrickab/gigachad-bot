# `src/lib/threads/task_scheduler.py`

Starts the scheduled agent tasks that are due and records how each run ends.

Consumes:
- `scheduled_tasks` for claims and run records
- The engine, `spare_threads` and `thread_sends` to start or message a thread
- A lock per run from the workspace follow-up store

Provides:
- `run_forever`: checks every 10 s until cancelled
- `begin`: starts a claimed run in the background, also a manual one

Invariants:
- A prompt that may have arrived is not sent again

State:
- The starts in progress, in a module-level set

Facts:
- A scheduled run whose start had no effect (lock not taken, or engine unreached without a new thread having been created) is given back and due again; a manual one fails
- A task whose thread is deleted or archived is paused
- A run still `starting` after 15 minutes with a free lock is failed: its worker died
- All due runs are claimed before any starts, so a returned claim is not taken again in the same pass
- The prompt comes before the schedule note because a skill call counts only at a message's start
- With `fires_due` false it claims nothing but still follows running runs and fails lost starts

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/scheduled_tasks.py`](../../backend/routes/scheduled_tasks.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LOCK_EXPECTED_AFTER`](#interface-LOCK_EXPECTED_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/task_scheduler.py:26` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/task_scheduler.py:24` |
| [`STOP_GRACE_SECONDS`](#interface-STOP_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/task_scheduler.py:27` |
| [`ThreadGone`](#interface-ThreadGone) | class | ×0 | ×0 | The task's thread cannot take a message again. | `src/lib/threads/task_scheduler.py:32-33` |
| [`begin`](#interface-begin) | function | ×0 | ×0 | Start the claimed *run* in the background; the end of `run_forever` waits for it. | `src/lib/threads/task_scheduler.py:36-40` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/task_scheduler.py:22` |
| [`run_forever`](#interface-run_forever) | function | ×0 | ×0 | Check the tasks until cancelled, then let the runs being started reach their thread. | `src/lib/threads/task_scheduler.py:158-164` |
| [`tick`](#interface-tick) | function | ×0 | ×0 | Start every due task, if it *fires_due*, and record the runs that ended. | `src/lib/threads/task_scheduler.py:134-155` |

<a id="interface-LOCK_EXPECTED_AFTER"></a>

**`LOCK_EXPECTED_AFTER`** · `src/lib/threads/task_scheduler.py:26` · constant · ×0 files · ×0 uses

```python
LOCK_EXPECTED_AFTER
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/threads/task_scheduler.py:24` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-STOP_GRACE_SECONDS"></a>

**`STOP_GRACE_SECONDS`** · `src/lib/threads/task_scheduler.py:27` · constant · ×0 files · ×0 uses

```python
STOP_GRACE_SECONDS
```

<a id="interface-ThreadGone"></a>

**`ThreadGone`** · `src/lib/threads/task_scheduler.py:32-33` · class · ×0 files · ×0 uses

```python
class ThreadGone(Exception)
```

The task's thread cannot take a message again.

<a id="interface-begin"></a>

**`begin`** · `src/lib/threads/task_scheduler.py:36-40` · function · ×0 files · ×0 uses

```python
def begin(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool = False) -> None
```

Start the claimed *run* in the background; the end of `run_forever` waits for it.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/task_scheduler.py:22` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_forever"></a>

**`run_forever`** · `src/lib/threads/task_scheduler.py:158-164` · function · ×0 files · ×0 uses

```python
async def run_forever(pool: ConnectionPool, *, fires_due: bool) -> None
```

Check the tasks until cancelled, then let the runs being started reach their thread.

<a id="interface-tick"></a>

**`tick`** · `src/lib/threads/task_scheduler.py:134-155` · function · ×0 files · ×0 uses

```python
async def tick(pool: ConnectionPool, *, fires_due: bool = True) -> None
```

Start every due task, if it *fires_due*, and record the runs that ended.
