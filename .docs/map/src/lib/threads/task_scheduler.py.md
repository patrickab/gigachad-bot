# `src/lib/threads/task_scheduler.py`

Runs the scheduled tasks: starts what is due and follows each run's turn to its end.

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
