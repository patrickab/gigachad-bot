# `src/lib/foundation/background.py`

Shared way to run periodic background jobs, log their failures and stop them all together.

Provides:
- `repeat`: runs at once, then a set time after each run ends; a failing run is logged and may get a shorter retry pause
- `FailureLog`: warns of a subject's failure once, until the failure changes or the subject succeeds
- `BackgroundJobs`: starts named tasks, and `stop` cancels them, also mid-run, and waits for them

State:
- `FailureLog` keeps the last failure per subject, `BackgroundJobs` its tasks, both in memory

Facts:
- Cancelling does not stop work already handed to a thread

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/machine_samples.py`](../../backend/machine_samples.py.md)
- [`src/backend/request_records.py`](../../backend/request_records.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/backend/sync.py`](../../backend/sync.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/factory_client/plan_starts.py`](../factory_client/plan_starts.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../machine_sync/machines.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/machine_sync/usage_sync.py`](../machine_sync/usage_sync.py.md)
- [`src/lib/machine_sync/vault_access.py`](../machine_sync/vault_access.py.md)
- [`src/lib/model_access/usage_report.py`](../model_access/usage_report.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/child_sessions.py`](../threads/child_sessions.py.md)
- [`src/lib/threads/factory_sessions.py`](../threads/factory_sessions.py.md)
- [`src/lib/threads/limit_resumes.py`](../threads/limit_resumes.py.md)
- [`src/lib/threads/task_scheduler.py`](../threads/task_scheduler.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`repeat`](#interface-repeat) | function | ×5 | ×6 | Run now and *every_seconds* after each run's end, until cancelled. | `src/lib/foundation/background.py:15-30` |
| [`FailureLog`](#interface-FailureLog) | class | ×2 | ×3 | Warns of a subject's failure once, until it changes or a success follows. | `src/lib/foundation/background.py:33-48` |
| [`BackgroundJobs`](#interface-BackgroundJobs) | class | ×1 | ×2 | Coroutines that run until they are stopped together. | `src/lib/foundation/background.py:51-65` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/foundation/background.py:12` |

<a id="interface-repeat"></a>

**`repeat`** · `src/lib/foundation/background.py:15-30` · function · ×5 files · ×6 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and *every_seconds* after each run's end, until cancelled.

A run that fails is logged with *failure_message*; the next one then comes after *retry_seconds*, if given.

<a id="interface-FailureLog"></a>

**`FailureLog`** · `src/lib/foundation/background.py:33-48` · class · ×2 files · ×3 uses

```python
class FailureLog
```

Warns of a subject's failure once, until it changes or a success follows.

<a id="interface-BackgroundJobs"></a>

**`BackgroundJobs`** · `src/lib/foundation/background.py:51-65` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

Coroutines that run until they are stopped together.

<a id="interface-log"></a>

**`log`** · `src/lib/foundation/background.py:12` · constant · ×0 files · ×0 uses

```python
log
```
