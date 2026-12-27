# `src/lib/foundation/background.py`

Periodic background work of the backend: how a job repeats, and how all jobs start and stop together.

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/machine_samples.py`](../../backend/machine_samples.py.md)
- [`src/backend/request_records.py`](../../backend/request_records.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/factory_client/plan_starts.py`](../factory_client/plan_starts.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/machine_sync/usage_sync.py`](../machine_sync/usage_sync.py.md)
- [`src/lib/model_access/usage_report.py`](../model_access/usage_report.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/factory_sessions.py`](../threads/factory_sessions.py.md)
- [`src/lib/threads/task_scheduler.py`](../threads/task_scheduler.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`repeat`](#interface-repeat) | function | ×3 | ×3 | Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed. | `src/lib/foundation/background.py:22-34` |
| [`BackgroundJobs`](#interface-BackgroundJobs) | class | ×1 | ×2 | The jobs that run for the backend's lifetime. | `src/lib/foundation/background.py:37-51` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/foundation/background.py:19` |

<a id="interface-repeat"></a>

**`repeat`** · `src/lib/foundation/background.py:22-34` · function · ×3 files · ×3 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed.

<a id="interface-BackgroundJobs"></a>

**`BackgroundJobs`** · `src/lib/foundation/background.py:37-51` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

The jobs that run for the backend's lifetime.

<a id="interface-log"></a>

**`log`** · `src/lib/foundation/background.py:19` · constant · ×0 files · ×0 uses

```python
log
```
