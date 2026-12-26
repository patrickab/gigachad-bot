# `src/lib/background.py`

Periodic background work of the backend: how a job repeats, and how all jobs start and stop together.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/login_sync.py`](login_sync.py.md)
- [`src/lib/plan_starts.py`](plan_starts.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/settings_sync.py`](settings_sync.py.md)
- [`src/lib/usage_report.py`](usage_report.py.md)
- [`src/lib/usage_sync.py`](usage_sync.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackgroundJobs`](#interface-BackgroundJobs) | class | ×1 | ×2 | The jobs that run for the backend's lifetime. | `src/lib/background.py:37-51` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/background.py:19` |
| [`repeat`](#interface-repeat) | function | ×0 | ×0 | Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed. | `src/lib/background.py:22-34` |

<a id="interface-BackgroundJobs"></a>

**`BackgroundJobs`** · `src/lib/background.py:37-51` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

The jobs that run for the backend's lifetime.

<a id="interface-log"></a>

**`log`** · `src/lib/background.py:19` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-repeat"></a>

**`repeat`** · `src/lib/background.py:22-34` · function · ×0 files · ×0 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed.
