# `src/lib/foundation/file_lock.py`

Named locks that hold across processes, for work the backend's several workers must not do at once.

Consumes:
- `flock` on files under the app's state folder

Provides:
- A blocking lock and an async one that polls

Invariants:
- Not reentrant; lock files are never deleted

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`async_file_lock`](#interface-async_file_lock) | function | ×2 | ×2 | Hold the lock *name* without blocking the event loop while another holds it. | `src/lib/foundation/file_lock.py:42-50` |
| [`file_lock`](#interface-file_lock) | function | ×2 | ×2 | Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop. | `src/lib/foundation/file_lock.py:34-38` |

<a id="interface-async_file_lock"></a>

**`async_file_lock`** · `src/lib/foundation/file_lock.py:42-50` · function · ×2 files · ×2 uses

```python
async def async_file_lock(name: str, poll_seconds: float = _POLL_SECONDS) -> AsyncIterator[None]
```

Hold the lock *name* without blocking the event loop while another holds it.

Polls: a thread waiting in `flock` could not be cancelled and would take the lock for a caller that is gone.

<a id="interface-file_lock"></a>

**`file_lock`** · `src/lib/foundation/file_lock.py:34-38` · function · ×2 files · ×2 uses

```python
def file_lock(name: str) -> Iterator[None]
```

Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop.
