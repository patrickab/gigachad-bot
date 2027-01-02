# `src/lib/foundation/file_lock.py`

Locks that hold across processes, for work the backend's several workers must not do at once.

Consumes:
- `flock` on lock files, those of named locks under the app's state folder

Provides:
- Locks by name: a blocking one and an async one that polls
- Locks on a lock file the caller chooses: a blocking one and one that only tries

Invariants:
- Not reentrant; lock files are never deleted, as two holders could then lock different files of one path

Facts:
- The async lock polls because a thread waiting in `flock` could not be cancelled and would take the lock for a caller that is gone

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/extract_queue.py`](../content/extract_queue.py.md)
- [`src/lib/factory_client/plan_starts.py`](../factory_client/plan_starts.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/previews/app_slots.py`](../previews/app_slots.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`async_file_lock`](#interface-async_file_lock) | function | ×5 | ×7 | Hold the lock *name* without blocking the event loop while another holds it. | `src/lib/foundation/file_lock.py:32-38` |
| [`file_lock`](#interface-file_lock) | function | ×3 | ×3 | Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop. | `src/lib/foundation/file_lock.py:25-28` |
| [`path_lock`](#interface-path_lock) | function | ×2 | ×3 | Hold the lock file *path*, made when missing. Blocks the thread while another holds it. | `src/lib/foundation/file_lock.py:42-46` |
| [`try_path_lock`](#interface-try_path_lock) | function | ×1 | ×1 | Hold the lock file *path* when it is free; yields whether it is held now. | `src/lib/foundation/file_lock.py:50-53` |

<a id="interface-async_file_lock"></a>

**`async_file_lock`** · `src/lib/foundation/file_lock.py:32-38` · function · ×5 files · ×7 uses

```python
async def async_file_lock(name: str, poll_seconds: float = _POLL_SECONDS) -> AsyncIterator[None]
```

Hold the lock *name* without blocking the event loop while another holds it.

<a id="interface-file_lock"></a>

**`file_lock`** · `src/lib/foundation/file_lock.py:25-28` · function · ×3 files · ×3 uses

```python
def file_lock(name: str) -> Iterator[None]
```

Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop.

<a id="interface-path_lock"></a>

**`path_lock`** · `src/lib/foundation/file_lock.py:42-46` · function · ×2 files · ×3 uses

```python
def path_lock(path: Path) -> Iterator[None]
```

Hold the lock file *path*, made when missing. Blocks the thread while another holds it.

<a id="interface-try_path_lock"></a>

**`try_path_lock`** · `src/lib/foundation/file_lock.py:50-53` · function · ×1 files · ×1 uses

```python
def try_path_lock(path: Path) -> Iterator[bool]
```

Hold the lock file *path* when it is free; yields whether it is held now.
