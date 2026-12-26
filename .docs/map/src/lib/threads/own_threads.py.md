# `src/lib/threads/own_threads.py`

Which threads this backend may change (contract own-threads): a preview only those it created.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`is_foreign_thread`](#interface-is_foreign_thread) | function | ×4 | ×6 | Whether this process is a preview that did not create the thread. | `src/lib/threads/own_threads.py:19-30` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/own_threads.py:14` |

<a id="interface-is_foreign_thread"></a>

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:19-30` · function · ×4 files · ×6 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this process is a preview that did not create the thread.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/own_threads.py:14` · constant · ×0 files · ×0 uses

```python
log
```
