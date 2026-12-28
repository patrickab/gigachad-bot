# `src/lib/threads/own_threads.py`

Which threads this backend may change: a preview only those it created.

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
| [`is_foreign_thread`](#interface-is_foreign_thread) | function | ×5 | ×7 | Whether this backend is a preview that did not create the thread; also when it cannot tell. | `src/lib/threads/own_threads.py:14-25` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/own_threads.py:9` |

<a id="interface-is_foreign_thread"></a>

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:14-25` · function · ×5 files · ×7 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this backend is a preview that did not create the thread; also when it cannot tell.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/own_threads.py:9` · constant · ×0 files · ×0 uses

```python
log
```
