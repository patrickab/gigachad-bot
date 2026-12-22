# `src/lib/thread_owners.py`

Which user owns which agent thread: the one authoritative record, the `agent_threads` table.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadNotOwned`](#interface-ThreadNotOwned) | class | ×8 | ×14 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:71-72` |
| [`ThreadOwners`](#interface-ThreadOwners) | class | ×6 | ×28 | One user's view of thread ownership. | `src/lib/thread_owners.py:75-209` |
| [`created_thread_ids`](#interface-created_thread_ids) | function | ×1 | ×1 | The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read. | `src/lib/thread_owners.py:52-57` |
| [`CREATED_THREADS_FILE`](#interface-CREATED_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/thread_owners.py:42` |
| [`created_threads_path`](#interface-created_threads_path) | function | ×0 | ×0 | The record of every thread id a backend of this host created, in the state directory they all share. | `src/lib/thread_owners.py:46-49` |

<a id="interface-ThreadNotOwned"></a>

**`ThreadNotOwned`** · `src/lib/thread_owners.py:71-72` · class · ×8 files · ×14 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

<a id="interface-ThreadOwners"></a>

**`ThreadOwners`** · `src/lib/thread_owners.py:75-209` · class · ×6 files · ×28 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

<a id="interface-created_thread_ids"></a>

**`created_thread_ids`** · `src/lib/thread_owners.py:52-57` · function · ×1 files · ×1 uses

```python
def created_thread_ids() -> set[str]
```

The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read.

<a id="interface-CREATED_THREADS_FILE"></a>

**`CREATED_THREADS_FILE`** · `src/lib/thread_owners.py:42` · constant · ×0 files · ×0 uses

```python
CREATED_THREADS_FILE
```

<a id="interface-created_threads_path"></a>

**`created_threads_path`** · `src/lib/thread_owners.py:46-49` · function · ×0 files · ×0 uses

```python
def created_threads_path() -> Path
```

The record of every thread id a backend of this host created, in the state directory they all share.
