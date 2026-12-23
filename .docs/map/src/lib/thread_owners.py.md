# `src/lib/thread_owners.py`

Records which user owns which agent thread (agent_threads), plus hidden-thread and adoption bookkeeping.

Every thread created through gigachad is registered here before its id reaches a browser; unknown and foreign threads answer the same ThreadNotOwned. Also hides side questions and earlier factory-session threads from `listed()`, and writes the adoption record the session sweep uses.

Consumes:
- tables agent_threads, thread_side_questions, thread_factory_sessions (read only), adopted_threads
- created-threads file in config.state_dir()

Provides:
- ThreadOwners: register, require, owned, listed, is_listed, register_side_question, side_questions, adopt, registered, forget
- created_thread_ids, created_threads_path

Invariants:
- _HIDDEN removes side questions and thread_factory_sessions rows from listed()/is_listed(); owned() still includes them
- register and register_side_question append to the created-threads record; adopt never does
- adopt inserts agent_threads and adopted_threads in one transaction, False when anyone owns the thread

Facts:
- Factory-session threads imported earlier stay owned and hidden by _HIDDEN; dropping that clause would list them

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadNotOwned`](#interface-ThreadNotOwned) | class | ×8 | ×12 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:70-71` |
| [`ThreadOwners`](#interface-ThreadOwners) | class | ×5 | ×17 | One user's view of thread ownership. | `src/lib/thread_owners.py:83-190` |
| [`created_thread_ids`](#interface-created_thread_ids) | function | ×1 | ×1 | The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read. | `src/lib/thread_owners.py:51-56` |
| [`CREATED_THREADS_FILE`](#interface-CREATED_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/thread_owners.py:42` |
| [`created_threads_path`](#interface-created_threads_path) | function | ×0 | ×0 | The record of every thread id a backend of this host created, in the state directory they all share. | `src/lib/thread_owners.py:46-48` |
| [`owner_of`](#interface-owner_of) | function | ×0 | ×0 | The user who owns the thread; `ThreadNotOwned` when nobody does. | `src/lib/thread_owners.py:74-80` |

<a id="interface-ThreadNotOwned"></a>

**`ThreadNotOwned`** · `src/lib/thread_owners.py:70-71` · class · ×8 files · ×12 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

<a id="interface-ThreadOwners"></a>

**`ThreadOwners`** · `src/lib/thread_owners.py:83-190` · class · ×5 files · ×17 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

<a id="interface-created_thread_ids"></a>

**`created_thread_ids`** · `src/lib/thread_owners.py:51-56` · function · ×1 files · ×1 uses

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

**`created_threads_path`** · `src/lib/thread_owners.py:46-48` · function · ×0 files · ×0 uses

```python
def created_threads_path() -> Path
```

The record of every thread id a backend of this host created, in the state directory they all share.

<a id="interface-owner_of"></a>

**`owner_of`** · `src/lib/thread_owners.py:74-80` · function · ×0 files · ×0 uses

```python
def owner_of(pool: ConnectionPool, thread_id: str) -> UUID
```

The user who owns the thread; `ThreadNotOwned` when nobody does.
