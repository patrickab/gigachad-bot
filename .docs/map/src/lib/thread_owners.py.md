# `src/lib/thread_owners.py`

Records which user owns which agent thread and answers every ownership check.

The agent engine knows nothing of users, so this record is what keeps one user's threads from another. Every thread created through the app is registered to its creator before its id reaches a browser, and thread lists are built from it. It also covers side questions (forks asked beside a thread), adopted threads (engine sessions nobody owned, given to a user later) and hidden factory agent sessions.

Consumes:
- Tables `agent_threads`, `thread_side_questions`, `thread_factory_sessions` and `adopted_threads`
- The state directory shared by all backends of the host user, for the `created-threads` file

Provides:
- A notification to every worker of each registered, adopted, hidden or archived imported thread, sent by the write's own transaction
- One error, `ThreadNotOwned`, for unknown and foreign threads alike, so a thread's existence never leaks
- The thread ids lists may show, without side questions and factory sessions
- Which written changes a user's lists must hear of: owned threads but side questions, hidden factory sessions included
- Hiding the factory agent sessions a user owns from lists, ownership kept
- The ids of threads any backend of this host created, which adoption must skip
- When a side question was registered, by which the items route leaves out what its fork inherited

Invariants:
- Only this module writes `agent_threads`
- A thread the app created is written to the `created-threads` file when registered; an adopted one never is
- Each id is appended to the file in one `O_APPEND` write, so concurrent backends do not interleave lines

State:
- Ownership in PostgreSQL
- `created-threads` in the state directory, one thread id per line, mode 0600

Facts:
- Side questions are notified too, though lists hide them: a listener must check `is_change_announced` before it tells a browser
- A session hidden by the factory's record names no role or caller, so its `thread_factory_sessions` row holds placeholders
- Registering a thread its user already owns notifies nobody
- Development and production have separate databases but share one engine and one Pi agent directory: without the file, one backend would adopt the other's threads
- The file is written inside the registration's transaction: a failed write also undoes the ownership record
- Side questions and factory sessions are missing from `listed()` but present in `owned()`: ownership checks must not use the listed ids
- The filter for hidden threads uses NOT EXISTS on purpose: `is_listed` runs per engine event, and NOT IN would scan both tables whole each time
- The registration time of a side question is read without an ownership check: the caller must have checked the thread

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/postgres_pool.py`](postgres_pool.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/terminal.py`](../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/user_threads.py`](user_threads.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadNotOwned`](#interface-ThreadNotOwned) | class | ×10 | ×13 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:85-86` |
| [`ThreadOwners`](#interface-ThreadOwners) | class | ×8 | ×23 | One user's view of thread ownership. | `src/lib/thread_owners.py:119-273` |
| [`announce_change`](#interface-announce_change) | function | ×1 | ×1 | Tell every worker of the thread's new or changed entry in the lists once *connection*'s transaction commits. | `src/lib/thread_owners.py:89-91` |
| [`created_thread_ids`](#interface-created_thread_ids) | function | ×1 | ×1 | The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read. | `src/lib/thread_owners.py:66-71` |
| [`thread_changes`](#interface-thread_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker. | `src/lib/thread_owners.py:95-98` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_owners.py:56` |
| [`CREATED_THREADS_FILE`](#interface-CREATED_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/thread_owners.py:57` |
| [`created_threads_path`](#interface-created_threads_path) | function | ×0 | ×0 | The record of every thread id a backend of this host created, in the state directory they all share. | `src/lib/thread_owners.py:61-63` |
| [`owner_of`](#interface-owner_of) | function | ×0 | ×0 | The user who owns the thread; `ThreadNotOwned` when nobody does. | `src/lib/thread_owners.py:101-107` |
| [`side_questions_among`](#interface-side_questions_among) | function | ×0 | ×0 | Those of *thread_ids* that are side questions, of any user. | `src/lib/thread_owners.py:110-116` |

<a id="interface-ThreadNotOwned"></a>

**`ThreadNotOwned`** · `src/lib/thread_owners.py:85-86` · class · ×10 files · ×13 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

<a id="interface-ThreadOwners"></a>

**`ThreadOwners`** · `src/lib/thread_owners.py:119-273` · class · ×8 files · ×23 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

<a id="interface-announce_change"></a>

**`announce_change`** · `src/lib/thread_owners.py:89-91` · function · ×1 files · ×1 uses

```python
def announce_change(connection: Connection, thread_id: str) -> None
```

Tell every worker of the thread's new or changed entry in the lists once *connection*'s transaction commits.

<a id="interface-created_thread_ids"></a>

**`created_thread_ids`** · `src/lib/thread_owners.py:66-71` · function · ×1 files · ×1 uses

```python
def created_thread_ids() -> set[str]
```

The ids in the record; empty when there is none yet, `OSError` when it exists but cannot be read.

<a id="interface-thread_changes"></a>

**`thread_changes`** · `src/lib/thread_owners.py:95-98` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker.

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/thread_owners.py:56` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-CREATED_THREADS_FILE"></a>

**`CREATED_THREADS_FILE`** · `src/lib/thread_owners.py:57` · constant · ×0 files · ×0 uses

```python
CREATED_THREADS_FILE
```

<a id="interface-created_threads_path"></a>

**`created_threads_path`** · `src/lib/thread_owners.py:61-63` · function · ×0 files · ×0 uses

```python
def created_threads_path() -> Path
```

The record of every thread id a backend of this host created, in the state directory they all share.

<a id="interface-owner_of"></a>

**`owner_of`** · `src/lib/thread_owners.py:101-107` · function · ×0 files · ×0 uses

```python
def owner_of(pool: ConnectionPool, thread_id: str) -> UUID
```

The user who owns the thread; `ThreadNotOwned` when nobody does.

<a id="interface-side_questions_among"></a>

**`side_questions_among`** · `src/lib/thread_owners.py:110-116` · function · ×0 files · ×0 uses

```python
def side_questions_among(pool: ConnectionPool, thread_ids: list[str]) -> set[str]
```

Those of *thread_ids* that are side questions, of any user.
