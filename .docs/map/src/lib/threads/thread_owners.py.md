# `src/lib/threads/thread_owners.py`

Records which user owns which agent thread and which threads the user's lists show.

The engine knows nothing of users, so this record decides who may reach a thread. Routes check ownership against it, and it announces new entries through Postgres to every backend worker.

Consumes:
- The `agent_threads` table and the tables of side questions, factory sessions, spares and adoptions
- A file of created thread ids in the state directory that the host's backends share

Provides:
- Ownership checks in which an unknown and a foreign thread raise the same error
- Registration and adoption, each announced to every worker; a spare's registration too
- The listed threads: the owned ones without side questions, spares and the factory sessions of `thread_factory_sessions`

Facts:
- Registering a thread the app created also appends it to the created-thread record that keeps the adoption sweep off it; adoption records nothing there
- Nothing here writes `thread_factory_sessions`, which holds factory sessions imported earlier: factory agents created hidden in the engine are not adopted at all
- The engine's visibility plays no part in the lists here: side questions and spares are left out by their own tables, so the check stays one indexed query

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/decisions.py`](decisions.py.md)
- [`src/lib/threads/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)
- [`src/lib/threads/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/lib/threads/session_log.py`](session_log.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/threads/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadOwners`](#interface-ThreadOwners) | class | ×14 | ×33 | The threads one user owns. | `src/lib/threads/thread_owners.py:115-245` |
| [`ThreadNotOwned`](#interface-ThreadNotOwned) | class | ×13 | ×22 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:64-65` |
| [`SparePlace`](#interface-SparePlace) | class | ×2 | ×6 | What a spare thread was started for, in the order of its columns; '' stands for no branch or agent. | `src/lib/threads/thread_owners.py:68-75` |
| [`announce_change`](#interface-announce_change) | function | ×2 | ×6 | Tell every worker that the thread's entry in the lists changed, once *connection*'s transaction commits. | `src/lib/threads/thread_owners.py:78-80` |
| [`created_thread_ids`](#interface-created_thread_ids) | function | ×1 | ×1 | The threads the backends of this host created; `OSError` when their file exists but cannot be read. | `src/lib/threads/thread_owners.py:45-50` |
| [`thread_changes`](#interface-thread_changes) | function | ×1 | ×1 | Yields the ids given to `announce_change` from now on, of every user and by any worker. | `src/lib/threads/thread_owners.py:84-87` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_owners.py:35` |
| [`CREATED_THREADS_FILE`](#interface-CREATED_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/threads/thread_owners.py:36` |
| [`created_threads_path`](#interface-created_threads_path) | function | ×0 | ×0 | The file with the id of every thread a backend of this host created. | `src/lib/threads/thread_owners.py:40-42` |
| [`listed_of_everyone`](#interface-listed_of_everyone) | function | ×0 | ×0 | Every user's threads that lists show, newest first. | `src/lib/threads/thread_owners.py:99-103` |
| [`owner_of`](#interface-owner_of) | function | ×0 | ×0 | The user who owns the thread; `ThreadNotOwned` when nobody does. | `src/lib/threads/thread_owners.py:90-96` |
| [`side_questions_among`](#interface-side_questions_among) | function | ×0 | ×0 | Those of *thread_ids* that are side questions, of any user. | `src/lib/threads/thread_owners.py:106-112` |

<a id="interface-ThreadOwners"></a>

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:115-245` · class · ×14 files · ×33 uses

```python
class ThreadOwners
```

The threads one user owns.

<a id="interface-ThreadNotOwned"></a>

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:64-65` · class · ×13 files · ×22 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

<a id="interface-SparePlace"></a>

**`SparePlace`** · `src/lib/threads/thread_owners.py:68-75` · class · ×2 files · ×6 uses

```python
class SparePlace(NamedTuple)
```

What a spare thread was started for, in the order of its columns; '' stands for no branch or agent.

<a id="interface-announce_change"></a>

**`announce_change`** · `src/lib/threads/thread_owners.py:78-80` · function · ×2 files · ×6 uses

```python
def announce_change(connection: Connection, thread_id: str) -> None
```

Tell every worker that the thread's entry in the lists changed, once *connection*'s transaction commits.

<a id="interface-created_thread_ids"></a>

**`created_thread_ids`** · `src/lib/threads/thread_owners.py:45-50` · function · ×1 files · ×1 uses

```python
def created_thread_ids() -> set[str]
```

The threads the backends of this host created; `OSError` when their file exists but cannot be read.

<a id="interface-thread_changes"></a>

**`thread_changes`** · `src/lib/threads/thread_owners.py:84-87` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Yields the ids given to `announce_change` from now on, of every user and by any worker.

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/threads/thread_owners.py:35` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-CREATED_THREADS_FILE"></a>

**`CREATED_THREADS_FILE`** · `src/lib/threads/thread_owners.py:36` · constant · ×0 files · ×0 uses

```python
CREATED_THREADS_FILE
```

<a id="interface-created_threads_path"></a>

**`created_threads_path`** · `src/lib/threads/thread_owners.py:40-42` · function · ×0 files · ×0 uses

```python
def created_threads_path() -> Path
```

The file with the id of every thread a backend of this host created.

<a id="interface-listed_of_everyone"></a>

**`listed_of_everyone`** · `src/lib/threads/thread_owners.py:99-103` · function · ×0 files · ×0 uses

```python
def listed_of_everyone(pool: ConnectionPool) -> list[str]
```

Every user's threads that lists show, newest first.

<a id="interface-owner_of"></a>

**`owner_of`** · `src/lib/threads/thread_owners.py:90-96` · function · ×0 files · ×0 uses

```python
def owner_of(pool: ConnectionPool, thread_id: str) -> UUID
```

The user who owns the thread; `ThreadNotOwned` when nobody does.

<a id="interface-side_questions_among"></a>

**`side_questions_among`** · `src/lib/threads/thread_owners.py:106-112` · function · ×0 files · ×0 uses

```python
def side_questions_among(pool: ConnectionPool, thread_ids: list[str]) -> set[str]
```

Those of *thread_ids* that are side questions, of any user.
