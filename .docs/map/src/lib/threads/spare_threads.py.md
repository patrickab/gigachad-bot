# `src/lib/threads/spare_threads.py`

Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process.

A spare is a whole hidden thread with its process running, which a new thread takes over. One is kept per place used recently, and a background job replaces claimed or outdated ones.

Consumes:
- The agent engine, thread workspaces and owners
- PostgreSQL tables of spares and start places
- The performance recorder

Provides:
- Starting a user's thread from a fitting spare, else the slow way
- Starting the agent process of a thread made the slow way behind the answer
- The background job that keeps the spares
- A `session` `start` performance record per thread start, with whether a spare was used or why not

Facts:
- The upkeep runs once a minute and at once after a start in the same worker
- Previews neither keep nor claim spares, but do start a new thread's process early
- A failed early process start is only logged; the first message starts the process
- The `session` `start` record does not include the early process start, which the caller does not wait for
- Recorded refusals: `outdated` means changed instruction files, `changed` a different resolved setup or a touched thread or workspace, `none` also a spare that does not fit the model
- A start that raises may be recorded without a `spare` reason or thread

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/threads/decision_asks.py`](decision_asks.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ABANDONED_AFTER`](#interface-ABANDONED_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:62` |
| [`INSTRUCTION_FILES`](#interface-INSTRUCTION_FILES) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:65` |
| [`KEPT_FOR`](#interface-KEPT_FOR) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:60` |
| [`SLOTS_PER_SPARE`](#interface-SLOTS_PER_SPARE) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:64` |
| [`StartPlace`](#interface-StartPlace) | class | ×0 | ×0 | What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's. | `src/lib/threads/spare_threads.py:80-98` |
| [`UPKEEP_SECONDS`](#interface-UPKEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:63` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Have one spare that is up to date for each place in use, and no other. | `src/lib/threads/spare_threads.py:271-289` |
| [`keep_forever`](#interface-keep_forever) | function | ×0 | ×0 | Run `keep` once a minute, and at once after a start in this worker. | `src/lib/threads/spare_threads.py:259-268` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:58` |
| [`note_use`](#interface-note_use) | function | ×0 | ×0 | A message to the thread counts as use of the places in its workspace's repository. | `src/lib/threads/spare_threads.py:387-403` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | `thread_workspaces.place_for_turn`, with the spares given up when the thread's next worktree finds no room. | `src/lib/threads/spare_threads.py:141-150` |
| [`start_thread`](#interface-start_thread) | function | ×0 | ×0 | A new thread of the user in *cwd*: a spare that fits, else one started now (`user_threads.start_in_resolved_place`). | `src/lib/threads/spare_threads.py:111-137` |

<a id="interface-ABANDONED_AFTER"></a>

**`ABANDONED_AFTER`** · `src/lib/threads/spare_threads.py:62` · constant · ×0 files · ×0 uses

```python
ABANDONED_AFTER
```

<a id="interface-INSTRUCTION_FILES"></a>

**`INSTRUCTION_FILES`** · `src/lib/threads/spare_threads.py:65` · constant · ×0 files · ×0 uses

```python
INSTRUCTION_FILES
```

<a id="interface-KEPT_FOR"></a>

**`KEPT_FOR`** · `src/lib/threads/spare_threads.py:60` · constant · ×0 files · ×0 uses

```python
KEPT_FOR
```

<a id="interface-SLOTS_PER_SPARE"></a>

**`SLOTS_PER_SPARE`** · `src/lib/threads/spare_threads.py:64` · constant · ×0 files · ×0 uses

```python
SLOTS_PER_SPARE
```

<a id="interface-StartPlace"></a>

**`StartPlace`** · `src/lib/threads/spare_threads.py:80-98` · class · ×0 files · ×0 uses

```python
class StartPlace
```

What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's.

<a id="interface-UPKEEP_SECONDS"></a>

**`UPKEEP_SECONDS`** · `src/lib/threads/spare_threads.py:63` · constant · ×0 files · ×0 uses

```python
UPKEEP_SECONDS
```

<a id="interface-keep"></a>

**`keep`** · `src/lib/threads/spare_threads.py:271-289` · function · ×0 files · ×0 uses

```python
async def keep(pool: ConnectionPool) -> None
```

Have one spare that is up to date for each place in use, and no other.

<a id="interface-keep_forever"></a>

**`keep_forever`** · `src/lib/threads/spare_threads.py:259-268` · function · ×0 files · ×0 uses

```python
async def keep_forever(pool: ConnectionPool) -> None
```

Run `keep` once a minute, and at once after a start in this worker.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/spare_threads.py:58` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-note_use"></a>

**`note_use`** · `src/lib/threads/spare_threads.py:387-403` · function · ×0 files · ×0 uses

```python
def note_use(pool: ConnectionPool, thread_id: str) -> None
```

A message to the thread counts as use of the places in its workspace's repository.

A failure is logged: the message was sent, and an error would have the user send it again.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/spare_threads.py:141-150` · function · ×0 files · ×0 uses

```python
async def place_for_turn(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> AsyncIterator[TurnPlace | None]
```

`thread_workspaces.place_for_turn`, with the spares given up when the thread's next worktree finds no room.

<a id="interface-start_thread"></a>

**`start_thread`** · `src/lib/threads/spare_threads.py:111-137` · function · ×0 files · ×0 uses

```python
async def start_thread(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, title: str | None, branch: str | None,
) -> engine.ThreadSummary
```

A new thread of the user in *cwd*: a spare that fits, else one started now (`user_threads.start_in_resolved_place`).
