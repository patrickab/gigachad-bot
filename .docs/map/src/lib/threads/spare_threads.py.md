# `src/lib/threads/spare_threads.py`

Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process.

A spare is a whole hidden thread with its process running, which a new thread takes over. One is kept per place used recently, and a background job replaces claimed or outdated ones.

Consumes:
- The agent engine, thread workspaces and owners
- The factory's sync of a spare's workspace that fell behind its target
- PostgreSQL tables of spares and start places
- The performance recorder

Provides:
- Starting a user's thread from a fitting spare, else the slow way
- Starting the agent process of a thread made the slow way behind the answer
- The background job that keeps the spares
- A place for a thread's turn, and injection of text into a thread, which give up the ready spares when no worktree has room
- Counting a message to a thread as recent use of the places in its workspace's repository
- A `session` `start` performance record per thread start, with whether a spare was used or why not

Facts:
- The upkeep runs once a minute and at once after a start in the same worker
- It keeps at most a tenth of the machine's `agent_slots` spares, for places used in the last 24 hours, the latest first
- A spare is replaced, at claim or upkeep, when its thread or workspace was touched, instruction files changed, or the repository's worktree setup no longer gives a new thread a workspace as the spare has one or none
- The upkeep also syncs a spare's workspace that is behind and replaces it on a conflict; an unreachable engine or other upstream does not replace it
- A place whose spare cannot be prepared is forgotten until used again, unless the upstream was unavailable
- A spare unready for over 5 minutes counts as left by a dead worker and is deleted
- A start with a title takes no spare
- Previews neither keep nor claim spares, but do start a new thread's process early
- A failed early process start is only logged; the first message starts the process
- The `session` `start` record does not include the early process start, which the caller does not wait for
- Recorded refusals: `outdated` means changed instruction files, `changed` a different resolved setup, a touched thread or workspace or a changed worktree setup, `none` also a spare that does not fit the model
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

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/decisions.py`](decisions.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ABANDONED_AFTER`](#interface-ABANDONED_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:47` |
| [`INSTRUCTION_FILES`](#interface-INSTRUCTION_FILES) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:50` |
| [`KEPT_FOR`](#interface-KEPT_FOR) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:45` |
| [`SLOTS_PER_SPARE`](#interface-SLOTS_PER_SPARE) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:49` |
| [`StartPlace`](#interface-StartPlace) | class | ×0 | ×0 | What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's. | `src/lib/threads/spare_threads.py:65-83` |
| [`UPKEEP_SECONDS`](#interface-UPKEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:48` |
| [`inject`](#interface-inject) | function | ×0 | ×0 | Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps. | `src/lib/threads/spare_threads.py:140-146` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Have one up-to-date spare for each of the places used last, as many as the machine allows, and no other. | `src/lib/threads/spare_threads.py:282-300` |
| [`keep_forever`](#interface-keep_forever) | function | ×0 | ×0 | Run `keep` again and again until cancelled, at once after a start in this worker. | `src/lib/threads/spare_threads.py:270-279` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:43` |
| [`note_use`](#interface-note_use) | function | ×0 | ×0 | Count a message to the thread as use of the places in its workspace's repository. | `src/lib/threads/spare_threads.py:399-415` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | `thread_workspaces.place_for_turn`, which gives the spares up when the thread's next worktree finds no room. | `src/lib/threads/spare_threads.py:126-137` |
| [`start_thread`](#interface-start_thread) | function | ×0 | ×0 | A new thread of the user in *cwd*: a spare that fits and else, or with a *title*, one started now. | `src/lib/threads/spare_threads.py:96-122` |

<a id="interface-ABANDONED_AFTER"></a>

**`ABANDONED_AFTER`** · `src/lib/threads/spare_threads.py:47` · constant · ×0 files · ×0 uses

```python
ABANDONED_AFTER
```

<a id="interface-INSTRUCTION_FILES"></a>

**`INSTRUCTION_FILES`** · `src/lib/threads/spare_threads.py:50` · constant · ×0 files · ×0 uses

```python
INSTRUCTION_FILES
```

<a id="interface-KEPT_FOR"></a>

**`KEPT_FOR`** · `src/lib/threads/spare_threads.py:45` · constant · ×0 files · ×0 uses

```python
KEPT_FOR
```

<a id="interface-SLOTS_PER_SPARE"></a>

**`SLOTS_PER_SPARE`** · `src/lib/threads/spare_threads.py:49` · constant · ×0 files · ×0 uses

```python
SLOTS_PER_SPARE
```

<a id="interface-StartPlace"></a>

**`StartPlace`** · `src/lib/threads/spare_threads.py:65-83` · class · ×0 files · ×0 uses

```python
class StartPlace
```

What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's.

<a id="interface-UPKEEP_SECONDS"></a>

**`UPKEEP_SECONDS`** · `src/lib/threads/spare_threads.py:48` · constant · ×0 files · ×0 uses

```python
UPKEEP_SECONDS
```

<a id="interface-inject"></a>

**`inject`** · `src/lib/threads/spare_threads.py:140-146` · function · ×0 files · ×0 uses

```python
async def inject(pool: ConnectionPool, thread_id: str, text: str, summary: str) -> None
```

Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps.

<a id="interface-keep"></a>

**`keep`** · `src/lib/threads/spare_threads.py:282-300` · function · ×0 files · ×0 uses

```python
async def keep(pool: ConnectionPool) -> None
```

Have one up-to-date spare for each of the places used last, as many as the machine allows, and no other.

<a id="interface-keep_forever"></a>

**`keep_forever`** · `src/lib/threads/spare_threads.py:270-279` · function · ×0 files · ×0 uses

```python
async def keep_forever(pool: ConnectionPool) -> None
```

Run `keep` again and again until cancelled, at once after a start in this worker.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/spare_threads.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-note_use"></a>

**`note_use`** · `src/lib/threads/spare_threads.py:399-415` · function · ×0 files · ×0 uses

```python
def note_use(pool: ConnectionPool, thread_id: str) -> None
```

Count a message to the thread as use of the places in its workspace's repository.

A failure is only logged: the message was sent, and an error would have the user send it again.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/spare_threads.py:126-137` · function · ×0 files · ×0 uses

```python
async def place_for_turn(
    pool: ConnectionPool, thread_id: str, starter: TurnStarter, message_key: str | None = None
) -> AsyncIterator[TurnPlace | None]
```

`thread_workspaces.place_for_turn`, which gives the spares up when the thread's next worktree finds no room.

<a id="interface-start_thread"></a>

**`start_thread`** · `src/lib/threads/spare_threads.py:96-122` · function · ×0 files · ×0 uses

```python
async def start_thread(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, title: str | None, branch: str | None,
) -> engine.ThreadSummary
```

A new thread of the user in *cwd*: a spare that fits and else, or with a *title*, one started now.
