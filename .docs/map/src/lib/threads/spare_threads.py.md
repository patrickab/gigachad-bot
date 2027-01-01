# `src/lib/threads/spare_threads.py`

Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process.

A spare is a whole hidden thread with its worktree and agent process, which a new thread takes over. One is kept for each place (folder, branch, role and agent of a user) where a start was announced in the last minutes or that was used recently; a background job replaces claimed or outdated ones.

Consumes:
- The agent engine, thread workspaces and owners
- The factory's sync of a spare's workspace that fell behind its target
- PostgreSQL tables of spares and start places
- The performance recorder

Provides:
- Starting a user's thread from a fitting spare, else the slow way
- Preparing a spare at once for a start the browser announces, without the caller waiting
- Starting the agent process of a thread made the slow way behind the answer
- The background job that keeps the spares
- A place for a thread's turn, and injection of text into a thread, which give up the ready spares when no worktree has room
- Counting a message to a thread as recent use of the places in its workspace's repository
- A `session` `start` performance record per thread start: whether a spare was used or why not, and whether the start was expected

Invariants:
- A ready spare is claimed or discarded only by whoever withdrew it in the database, so two callers never take the same one
- A spare a user claimed is not deleted when its early process start fails
- A user has at most one expected place, and announcing one does not count it as used

Facts:
- The upkeep runs once a minute and at once after a start or an expected one in the same worker
- Spares are created under a database lock of their own, apart from the upkeep's, so an expected start waits for one creation at most and never for a whole round
- It keeps at most a tenth of the machine's `agent_slots` spares: places expected in the last 10 minutes first, then those used in the last 24 hours, the latest first
- A spare can be claimed as soon as it is ready, before its process is up
- Spares no place keeps any more are deleted after the new one is created, as a deletion takes seconds, or before it when they hold the room it needs
- A spare is replaced, at claim or upkeep, when its thread or workspace was touched, instruction files changed, or the repository's worktree setup no longer gives a new thread a workspace as the spare has one or none
- The upkeep also syncs a spare's workspace that is behind and replaces it on a conflict; an unreachable upstream does not replace it
- A place whose spare cannot be prepared is forgotten until used or expected again, unless the upstream was unavailable
- A spare unready for over 5 minutes counts as left by a dead worker and is deleted
- A start with a title takes no spare
- Previews neither claim spares nor prepare them for an announced start, but do start a new thread's process early
- A failed early process start of a new thread is only logged; the first message starts the process
- The `session` `start` record does not include the early process start, which the caller does not wait for
- Recorded refusals: `unused` means nothing asked for a spare here, `none` that the place counted but no ready spare fits, `outdated` changed instruction files, `changed` a different resolved setup, a touched thread or workspace or a changed worktree setup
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
| [`INSTRUCTION_FILES`](#interface-INSTRUCTION_FILES) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:54` |
| [`KEPT_FOR`](#interface-KEPT_FOR) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:45` |
| [`PREPARATION_POLL_SECONDS`](#interface-PREPARATION_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:52` |
| [`PREPARATION_WAIT_SECONDS`](#interface-PREPARATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:51` |
| [`SLOTS_PER_SPARE`](#interface-SLOTS_PER_SPARE) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:53` |
| [`StartPlace`](#interface-StartPlace) | class | ×0 | ×0 | What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's. | `src/lib/threads/spare_threads.py:69-87` |
| [`UPKEEP_RETRY_SECONDS`](#interface-UPKEEP_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:50` |
| [`UPKEEP_SECONDS`](#interface-UPKEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:48` |
| [`expect_start`](#interface-expect_start) | function | ×0 | ×0 | Count a start the user is about to make as use of its place, so that the upkeep prepares a spare for it at once. | `src/lib/threads/spare_threads.py:100-109` |
| [`inject`](#interface-inject) | function | ×0 | ×0 | Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps. | `src/lib/threads/spare_threads.py:161-167` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Have one up-to-date spare for each of the places used last, as many as the machine allows, and no other. | `src/lib/threads/spare_threads.py:308-330` |
| [`keep_forever`](#interface-keep_forever) | function | ×0 | ×0 | Run `keep` again and again until cancelled, at once after a start or an expected one in this worker. | `src/lib/threads/spare_threads.py:291-305` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/spare_threads.py:43` |
| [`note_use`](#interface-note_use) | function | ×0 | ×0 | Count a message to the thread as use of the places in its workspace's repository. | `src/lib/threads/spare_threads.py:440-456` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | `thread_workspaces.place_for_turn`, which gives the spares up when the thread's next worktree finds no room. | `src/lib/threads/spare_threads.py:147-158` |
| [`start_thread`](#interface-start_thread) | function | ×0 | ×0 | A new thread of the user in *cwd*: a spare that fits and else, or with a *title*, one started now. | `src/lib/threads/spare_threads.py:112-143` |

<a id="interface-ABANDONED_AFTER"></a>

**`ABANDONED_AFTER`** · `src/lib/threads/spare_threads.py:47` · constant · ×0 files · ×0 uses

```python
ABANDONED_AFTER
```

<a id="interface-INSTRUCTION_FILES"></a>

**`INSTRUCTION_FILES`** · `src/lib/threads/spare_threads.py:54` · constant · ×0 files · ×0 uses

```python
INSTRUCTION_FILES
```

<a id="interface-KEPT_FOR"></a>

**`KEPT_FOR`** · `src/lib/threads/spare_threads.py:45` · constant · ×0 files · ×0 uses

```python
KEPT_FOR
```

<a id="interface-PREPARATION_POLL_SECONDS"></a>

**`PREPARATION_POLL_SECONDS`** · `src/lib/threads/spare_threads.py:52` · constant · ×0 files · ×0 uses

```python
PREPARATION_POLL_SECONDS
```

<a id="interface-PREPARATION_WAIT_SECONDS"></a>

**`PREPARATION_WAIT_SECONDS`** · `src/lib/threads/spare_threads.py:51` · constant · ×0 files · ×0 uses

```python
PREPARATION_WAIT_SECONDS
```

<a id="interface-SLOTS_PER_SPARE"></a>

**`SLOTS_PER_SPARE`** · `src/lib/threads/spare_threads.py:53` · constant · ×0 files · ×0 uses

```python
SLOTS_PER_SPARE
```

<a id="interface-StartPlace"></a>

**`StartPlace`** · `src/lib/threads/spare_threads.py:69-87` · class · ×0 files · ×0 uses

```python
class StartPlace
```

What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's.

<a id="interface-UPKEEP_RETRY_SECONDS"></a>

**`UPKEEP_RETRY_SECONDS`** · `src/lib/threads/spare_threads.py:50` · constant · ×0 files · ×0 uses

```python
UPKEEP_RETRY_SECONDS
```

<a id="interface-UPKEEP_SECONDS"></a>

**`UPKEEP_SECONDS`** · `src/lib/threads/spare_threads.py:48` · constant · ×0 files · ×0 uses

```python
UPKEEP_SECONDS
```

<a id="interface-expect_start"></a>

**`expect_start`** · `src/lib/threads/spare_threads.py:100-109` · function · ×0 files · ×0 uses

```python
async def expect_start(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, branch: str | None,
) -> None
```

Count a start the user is about to make as use of its place, so that the upkeep prepares a spare for it at once.

<a id="interface-inject"></a>

**`inject`** · `src/lib/threads/spare_threads.py:161-167` · function · ×0 files · ×0 uses

```python
async def inject(pool: ConnectionPool, thread_id: str, text: str, summary: str) -> None
```

Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps.

<a id="interface-keep"></a>

**`keep`** · `src/lib/threads/spare_threads.py:308-330` · function · ×0 files · ×0 uses

```python
async def keep(pool: ConnectionPool) -> bool
```

Have one up-to-date spare for each of the places used last, as many as the machine allows, and no other.

False when another worker is at it.

<a id="interface-keep_forever"></a>

**`keep_forever`** · `src/lib/threads/spare_threads.py:291-305` · function · ×0 files · ×0 uses

```python
async def keep_forever(pool: ConnectionPool) -> None
```

Run `keep` again and again until cancelled, at once after a start or an expected one in this worker.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/spare_threads.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-note_use"></a>

**`note_use`** · `src/lib/threads/spare_threads.py:440-456` · function · ×0 files · ×0 uses

```python
def note_use(pool: ConnectionPool, thread_id: str) -> None
```

Count a message to the thread as use of the places in its workspace's repository.

A failure is only logged: the message was sent, and an error would have the user send it again.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/spare_threads.py:147-158` · function · ×0 files · ×0 uses

```python
async def place_for_turn(
    pool: ConnectionPool, thread_id: str, starter: TurnStarter, message_key: str | None = None
) -> AsyncIterator[TurnPlace | None]
```

`thread_workspaces.place_for_turn`, which gives the spares up when the thread's next worktree finds no room.

<a id="interface-start_thread"></a>

**`start_thread`** · `src/lib/threads/spare_threads.py:112-143` · function · ×0 files · ×0 uses

```python
async def start_thread(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, title: str | None, branch: str | None,
) -> engine.ThreadSummary
```

A new thread of the user in *cwd*: a spare that fits and else, or with a *title*, one started now.
