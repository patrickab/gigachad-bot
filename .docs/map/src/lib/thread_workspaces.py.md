# `src/lib/thread_workspaces.py`

Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/upstream.py`](upstream.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×2 | ×4 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:89-107` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×1 | ×3 | The thread works in no workspace. | `src/lib/thread_workspaces.py:57-58` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/thread_workspaces.py:111-121` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×1 | ×1 | The files that conflict with the workspace's target branch. | `src/lib/thread_workspaces.py:65-69` |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×1 | ×1 | The thread's workspace landed or was released: no turn or `!` command starts in it; the message says why. | `src/lib/thread_workspaces.py:61-62` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:49` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:54` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:51` |
| [`UNKNOWN_WORKSPACE`](#interface-UNKNOWN_WORKSPACE) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:53` |
| [`UNREGISTERED_REPOSITORY`](#interface-UNREGISTERED_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:52` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×0 | ×0 | The outcome of the workspace's last landing; `reason` and `detail` say why one failed. | `src/lib/thread_workspaces.py:72-78` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×0 | ×0 | The workspace's review: running, or done with its verdict and findings. | `src/lib/thread_workspaces.py:81-86` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:48` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/thread_workspaces.py:187-189` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/thread_workspaces.py:192-194` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict, put before the user's message. | `src/lib/thread_workspaces.py:237-243` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:219-229` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace on its target; the workspace in state `landing`. | `src/lib/thread_workspaces.py:253-257` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:46` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, select its preview and write its context file. | `src/lib/thread_workspaces.py:150-171` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:272-289` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:174-184` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/thread_workspaces.py:260-269` |
| [`review`](#interface-review) | function | ×0 | ×0 | Start the review of the thread's workspace; the workspace in state `reviewing`. | `src/lib/thread_workspaces.py:246-250` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/thread_workspaces.py:211-216` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget that *conflict* was told: the send carrying it did not reach the agent. | `src/lib/thread_workspaces.py:232-234` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/thread_workspaces.py:197-208` |

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:89-107` · class · ×2 files · ×4 uses

```python
class ThreadWorkspace(BaseModel)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:57-58` · class · ×1 files · ×3 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/thread_workspaces.py:111-121` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/thread_workspaces.py:65-69` · class · ×1 files · ×1 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:61-62` · class · ×1 files · ×1 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace landed or was released: no turn or `!` command starts in it; the message says why.

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/thread_workspaces.py:49` · constant · ×0 files · ×0 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/thread_workspaces.py:54` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/thread_workspaces.py:51` · constant · ×0 files · ×0 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-UNKNOWN_WORKSPACE"></a>

**`UNKNOWN_WORKSPACE`** · `src/lib/thread_workspaces.py:53` · constant · ×0 files · ×0 uses

```python
UNKNOWN_WORKSPACE
```

<a id="interface-UNREGISTERED_REPOSITORY"></a>

**`UNREGISTERED_REPOSITORY`** · `src/lib/thread_workspaces.py:52` · constant · ×0 files · ×0 uses

```python
UNREGISTERED_REPOSITORY
```

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/thread_workspaces.py:72-78` · class · ×0 files · ×0 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing; `reason` and `detail` say why one failed.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/thread_workspaces.py:81-86` · class · ×0 files · ×0 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/thread_workspaces.py:48` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/thread_workspaces.py:187-189` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/thread_workspaces.py:192-194` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/thread_workspaces.py:237-243` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict, put before the user's message.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/thread_workspaces.py:219-229` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is.

<a id="interface-land"></a>

**`land`** · `src/lib/thread_workspaces.py:253-257` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Land the thread's workspace on its target; the workspace in state `landing`.

<a id="interface-log"></a>

**`log`** · `src/lib/thread_workspaces.py:46` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/thread_workspaces.py:150-171` · function · ×0 files · ×0 uses

```python
async def open_workspace(cwd: Path, title: str, owner: str) -> OpenedWorkspace | None
```

Open a workspace for a new thread in *cwd*, select its preview and write its context file.

None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/thread_workspaces.py:272-289` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/thread_workspaces.py:174-184` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/thread_workspaces.py:260-269` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-review"></a>

**`review`** · `src/lib/thread_workspaces.py:246-250` · function · ×0 files · ×0 uses

```python
async def review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Start the review of the thread's workspace; the workspace in state `reviewing`.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/thread_workspaces.py:211-216` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/thread_workspaces.py:232-234` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str, conflict: WorkspaceConflict) -> None
```

Forget that *conflict* was told: the send carrying it did not reach the agent.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/thread_workspaces.py:197-208` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.
