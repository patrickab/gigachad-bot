# `src/backend/routes/thread_workspace.py`

HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.

An agent thread can work in a workspace: a worktree and branch opened by the agent factory. These routes let the user look at that work, try it in a running preview and have it reviewed or merged into the target branch (landed).

Consumes:
- The thread workspace library, which reconciles the stored workspace with the factory's on every read
- The preview service, which starts and reports a workspace's running copy of the app
- The factory route file's mapping of factory refusals to HTTP answers

Provides:
- The workspace with its preview's status after every action but the diff
- The worktree's diff, uncommitted changes included, against where its branch left the target, in the shape of a factory task's diff

Invariants:
- Every route needs host access and ownership of the thread; an unknown or foreign user's thread answers 404
- In a preview instance of the app, review and land answer 409 for a thread that preview did not create, and selecting starts nothing
- An ended workspace (landed or released) has no preview

Facts:
- Renaming the branch does not pass the guard for threads a preview did not create: a live preview can rename the branch of a real thread's workspace
- Reading the state starts no stopped preview, but restarts one whose process ended after it was ready
- Outcomes of a review or landing are not pushed: the browser has to poll the state
- Review is done by the thread's own agent, which starts review, fixes and merge itself; land merges without review and gates
- A landing that hits a conflict goes to the agent and starts again by itself, so it counts as pending until settled and blocks review and land with 409
- Selecting a preview answers 503 with the reason when it cannot be set up
- The browser selects whenever a tab comes to the front, so a refusal there for foreign threads would show as an error; it answers the state instead

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/factory_preview.py`](../../lib/factory_preview.py.md)
- [`src/lib/factory_task_code.py`](../../lib/factory_task_code.py.md)
- [`src/lib/git.py`](../../lib/git.py.md)
- [`src/lib/thread_workspaces.py`](../../lib/thread_workspaces.py.md)
- [`src/lib/workspace_preview.py`](../../lib/workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NO_WORKSPACE`](#interface-NO_WORKSPACE) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:42` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:44` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:45` |
| [`RenameWorkspace`](#interface-RenameWorkspace) | class | ×0 | ×0 | The new name of the workspace's branch. | `src/backend/routes/thread_workspace.py:50-53` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | class | ×0 | ×0 | A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended). | `src/backend/routes/thread_workspace.py:56-60` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:72-73` |
| [`get_workspace_diff`](#interface-get_workspace_diff) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:110-119` |
| [`post_land`](#interface-post_land) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:84-87` |
| [`post_rename`](#interface-post_rename) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:91-94` |
| [`post_review`](#interface-post_review) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:77-80` |
| [`post_select_preview`](#interface-post_select_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:98-106` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:47` |

<a id="interface-NO_WORKSPACE"></a>

**`NO_WORKSPACE`** · `src/backend/routes/thread_workspace.py:42` · constant · ×0 files · ×0 uses

```python
NO_WORKSPACE
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/thread_workspace.py:44` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/thread_workspace.py:45` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-RenameWorkspace"></a>

**`RenameWorkspace`** · `src/backend/routes/thread_workspace.py:50-53` · class · ×0 files · ×0 uses

```python
class RenameWorkspace(BaseModel)
```

The new name of the workspace's branch.

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/backend/routes/thread_workspace.py:56-60` · class · ×0 files · ×0 uses

```python
class ThreadWorkspaceState(BaseModel)
```

A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended).

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/backend/routes/thread_workspace.py:72-73` · function · ×0 files · ×0 uses

```python
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-get_workspace_diff"></a>

**`get_workspace_diff`** · `src/backend/routes/thread_workspace.py:110-119` · function · ×0 files · ×0 uses

```python
async def get_workspace_diff(thread_id: OwnedThread, pool: Pool) -> TaskDiff
```

<a id="interface-post_land"></a>

**`post_land`** · `src/backend/routes/thread_workspace.py:84-87` · function · ×0 files · ×0 uses

```python
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_rename"></a>

**`post_rename`** · `src/backend/routes/thread_workspace.py:91-94` · function · ×0 files · ×0 uses

```python
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState
```

<a id="interface-post_review"></a>

**`post_review`** · `src/backend/routes/thread_workspace.py:77-80` · function · ×0 files · ×0 uses

```python
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_select_preview"></a>

**`post_select_preview`** · `src/backend/routes/thread_workspace.py:98-106` · function · ×0 files · ×0 uses

```python
async def post_select_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/thread_workspace.py:47` · constant · ×0 files · ×0 uses

```python
router
```
