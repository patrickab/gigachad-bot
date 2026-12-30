# `src/backend/routes/thread_workspace.py`

HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.

An agent thread can work in a workspace: a worktree and branch opened by the agent factory. These routes let the user look at that work, try it in a running preview and have it reviewed or merged into the target branch (landed).

Consumes:
- The thread workspace library, which reconciles the stored workspace with the factory's on every read
- The preview service, which starts and reports a workspace's running copy of the app
- The factory route file's mapping of factory refusals to HTTP answers

Provides:
- The workspace with its preview's status after every action but the diff
- The worktree's diff, uncommitted changes included, against where its branch left the target or against the commit the workspace started on, in the shape of a factory task's diff

Invariants:
- Every route needs host access and ownership of the thread; an unknown or foreign user's thread answers 404
- In a preview instance of the app, review, land and rename answer 409 for a thread that preview did not create, and the preview routes change nothing
- An ended workspace (landed or released) has no preview

Facts:
- One state read serves one thread and reconciles with the factory, reads the preview's status and, through the library, asks git for uncommitted and unmerged work
- The workspace's state is not pushed: the browser has to poll it to see how a review or landing went
- Of the routes only preview select starts a preview; keep counts a running one as used and stop ends it, except while an agent's browser has it open
- The review route only asks the thread's own agent: it starts the factory's review through its tool; land merges without review and gates
- Review answers 409 while a reading turn runs; an idle reading session is moved back into its worktree first
- A landing that hits a conflict goes to the agent and starts again by itself, so it counts as pending until settled and blocks review and land with 409
- Selecting a preview answers 503 with the reason when the preview cannot be set up

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../../lib/factory_client/factory_task_code.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](../../lib/previews/preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](../../lib/previews/workspace_preview.py.md)
- [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md)
- [`src/lib/threads/spare_threads.py`](../../lib/threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../../lib/threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](../../lib/threads/workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NO_WORKSPACE`](#interface-NO_WORKSPACE) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:31` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:33` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:34` |
| [`RenameWorkspace`](#interface-RenameWorkspace) | class | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:39-40` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | class | ×0 | ×0 | A thread's workspace, None without one, and its preview, None when the workspace landed or offers none. | `src/backend/routes/thread_workspace.py:43-47` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:63-64` |
| [`get_workspace_diff`](#interface-get_workspace_diff) | function | ×0 | ×0 | The workspace's code, uncommitted work included, against its target or the commit it started on. | `src/backend/routes/thread_workspace.py:146-158` |
| [`post_keep_preview`](#interface-post_keep_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:122-123` |
| [`post_land`](#interface-post_land) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:75-78` |
| [`post_rename`](#interface-post_rename) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:90-93` |
| [`post_retry`](#interface-post_retry) | function | ×0 | ×0 | Merge as `land` does, but with the gates: for a merge that failed. | `src/backend/routes/thread_workspace.py:82-86` |
| [`post_review`](#interface-post_review) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:68-71` |
| [`post_select_preview`](#interface-post_select_preview) | function | ×0 | ×0 | Start the preview; a session whose workspace was released first gets a worktree on its branch again. | `src/backend/routes/thread_workspace.py:97-104` |
| [`post_stop_preview`](#interface-post_stop_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:127-128` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:36` |

<a id="interface-NO_WORKSPACE"></a>

**`NO_WORKSPACE`** · `src/backend/routes/thread_workspace.py:31` · constant · ×0 files · ×0 uses

```python
NO_WORKSPACE
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/thread_workspace.py:33` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/thread_workspace.py:34` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-RenameWorkspace"></a>

**`RenameWorkspace`** · `src/backend/routes/thread_workspace.py:39-40` · class · ×0 files · ×0 uses

```python
class RenameWorkspace(BaseModel)
```

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/backend/routes/thread_workspace.py:43-47` · class · ×0 files · ×0 uses

```python
class ThreadWorkspaceState(BaseModel)
```

A thread's workspace, None without one, and its preview, None when the workspace landed or offers none.

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/backend/routes/thread_workspace.py:63-64` · function · ×0 files · ×0 uses

```python
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-get_workspace_diff"></a>

**`get_workspace_diff`** · `src/backend/routes/thread_workspace.py:146-158` · function · ×0 files · ×0 uses

```python
async def get_workspace_diff(thread_id: OwnedThread, pool: Pool, since: DiffStart = "target") -> TaskDiff
```

The workspace's code, uncommitted work included, against its target or the commit it started on.

<a id="interface-post_keep_preview"></a>

**`post_keep_preview`** · `src/backend/routes/thread_workspace.py:122-123` · function · ×0 files · ×0 uses

```python
async def post_keep_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_land"></a>

**`post_land`** · `src/backend/routes/thread_workspace.py:75-78` · function · ×0 files · ×0 uses

```python
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_rename"></a>

**`post_rename`** · `src/backend/routes/thread_workspace.py:90-93` · function · ×0 files · ×0 uses

```python
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState
```

<a id="interface-post_retry"></a>

**`post_retry`** · `src/backend/routes/thread_workspace.py:82-86` · function · ×0 files · ×0 uses

```python
async def post_retry(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

Merge as `land` does, but with the gates: for a merge that failed.

<a id="interface-post_review"></a>

**`post_review`** · `src/backend/routes/thread_workspace.py:68-71` · function · ×0 files · ×0 uses

```python
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_select_preview"></a>

**`post_select_preview`** · `src/backend/routes/thread_workspace.py:97-104` · function · ×0 files · ×0 uses

```python
async def post_select_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

Start the preview; a session whose workspace was released first gets a worktree on its branch again.

<a id="interface-post_stop_preview"></a>

**`post_stop_preview`** · `src/backend/routes/thread_workspace.py:127-128` · function · ×0 files · ×0 uses

```python
async def post_stop_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/thread_workspace.py:36` · constant · ×0 files · ×0 uses

```python
router
```
