# `src/backend/routes/thread_workspace.py`

Routes for a thread's factory workspace and its live preview.

Host-access-only routes under /api/threads/{id}/workspace; engine-independent: they use lib.thread_workspaces and lib.workspace_preview, never the engine or import code, so nothing here depends on t3.

Consumes:
- lib.thread_workspaces
- lib.workspace_preview
- routes.factory.factory_result
- deps.py's changes_thread and is_foreign_thread (contract own-threads)

Provides:
- GET /{id}/workspace, GET .../diff, POST .../review, /land, /rename, /preview/select

Invariants:
- no t3-only or Pi-missing-capability behaviour
- In a preview, review and land of a thread it did not create answer 409; preview/select answers its state like GET and starts nothing
- review and land answer 409 while a follow-up is pending on the workspace, whichever of its threads clicked

Facts:
- review normally answers state open with follow_up kind brief; lib.workspace_follow_ups starts the factory's review later
- land stores a fix follow-up with every Merge click; lib.workspace_follow_ups watches the landing and, after a gates or conflict failure, has the agent fix it and lands again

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
| [`NO_WORKSPACE`](#interface-NO_WORKSPACE) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:37` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:39` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:40` |
| [`RenameWorkspace`](#interface-RenameWorkspace) | class | ×0 | ×0 | The new name of the workspace's branch. | `src/backend/routes/thread_workspace.py:45-48` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | class | ×0 | ×0 | A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended). | `src/backend/routes/thread_workspace.py:51-55` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:67-68` |
| [`get_workspace_diff`](#interface-get_workspace_diff) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:105-114` |
| [`post_land`](#interface-post_land) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:79-82` |
| [`post_rename`](#interface-post_rename) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:86-89` |
| [`post_review`](#interface-post_review) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:72-75` |
| [`post_select_preview`](#interface-post_select_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:93-101` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:42` |

<a id="interface-NO_WORKSPACE"></a>

**`NO_WORKSPACE`** · `src/backend/routes/thread_workspace.py:37` · constant · ×0 files · ×0 uses

```python
NO_WORKSPACE
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/thread_workspace.py:39` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/thread_workspace.py:40` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-RenameWorkspace"></a>

**`RenameWorkspace`** · `src/backend/routes/thread_workspace.py:45-48` · class · ×0 files · ×0 uses

```python
class RenameWorkspace(BaseModel)
```

The new name of the workspace's branch.

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/backend/routes/thread_workspace.py:51-55` · class · ×0 files · ×0 uses

```python
class ThreadWorkspaceState(BaseModel)
```

A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended).

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/backend/routes/thread_workspace.py:67-68` · function · ×0 files · ×0 uses

```python
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-get_workspace_diff"></a>

**`get_workspace_diff`** · `src/backend/routes/thread_workspace.py:105-114` · function · ×0 files · ×0 uses

```python
async def get_workspace_diff(thread_id: OwnedThread, pool: Pool) -> TaskDiff
```

<a id="interface-post_land"></a>

**`post_land`** · `src/backend/routes/thread_workspace.py:79-82` · function · ×0 files · ×0 uses

```python
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_rename"></a>

**`post_rename`** · `src/backend/routes/thread_workspace.py:86-89` · function · ×0 files · ×0 uses

```python
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState
```

<a id="interface-post_review"></a>

**`post_review`** · `src/backend/routes/thread_workspace.py:72-75` · function · ×0 files · ×0 uses

```python
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_select_preview"></a>

**`post_select_preview`** · `src/backend/routes/thread_workspace.py:93-101` · function · ×0 files · ×0 uses

```python
async def post_select_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/thread_workspace.py:42` · constant · ×0 files · ×0 uses

```python
router
```
