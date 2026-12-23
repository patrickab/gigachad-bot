# `src/backend/routes/thread_workspace.py`

Routes for a thread's factory workspace and its live preview.

Host-access-only routes under /api/threads/{id}/workspace; engine-independent: they use lib.thread_workspaces and lib.workspace_preview, never the engine or import code, so nothing here depends on t3.

Consumes:
- lib.thread_workspaces
- lib.workspace_preview
- routes.factory.factory_result

Provides:
- GET /{id}/workspace, POST /{id}/workspace/review, /land, /preview/select

Invariants:
- no t3-only or Pi-missing-capability behaviour

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/factory_preview.py`](../../lib/factory_preview.py.md)
- [`src/lib/thread_workspaces.py`](../../lib/thread_workspaces.py.md)
- [`src/lib/workspace_preview.py`](../../lib/workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NO_WORKSPACE`](#interface-NO_WORKSPACE) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:31` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:33` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:34` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | class | ×0 | ×0 | A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended). | `src/backend/routes/thread_workspace.py:39-43` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:55-56` |
| [`post_land`](#interface-post_land) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:67-70` |
| [`post_review`](#interface-post_review) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:60-63` |
| [`post_select_preview`](#interface-post_select_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:74-80` |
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

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/backend/routes/thread_workspace.py:39-43` · class · ×0 files · ×0 uses

```python
class ThreadWorkspaceState(BaseModel)
```

A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended).

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/backend/routes/thread_workspace.py:55-56` · function · ×0 files · ×0 uses

```python
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_land"></a>

**`post_land`** · `src/backend/routes/thread_workspace.py:67-70` · function · ×0 files · ×0 uses

```python
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_review"></a>

**`post_review`** · `src/backend/routes/thread_workspace.py:60-63` · function · ×0 files · ×0 uses

```python
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_select_preview"></a>

**`post_select_preview`** · `src/backend/routes/thread_workspace.py:74-80` · function · ×0 files · ×0 uses

```python
async def post_select_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/thread_workspace.py:36` · constant · ×0 files · ×0 uses

```python
router
```
