# `src/lib/workspace_preview.py`

Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_preview.py`](factory_preview.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×2 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:55-66` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:51` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/workspace_preview.py:69-86` |
| [`WARM_PREVIEWS_PER_REPOSITORY`](#interface-WARM_PREVIEWS_PER_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:52` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Stop the workspace's preview and drop its database, ports and state; idempotent. | `src/lib/workspace_preview.py:134-136` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/workspace_preview.py:89-109` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview; None when it was never selected or was forgotten. | `src/lib/workspace_preview.py:112-131` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/workspace_preview.py:55-66` · class · ×2 files · ×2 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/workspace_preview.py:51` · constant · ×0 files · ×0 uses

```python
KEY_PREFIX
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/workspace_preview.py:69-86` · class · ×0 files · ×0 uses

```python
class LiveState(PreviewState)
```

What `state.json` keeps of a workspace's preview besides a task preview's fields.

- `selected_at` orders the warm set of `repo`
- `is_stopped`: runs nothing (stopped by the warm set, or never started); ports, database and `agent_url` stay
- `is_failed`: its last start failed; `error` says why
- `was_ready`: every process answered since the last start, so a process that ends now crashed

<a id="interface-WARM_PREVIEWS_PER_REPOSITORY"></a>

**`WARM_PREVIEWS_PER_REPOSITORY`** · `src/lib/workspace_preview.py:52` · constant · ×0 files · ×0 uses

```python
WARM_PREVIEWS_PER_REPOSITORY
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/workspace_preview.py:134-136` · function · ×0 files · ×0 uses

```python
def forget(workspace_id: str) -> None
```

Stop the workspace's preview and drop its database, ports and state; idempotent.

<a id="interface-select"></a>

**`select`** · `src/lib/workspace_preview.py:89-109` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/workspace_preview.py:112-131` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str) -> WorkspacePreview | None
```

The workspace's preview; None when it was never selected or was forgotten.
