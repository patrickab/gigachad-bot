# `src/lib/workspace_preview.py`

Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/database_copy.py`](database_copy.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×2 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:74-85` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×4 |  | `src/lib/workspace_preview.py:67` |
| [`forget`](#interface-forget) | function | ×1 | ×1 | Stop the workspace's preview and drop its database, ports and state; idempotent. | `src/lib/workspace_preview.py:158-160` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:70` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/workspace_preview.py:88-107` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:71` |
| [`WARM_PREVIEWS_PER_REPOSITORY`](#interface-WARM_PREVIEWS_PER_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:68` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/workspace_preview.py:110-129` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview; None when it was never selected or was forgotten. | `src/lib/workspace_preview.py:132-155` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/workspace_preview.py:74-85` · class · ×2 files · ×2 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/workspace_preview.py:67` · constant · ×1 files · ×4 uses

```python
KEY_PREFIX
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/workspace_preview.py:158-160` · function · ×1 files · ×1 uses

```python
def forget(workspace_id: str) -> None
```

Stop the workspace's preview and drop its database, ports and state; idempotent.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/workspace_preview.py:70` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/workspace_preview.py:88-107` · class · ×0 files · ×0 uses

```python
class LiveState(PreviewState)
```

What `state.json` keeps of a workspace's preview besides a task preview's fields.

- `selected_at` orders the warm set of `repo`
- `is_stopped`: runs nothing (stopped by the warm set, or never started); ports, `agent_url` and an empty-made database stay
- `is_failed`: its last start failed; `error` says why
- `was_ready`: every process answered since the last start, so a process that ends now crashed
- `is_database_copied`: the last fresh start made `database` as a copy, which a stop or a failed copy or setup drops

<a id="interface-SOURCE_ROOT"></a>

**`SOURCE_ROOT`** · `src/lib/workspace_preview.py:71` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-WARM_PREVIEWS_PER_REPOSITORY"></a>

**`WARM_PREVIEWS_PER_REPOSITORY`** · `src/lib/workspace_preview.py:68` · constant · ×0 files · ×0 uses

```python
WARM_PREVIEWS_PER_REPOSITORY
```

<a id="interface-select"></a>

**`select`** · `src/lib/workspace_preview.py:110-129` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/workspace_preview.py:132-155` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str) -> WorkspacePreview | None
```

The workspace's preview; None when it was never selected or was forgotten.
