# `src/lib/workspace_preview.py`

Runs a live preview of an agent's workspace, so its edits show in a running copy of the app at once.

A workspace is a separate worktree an agent edits in. Selecting one starts the processes its repository's `factory.yaml` describes, right in that folder, and only a few recently used ones keep running. It builds on the machinery for previews of finished factory tasks, but keeps an address that stays true for the workspace's life.

Consumes:
- The `preview` section of the workspace folder's `factory.yaml`, in its live variant
- The ports, lock, process handling and state folder of `lib.factory_preview`, including many of its private helpers
- The preview gate's address from `lib.factory_preview`, which raises `PreviewError` when it cannot be worked out
- The machine's `warmPreviews` setting, read at each selection before the lock is taken
- The development database, copied when the section says `database: copy`

Provides:
- Selecting, reading the status of, stopping when idle and forgetting a workspace's preview
- One address for the browser through the preview gate and one fixed address for the agent's own browser
- A status read that does not raise for a missing gate address: a starting or running preview then reads failed, with the reason and no URL

Invariants:
- Ports, the agent's address and an empty-made database stay from the first selection until the preview is forgotten, also while it is stopped
- A selection leaves at most `warmPreviews` previews of its repository running, but always the selected one, and stops only the least recently selected others of that repository
- Every start except a restart after a crash gets a fresh database copy; a stop or a failed start drops the copy
- State is changed only under the lock shared with task previews
- A failure for a missing gate address is not stored, so the preview reads normally again once the address resolves

State:
- `state.json` per preview beside those of the task previews, under the key `live-<workspace id>`
- One throwaway database per preview, `gigachad_preview_<key>` when it is a copy

Facts:
- A selection whose machine settings cannot be read fails before anything is started or stopped
- A selection raises for a missing gate address where a status read answers failed, so it does not end in `status` but shares its inner steps
- The database copy runs outside the lock in its own process, this module started with `python -m`, which then starts the preview's processes: selecting does not wait for it
- The copying process turns SIGTERM into an interrupt, so that a stop also cancels a running `CREATE DATABASE`
- After a preview was ready, a process that runs but does not answer counts as reloading; only an ended process is a crash, and the next status call or selection restarts it
- A preview that failed before it was ready stays failed until it is selected again
- An idle preview is kept while an agent's browser has it open, seen as an established connection to its gate port in `/proc/net/tcp`, so this check is bound to Linux and IPv4
- Every call can block on subprocesses, the database and HTTP: async callers run them in a thread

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
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×2 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:79-90` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×4 |  | `src/lib/workspace_preview.py:70` |
| [`forget`](#interface-forget) | function | ×1 | ×1 | Stop the workspace's preview and drop its database, ports and state; idempotent. | `src/lib/workspace_preview.py:190-192` |
| [`stop_idle`](#interface-stop_idle) | function | ×1 | ×1 | Stop the running previews that are out of use (module docstring); the number stopped. | `src/lib/workspace_preview.py:163-174` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:74` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:72` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/workspace_preview.py:93-112` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:76` |
| [`TCP_ESTABLISHED`](#interface-TCP_ESTABLISHED) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:75` |
| [`WARM_PREVIEWS_PER_REPOSITORY`](#interface-WARM_PREVIEWS_PER_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:71` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/workspace_preview.py:115-134` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview; None when it was never selected or was forgotten. | `src/lib/workspace_preview.py:137-160` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/workspace_preview.py:79-90` · class · ×2 files · ×2 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/workspace_preview.py:70` · constant · ×1 files · ×4 uses

```python
KEY_PREFIX
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/workspace_preview.py:190-192` · function · ×1 files · ×1 uses

```python
def forget(workspace_id: str) -> None
```

Stop the workspace's preview and drop its database, ports and state; idempotent.

<a id="interface-stop_idle"></a>

**`stop_idle`** · `src/lib/workspace_preview.py:163-174` · function · ×1 files · ×1 uses

```python
def stop_idle() -> int
```

Stop the running previews that are out of use (module docstring); the number stopped.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/workspace_preview.py:74` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/workspace_preview.py:72` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/workspace_preview.py:93-112` · class · ×0 files · ×0 uses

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

**`SOURCE_ROOT`** · `src/lib/workspace_preview.py:76` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-TCP_ESTABLISHED"></a>

**`TCP_ESTABLISHED`** · `src/lib/workspace_preview.py:75` · constant · ×0 files · ×0 uses

```python
TCP_ESTABLISHED
```

<a id="interface-WARM_PREVIEWS_PER_REPOSITORY"></a>

**`WARM_PREVIEWS_PER_REPOSITORY`** · `src/lib/workspace_preview.py:71` · constant · ×0 files · ×0 uses

```python
WARM_PREVIEWS_PER_REPOSITORY
```

<a id="interface-select"></a>

**`select`** · `src/lib/workspace_preview.py:115-134` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/workspace_preview.py:137-160` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str) -> WorkspacePreview | None
```

The workspace's preview; None when it was never selected or was forgotten.
