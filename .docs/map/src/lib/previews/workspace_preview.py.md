# `src/lib/previews/workspace_preview.py`

Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there.

A live preview runs in the workspace's own folder, so edits hot-reload. It is started by the user selecting it or by the agent's browser opening its address, and stopped by the user, by idleness or to make room for more recently selected ones.

Consumes:
- The `preview` section of the workspace's `factory.yaml` in its live variant, and the preview runtime
- The development database, copied for `database: copy`
- The machine's `warm_previews` setting

Provides:
- A fixed address for the agent (`agent_url`, through the preview's own gate) and a shared-gate URL for the user's browser
- Start, stop, keep-alive, status, idle stop and removal of a workspace's preview

Invariants:
- Preparing a preview starts no process
- The workspace id is checked before it names a directory or database

State:
- One state.json per workspace under the preview state root, key `live-<workspace id>`

Facts:
- Every start except the restart after a crash makes a fresh database copy; a stop drops it
- A user's stop leaves a ready preview running while an agent's browser has it open
- An open page through the preview's own gate keeps it from the idle stop
- A ready preview reads `ready` while its processes live, without an HTTP probe

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)
- [`src/lib/storage/database_copy.py`](../storage/database_copy.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/previews/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×3 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:93-104` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×4 |  | `src/lib/previews/workspace_preview.py:82` |
| [`stop_idle`](#interface-stop_idle) | function | ×1 | ×1 | Stop the running previews that are out of use (module docstring); the number stopped. | `src/lib/previews/workspace_preview.py:274-281` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:85` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:83` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/previews/workspace_preview.py:107-127` |
| [`OPEN_POLL_SECONDS`](#interface-OPEN_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:89` |
| [`OPEN_WAIT_SECONDS`](#interface-OPEN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:88` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:90` |
| [`TCP_ESTABLISHED`](#interface-TCP_ESTABLISHED) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:86` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Stop the workspace's preview and drop its database, ports and state; idempotent. | `src/lib/previews/workspace_preview.py:297-299` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Count a running preview as used now, which starts nothing; its status. | `src/lib/previews/workspace_preview.py:203-211` |
| [`open_for_agent`](#interface-open_for_agent) | function | ×0 | ×0 | Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None. | `src/lib/previews/workspace_preview.py:175-192` |
| [`prepare`](#interface-prepare) | function | ×0 | ×0 | Give the workspace its preview without starting it; one it already has is left as it is. | `src/lib/previews/workspace_preview.py:130-143` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/previews/workspace_preview.py:146-172` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview; None when it was never prepared or selected, or was forgotten. | `src/lib/previews/workspace_preview.py:229-240` |
| [`stop`](#interface-stop) | function | ×0 | ×0 | Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status. | `src/lib/previews/workspace_preview.py:214-226` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:93-104` · class · ×2 files · ×3 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/previews/workspace_preview.py:82` · constant · ×1 files · ×4 uses

```python
KEY_PREFIX
```

<a id="interface-stop_idle"></a>

**`stop_idle`** · `src/lib/previews/workspace_preview.py:274-281` · function · ×1 files · ×1 uses

```python
def stop_idle() -> int
```

Stop the running previews that are out of use (module docstring); the number stopped.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/previews/workspace_preview.py:85` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/previews/workspace_preview.py:83` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/previews/workspace_preview.py:107-127` · class · ×0 files · ×0 uses

```python
class LiveState(PreviewState)
```

What `state.json` keeps of a workspace's preview besides a task preview's fields.

- `selected_at` orders the warm set of `repo`
- `is_stopped`: runs nothing (stopped by the user, the warm set or idleness, or never started); ports, `agent_url` and
  an empty-made database stay
- `is_failed`: its last start failed; `error` says why
- `was_ready`: every process answered since the last start, so a process that ends now crashed
- `is_database_copied`: the last fresh start made `database` as a copy, which a stop or a failed copy or setup drops

<a id="interface-OPEN_POLL_SECONDS"></a>

**`OPEN_POLL_SECONDS`** · `src/lib/previews/workspace_preview.py:89` · constant · ×0 files · ×0 uses

```python
OPEN_POLL_SECONDS
```

<a id="interface-OPEN_WAIT_SECONDS"></a>

**`OPEN_WAIT_SECONDS`** · `src/lib/previews/workspace_preview.py:88` · constant · ×0 files · ×0 uses

```python
OPEN_WAIT_SECONDS
```

<a id="interface-SOURCE_ROOT"></a>

**`SOURCE_ROOT`** · `src/lib/previews/workspace_preview.py:90` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-TCP_ESTABLISHED"></a>

**`TCP_ESTABLISHED`** · `src/lib/previews/workspace_preview.py:86` · constant · ×0 files · ×0 uses

```python
TCP_ESTABLISHED
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/previews/workspace_preview.py:297-299` · function · ×0 files · ×0 uses

```python
def forget(workspace_id: str) -> None
```

Stop the workspace's preview and drop its database, ports and state; idempotent.

<a id="interface-keep"></a>

**`keep`** · `src/lib/previews/workspace_preview.py:203-211` · function · ×0 files · ×0 uses

```python
def keep(workspace_id: str) -> WorkspacePreview | None
```

Count a running preview as used now, which starts nothing; its status.

<a id="interface-open_for_agent"></a>

**`open_for_agent`** · `src/lib/previews/workspace_preview.py:175-192` · function · ×0 files · ×0 uses

```python
def open_for_agent(workspace_id: str, repo: Path, worktree: Path, url: str) -> str | None
```

Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None.

<a id="interface-prepare"></a>

**`prepare`** · `src/lib/previews/workspace_preview.py:130-143` · function · ×0 files · ×0 uses

```python
def prepare(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Give the workspace its preview without starting it; one it already has is left as it is.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-select"></a>

**`select`** · `src/lib/previews/workspace_preview.py:146-172` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/previews/workspace_preview.py:229-240` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str, is_probed: bool = False) -> WorkspacePreview | None
```

The workspace's preview; None when it was never prepared or selected, or was forgotten.

*is_probed* asks a preview that was ready once over HTTP again, instead of trusting its live processes.

<a id="interface-stop"></a>

**`stop`** · `src/lib/previews/workspace_preview.py:214-226` · function · ×0 files · ×0 uses

```python
def stop(workspace_id: str) -> WorkspacePreview | None
```

Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status.
