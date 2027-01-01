# `src/lib/previews/workspace_preview.py`

Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there.

A live preview runs in the workspace's own folder, so edits hot-reload. It is started by the user selecting it or by the agent's browser opening its address, and stopped by the user, by idleness or to make room for more recently selected ones.

Consumes:
- The `preview` section of the workspace's `factory.yaml` in its live variant, and the preview runtime
- The development database, copied for `database: copy`
- The machine's `warm_previews` setting

Provides:
- A fixed address for the agent (`agent_url`, through the preview's own gate when the section has one) and a shared-gate URL for the user's browser
- Start, stop, keep-alive, status, idle stop and removal of a workspace's preview

Invariants:
- Preparing a preview starts no process
- The workspace id is checked before it names a directory or database

State:
- One state.json per workspace under the preview state root, key `live-<workspace id>`

Facts:
- With `database: copy` every start except the restart after a crash makes a fresh copy; a stop drops it
- The copy is made by a separate process (this module run as a script), which also starts the preview; it stands in the state's processes until it is done, and the preview reads `starting` meanwhile
- That process runs the setup, starts the processes marked `keeps_running` before the copy (they hold no data) and the others after it, so a `keeps_running` process must work without the database at first
- While it copies, it requests the page so that a development server compiles it early; those requests end with the process, answered or not
- A process that ends before the copy is done, the copying one or one started early, fails the preview
- After a copy `ready_timeout_s` counts from the copy's end
- A stop's SIGTERM is turned into an interrupt in the copying process, which also cancels a running `CREATE DATABASE`
- A user's stop leaves a ready preview running while an agent's browser has it open
- An open page through the preview's own gate keeps it from the idle stop
- A ready preview reads `ready` while its processes live, without an HTTP probe unless the caller asks for one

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
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×5 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:68-79` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×4 |  | `src/lib/previews/workspace_preview.py:58` |
| [`stop_idle`](#interface-stop_idle) | function | ×1 | ×1 | Stop the running previews that are out of use (module docstring); the number stopped. | `src/lib/previews/workspace_preview.py:258-265` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:61` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:59` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/previews/workspace_preview.py:82-100` |
| [`OPEN_POLL_SECONDS`](#interface-OPEN_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:64` |
| [`OPEN_WAIT_SECONDS`](#interface-OPEN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:63` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:65` |
| [`TCP_ESTABLISHED`](#interface-TCP_ESTABLISHED) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:62` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Remove the workspace's preview with its database, ports and state; one that has none is fine. | `src/lib/previews/workspace_preview.py:279-281` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Count a running preview as used now, which starts nothing; its status. | `src/lib/previews/workspace_preview.py:187-195` |
| [`offered`](#interface-offered) | function | ×0 | ×0 | What a session without a worktree can start again, by *repo*'s own `factory.yaml`; None when that has no preview. | `src/lib/previews/workspace_preview.py:168-176` |
| [`open_for_agent`](#interface-open_for_agent) | function | ×0 | ×0 | Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None. | `src/lib/previews/workspace_preview.py:148-165` |
| [`prepare`](#interface-prepare) | function | ×0 | ×0 | Give the workspace its preview without starting it; one it already has is left as it is. | `src/lib/previews/workspace_preview.py:103-116` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/previews/workspace_preview.py:119-145` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview, restarted if it crashed; None when it was never prepared or selected, or was forgotten. | `src/lib/previews/workspace_preview.py:213-224` |
| [`stop`](#interface-stop) | function | ×0 | ×0 | Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status. | `src/lib/previews/workspace_preview.py:198-210` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:68-79` · class · ×2 files · ×5 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/previews/workspace_preview.py:58` · constant · ×1 files · ×4 uses

```python
KEY_PREFIX
```

<a id="interface-stop_idle"></a>

**`stop_idle`** · `src/lib/previews/workspace_preview.py:258-265` · function · ×1 files · ×1 uses

```python
def stop_idle() -> int
```

Stop the running previews that are out of use (module docstring); the number stopped.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/previews/workspace_preview.py:61` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/previews/workspace_preview.py:59` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/previews/workspace_preview.py:82-100` · class · ×0 files · ×0 uses

```python
class LiveState(PreviewState)
```

What `state.json` keeps of a workspace's preview besides a task preview's fields.

- `is_stopped`: runs nothing, stopped or never started
- `is_failed`: its last start failed; `error` says why
- `was_ready`: every process answered since the last start, so a process that ends now crashed
- `is_database_copied`: `database` is a copy, which goes when the preview stops

<a id="interface-OPEN_POLL_SECONDS"></a>

**`OPEN_POLL_SECONDS`** · `src/lib/previews/workspace_preview.py:64` · constant · ×0 files · ×0 uses

```python
OPEN_POLL_SECONDS
```

<a id="interface-OPEN_WAIT_SECONDS"></a>

**`OPEN_WAIT_SECONDS`** · `src/lib/previews/workspace_preview.py:63` · constant · ×0 files · ×0 uses

```python
OPEN_WAIT_SECONDS
```

<a id="interface-SOURCE_ROOT"></a>

**`SOURCE_ROOT`** · `src/lib/previews/workspace_preview.py:65` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-TCP_ESTABLISHED"></a>

**`TCP_ESTABLISHED`** · `src/lib/previews/workspace_preview.py:62` · constant · ×0 files · ×0 uses

```python
TCP_ESTABLISHED
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/previews/workspace_preview.py:279-281` · function · ×0 files · ×0 uses

```python
def forget(workspace_id: str) -> None
```

Remove the workspace's preview with its database, ports and state; one that has none is fine.

<a id="interface-keep"></a>

**`keep`** · `src/lib/previews/workspace_preview.py:187-195` · function · ×0 files · ×0 uses

```python
def keep(workspace_id: str) -> WorkspacePreview | None
```

Count a running preview as used now, which starts nothing; its status.

<a id="interface-offered"></a>

**`offered`** · `src/lib/previews/workspace_preview.py:168-176` · function · ×0 files · ×0 uses

```python
def offered(repo: Path) -> WorkspacePreview | None
```

What a session without a worktree can start again, by *repo*'s own `factory.yaml`; None when that has no preview.

<a id="interface-open_for_agent"></a>

**`open_for_agent`** · `src/lib/previews/workspace_preview.py:148-165` · function · ×0 files · ×0 uses

```python
def open_for_agent(workspace_id: str, repo: Path, worktree: Path, url: str) -> str | None
```

Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None.

<a id="interface-prepare"></a>

**`prepare`** · `src/lib/previews/workspace_preview.py:103-116` · function · ×0 files · ×0 uses

```python
def prepare(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Give the workspace its preview without starting it; one it already has is left as it is.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-select"></a>

**`select`** · `src/lib/previews/workspace_preview.py:119-145` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/previews/workspace_preview.py:213-224` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str, is_probed: bool = False) -> WorkspacePreview | None
```

The workspace's preview, restarted if it crashed; None when it was never prepared or selected, or was forgotten.

*is_probed* asks a preview that was ready once over HTTP again, instead of trusting its live processes.

<a id="interface-stop"></a>

**`stop`** · `src/lib/previews/workspace_preview.py:198-210` · function · ×0 files · ×0 uses

```python
def stop(workspace_id: str) -> WorkspacePreview | None
```

Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status.
