# `src/lib/previews/workspace_preview.py`

Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there.

A live preview runs in the workspace's own folder, so edits hot-reload. It is started by the user selecting it or by the agent's browser opening its address, and stopped by the user, by idleness or to make room for more recently selected ones. A preview that works on a copy of the development database keeps the copy when stopped, so what was entered there is still present at the next start.

Consumes:
- The `preview` section of the workspace's `factory.yaml` in its live variant, and the preview runtime
- The development database, copied for `database: copy`
- The worktree's `db/schema` steps, applied to a kept copy before a start on it
- The machine's `warm_previews` setting

Provides:
- A fixed address for the agent (`agent_url`, through the preview's own gate when the section has one) and a shared-gate URL for the user's browser
- Start, stop, keep-alive, status, idle stop and removal of a workspace's preview
- A complete database copy, with what was written to it, that outlasts stops, failed starts, crashes and reboots until the preview is forgotten, unless it is replaced or given up
- A fresh copy on request (`fresh_data`), and a data notice when a copy was replaced or given up without a request
- The data notice for an agent that opens the address of a ready preview
- Giving up the kept copy of the least recently selected preview that runs nothing, to free disk space

Invariants:
- Preparing a preview starts no process
- The workspace id is checked before it names a directory or database
- A copy that is not complete is dropped when the preview stops or fails, and is never started on

State:
- One state.json per workspace under the preview state root, key `live-<workspace id>`, and its database

Facts:
- With `database: copy` a start copies only without a complete copy, on `fresh_data`, or when the kept copy misfits the worktree's schema steps or is gone from the server
- The misfit is judged before the start because a backend under `uvicorn --reload` does not end on a failing database; a server that does not answer fails the start and keeps the data
- A drop that frees space for a new copy is followed by `os.sync()`: btrfs counts freed space only after a commit
- While a copy does not fit on the disk, previews that run nothing give up their kept copies and it is tried again
- A section that asks for an empty database instead of a copy gets one at the next start other than a crash restart, with a data notice when the replaced copy was complete
- A data notice stays in the state until a selection with `fresh_data` clears it
- `fresh_data` while a copy is already being made starts no second one; on a preview that copies none it is a `PreviewError`
- An agent's `fresh_data` for another address than the preview's is refused with an error; without it another address is ignored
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
- [`src/lib/storage/db_schema.py`](../storage/db_schema.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/previews/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×5 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:81-96` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×4 |  | `src/lib/previews/workspace_preview.py:69` |
| [`give_up_oldest_copy`](#interface-give_up_oldest_copy) | function | ×1 | ×1 | Drop the kept copy of the least recently selected preview that runs nothing; whether one was dropped. | `src/lib/previews/workspace_preview.py:432-439` |
| [`stop_idle`](#interface-stop_idle) | function | ×1 | ×1 | Stop the running previews that are out of use (module docstring); the number stopped. | `src/lib/previews/workspace_preview.py:300-307` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:72` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:70` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/previews/workspace_preview.py:99-121` |
| [`NOT_THE_PREVIEW`](#interface-NOT_THE_PREVIEW) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:76` |
| [`NO_DATA_COPY`](#interface-NO_DATA_COPY) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:77` |
| [`OPEN_POLL_SECONDS`](#interface-OPEN_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:75` |
| [`OPEN_WAIT_SECONDS`](#interface-OPEN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:74` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:78` |
| [`TCP_ESTABLISHED`](#interface-TCP_ESTABLISHED) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:73` |
| [`data_notice_at`](#interface-data_notice_at) | function | ×0 | ×0 | The data notice of the workspace's preview when *url* is its address and it is ready. | `src/lib/previews/workspace_preview.py:202-207` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Remove the workspace's preview with its database, ports and state; one that has none is fine. | `src/lib/previews/workspace_preview.py:321-323` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Count a running preview as used now, which starts nothing; its status. | `src/lib/previews/workspace_preview.py:229-237` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/previews/workspace_preview.py:67` |
| [`offered`](#interface-offered) | function | ×0 | ×0 | What a session without a worktree can start again, by *repo*'s own `factory.yaml`; None when that has no preview. | `src/lib/previews/workspace_preview.py:210-218` |
| [`open_for_agent`](#interface-open_for_agent) | function | ×0 | ×0 | Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None. | `src/lib/previews/workspace_preview.py:177-199` |
| [`prepare`](#interface-prepare) | function | ×0 | ×0 | Give the workspace its preview without starting it; one it already has is left as it is. | `src/lib/previews/workspace_preview.py:124-137` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/previews/workspace_preview.py:140-174` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview, restarted if it crashed; None when it was never prepared or selected, or was forgotten. | `src/lib/previews/workspace_preview.py:255-266` |
| [`stop`](#interface-stop) | function | ×0 | ×0 | Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status. | `src/lib/previews/workspace_preview.py:240-252` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:81-96` · class · ×2 files · ×5 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/previews/workspace_preview.py:69` · constant · ×1 files · ×4 uses

```python
KEY_PREFIX
```

<a id="interface-give_up_oldest_copy"></a>

**`give_up_oldest_copy`** · `src/lib/previews/workspace_preview.py:432-439` · function · ×1 files · ×1 uses

```python
def give_up_oldest_copy() -> bool
```

Drop the kept copy of the least recently selected preview that runs nothing; whether one was dropped.

One that cannot be dropped is passed over. Hold no preview's lock.

<a id="interface-stop_idle"></a>

**`stop_idle`** · `src/lib/previews/workspace_preview.py:300-307` · function · ×1 files · ×1 uses

```python
def stop_idle() -> int
```

Stop the running previews that are out of use (module docstring); the number stopped.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/previews/workspace_preview.py:72` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/previews/workspace_preview.py:70` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/previews/workspace_preview.py:99-121` · class · ×0 files · ×0 uses

```python
class LiveState(PreviewState)
```

What `state.json` keeps of a workspace's preview besides a task preview's fields.

- `is_stopped`: runs nothing, stopped or never started
- `is_failed`: its last start failed; `error` says why
- `was_ready`: every process answered since the last start, so a process that ends now crashed
- `is_database_copied`: `database` is a copy, or one was begun
- `is_copy_complete`: the copy is whole, so it outlasts stops and failures; any other goes with the next one

<a id="interface-NOT_THE_PREVIEW"></a>

**`NOT_THE_PREVIEW`** · `src/lib/previews/workspace_preview.py:76` · constant · ×0 files · ×0 uses

```python
NOT_THE_PREVIEW
```

<a id="interface-NO_DATA_COPY"></a>

**`NO_DATA_COPY`** · `src/lib/previews/workspace_preview.py:77` · constant · ×0 files · ×0 uses

```python
NO_DATA_COPY
```

<a id="interface-OPEN_POLL_SECONDS"></a>

**`OPEN_POLL_SECONDS`** · `src/lib/previews/workspace_preview.py:75` · constant · ×0 files · ×0 uses

```python
OPEN_POLL_SECONDS
```

<a id="interface-OPEN_WAIT_SECONDS"></a>

**`OPEN_WAIT_SECONDS`** · `src/lib/previews/workspace_preview.py:74` · constant · ×0 files · ×0 uses

```python
OPEN_WAIT_SECONDS
```

<a id="interface-SOURCE_ROOT"></a>

**`SOURCE_ROOT`** · `src/lib/previews/workspace_preview.py:78` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-TCP_ESTABLISHED"></a>

**`TCP_ESTABLISHED`** · `src/lib/previews/workspace_preview.py:73` · constant · ×0 files · ×0 uses

```python
TCP_ESTABLISHED
```

<a id="interface-data_notice_at"></a>

**`data_notice_at`** · `src/lib/previews/workspace_preview.py:202-207` · function · ×0 files · ×0 uses

```python
def data_notice_at(workspace_id: str, url: str) -> str | None
```

The data notice of the workspace's preview when *url* is its address and it is ready.

<a id="interface-forget"></a>

**`forget`** · `src/lib/previews/workspace_preview.py:321-323` · function · ×0 files · ×0 uses

```python
def forget(workspace_id: str) -> None
```

Remove the workspace's preview with its database, ports and state; one that has none is fine.

<a id="interface-keep"></a>

**`keep`** · `src/lib/previews/workspace_preview.py:229-237` · function · ×0 files · ×0 uses

```python
def keep(workspace_id: str) -> WorkspacePreview | None
```

Count a running preview as used now, which starts nothing; its status.

<a id="interface-log"></a>

**`log`** · `src/lib/previews/workspace_preview.py:67` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-offered"></a>

**`offered`** · `src/lib/previews/workspace_preview.py:210-218` · function · ×0 files · ×0 uses

```python
def offered(repo: Path) -> WorkspacePreview | None
```

What a session without a worktree can start again, by *repo*'s own `factory.yaml`; None when that has no preview.

<a id="interface-open_for_agent"></a>

**`open_for_agent`** · `src/lib/previews/workspace_preview.py:177-199` · function · ×0 files · ×0 uses

```python
def open_for_agent(
    workspace_id: str, repo: Path, worktree: Path, url: str, fresh_data: bool = False,
) -> str | None
```

Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None.

Another address is an error only with *fresh_data*, which does as in `select`.

<a id="interface-prepare"></a>

**`prepare`** · `src/lib/previews/workspace_preview.py:124-137` · function · ×0 files · ×0 uses

```python
def prepare(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Give the workspace its preview without starting it; one it already has is left as it is.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-select"></a>

**`select`** · `src/lib/previews/workspace_preview.py:140-174` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path, fresh_data: bool = False) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

*fresh_data* restarts it on a new copy of the development data, unless one is being made; `PreviewError` when the
preview copies none. None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/previews/workspace_preview.py:255-266` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str, is_probed: bool = False) -> WorkspacePreview | None
```

The workspace's preview, restarted if it crashed; None when it was never prepared or selected, or was forgotten.

*is_probed* asks a preview that was ready once over HTTP again, instead of trusting its live processes.

<a id="interface-stop"></a>

**`stop`** · `src/lib/previews/workspace_preview.py:240-252` · function · ×0 files · ×0 uses

```python
def stop(workspace_id: str) -> WorkspacePreview | None
```

Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status.
