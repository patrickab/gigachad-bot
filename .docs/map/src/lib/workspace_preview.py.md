# `src/lib/workspace_preview.py`

Runs a live preview of an agent's workspace, so its edits show in a running copy of the app at once.

A workspace is a separate worktree an agent edits in. Selecting one starts the processes its repository's `factory.yaml` describes, right in that folder, and only a few recently used ones keep running. It builds on the machinery for previews of finished factory tasks, but keeps an address that stays true for the workspace's life.

Consumes:
- The `preview` section of the workspace folder's `factory.yaml`, in its live variant
- The ports, locks, process handling and state folder of `lib.factory_preview`, including many of its private helpers
- The development database, copied when the section says `database: copy`
- The machine's `warm_previews` setting, the size of a repository's warm set

Provides:
- Selecting, reading the status of, stopping when idle and forgetting a workspace's preview
- One address for the browser through the preview gate and one fixed address for the agent's own browser

Invariants:
- The port of each name the section still has, the agent's address and an empty-made database stay from the first selection until the preview is forgotten, also while it is stopped; a section that changed to `database: copy` replaces that database at the next start
- A selection, after its own preview started, stops only the least recently selected other previews of its repository beyond `warm_previews` that were selected before it
- State is changed under that preview's own lock; ports are chosen and written under the lock all previews share
- No preview's lock is held while another's is taken, so warm-set stops happen after the selection released its own
- With `database: copy` every start except a restart after a crash gets a fresh database copy; a stop or a start whose copy, setup or launch failed drops the copy, a start that only never became ready keeps it until the next selection or stop

State:
- `state.json` per preview beside those of the task previews, under the key `live-<workspace id>`
- One throwaway database `gigachad_preview_<key>` per preview whose section asks for a database, made empty or as a copy

Facts:
- The database copy runs outside the locks in its own process, this module started with `python -m`, which then starts the preview's processes: selecting does not wait for it
- A selection reads its answer before it stops others: stopping takes long enough for the new preview to be up already
- An older preview still in its setup is stopped only once that setup ends, so the selection returns late and both run meanwhile
- The copying process turns SIGTERM into an interrupt, so that a stop also cancels a running `CREATE DATABASE`
- HTTP probes run while a preview starts; once ready, a status read answers `ready` while its processes live, also when one reloads or hangs, and only `open_for_agent` probes it again
- After a preview was ready only an ended process is a crash, and the next status call or selection restarts it
- A preview that failed before it was ready stays failed until it is selected again
- An idle preview whose section has a review gate is kept while an agent's browser has it open, seen as an established connection to its gate port in `/proc/net/tcp`, so this check is bound to Linux and IPv4; without a review gate it is stopped all the same
- Every call can block on subprocesses, the database and HTTP: async callers run them in a thread

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/database_copy.py`](database_copy.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/machine_settings.py`](machine_settings.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspacePreview`](#interface-WorkspacePreview) | class | ×2 | ×3 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:91-102` |
| [`KEY_PREFIX`](#interface-KEY_PREFIX) | constant | ×1 | ×3 |  | `src/lib/workspace_preview.py:80` |
| [`stop_idle`](#interface-stop_idle) | function | ×1 | ×1 | Stop the running previews that are out of use (module docstring); the number stopped. | `src/lib/workspace_preview.py:270-277` |
| [`COPY_PROCESS`](#interface-COPY_PROCESS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:83` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:81` |
| [`LiveState`](#interface-LiveState) | class | ×0 | ×0 | What `state.json` keeps of a workspace's preview besides a task preview's fields. | `src/lib/workspace_preview.py:105-125` |
| [`OPEN_POLL_SECONDS`](#interface-OPEN_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:87` |
| [`OPEN_WAIT_SECONDS`](#interface-OPEN_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:86` |
| [`SOURCE_ROOT`](#interface-SOURCE_ROOT) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:88` |
| [`TCP_ESTABLISHED`](#interface-TCP_ESTABLISHED) | constant | ×0 | ×0 |  | `src/lib/workspace_preview.py:84` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Stop the workspace's preview and drop its database, ports and state; idempotent. | `src/lib/workspace_preview.py:293-295` |
| [`keep`](#interface-keep) | function | ×0 | ×0 | Count a running preview as used now, which starts nothing; its status. | `src/lib/workspace_preview.py:201-209` |
| [`open_for_agent`](#interface-open_for_agent) | function | ×0 | ×0 | Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None. | `src/lib/workspace_preview.py:173-190` |
| [`prepare`](#interface-prepare) | function | ×0 | ×0 | Give the workspace its preview without starting it; one it already has is left as it is. | `src/lib/workspace_preview.py:128-141` |
| [`select`](#interface-select) | function | ×0 | ×0 | Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs. | `src/lib/workspace_preview.py:144-170` |
| [`status`](#interface-status) | function | ×0 | ×0 | The workspace's preview; None when it was never prepared or selected, or was forgotten. | `src/lib/workspace_preview.py:225-236` |
| [`stop`](#interface-stop) | function | ×0 | ×0 | Stop the workspace's preview until it is selected again; its status. | `src/lib/workspace_preview.py:212-222` |

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/lib/workspace_preview.py:91-102` · class · ×2 files · ×3 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

<a id="interface-KEY_PREFIX"></a>

**`KEY_PREFIX`** · `src/lib/workspace_preview.py:80` · constant · ×1 files · ×3 uses

```python
KEY_PREFIX
```

<a id="interface-stop_idle"></a>

**`stop_idle`** · `src/lib/workspace_preview.py:270-277` · function · ×1 files · ×1 uses

```python
def stop_idle() -> int
```

Stop the running previews that are out of use (module docstring); the number stopped.

<a id="interface-COPY_PROCESS"></a>

**`COPY_PROCESS`** · `src/lib/workspace_preview.py:83` · constant · ×0 files · ×0 uses

```python
COPY_PROCESS
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/workspace_preview.py:81` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-LiveState"></a>

**`LiveState`** · `src/lib/workspace_preview.py:105-125` · class · ×0 files · ×0 uses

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

**`OPEN_POLL_SECONDS`** · `src/lib/workspace_preview.py:87` · constant · ×0 files · ×0 uses

```python
OPEN_POLL_SECONDS
```

<a id="interface-OPEN_WAIT_SECONDS"></a>

**`OPEN_WAIT_SECONDS`** · `src/lib/workspace_preview.py:86` · constant · ×0 files · ×0 uses

```python
OPEN_WAIT_SECONDS
```

<a id="interface-SOURCE_ROOT"></a>

**`SOURCE_ROOT`** · `src/lib/workspace_preview.py:88` · constant · ×0 files · ×0 uses

```python
SOURCE_ROOT
```

<a id="interface-TCP_ESTABLISHED"></a>

**`TCP_ESTABLISHED`** · `src/lib/workspace_preview.py:84` · constant · ×0 files · ×0 uses

```python
TCP_ESTABLISHED
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/workspace_preview.py:293-295` · function · ×0 files · ×0 uses

```python
def forget(workspace_id: str) -> None
```

Stop the workspace's preview and drop its database, ports and state; idempotent.

<a id="interface-keep"></a>

**`keep`** · `src/lib/workspace_preview.py:201-209` · function · ×0 files · ×0 uses

```python
def keep(workspace_id: str) -> WorkspacePreview | None
```

Count a running preview as used now, which starts nothing; its status.

<a id="interface-open_for_agent"></a>

**`open_for_agent`** · `src/lib/workspace_preview.py:173-190` · function · ×0 files · ×0 uses

```python
def open_for_agent(workspace_id: str, repo: Path, worktree: Path, url: str) -> str | None
```

Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None.

<a id="interface-prepare"></a>

**`prepare`** · `src/lib/workspace_preview.py:128-141` · function · ×0 files · ×0 uses

```python
def prepare(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Give the workspace its preview without starting it; one it already has is left as it is.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-select"></a>

**`select`** · `src/lib/workspace_preview.py:144-170` · function · ×0 files · ×0 uses

```python
def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None
```

Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

None when *worktree*'s `factory.yaml` has no `preview` section.

<a id="interface-status"></a>

**`status`** · `src/lib/workspace_preview.py:225-236` · function · ×0 files · ×0 uses

```python
def status(workspace_id: str, is_probed: bool = False) -> WorkspacePreview | None
```

The workspace's preview; None when it was never prepared or selected, or was forgotten.

*is_probed* asks a preview that was ready once over HTTP again, instead of trusting its live processes.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_preview.py:212-222` · function · ×0 files · ×0 uses

```python
def stop(workspace_id: str) -> WorkspacePreview | None
```

Stop the workspace's preview until it is selected again; its status.
