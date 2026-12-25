# `src/lib/preview_cleanup.py`

Background job that stops idle live previews and removes those of finished workspaces, removed tasks and old age

A preview runs a version of the app with its own processes, state directory and, where the repository's preview section asks for one, database: live from a factory workspace (a worktree an agent works in), or from a task's or a reviewed wave's code. Without this job previews would stay behind when their thread is not opened again, their task is removed, their pane is closed without Stop or the process running their review is killed. A backend that is not itself a preview starts it for its whole lifetime, and it also triggers the more frequent upkeep of the app slots.

Consumes:
- The factory's `workspaces.list` and `tasks.list` (with `all: true`) answers, the only authority on which workspaces are open and which tasks exist
- Preview state directories and the preview databases on the preview PostgreSQL server
- Private helpers of `factory_preview`, among them the per-preview lock: changing them there affects this job

Provides:
- Idle live previews stopped and unused previews dropped at start and every 10 minutes, app slot upkeep every minute

Invariants:
- Candidates are collected before the factory is asked, so a workspace or task made in between is never taken for an ended one
- A failed listing or factory answer aborts the sweep before anything is dropped, overaged previews included
- Only previews whose workspace, task or wave id is a full UUID are dropped, as test suites use other ids on the same server; stopping idle ones looks at every live preview's state
- A task or review preview is dropped 12 hours after its start even if it is in use; a task preview of a removed task is dropped at once

State:
- The two background tasks, in a module list

Facts:
- `tasks.list` without `all: true` answers only unfinished and recently ended tasks, so older tasks would be taken for removed
- A preview's start is read from its state directory's modification time: writing anything directly into that directory later would make it look younger
- Age is checked after the factory answered, so a preview started again during the calls is kept; a directory gone by then counts as not overaged
- Every worker of a backend that is not itself a preview runs the job; overlapping sweeps are harmless because workspaces never reopen and drops take the preview's lock
- A preview started between the two locked steps of a drop (ending it by its state, then removing what no state named) is left alone, as only its state names the processes to end
- One preview that cannot be dropped is logged and left for the next sweep
- Leftover databases are dropped with `FORCE`, which disconnects their users

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/app_slots.py`](app_slots.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`APP_SLOTS_SECONDS`](#interface-APP_SLOTS_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:47` |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:50` |
| [`ListedEntry`](#interface-ListedEntry) | class | ×0 | ×0 | An entry of `workspaces.list` or `tasks.list`, of which only the id matters here. | `src/lib/preview_cleanup.py:53-56` |
| [`ListedTasks`](#interface-ListedTasks) | class | ×0 | ×0 | The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones. | `src/lib/preview_cleanup.py:65-68` |
| [`OpenWorkspaces`](#interface-OpenWorkspaces) | class | ×0 | ×0 | The factory's `workspaces.list` answer; ended workspaces are left out of it. | `src/lib/preview_cleanup.py:59-62` |
| [`PREVIEW_MAX_AGE_SECONDS`](#interface-PREVIEW_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:49` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:46` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:44` |
| [`start`](#interface-start) | function | ×0 | ×0 | Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/preview_cleanup.py:188-191` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/preview_cleanup.py:194-198` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep. | `src/lib/preview_cleanup.py:71-94` |

<a id="interface-APP_SLOTS_SECONDS"></a>

**`APP_SLOTS_SECONDS`** · `src/lib/preview_cleanup.py:47` · constant · ×0 files · ×0 uses

```python
APP_SLOTS_SECONDS
```

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/preview_cleanup.py:50` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-ListedEntry"></a>

**`ListedEntry`** · `src/lib/preview_cleanup.py:53-56` · class · ×0 files · ×0 uses

```python
class ListedEntry(BaseModel)
```

An entry of `workspaces.list` or `tasks.list`, of which only the id matters here.

<a id="interface-ListedTasks"></a>

**`ListedTasks`** · `src/lib/preview_cleanup.py:65-68` · class · ×0 files · ×0 uses

```python
class ListedTasks(BaseModel)
```

The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones.

<a id="interface-OpenWorkspaces"></a>

**`OpenWorkspaces`** · `src/lib/preview_cleanup.py:59-62` · class · ×0 files · ×0 uses

```python
class OpenWorkspaces(BaseModel)
```

The factory's `workspaces.list` answer; ended workspaces are left out of it.

<a id="interface-PREVIEW_MAX_AGE_SECONDS"></a>

**`PREVIEW_MAX_AGE_SECONDS`** · `src/lib/preview_cleanup.py:49` · constant · ×0 files · ×0 uses

```python
PREVIEW_MAX_AGE_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/preview_cleanup.py:46` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/preview_cleanup.py:44` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/preview_cleanup.py:188-191` · function · ×0 files · ×0 uses

```python
def start() -> None
```

Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/preview_cleanup.py:194-198` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/preview_cleanup.py:71-94` · function · ×0 files · ×0 uses

```python
async def sweep() -> int
```

Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep.
