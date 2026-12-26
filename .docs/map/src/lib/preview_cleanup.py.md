# `src/lib/preview_cleanup.py`

Background job that stops idle live previews and removes those of finished workspaces, removed tasks and old age

A preview runs a version of the app with its own processes, state directory and, where the repository's preview section asks for one, database: live from a factory workspace (a worktree an agent works in), or from a task's or a reviewed wave's code. Without this job previews would stay behind when their thread is not opened again, their task is removed, their pane is closed without Stop or the process running their review is killed. A backend that is not itself a preview starts it for its whole lifetime, and it also triggers the more frequent upkeep of the app slots.

Consumes:
- The factory's open workspaces, through `lib.factory_workspaces`, and its `tasks.list` answer (with `all: true`), the only authority on which workspaces are open and which tasks exist
- Preview state directories, databases and the per-preview lock of `lib.preview_runtime`, which also names and finds the databases

Provides:
- Idle live previews stopped and unused previews dropped at start and every 10 minutes, app slot upkeep every minute

Invariants:
- Candidates are collected before the factory is asked, so a workspace or task made in between is never taken for an ended one
- A failed listing or factory answer, one workspace of an unknown shape or one id that is no UUID aborts the sweep before anything is dropped, overaged previews included
- Only previews whose workspace, task or wave id is a full UUID are dropped, as test suites use other ids on the same server; stopping idle ones looks at every live preview's state
- A task or review preview is dropped 12 hours after its start even if it is in use; a task preview of a removed task is dropped at once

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
- [`src/lib/background.py`](background.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/preview_runtime.py`](preview_runtime.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`APP_SLOTS_SECONDS`](#interface-APP_SLOTS_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:46` |
| [`ListedTask`](#interface-ListedTask) | class | ×0 | ×0 | An entry of `tasks.list`, of which only the id matters here. | `src/lib/preview_cleanup.py:51-54` |
| [`ListedTasks`](#interface-ListedTasks) | class | ×0 | ×0 | The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones. | `src/lib/preview_cleanup.py:57-60` |
| [`PREVIEW_MAX_AGE_SECONDS`](#interface-PREVIEW_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:48` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:45` |
| [`clean_up_forever`](#interface-clean_up_forever) | function | ×0 | ×0 |  | `src/lib/preview_cleanup.py:154-155` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:43` |
| [`maintain_app_slots_forever`](#interface-maintain_app_slots_forever) | function | ×0 | ×0 |  | `src/lib/preview_cleanup.py:163-164` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep. | `src/lib/preview_cleanup.py:63-88` |

<a id="interface-APP_SLOTS_SECONDS"></a>

**`APP_SLOTS_SECONDS`** · `src/lib/preview_cleanup.py:46` · constant · ×0 files · ×0 uses

```python
APP_SLOTS_SECONDS
```

<a id="interface-ListedTask"></a>

**`ListedTask`** · `src/lib/preview_cleanup.py:51-54` · class · ×0 files · ×0 uses

```python
class ListedTask(BaseModel)
```

An entry of `tasks.list`, of which only the id matters here.

<a id="interface-ListedTasks"></a>

**`ListedTasks`** · `src/lib/preview_cleanup.py:57-60` · class · ×0 files · ×0 uses

```python
class ListedTasks(BaseModel)
```

The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones.

<a id="interface-PREVIEW_MAX_AGE_SECONDS"></a>

**`PREVIEW_MAX_AGE_SECONDS`** · `src/lib/preview_cleanup.py:48` · constant · ×0 files · ×0 uses

```python
PREVIEW_MAX_AGE_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/preview_cleanup.py:45` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-clean_up_forever"></a>

**`clean_up_forever`** · `src/lib/preview_cleanup.py:154-155` · function · ×0 files · ×0 uses

```python
async def clean_up_forever() -> None
```

<a id="interface-log"></a>

**`log`** · `src/lib/preview_cleanup.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-maintain_app_slots_forever"></a>

**`maintain_app_slots_forever`** · `src/lib/preview_cleanup.py:163-164` · function · ×0 files · ×0 uses

```python
async def maintain_app_slots_forever() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/preview_cleanup.py:63-88` · function · ×0 files · ×0 uses

```python
async def sweep() -> int
```

Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep.
