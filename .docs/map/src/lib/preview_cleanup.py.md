# `src/lib/preview_cleanup.py`

Background job that stops idle live previews and removes those of finished workspaces, removed tasks and dead reviews

A preview runs a version of the app with its own processes, state directory and, where the repository's preview section asks for one, database: live from a factory workspace (a worktree an agent works in), or from a task's or a reviewed wave's code. Without this job previews would stay behind when their thread is not opened again, their task is removed or the process running their review is killed. A backend that is not itself a preview starts it for its whole lifetime, and it also triggers the more frequent upkeep of the app slots.

Consumes:
- The factory's `workspaces.list` and `tasks.list` answers, the only authority on which workspaces are open and which tasks exist
- Preview state directories and the preview databases on the preview PostgreSQL server
- Private helpers of `factory_preview`, among them its lock: changing them there affects this job

Provides:
- Idle live previews stopped and unused previews dropped at start and every 10 minutes, app slot upkeep every minute

Invariants:
- Candidates are collected before the factory is asked, so a workspace or task made in between is never taken for an ended one
- A failed listing or factory answer aborts the sweep before anything is dropped, reviews included
- Only previews whose workspace, task or wave id is a full UUID are dropped, as test suites use other ids on the same server; stopping idle ones looks at every live preview's state
- A review preview counts as left over by age alone, 12 hours after its start; the preview of a listed task is kept however old or finished the task is

State:
- The two background tasks, in a module list

Facts:
- A review's start is read from its directory's modification time: writing anything directly into that directory later would make it look younger
- Every worker of a backend that is not itself a preview runs the job; overlapping sweeps are harmless because workspaces never reopen and drops take a lock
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
| [`APP_SLOTS_SECONDS`](#interface-APP_SLOTS_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:46` |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:49` |
| [`ListedEntry`](#interface-ListedEntry) | class | ×0 | ×0 | An entry of `workspaces.list` or `tasks.list`, of which only the id matters here. | `src/lib/preview_cleanup.py:52-55` |
| [`ListedTasks`](#interface-ListedTasks) | class | ×0 | ×0 | The factory's `tasks.list` answer: every task there is, finished ones too. | `src/lib/preview_cleanup.py:64-67` |
| [`OpenWorkspaces`](#interface-OpenWorkspaces) | class | ×0 | ×0 | The factory's `workspaces.list` answer; ended workspaces are left out of it. | `src/lib/preview_cleanup.py:58-61` |
| [`REVIEW_MAX_AGE_SECONDS`](#interface-REVIEW_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:48` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:45` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:43` |
| [`start`](#interface-start) | function | ×0 | ×0 | Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/preview_cleanup.py:178-181` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/preview_cleanup.py:184-188` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep. | `src/lib/preview_cleanup.py:70-91` |

<a id="interface-APP_SLOTS_SECONDS"></a>

**`APP_SLOTS_SECONDS`** · `src/lib/preview_cleanup.py:46` · constant · ×0 files · ×0 uses

```python
APP_SLOTS_SECONDS
```

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/preview_cleanup.py:49` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-ListedEntry"></a>

**`ListedEntry`** · `src/lib/preview_cleanup.py:52-55` · class · ×0 files · ×0 uses

```python
class ListedEntry(BaseModel)
```

An entry of `workspaces.list` or `tasks.list`, of which only the id matters here.

<a id="interface-ListedTasks"></a>

**`ListedTasks`** · `src/lib/preview_cleanup.py:64-67` · class · ×0 files · ×0 uses

```python
class ListedTasks(BaseModel)
```

The factory's `tasks.list` answer: every task there is, finished ones too.

<a id="interface-OpenWorkspaces"></a>

**`OpenWorkspaces`** · `src/lib/preview_cleanup.py:58-61` · class · ×0 files · ×0 uses

```python
class OpenWorkspaces(BaseModel)
```

The factory's `workspaces.list` answer; ended workspaces are left out of it.

<a id="interface-REVIEW_MAX_AGE_SECONDS"></a>

**`REVIEW_MAX_AGE_SECONDS`** · `src/lib/preview_cleanup.py:48` · constant · ×0 files · ×0 uses

```python
REVIEW_MAX_AGE_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/preview_cleanup.py:45` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/preview_cleanup.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/preview_cleanup.py:178-181` · function · ×0 files · ×0 uses

```python
def start() -> None
```

Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/preview_cleanup.py:184-188` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/preview_cleanup.py:70-91` · function · ×0 files · ×0 uses

```python
async def sweep() -> int
```

Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep.
