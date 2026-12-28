# `src/lib/factory_client`

The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.

The agent factory, which has coding agents build changes in the background, is a package of its own; these modules are how the backend reaches it, used by the factory routes, previews and agent threads. They also register the repositories the user mounts with it and regularly have it start due work that was missed.

Actions run through its command line tool (`factory_cli.py`), and answers the backend reads field by field, such as those on workspaces and due plans, are read into models that these modules define. Its state files are watched and read directly, so that the interface need not poll, and a task's code is read from the repository with git.

## Boundaries

- Of the packages of `src/lib`, imports only from `foundation/`; the allowed imports stand in the root's `pyproject.toml`

## Where to change

- Read another field of a factory answer: `src/lib/factory_client/factory_workspaces.py`, `src/lib/factory_client/plan_starts.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                       | Description |
| -------------------------------------------------------------------------- | --- |
| [`__init__.py`](factory_client/__init__.py.md)                             | ? |
| [`factory_agent_sessions.py`](factory_client/factory_agent_sessions.py.md) | Finds the files and engine threads the factory recorded for an agent's session. Reads files: call it in a thread. |
| [`factory_changes.py`](factory_client/factory_changes.py.md)               | Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll |
| [`factory_cli.py`](factory_client/factory_cli.py.md)                       | Runs the agent factory's actions for the backend, one `factory` command process per call. |
| [`factory_images.py`](factory_client/factory_images.py.md)                 | Stores images attached to a factory task or message where the coding agent can open them. |
| [`factory_revert.py`](factory_client/factory_revert.py.md)                 | Reverts a merged factory task's commit in its repository, so deleting the task also removes its code. |
| [`factory_supervisors.py`](factory_client/factory_supervisors.py.md)       | Finds which sessions started a factory wave or have a factory scout or explainer working for them |
| [`factory_task_code.py`](factory_client/factory_task_code.py.md)           | Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree. |
| [`factory_workspaces.py`](factory_client/factory_workspaces.py.md)         | The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release |
| [`mounted_repositories.py`](factory_client/mounted_repositories.py.md)     | Registers the git repositories the user mounted with the factory, so that their setup form and board work at once. |
| [`plan_starts.py`](factory_client/plan_starts.py.md)                       | Background sweep that lets the factory resume missed work: due plans and finding explainers. |
| [`pyproject.toml`](factory_client/pyproject.toml.md)                       | ? |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)

## Imported by

- [`perf/`](../../perf.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/previews/`](previews.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×5 | ×5 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:29-39` |
| [`FactoryCliMissing`](factory_client/factory_cli.py.md#interface-FactoryCliMissing) | class | ×5 | ×5 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:25-26` |
| [`FactoryTaskRef`](factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×3 | ×9 | What locates a task's code. | `src/lib/factory_client/factory_task_code.py:22-29` |
| [`TaskCodeUnavailable`](factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×3 | ×4 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:32-33` |
| [`WorkspaceConflict`](factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | class | ×3 | ×7 | The files that conflict with the workspace's target branch. | `src/lib/factory_client/factory_workspaces.py:49-53` |
| [`DiffStart`](factory_client/factory_task_code.py.md#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`FactoryBusy`](factory_client/factory_workspaces.py.md#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace. | `src/lib/factory_client/factory_workspaces.py:45-46` |
| [`LANDABLE_STATES`](factory_client/factory_workspaces.py.md#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:24` |
| [`RecordedConflict`](factory_client/factory_workspaces.py.md#interface-RecordedConflict) | class | ×2 | ×4 | A conflict as the factory records it. | `src/lib/factory_client/factory_workspaces.py:56-62` |
| [`TaskDiff`](factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:56-64` |
| [`UnknownToFactory`](factory_client/factory_workspaces.py.md#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace. | `src/lib/factory_client/factory_workspaces.py:37-38` |
| [`WorkspaceReview`](factory_client/factory_workspaces.py.md#interface-WorkspaceReview) | class | ×2 | ×6 | The workspace's review; `has_brief` when it was given the agent's brief. | `src/lib/factory_client/factory_workspaces.py:78-84` |
| [`WorkspaceTargets`](factory_client/factory_workspaces.py.md#interface-WorkspaceTargets) | class | ×2 | ×3 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:161-171` |
| [`factory_home`](factory_client/factory_changes.py.md#interface-factory_home) | function | ×2 | ×3 | The factory's state folder in Pi's agent folder. | `src/lib/factory_client/factory_changes.py:110-112` |
| [`task_diff`](factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files. | `src/lib/factory_client/factory_task_code.py:183-199` |
| [`ENDED_STATES`](factory_client/factory_workspaces.py.md#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:20` |
| [`FactoryChanges`](factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | One watch of the factory's state for all listeners, running while there is one. | `src/lib/factory_client/factory_changes.py:265-386` |
| [`GateProgress`](factory_client/factory_workspaces.py.md#interface-GateProgress) | class | ×1 | ×1 | How far the gates of a landing or full run are. | `src/lib/factory_client/factory_workspaces.py:116-134` |
| [`NoWorktreeHere`](factory_client/factory_workspaces.py.md#interface-NoWorktreeHere) | class | ×1 | ×2 | The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`. | `src/lib/factory_client/factory_workspaces.py:41-42` |
| [`SYNCABLE_STATES`](factory_client/factory_workspaces.py.md#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:23` |
| [`Topics`](factory_client/factory_changes.py.md#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`WORKING_STATES`](factory_client/factory_workspaces.py.md#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:21` |
| [`Workspace`](factory_client/factory_workspaces.py.md#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it. | `src/lib/factory_client/factory_workspaces.py:155-158` |
| [`WorkspaceBase`](factory_client/factory_workspaces.py.md#interface-WorkspaceBase) | class | ×1 | ×1 | What every model of a workspace shares; `path` is None once it is released. | `src/lib/factory_client/factory_workspaces.py:137-152` |
| [`WorkspaceLanding`](factory_client/factory_workspaces.py.md#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing; `detail` of a successful one says what stayed on the branch. | `src/lib/factory_client/factory_workspaces.py:65-75` |
| [`export_task_code`](factory_client/factory_task_code.py.md#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_client/factory_task_code.py:202-212` |
| [`factory_actions`](factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:88-93` |
| [`factory_call`](factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:42-50` |
| [`require_diffable`](factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:109-118` |
| [`sessions_with_subagents`](factory_client/factory_supervisors.py.md#interface-sessions_with_subagents) | function | ×1 | ×1 | The sessions a scout or explainer works for now, not counting those that work for waves, tasks and plans. | `src/lib/factory_client/factory_supervisors.py:21-24` |
| [`supervisor_session_ids`](factory_client/factory_supervisors.py.md#interface-supervisor_session_ids) | function | ×1 | ×1 |  | `src/lib/factory_client/factory_supervisors.py:15-18` |
| [`task_folder`](factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now: its worktree, or the repository's checkout once it merged. | `src/lib/factory_client/factory_task_code.py:77-84` |

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:29-39` · class · ×5 files · ×5 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:25-26` · class · ×5 files · ×5 uses

```python
class FactoryCliMissing(RuntimeError)
```

No factory CLI could be started.

**`FactoryTaskRef`** · `src/lib/factory_client/factory_task_code.py:22-29` · class · ×3 files · ×9 uses

```python
class FactoryTaskRef
```

What locates a task's code.

**`TaskCodeUnavailable`** · `src/lib/factory_client/factory_task_code.py:32-33` · class · ×3 files · ×4 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:49-53` · class · ×3 files · ×7 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:45-46` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace.

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:24` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

**`RecordedConflict`** · `src/lib/factory_client/factory_workspaces.py:56-62` · class · ×2 files · ×4 uses

```python
class RecordedConflict(WorkspaceConflict)
```

A conflict as the factory records it.

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:56-64` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit.

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:37-38` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace.

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:78-84` · class · ×2 files · ×6 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review; `has_brief` when it was given the agent's brief.

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:161-171` · class · ×2 files · ×3 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

`no_worktree` says why a session gets none: no committed `factory.yaml`, or one with `worktree: false`.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:110-112` · function · ×2 files · ×3 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:183-199` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:20` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:265-386` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

One watch of the factory's state for all listeners, running while there is one.

Changes within `window_seconds` are one notice. Without given roots it watches the machine's factory and memory store.

**`GateProgress`** · `src/lib/factory_client/factory_workspaces.py:116-134` · class · ×1 files · ×1 uses

```python
class GateProgress(BaseModel)
```

How far the gates of a landing or full run are.

- `gates`: all of them as command lines, in the order they run; the first `finished` ones are done
- `started_at`: when the next one started, None while it waits
- `usual_ms`: how long each usually takes, None when unknown
- `took_ms`: how long each finished one took, None when unknown
- `status`: what the landing does while no gate runs

**`NoWorktreeHere`** · `src/lib/factory_client/factory_workspaces.py:41-42` · class · ×1 files · ×2 uses

```python
class NoWorktreeHere(FactoryCallError)
```

The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`.

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:23` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:21` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

**`Workspace`** · `src/lib/factory_client/factory_workspaces.py:155-158` · class · ×1 files · ×2 uses

```python
class Workspace(WorkspaceBase)
```

A workspace as the factory reports it.

**`WorkspaceBase`** · `src/lib/factory_client/factory_workspaces.py:137-152` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(BaseModel)
```

What every model of a workspace shares; `path` is None once it is released.

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:65-75` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing; `detail` of a successful one says what stayed on the branch.

**`export_task_code`** · `src/lib/factory_client/factory_task_code.py:202-212` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:88-93` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:42-50` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:109-118` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`sessions_with_subagents`** · `src/lib/factory_client/factory_supervisors.py:21-24` · function · ×1 files · ×1 uses

```python
def sessions_with_subagents() -> set[str]
```

The sessions a scout or explainer works for now, not counting those that work for waves, tasks and plans.

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:15-18` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:77-84` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now: its worktree, or the repository's checkout once it merged.
