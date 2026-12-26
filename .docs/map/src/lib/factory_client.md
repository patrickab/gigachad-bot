# `src/lib/factory_client`

The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.

The agent factory, which has coding agents build changes in the background, is a package of its own; these modules are how the backend reaches it, used by the factory routes, previews and agent threads. Actions run through its command line tool, while its state files are watched and read directly, and a task's code is read from the repository with git.

## Boundaries

- Of the packages of `src/lib`, imports only from `foundation/`; the allowed imports stand in the root's `pyproject.toml`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`__init__.py`](factory_client/__init__.py.md)                       | ? |
| [`factory_changes.py`](factory_client/factory_changes.py.md)         | Watches the agent factory's state on disk and notifies listeners when it changes, so the interface need not poll. |
| [`factory_cli.py`](factory_client/factory_cli.py.md)                 | The factory core's actions, run by the agent-factory package's `factory` CLI once per call (contract… |
| [`factory_images.py`](factory_client/factory_images.py.md)           | Stores images attached to a factory task or message where the coding agent can open them. |
| [`factory_revert.py`](factory_client/factory_revert.py.md)           | Reverts a merged factory task's commit in its repository, so deleting the task also removes its code. |
| [`factory_supervisors.py`](factory_client/factory_supervisors.py.md) | Which sessions started a factory wave: the app calls them supervisors. |
| [`factory_task_code.py`](factory_client/factory_task_code.py.md)     | Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree. |
| [`factory_workspaces.py`](factory_client/factory_workspaces.py.md)   | Client of the factory's `workspaces.*` actions (contract factory-workspaces): one typed function per action the backend… |
| [`plan_starts.py`](factory_client/plan_starts.py.md)                 | Factory work that was left behind (machine off, process died) goes on without any chat or client open: a background… |
| [`pyproject.toml`](factory_client/pyproject.toml.md)                 | ? |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/previews/`](previews.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×3 | ×3 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_client/factory_cli.py:51-59` |
| [`FactoryPluginMissing`](factory_client/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×3 | ×3 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_client/factory_cli.py:47-48` |
| [`FactoryTaskRef`](factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×3 | ×9 | What locates a task's code. `target` is the branch it merges into, None until the task started. | `src/lib/factory_client/factory_task_code.py:35-42` |
| [`TaskCodeUnavailable`](factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×3 | ×4 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:45-46` |
| [`FactoryBusy`](factory_client/factory_workspaces.py.md#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace: not yet. | `src/lib/factory_client/factory_workspaces.py:51-52` |
| [`LANDABLE_STATES`](factory_client/factory_workspaces.py.md#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:39` |
| [`RecordedConflict`](factory_client/factory_workspaces.py.md#interface-RecordedConflict) | class | ×2 | ×4 | A conflict as the factory records it. | `src/lib/factory_client/factory_workspaces.py:62-68` |
| [`TaskDiff`](factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:67-75` |
| [`UnknownToFactory`](factory_client/factory_workspaces.py.md#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace: it answers `not_found` for all three. | `src/lib/factory_client/factory_workspaces.py:47-48` |
| [`WorkspaceConflict`](factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | class | ×2 | ×6 | The files that conflict with the workspace's target branch. | `src/lib/factory_client/factory_workspaces.py:55-59` |
| [`WorkspaceTargets`](factory_client/factory_workspaces.py.md#interface-WorkspaceTargets) | class | ×2 | ×2 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:136-140` |
| [`task_diff`](factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last. A diff over the limit leaves out whole files. | `src/lib/factory_client/factory_task_code.py:192-208` |
| [`ENDED_STATES`](factory_client/factory_workspaces.py.md#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:34` |
| [`FactoryChanges`](factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_client/factory_changes.py:219-352` |
| [`SYNCABLE_STATES`](factory_client/factory_workspaces.py.md#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:38` |
| [`WORKING_STATES`](factory_client/factory_workspaces.py.md#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:36` |
| [`Workspace`](factory_client/factory_workspaces.py.md#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it. | `src/lib/factory_client/factory_workspaces.py:130-133` |
| [`WorkspaceBase`](factory_client/factory_workspaces.py.md#interface-WorkspaceBase) | class | ×1 | ×1 | A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it. | `src/lib/factory_client/factory_workspaces.py:114-127` |
| [`WorkspaceLanding`](factory_client/factory_workspaces.py.md#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one… | `src/lib/factory_client/factory_workspaces.py:71-83` |
| [`WorkspaceReview`](factory_client/factory_workspaces.py.md#interface-WorkspaceReview) | class | ×1 | ×3 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/factory_client/factory_workspaces.py:86-92` |
| [`export_task_code`](factory_client/factory_task_code.py.md#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_client/factory_task_code.py:211-221` |
| [`factory_home`](factory_client/factory_changes.py.md#interface-factory_home) | function | ×1 | ×1 | The factory's state folder in Pi's agent folder, resolved on every call. | `src/lib/factory_client/factory_changes.py:113-115` |
| [`require_diffable`](factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:120-129` |
| [`supervisor_session_ids`](factory_client/factory_supervisors.py.md#interface-supervisor_session_ids) | function | ×1 | ×1 | The harness session ids that started a wave; empty without a factory. | `src/lib/factory_client/factory_supervisors.py:24-28` |
| [`task_folder`](factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none. | `src/lib/factory_client/factory_task_code.py:88-95` |

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:51-59` · class · ×3 files · ×3 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryPluginMissing`** · `src/lib/factory_client/factory_cli.py:47-48` · class · ×3 files · ×3 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

**`FactoryTaskRef`** · `src/lib/factory_client/factory_task_code.py:35-42` · class · ×3 files · ×9 uses

```python
class FactoryTaskRef
```

What locates a task's code. `target` is the branch it merges into, None until the task started.

**`TaskCodeUnavailable`** · `src/lib/factory_client/factory_task_code.py:45-46` · class · ×3 files · ×4 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:51-52` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace: not yet.

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:39` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

**`RecordedConflict`** · `src/lib/factory_client/factory_workspaces.py:62-68` · class · ×2 files · ×4 uses

```python
class RecordedConflict(WorkspaceConflict)
```

A conflict as the factory records it.

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:67-75` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit.

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:47-48` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace: it answers `not_found` for all three.

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:55-59` · class · ×2 files · ×6 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:136-140` · class · ×2 files · ×2 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:192-208` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last. A diff over the limit leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:34` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:219-352` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:38` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:36` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

**`Workspace`** · `src/lib/factory_client/factory_workspaces.py:130-133` · class · ×1 files · ×2 uses

```python
class Workspace(WorkspaceBase)
```

A workspace as the factory reports it.

**`WorkspaceBase`** · `src/lib/factory_client/factory_workspaces.py:114-127` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(BaseModel)
```

A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it.

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:71-83` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one
what stayed on the branch.

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:86-92` · class · ×1 files · ×3 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

**`export_task_code`** · `src/lib/factory_client/factory_task_code.py:211-221` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:113-115` · function · ×1 files · ×1 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder, resolved on every call.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:120-129` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:24-28` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```

The harness session ids that started a wave; empty without a factory.

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:88-95` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none.
