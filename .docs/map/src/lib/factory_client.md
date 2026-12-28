# `src/lib/factory_client`

The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.

The agent factory, which has coding agents build changes in the background, is a package of its own; these modules are how the backend reaches it, used by the factory routes, previews and agent threads. They also register the repositories the user mounts with it and regularly have it start due work that was missed.

Actions run through its command line tool (`factory_cli.py`), and answers the backend reads field by field are checked against models generated from the schemas of the factory's answers and of what its agents hand over, such as review findings (`generated_models.py`), so that an answer of another shape is refused. Its state files are watched and read directly, so that the interface need not poll, and a task's code is read from the repository with git.

## Boundaries

- Of the packages of `src/lib`, imports only from `foundation/`; the allowed imports stand in the root's `pyproject.toml`
- `generated_models.py` is written by `scripts/sync-factory-answers.sh` and never edited by hand

## Where to change

- Read another field of a factory answer: change the schema in the factory's `answer-schemas.ts` (for what an agent hands over, in `agents/contracts/`) and regenerate, then the code that reads it: `src/lib/factory_client/factory_cli.py`, `src/lib/factory_client/generated_models.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                       | Description |
| -------------------------------------------------------------------------- | --- |
| [`__init__.py`](factory_client/__init__.py.md)                             | ? |
| [`factory_agent_sessions.py`](factory_client/factory_agent_sessions.py.md) | Where the factory records an agent's session: its own file and the engine threads it ran as. |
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
| [`FactoryCallError`](factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×5 | ×5 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_client/factory_cli.py:53-61` |
| [`FactoryPluginMissing`](factory_client/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×5 | ×5 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_client/factory_cli.py:49-50` |
| [`FactoryTaskRef`](factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×3 | ×9 | What locates a task's code. `target` is the branch it merges into, None until the task started. | `src/lib/factory_client/factory_task_code.py:35-42` |
| [`TaskCodeUnavailable`](factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×3 | ×4 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:45-46` |
| [`WorkspaceConflict`](factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | class | ×3 | ×7 | The files that conflict with the workspace's target branch. | `src/lib/factory_client/factory_workspaces.py:69-73` |
| [`DiffStart`](factory_client/factory_task_code.py.md#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`FactoryBusy`](factory_client/factory_workspaces.py.md#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace: not yet. | `src/lib/factory_client/factory_workspaces.py:65-66` |
| [`LANDABLE_STATES`](factory_client/factory_workspaces.py.md#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:45` |
| [`RecordedConflict`](factory_client/factory_workspaces.py.md#interface-RecordedConflict) | class | ×2 | ×4 | A conflict as the factory records it. | `src/lib/factory_client/factory_workspaces.py:76-82` |
| [`TaskDiff`](factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:69-77` |
| [`UnknownToFactory`](factory_client/factory_workspaces.py.md#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace: it answers `not_found` for all three. | `src/lib/factory_client/factory_workspaces.py:57-58` |
| [`WorkspaceReview`](factory_client/factory_workspaces.py.md#interface-WorkspaceReview) | class | ×2 | ×6 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/factory_client/factory_workspaces.py:100-108` |
| [`WorkspaceTargets`](factory_client/factory_workspaces.py.md#interface-WorkspaceTargets) | class | ×2 | ×3 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:185-195` |
| [`factory_home`](factory_client/factory_changes.py.md#interface-factory_home) | function | ×2 | ×3 | The factory's state folder in Pi's agent folder, resolved on every call. | `src/lib/factory_client/factory_changes.py:151-153` |
| [`task_diff`](factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last. A diff over the limit leaves out whole files. | `src/lib/factory_client/factory_task_code.py:196-212` |
| [`ENDED_STATES`](factory_client/factory_workspaces.py.md#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:40` |
| [`FactoryChanges`](factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_client/factory_changes.py:308-429` |
| [`GateProgress`](factory_client/factory_workspaces.py.md#interface-GateProgress) | class | ×1 | ×1 | How far the gates of a landing or full run are. | `src/lib/factory_client/factory_workspaces.py:140-158` |
| [`NoWorktreeHere`](factory_client/factory_workspaces.py.md#interface-NoWorktreeHere) | class | ×1 | ×2 | The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`. | `src/lib/factory_client/factory_workspaces.py:61-62` |
| [`SYNCABLE_STATES`](factory_client/factory_workspaces.py.md#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:44` |
| [`Topics`](factory_client/factory_changes.py.md#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`WORKING_STATES`](factory_client/factory_workspaces.py.md#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:42` |
| [`Workspace`](factory_client/factory_workspaces.py.md#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it. | `src/lib/factory_client/factory_workspaces.py:179-182` |
| [`WorkspaceBase`](factory_client/factory_workspaces.py.md#interface-WorkspaceBase) | class | ×1 | ×1 | A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it. | `src/lib/factory_client/factory_workspaces.py:161-176` |
| [`WorkspaceLanding`](factory_client/factory_workspaces.py.md#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one… | `src/lib/factory_client/factory_workspaces.py:85-97` |
| [`export_task_code`](factory_client/factory_task_code.py.md#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_client/factory_task_code.py:215-225` |
| [`factory_actions`](factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:113-118` |
| [`factory_call`](factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one. | `src/lib/factory_client/factory_cli.py:64-72` |
| [`require_diffable`](factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:122-131` |
| [`sessions_with_subagents`](factory_client/factory_supervisors.py.md#interface-sessions_with_subagents) | function | ×1 | ×1 | The harness session ids a scout or explainer works for now; those of waves, tasks and plans are not theirs. | `src/lib/factory_client/factory_supervisors.py:31-34` |
| [`supervisor_session_ids`](factory_client/factory_supervisors.py.md#interface-supervisor_session_ids) | function | ×1 | ×1 | The harness session ids that started a wave; empty without a factory. | `src/lib/factory_client/factory_supervisors.py:24-28` |
| [`task_folder`](factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none. | `src/lib/factory_client/factory_task_code.py:90-97` |

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:53-61` · class · ×5 files · ×5 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryPluginMissing`** · `src/lib/factory_client/factory_cli.py:49-50` · class · ×5 files · ×5 uses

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

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:69-73` · class · ×3 files · ×7 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:65-66` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace: not yet.

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:45` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

**`RecordedConflict`** · `src/lib/factory_client/factory_workspaces.py:76-82` · class · ×2 files · ×4 uses

```python
class RecordedConflict(WorkspaceConflict)
```

A conflict as the factory records it.

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:69-77` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit.

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:57-58` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace: it answers `not_found` for all three.

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:100-108` · class · ×2 files · ×6 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:185-195` · class · ×2 files · ×3 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

`no_worktree` says why a session gets none: no committed `factory.yaml`, or one with `worktree: false`.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:151-153` · function · ×2 files · ×3 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder, resolved on every call.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:196-212` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last. A diff over the limit leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:40` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:308-429` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

**`GateProgress`** · `src/lib/factory_client/factory_workspaces.py:140-158` · class · ×1 files · ×1 uses

```python
class GateProgress(BaseModel)
```

How far the gates of a landing or full run are.

- `gates`: all of them as command lines, in the order they run; the first `finished` ones are done
- `started_at`: when the next one started, None while it waits
- `usual_ms`: how long each usually takes, None when unknown
- `took_ms`: how long each finished one took, None when unknown
- `status`: what the landing does while no gate runs

**`NoWorktreeHere`** · `src/lib/factory_client/factory_workspaces.py:61-62` · class · ×1 files · ×2 uses

```python
class NoWorktreeHere(FactoryCallError)
```

The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`.

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:44` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:42` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

**`Workspace`** · `src/lib/factory_client/factory_workspaces.py:179-182` · class · ×1 files · ×2 uses

```python
class Workspace(WorkspaceBase)
```

A workspace as the factory reports it.

**`WorkspaceBase`** · `src/lib/factory_client/factory_workspaces.py:161-176` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(BaseModel)
```

A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it.

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:85-97` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one
what stayed on the branch.

**`export_task_code`** · `src/lib/factory_client/factory_task_code.py:215-225` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:113-118` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:64-72` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:122-131` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`sessions_with_subagents`** · `src/lib/factory_client/factory_supervisors.py:31-34` · function · ×1 files · ×1 uses

```python
def sessions_with_subagents() -> set[str]
```

The harness session ids a scout or explainer works for now; those of waves, tasks and plans are not theirs.

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:24-28` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```

The harness session ids that started a wave; empty without a factory.

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:90-97` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none.
