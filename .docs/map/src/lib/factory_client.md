# `src/lib/factory_client`

The backend's client of the agent factory: calls its actions, watches its state and reads a task's code.

The agent factory, which has coding agents build changes in the background, is a package of its own; these modules are how the backend reaches it, used by the factory routes, previews and agent threads. They also register the repositories the user mounts with it and regularly have it start due work that was missed.

Actions run through its command line tool (`factory_cli.py`), and answers the backend reads field by field, such as those on workspaces and due plans, are read into models generated from the factory's own schemas (`generated_models.py`), some of which these modules extend. Its state files are watched and read directly, so that the interface need not poll, and a task's code is read from the repository with git.

## Boundaries

- Of the packages of `src/lib`, imports only from `foundation/`; the allowed imports stand in the root's `pyproject.toml`

## Where to change

- Read another field of a factory answer: `src/lib/factory_client/factory_workspaces.py`, `src/lib/factory_client/plan_starts.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                       | Description |
| -------------------------------------------------------------------------- | --- |
| [`__init__.py`](factory_client/__init__.py.md)                             | Empty file that marks the agent factory client folder as a Python package. |
| [`factory_agent_sessions.py`](factory_client/factory_agent_sessions.py.md) | Looks up which session file and engine threads the agent factory recorded for one of its agents' sessions. |
| [`factory_changes.py`](factory_client/factory_changes.py.md)               | Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll |
| [`factory_cli.py`](factory_client/factory_cli.py.md)                       | Runs the agent factory's actions for the backend, one `factory` command process per call. |
| [`factory_images.py`](factory_client/factory_images.py.md)                 | Stores images attached to a factory task or message where the coding agent can open them. |
| [`factory_revert.py`](factory_client/factory_revert.py.md)                 | Reverts a merged factory task's commit in its repository, so deleting the task also removes its code. |
| [`factory_supervisors.py`](factory_client/factory_supervisors.py.md)       | Finds which sessions started a factory wave or have a factory scout or explainer working for them |
| [`factory_task_code.py`](factory_client/factory_task_code.py.md)           | Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree. |
| [`factory_workspaces.py`](factory_client/factory_workspaces.py.md)         | The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release |
| [`generated_models.py`](factory_client/generated_models.py.md)             | Generated Python models of what the agent factory answers and its agents hand over. |
| [`mounted_repositories.py`](factory_client/mounted_repositories.py.md)     | Registers the git repositories behind the user's mounted folders with the agent factory. |
| [`plan_starts.py`](factory_client/plan_starts.py.md)                       | Background sweep that lets the factory resume missed work: due plans and finding explainers. |
| [`pyproject.toml`](factory_client/pyproject.toml.md)                       | Package manifest of the backend's agent factory client, naming the packages it depends on. |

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
| [`FactoryCallError`](factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×5 | ×5 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:28-38` |
| [`FactoryCliMissing`](factory_client/factory_cli.py.md#interface-FactoryCliMissing) | class | ×5 | ×6 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:24-25` |
| [`FactoryTaskRef`](factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×3 | ×9 | What locates a task's code. | `src/lib/factory_client/factory_task_code.py:22-29` |
| [`TaskCodeUnavailable`](factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×3 | ×4 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:32-33` |
| [`WorkspaceConflict`](factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | class | ×3 | ×7 | The files that conflict with the workspace's target branch, as the browser gets them. | `src/lib/factory_client/factory_workspaces.py:91-95` |
| [`WorkspaceReview`](factory_client/factory_workspaces.py.md#interface-WorkspaceReview) | class | ×3 | ×9 | The workspace's review: running, or done with its verdict and findings. | `src/lib/factory_client/factory_workspaces.py:141-173` |
| [`DiffStart`](factory_client/factory_task_code.py.md#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`FactoryBusy`](factory_client/factory_workspaces.py.md#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace. | `src/lib/factory_client/factory_workspaces.py:87-88` |
| [`FindingAnswer`](factory_client/generated_models.py.md#interface-FindingAnswer) | class | ×2 | ×5 |  | `src/lib/factory_client/generated_models.py:284-290` |
| [`FindingRuling`](factory_client/generated_models.py.md#interface-FindingRuling) | class | ×2 | ×2 |  | `src/lib/factory_client/generated_models.py:300-306` |
| [`FindingTranslation`](factory_client/generated_models.py.md#interface-FindingTranslation) | class | ×2 | ×6 |  | `src/lib/factory_client/generated_models.py:331-335` |
| [`LANDABLE_STATES`](factory_client/factory_workspaces.py.md#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:42` |
| [`RecordedConflict`](factory_client/generated_models.py.md#interface-RecordedConflict) | class | ×2 | ×4 |  | `src/lib/factory_client/generated_models.py:28-34` |
| [`TaskDiff`](factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:56-64` |
| [`UnknownToFactory`](factory_client/factory_workspaces.py.md#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace. | `src/lib/factory_client/factory_workspaces.py:75-76` |
| [`WorkspaceFinding`](factory_client/factory_workspaces.py.md#interface-WorkspaceFinding) | class | ×2 | ×14 | A finding of a workspace's review; `file` is empty when an older factory's line named none. | `src/lib/factory_client/factory_workspaces.py:117-138` |
| [`WorkspaceLanding`](factory_client/factory_workspaces.py.md#interface-WorkspaceLanding) | class | ×2 | ×3 | The outcome of the workspace's last landing as one flat object; `detail` of a successful one says what stayed on the… | `src/lib/factory_client/factory_workspaces.py:98-114` |
| [`WorkspaceTargets`](factory_client/generated_models.py.md#interface-WorkspaceTargets) | class | ×2 | ×3 | The branches a workspace can fork from and land on; `current` is the one it takes when none is named. | `src/lib/factory_client/generated_models.py:16-22` |
| [`task_diff`](factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files. | `src/lib/factory_client/factory_task_code.py:183-199` |
| [`ENDED_STATES`](factory_client/factory_workspaces.py.md#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:38` |
| [`FactoryChanges`](factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | One watch of the factory's state for all listeners, running while there is one. | `src/lib/factory_client/factory_changes.py:265-386` |
| [`FindingToSettle`](factory_client/generated_models.py.md#interface-FindingToSettle) | class | ×1 | ×3 | One earlier finding as a review is given it. | `src/lib/factory_client/generated_models.py:309-319` |
| [`GateProgress`](factory_client/generated_models.py.md#interface-GateProgress) | class | ×1 | ×1 | How far the gates of a landing or full run are. | `src/lib/factory_client/generated_models.py:191-206` |
| [`ListedDecision`](factory_client/generated_models.py.md#interface-ListedDecision) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:274-277` |
| [`ListedDecisions`](factory_client/generated_models.py.md#interface-ListedDecisions) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:280-281` |
| [`ListedTasks`](factory_client/generated_models.py.md#interface-ListedTasks) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:231-232` |
| [`NoWorktreeHere`](factory_client/factory_workspaces.py.md#interface-NoWorktreeHere) | class | ×1 | ×2 | The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`. | `src/lib/factory_client/factory_workspaces.py:79-80` |
| [`RemovedTask`](factory_client/generated_models.py.md#interface-RemovedTask) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:258-260` |
| [`Ruling`](factory_client/generated_models.py.md#interface-Ruling) | class | ×1 | ×3 |  | `src/lib/factory_client/generated_models.py:293-297` |
| [`SEVERITIES`](factory_client/factory_workspaces.py.md#interface-SEVERITIES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:53` |
| [`SYNCABLE_STATES`](factory_client/factory_workspaces.py.md#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:41` |
| [`TaskDiffBase`](factory_client/generated_models.py.md#interface-TaskDiffBase) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:253-255` |
| [`TaskLocation`](factory_client/generated_models.py.md#interface-TaskLocation) | class | ×1 | ×2 | Where a task's code is, of the answer of `tasks.get`. | `src/lib/factory_client/generated_models.py:240-250` |
| [`Topics`](factory_client/factory_changes.py.md#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`TranslatedFinding`](factory_client/generated_models.py.md#interface-TranslatedFinding) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:322-328` |
| [`UnrelatedHistory`](factory_client/factory_workspaces.py.md#interface-UnrelatedHistory) | class | ×1 | ×1 | The workspace's branch shares no commit with its target, whose history was rewritten; the message says how to move it. | `src/lib/factory_client/factory_workspaces.py:83-84` |
| [`WORKING_STATES`](factory_client/factory_workspaces.py.md#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:39` |
| [`Workspace`](factory_client/generated_models.py.md#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it, without what only its other clients read. | `src/lib/factory_client/generated_models.py:148-171` |
| [`WorkspaceBase`](factory_client/generated_models.py.md#interface-WorkspaceBase) | class | ×1 | ×1 | What a workspace of the factory and one shown in the browser have in common. | `src/lib/factory_client/generated_models.py:126-145` |
| [`WorkspaceTargets`](factory_client/generated_models.py.md#interface-WorkspaceTargets) | re-export | ×1 | ×1 | from src/lib/factory_client/generated_models.py | `src/lib/factory_client/factory_workspaces.py:34` |
| [`export_task_code`](factory_client/factory_task_code.py.md#interface-export_task_code) | function | ×1 | ×1 | Write the files of the task's head into *destination*, which must not exist yet. | `src/lib/factory_client/factory_task_code.py:202-212` |
| [`factory_actions`](factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:95-100` |
| [`factory_call`](factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:41-49` |
| [`factory_home`](factory_client/factory_changes.py.md#interface-factory_home) | function | ×1 | ×2 | The factory's state folder in Pi's agent folder. | `src/lib/factory_client/factory_changes.py:110-112` |
| [`is_rejecting`](factory_client/factory_workspaces.py.md#interface-is_rejecting) | function | ×1 | ×1 | Whether a finding of *severity* rejects the work; only the lowest does not. | `src/lib/factory_client/factory_workspaces.py:70-72` |
| [`require_diffable`](factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:109-118` |
| [`sessions_with_subagents`](factory_client/factory_supervisors.py.md#interface-sessions_with_subagents) | function | ×1 | ×1 | The sessions a scout or explainer works for now, not counting those that work for waves, tasks and plans. | `src/lib/factory_client/factory_supervisors.py:25-28` |
| [`supervisor_session_ids`](factory_client/factory_supervisors.py.md#interface-supervisor_session_ids) | function | ×1 | ×1 |  | `src/lib/factory_client/factory_supervisors.py:19-22` |
| [`task_folder`](factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now: its worktree, or the repository's checkout once it merged. | `src/lib/factory_client/factory_task_code.py:77-84` |

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:28-38` · class · ×5 files · ×5 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:24-25` · class · ×5 files · ×6 uses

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

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:91-95` · class · ×3 files · ×7 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch, as the browser gets them.

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:141-173` · class · ×3 files · ×9 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings.

- `failure`: why a done review failed; nothing was judged then, so it has no verdict and no findings
- `has_brief`: the agent's brief went with it

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:87-88` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace.

**`FindingAnswer`** · `src/lib/factory_client/generated_models.py:284-290` · class · ×2 files · ×5 uses

```python
class FindingAnswer(AnswerModel)
```

**`FindingRuling`** · `src/lib/factory_client/generated_models.py:300-306` · class · ×2 files · ×2 uses

```python
class FindingRuling(AnswerModel)
```

**`FindingTranslation`** · `src/lib/factory_client/generated_models.py:331-335` · class · ×2 files · ×6 uses

```python
class FindingTranslation(AnswerModel)
```

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:42` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

**`RecordedConflict`** · `src/lib/factory_client/generated_models.py:28-34` · class · ×2 files · ×4 uses

```python
class RecordedConflict(AnswerModel)
```

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:56-64` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit.

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:75-76` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace.

**`WorkspaceFinding`** · `src/lib/factory_client/factory_workspaces.py:117-138` · class · ×2 files · ×14 uses

```python
class WorkspaceFinding(Finding)
```

A finding of a workspace's review; `file` is empty when an older factory's line named none.

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:98-114` · class · ×2 files · ×3 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing as one flat object; `detail` of a successful one says what stayed
on the branch.

**`WorkspaceTargets`** · `src/lib/factory_client/generated_models.py:16-22` · class · ×2 files · ×3 uses

```python
class WorkspaceTargets(AnswerModel)
```

The branches a workspace can fork from and land on; `current` is the one it takes when none is named.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:183-199` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:38` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:265-386` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

One watch of the factory's state for all listeners, running while there is one.

Changes within `window_seconds` are one notice. Without given roots it watches the machine's factory and memory store.

**`FindingToSettle`** · `src/lib/factory_client/generated_models.py:309-319` · class · ×1 files · ×3 uses

```python
class FindingToSettle(AnswerModel)
```

One earlier finding as a review is given it.

**`GateProgress`** · `src/lib/factory_client/generated_models.py:191-206` · class · ×1 files · ×1 uses

```python
class GateProgress(AnswerModel)
```

How far the gates of a landing or full run are.

**`ListedDecision`** · `src/lib/factory_client/generated_models.py:274-277` · class · ×1 files · ×1 uses

```python
class ListedDecision(AnswerModel)
```

**`ListedDecisions`** · `src/lib/factory_client/generated_models.py:280-281` · class · ×1 files · ×1 uses

```python
class ListedDecisions(AnswerModel)
```

**`ListedTasks`** · `src/lib/factory_client/generated_models.py:231-232` · class · ×1 files · ×1 uses

```python
class ListedTasks(AnswerModel)
```

**`NoWorktreeHere`** · `src/lib/factory_client/factory_workspaces.py:79-80` · class · ×1 files · ×2 uses

```python
class NoWorktreeHere(FactoryCallError)
```

The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`.

**`RemovedTask`** · `src/lib/factory_client/generated_models.py:258-260` · class · ×1 files · ×1 uses

```python
class RemovedTask(AnswerModel)
```

**`Ruling`** · `src/lib/factory_client/generated_models.py:293-297` · class · ×1 files · ×3 uses

```python
class Ruling(AnswerModel)
```

**`SEVERITIES`** · `src/lib/factory_client/factory_workspaces.py:53` · constant · ×1 files · ×1 uses

```python
SEVERITIES: tuple[Severity, ...]
```

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:41` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

**`TaskDiffBase`** · `src/lib/factory_client/generated_models.py:253-255` · class · ×1 files · ×1 uses

```python
class TaskDiffBase(AnswerModel)
```

**`TaskLocation`** · `src/lib/factory_client/generated_models.py:240-250` · class · ×1 files · ×2 uses

```python
class TaskLocation(AnswerModel)
```

Where a task's code is, of the answer of `tasks.get`.

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

**`TranslatedFinding`** · `src/lib/factory_client/generated_models.py:322-328` · class · ×1 files · ×1 uses

```python
class TranslatedFinding(AnswerModel)
```

**`UnrelatedHistory`** · `src/lib/factory_client/factory_workspaces.py:83-84` · class · ×1 files · ×1 uses

```python
class UnrelatedHistory(FactoryCallError)
```

The workspace's branch shares no commit with its target, whose history was rewritten; the message says how to move it.

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:39` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

**`Workspace`** · `src/lib/factory_client/generated_models.py:148-171` · class · ×1 files · ×2 uses

```python
class Workspace(AnswerModel)
```

A workspace as the factory reports it, without what only its other clients read.

**`WorkspaceBase`** · `src/lib/factory_client/generated_models.py:126-145` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(AnswerModel)
```

What a workspace of the factory and one shown in the browser have in common.

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:34` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/factory_client/generated_models.py`](factory_client/generated_models.py.md#interface-WorkspaceTargets)

**`export_task_code`** · `src/lib/factory_client/factory_task_code.py:202-212` · function · ×1 files · ×1 uses

```python
def export_task_code(task: FactoryTaskRef, destination: Path) -> None
```

Write the files of the task's head into *destination*, which must not exist yet.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:95-100` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:41-49` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:110-112` · function · ×1 files · ×2 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder.

**`is_rejecting`** · `src/lib/factory_client/factory_workspaces.py:70-72` · function · ×1 files · ×1 uses

```python
def is_rejecting(severity: Severity) -> bool
```

Whether a finding of *severity* rejects the work; only the lowest does not.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:109-118` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`sessions_with_subagents`** · `src/lib/factory_client/factory_supervisors.py:25-28` · function · ×1 files · ×1 uses

```python
def sessions_with_subagents() -> set[str]
```

The sessions a scout or explainer works for now, not counting those that work for waves, tasks and plans.

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:19-22` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:77-84` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now: its worktree, or the repository's checkout once it merged.
