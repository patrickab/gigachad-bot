# `src/lib/factory_client/factory_workspaces.py`

The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release

A read is answered from memory while the content of the workspace's record file and its branch tips are unchanged, so that it does not start a factory process each time.

Consumes:
- The factory command through `factory_cli`
- The answer models generated from the factory's schemas (`generated_models`)
- The record file of a workspace and the branch and target tips
- The gate progress file the factory rewrites during a landing or full run

Provides:
- Workspaces, sync conflicts and gate progress as typed models in snake_case; an action answer of an unknown shape is an error
- Hand-written flat models of a conflict, last landing and review, for the shapes the browser gets
- Review findings as typed objects with an id, whichever release recorded the review, and the severities most severe first
- `get_workspace` answers from memory while its sources are unchanged; a job under way is still asked for every 30 s

Invariants:
- A read takes the sources before the factory call; an open takes them afterwards and keeps the answer only if record and tips agree
- `UNANSWERED_FIELDS` may name only record fields that reach no `WorkspaceView`
- A review with a `failure` carries no verdict and no findings, whatever the factory's `changes` verdict and line say

State:
- Remembered answers in process memory, at most 256

Facts:
- A generated workspace holds the last landing and review as unions by outcome and state; the flat browser models are built from them with `of`
- `WorkspaceFinding.of_line` is the one reader of finding lines, for answers without `typedFindings` and for rounds stored as lines; a line of another form or with an unknown severity becomes a minor finding with the whole line as claim and an empty file
- The id of a finding read from a line is a hash of a review key, its position and the line: the key is the brief for a factory answer and the round number for a stored round
- A gate progress file that is missing or of another shape reads as no progress, not as an error

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)
- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)
- [`src/lib/threads/workspace_reviews.py`](../threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×3 | ×7 | The files that conflict with the workspace's target branch. | `src/lib/factory_client/factory_workspaces.py:49-53` |
| [`FactoryBusy`](#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace. | `src/lib/factory_client/factory_workspaces.py:45-46` |
| [`LANDABLE_STATES`](#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:24` |
| [`RecordedConflict`](#interface-RecordedConflict) | class | ×2 | ×4 | A conflict as the factory records it. | `src/lib/factory_client/factory_workspaces.py:56-62` |
| [`UnknownToFactory`](#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace. | `src/lib/factory_client/factory_workspaces.py:37-38` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×2 | ×6 | The workspace's review; `has_brief` when it was given the agent's brief. | `src/lib/factory_client/factory_workspaces.py:78-84` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | class | ×2 | ×3 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:161-171` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:20` |
| [`GateProgress`](#interface-GateProgress) | class | ×1 | ×1 | How far the gates of a landing or full run are. | `src/lib/factory_client/factory_workspaces.py:116-134` |
| [`NoWorktreeHere`](#interface-NoWorktreeHere) | class | ×1 | ×2 | The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`. | `src/lib/factory_client/factory_workspaces.py:41-42` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:23` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:21` |
| [`Workspace`](#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it. | `src/lib/factory_client/factory_workspaces.py:155-158` |
| [`WorkspaceBase`](#interface-WorkspaceBase) | class | ×1 | ×1 | What every model of a workspace shares; `path` is None once it is released. | `src/lib/factory_client/factory_workspaces.py:137-152` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing; `detail` of a successful one says what stayed on the branch. | `src/lib/factory_client/factory_workspaces.py:65-75` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:26` |
| [`GateTests`](#interface-GateTests) | class | ×0 | ×0 | How far the running gate is; `unit` is what it counts, `%` when it tells only a share. | `src/lib/factory_client/factory_workspaces.py:108-113` |
| [`JOB_CHECK_SECONDS`](#interface-JOB_CHECK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:28` |
| [`MAX_REMEMBERED_WORKSPACES`](#interface-MAX_REMEMBERED_WORKSPACES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:30` |
| [`RECORDED_FIELDS`](#interface-RECORDED_FIELDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:32` |
| [`UNANSWERED_FIELDS`](#interface-UNANSWERED_FIELDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:34` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/factory_client/factory_workspaces.py:87-91` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/factory_client/factory_workspaces.py:94-105` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:19` |
| [`commit_message_command`](#interface-commit_message_command) | function | ×0 | ×0 | The shell command with which an agent stores the message its landing commits. | `src/lib/factory_client/factory_workspaces.py:248-250` |
| [`gate_progress`](#interface-gate_progress) | function | ×0 | ×0 | How far the gates of *workspace*'s landing or full run are; None while neither runs or nothing is known. | `src/lib/factory_client/factory_workspaces.py:294-309` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 | The workspace as it is now; callers must not change the answer, which others share. | `src/lib/factory_client/factory_workspaces.py:279-291` |
| [`land_workspace`](#interface-land_workspace) | function | ×0 | ×0 | Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree. | `src/lib/factory_client/factory_workspaces.py:228-231` |
| [`list_targets`](#interface-list_targets) | function | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:174-179` |
| [`list_workspaces`](#interface-list_workspaces) | function | ×0 | ×0 | Every workspace that has not ended. | `src/lib/factory_client/factory_workspaces.py:198-204` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace on *target*, else the default branch, going on with the ended workspace *earlier_id* if given. | `src/lib/factory_client/factory_workspaces.py:182-195` |
| [`release_workspace`](#interface-release_workspace) | function | ×0 | ×0 | End the workspace; its work stays on its branch. | `src/lib/factory_client/factory_workspaces.py:238-240` |
| [`rename_workspace`](#interface-rename_workspace) | function | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:234-235` |
| [`report_moved_target`](#interface-report_moved_target) | function | ×0 | ×0 | Have every workspace that lands on *target* brought up to it, after the branch moved without the factory. | `src/lib/factory_client/factory_workspaces.py:243-245` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start a review with the agent's *brief*; the answer is not `reviewing` when the last approval still holds. | `src/lib/factory_client/factory_workspaces.py:216-218` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Store the next landing's changelog entry, or the thread the factory asks for a missing one. | `src/lib/factory_client/factory_workspaces.py:221-225` |
| [`sync_workspace`](#interface-sync_workspace) | function | ×0 | ×0 | Merge the target into the worktree and return the conflict that is left. | `src/lib/factory_client/factory_workspaces.py:207-213` |

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:49-53` · class · ×3 files · ×7 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-FactoryBusy"></a>

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:45-46` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace.

<a id="interface-LANDABLE_STATES"></a>

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:24` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-RecordedConflict"></a>

**`RecordedConflict`** · `src/lib/factory_client/factory_workspaces.py:56-62` · class · ×2 files · ×4 uses

```python
class RecordedConflict(WorkspaceConflict)
```

A conflict as the factory records it.

<a id="interface-UnknownToFactory"></a>

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:37-38` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:78-84` · class · ×2 files · ×6 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review; `has_brief` when it was given the agent's brief.

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:161-171` · class · ×2 files · ×3 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

`no_worktree` says why a session gets none: no committed `factory.yaml`, or one with `worktree: false`.

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:20` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-GateProgress"></a>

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

<a id="interface-NoWorktreeHere"></a>

**`NoWorktreeHere`** · `src/lib/factory_client/factory_workspaces.py:41-42` · class · ×1 files · ×2 uses

```python
class NoWorktreeHere(FactoryCallError)
```

The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`.

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:23` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:21` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-Workspace"></a>

**`Workspace`** · `src/lib/factory_client/factory_workspaces.py:155-158` · class · ×1 files · ×2 uses

```python
class Workspace(WorkspaceBase)
```

A workspace as the factory reports it.

<a id="interface-WorkspaceBase"></a>

**`WorkspaceBase`** · `src/lib/factory_client/factory_workspaces.py:137-152` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(BaseModel)
```

What every model of a workspace shares; `path` is None once it is released.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:65-75` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing; `detail` of a successful one says what stayed on the branch.

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/factory_client/factory_workspaces.py:26` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-GateTests"></a>

**`GateTests`** · `src/lib/factory_client/factory_workspaces.py:108-113` · class · ×0 files · ×0 uses

```python
class GateTests(BaseModel)
```

How far the running gate is; `unit` is what it counts, `%` when it tells only a share.

<a id="interface-JOB_CHECK_SECONDS"></a>

**`JOB_CHECK_SECONDS`** · `src/lib/factory_client/factory_workspaces.py:28` · constant · ×0 files · ×0 uses

```python
JOB_CHECK_SECONDS
```

<a id="interface-MAX_REMEMBERED_WORKSPACES"></a>

**`MAX_REMEMBERED_WORKSPACES`** · `src/lib/factory_client/factory_workspaces.py:30` · constant · ×0 files · ×0 uses

```python
MAX_REMEMBERED_WORKSPACES
```

<a id="interface-RECORDED_FIELDS"></a>

**`RECORDED_FIELDS`** · `src/lib/factory_client/factory_workspaces.py:32` · constant · ×0 files · ×0 uses

```python
RECORDED_FIELDS
```

<a id="interface-UNANSWERED_FIELDS"></a>

**`UNANSWERED_FIELDS`** · `src/lib/factory_client/factory_workspaces.py:34` · constant · ×0 files · ×0 uses

```python
UNANSWERED_FIELDS
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/factory_client/factory_workspaces.py:87-91` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(BaseModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/factory_client/factory_workspaces.py:94-105` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(BaseModel)
```

The full gates on the landed commit.

- `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
- `failing`: the failed gate's command or what broke
- `proof`: the id of the factory's gate proof

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/factory_client/factory_workspaces.py:19` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-commit_message_command"></a>

**`commit_message_command`** · `src/lib/factory_client/factory_workspaces.py:248-250` · function · ×0 files · ×0 uses

```python
def commit_message_command(workspace_id: str) -> str
```

The shell command with which an agent stores the message its landing commits.

<a id="interface-gate_progress"></a>

**`gate_progress`** · `src/lib/factory_client/factory_workspaces.py:294-309` · function · ×0 files · ×0 uses

```python
def gate_progress(workspace: WorkspaceBase) -> GateProgress | None
```

How far the gates of *workspace*'s landing or full run are; None while neither runs or nothing is known.

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/lib/factory_client/factory_workspaces.py:279-291` · function · ×0 files · ×0 uses

```python
async def get_workspace(workspace_id: str) -> Workspace
```

The workspace as it is now; callers must not change the answer, which others share.

<a id="interface-land_workspace"></a>

**`land_workspace`** · `src/lib/factory_client/factory_workspaces.py:228-231` · function · ×0 files · ×0 uses

```python
async def land_workspace(workspace_id: str, *, skips_gates: bool) -> Workspace
```

Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree.

<a id="interface-list_targets"></a>

**`list_targets`** · `src/lib/factory_client/factory_workspaces.py:174-179` · function · ×0 files · ×0 uses

```python
async def list_targets(repo: Path) -> WorkspaceTargets
```

<a id="interface-list_workspaces"></a>

**`list_workspaces`** · `src/lib/factory_client/factory_workspaces.py:198-204` · function · ×0 files · ×0 uses

```python
async def list_workspaces() -> list[Workspace]
```

Every workspace that has not ended.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/factory_client/factory_workspaces.py:182-195` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    repo: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> Workspace
```

Open a workspace on *target*, else the default branch, going on with the ended workspace *earlier_id* if given.

<a id="interface-release_workspace"></a>

**`release_workspace`** · `src/lib/factory_client/factory_workspaces.py:238-240` · function · ×0 files · ×0 uses

```python
async def release_workspace(workspace_id: str) -> Workspace
```

End the workspace; its work stays on its branch.

<a id="interface-rename_workspace"></a>

**`rename_workspace`** · `src/lib/factory_client/factory_workspaces.py:234-235` · function · ×0 files · ×0 uses

```python
async def rename_workspace(workspace_id: str, branch: str) -> Workspace
```

<a id="interface-report_moved_target"></a>

**`report_moved_target`** · `src/lib/factory_client/factory_workspaces.py:243-245` · function · ×0 files · ×0 uses

```python
async def report_moved_target(repo: str, target: str) -> None
```

Have every workspace that lands on *target* brought up to it, after the branch moved without the factory.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/factory_client/factory_workspaces.py:216-218` · function · ×0 files · ×0 uses

```python
async def start_review(workspace_id: str, brief: str) -> Workspace
```

Start a review with the agent's *brief*; the answer is not `reviewing` when the last approval still holds.

<a id="interface-store_changelog"></a>

**`store_changelog`** · `src/lib/factory_client/factory_workspaces.py:221-225` · function · ×0 files · ×0 uses

```python
async def store_changelog(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None
```

Store the next landing's changelog entry, or the thread the factory asks for a missing one.

<a id="interface-sync_workspace"></a>

**`sync_workspace`** · `src/lib/factory_client/factory_workspaces.py:207-213` · function · ×0 files · ×0 uses

```python
async def sync_workspace(workspace_id: str) -> RecordedConflict | None
```

Merge the target into the worktree and return the conflict that is left.
