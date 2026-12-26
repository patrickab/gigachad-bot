# `src/lib/factory_client/factory_workspaces.py`

The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release.

Consumes:
- The factory command through `factory_cli`

Provides:
- Workspaces and their sync conflicts as typed values; an unknown answer shape is an error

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×3 | ×7 | The files that conflict with the workspace's target branch. | `src/lib/factory_client/factory_workspaces.py:55-59` |
| [`FactoryBusy`](#interface-FactoryBusy) | class | ×2 | ×3 | No free slot, or a session's turn still holds the workspace: not yet. | `src/lib/factory_client/factory_workspaces.py:51-52` |
| [`LANDABLE_STATES`](#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:39` |
| [`RecordedConflict`](#interface-RecordedConflict) | class | ×2 | ×4 | A conflict as the factory records it. | `src/lib/factory_client/factory_workspaces.py:62-68` |
| [`UnknownToFactory`](#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace: it answers `not_found` for all three. | `src/lib/factory_client/factory_workspaces.py:47-48` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | class | ×2 | ×2 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:136-140` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:34` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:38` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:36` |
| [`Workspace`](#interface-Workspace) | class | ×1 | ×2 | A workspace as the factory reports it. | `src/lib/factory_client/factory_workspaces.py:130-133` |
| [`WorkspaceBase`](#interface-WorkspaceBase) | class | ×1 | ×1 | A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it. | `src/lib/factory_client/factory_workspaces.py:114-127` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one… | `src/lib/factory_client/factory_workspaces.py:71-83` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×1 | ×3 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/factory_client/factory_workspaces.py:86-92` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:41` |
| [`JOB_CHECK_SECONDS`](#interface-JOB_CHECK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:42` |
| [`MAX_REMEMBERED_WORKSPACES`](#interface-MAX_REMEMBERED_WORKSPACES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:44` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/factory_client/factory_workspaces.py:95-99` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/factory_client/factory_workspaces.py:102-111` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:33` |
| [`commit_message_command`](#interface-commit_message_command) | function | ×0 | ×0 | The shell command with which an agent stores the message its landing commits. | `src/lib/factory_client/factory_workspaces.py:213-215` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 | The workspace as it is now, from the last answer while that holds; not to be changed. | `src/lib/factory_client/factory_workspaces.py:246-261` |
| [`land_workspace`](#interface-land_workspace) | function | ×0 | ×0 | Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree. | `src/lib/factory_client/factory_workspaces.py:192-195` |
| [`list_targets`](#interface-list_targets) | function | ×0 | ×0 | The branches a workspace of the repository *repo* lies in can start from. | `src/lib/factory_client/factory_workspaces.py:143-149` |
| [`list_workspaces`](#interface-list_workspaces) | function | ×0 | ×0 | Every workspace that holds a worktree; landed and released ones are left out. | `src/lib/factory_client/factory_workspaces.py:162-168` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace on the branch *target*, else the default branch; it goes on with the released one *released_id*. | `src/lib/factory_client/factory_workspaces.py:152-159` |
| [`release_workspace`](#interface-release_workspace) | function | ×0 | ×0 | End the workspace and give its folder back; its work stays on its branch. | `src/lib/factory_client/factory_workspaces.py:203-205` |
| [`rename_workspace`](#interface-rename_workspace) | function | ×0 | ×0 | Rename the workspace's branch. | `src/lib/factory_client/factory_workspaces.py:198-200` |
| [`report_moved_target`](#interface-report_moved_target) | function | ×0 | ×0 | Have every worktree of *repo* that lands on *target* brought up to it: the factory sees only its own landings. | `src/lib/factory_client/factory_workspaces.py:208-210` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Have the factory's reviewer judge the workspace, told the agent's *brief*. | `src/lib/factory_client/factory_workspaces.py:180-182` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Store the coming landing's changelog entry, or the engine thread the factory asks for the wording still missing. | `src/lib/factory_client/factory_workspaces.py:185-189` |
| [`sync_workspace`](#interface-sync_workspace) | function | ×0 | ×0 | Merge the target into the worktree; the conflict that left. | `src/lib/factory_client/factory_workspaces.py:171-177` |

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:55-59` · class · ×3 files · ×7 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-FactoryBusy"></a>

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:51-52` · class · ×2 files · ×3 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace: not yet.

<a id="interface-LANDABLE_STATES"></a>

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:39` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-RecordedConflict"></a>

**`RecordedConflict`** · `src/lib/factory_client/factory_workspaces.py:62-68` · class · ×2 files · ×4 uses

```python
class RecordedConflict(WorkspaceConflict)
```

A conflict as the factory records it.

<a id="interface-UnknownToFactory"></a>

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:47-48` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace: it answers `not_found` for all three.

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:136-140` · class · ×2 files · ×2 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:34` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:38` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:36` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-Workspace"></a>

**`Workspace`** · `src/lib/factory_client/factory_workspaces.py:130-133` · class · ×1 files · ×2 uses

```python
class Workspace(WorkspaceBase)
```

A workspace as the factory reports it.

<a id="interface-WorkspaceBase"></a>

**`WorkspaceBase`** · `src/lib/factory_client/factory_workspaces.py:114-127` · class · ×1 files · ×1 uses

```python
class WorkspaceBase(BaseModel)
```

A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:71-83` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one
what stayed on the branch.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:86-92` · class · ×1 files · ×3 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/factory_client/factory_workspaces.py:41` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-JOB_CHECK_SECONDS"></a>

**`JOB_CHECK_SECONDS`** · `src/lib/factory_client/factory_workspaces.py:42` · constant · ×0 files · ×0 uses

```python
JOB_CHECK_SECONDS
```

<a id="interface-MAX_REMEMBERED_WORKSPACES"></a>

**`MAX_REMEMBERED_WORKSPACES`** · `src/lib/factory_client/factory_workspaces.py:44` · constant · ×0 files · ×0 uses

```python
MAX_REMEMBERED_WORKSPACES
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/factory_client/factory_workspaces.py:95-99` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(BaseModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/factory_client/factory_workspaces.py:102-111` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(BaseModel)
```

The full gates on the landed commit.

- `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
- `failing`: the failed gate's command or what broke

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/factory_client/factory_workspaces.py:33` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-commit_message_command"></a>

**`commit_message_command`** · `src/lib/factory_client/factory_workspaces.py:213-215` · function · ×0 files · ×0 uses

```python
def commit_message_command(workspace_id: str) -> str
```

The shell command with which an agent stores the message its landing commits.

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/lib/factory_client/factory_workspaces.py:246-261` · function · ×0 files · ×0 uses

```python
async def get_workspace(workspace_id: str) -> Workspace
```

The workspace as it is now, from the last answer while that holds; not to be changed.

<a id="interface-land_workspace"></a>

**`land_workspace`** · `src/lib/factory_client/factory_workspaces.py:192-195` · function · ×0 files · ×0 uses

```python
async def land_workspace(workspace_id: str, *, skips_gates: bool) -> Workspace
```

Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree.

<a id="interface-list_targets"></a>

**`list_targets`** · `src/lib/factory_client/factory_workspaces.py:143-149` · function · ×0 files · ×0 uses

```python
async def list_targets(repo: Path) -> WorkspaceTargets
```

The branches a workspace of the repository *repo* lies in can start from.

<a id="interface-list_workspaces"></a>

**`list_workspaces`** · `src/lib/factory_client/factory_workspaces.py:162-168` · function · ×0 files · ×0 uses

```python
async def list_workspaces() -> list[Workspace]
```

Every workspace that holds a worktree; landed and released ones are left out.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/factory_client/factory_workspaces.py:152-159` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    repo: Path, title: str, owner: str, target: str | None = None, released_id: str | None = None
) -> Workspace
```

Open a workspace on the branch *target*, else the default branch; it goes on with the released one *released_id*.

<a id="interface-release_workspace"></a>

**`release_workspace`** · `src/lib/factory_client/factory_workspaces.py:203-205` · function · ×0 files · ×0 uses

```python
async def release_workspace(workspace_id: str) -> Workspace
```

End the workspace and give its folder back; its work stays on its branch.

<a id="interface-rename_workspace"></a>

**`rename_workspace`** · `src/lib/factory_client/factory_workspaces.py:198-200` · function · ×0 files · ×0 uses

```python
async def rename_workspace(workspace_id: str, branch: str) -> Workspace
```

Rename the workspace's branch.

<a id="interface-report_moved_target"></a>

**`report_moved_target`** · `src/lib/factory_client/factory_workspaces.py:208-210` · function · ×0 files · ×0 uses

```python
async def report_moved_target(repo: str, target: str) -> None
```

Have every worktree of *repo* that lands on *target* brought up to it: the factory sees only its own landings.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/factory_client/factory_workspaces.py:180-182` · function · ×0 files · ×0 uses

```python
async def start_review(workspace_id: str, brief: str) -> None
```

Have the factory's reviewer judge the workspace, told the agent's *brief*.

<a id="interface-store_changelog"></a>

**`store_changelog`** · `src/lib/factory_client/factory_workspaces.py:185-189` · function · ×0 files · ×0 uses

```python
async def store_changelog(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None
```

Store the coming landing's changelog entry, or the engine thread the factory asks for the wording still missing.

<a id="interface-sync_workspace"></a>

**`sync_workspace`** · `src/lib/factory_client/factory_workspaces.py:171-177` · function · ×0 files · ×0 uses

```python
async def sync_workspace(workspace_id: str) -> RecordedConflict | None
```

Merge the target into the worktree; the conflict that left.
