# `src/lib/factory_client/factory_workspaces.py`

The backend's typed calls for the factory's workspaces: open, read, sync, review, land and release

Reads of a workspace and of a repository's target branches are answered from memory while what the factory answers them from is unchanged, so that they do not start a factory process each time.

Consumes:
- The factory command through `factory_cli`
- The answer models generated from the factory's schemas (`generated_models`)
- The record file of a workspace and the branch and target tips
- A repository's local branches, `origin/HEAD` and default-branch candidates, and its registration file under `repos/` in the factory home
- The gate progress file the factory rewrites during a landing or full run

Provides:
- Workspaces, sync conflicts and gate progress as typed models in snake_case; an action answer of an unknown shape is an error
- Hand-written flat models of a conflict, last landing and review, for the shapes the browser gets
- Which failed landings the workspace's agent can fix: `gates`, `conflict` and `message`
- The shell command with which an agent stores the commit message of its landing
- Review findings as typed objects with an id, also those an older release recorded as lines, the severities most severe first and which of them reject
- A review start that hands the factory's reviewer the findings of earlier reviews to settle
- The git tree a done review judged (`reviewed_tree`), None from an older factory, and what the reviewer said of earlier findings (`earlier`); both are left out of serialization, so the browser does not get these fields
- `get_workspace` answers from memory while its sources are unchanged; a job under way is still asked for every 30 s
- `list_targets` answers from memory, without a time limit, while its sources are unchanged

Invariants:
- A read takes the sources before the factory call; an open takes them afterwards and keeps the answer only if record and tips agree
- `UNANSWERED_FIELDS` may name only record fields that reach no `WorkspaceView`
- What `list_targets` compares must cover everything the factory's `workspaceTargets` (`workspaces.ts`) answers from, else a stale answer stays
- A review with a `failure` carries no verdict and no findings, whatever the factory's `changes` verdict and line say

State:
- Remembered workspaces in process memory, at most 256
- Remembered targets in process memory, one per primary checkout asked about

Facts:
- The targets' sources leave out the tips of slot branches and of `origin`, as the answer does not depend on them
- `list_targets` asks the factory every time for a repository that is not registered or whose sources cannot be read
- A refused `list_targets` call is not remembered
- Answers of `get_workspace` and `list_targets` are shared between callers, which must not change them
- The `earlier` parameter of a review start is sent only when there are findings, because an older release refuses the parameter
- In an earlier finding sent to the factory, a null `unchanged` is left out, not sent as null
- The older severity names (`blocker`, `major`, `minor`) are mapped to `critical`, `high`, `medium` in finding lines here: a finding object is validated as it is, so one with an older name fails validation
- `WorkspaceFinding.of_line` is the reader of finding lines, for answers without `typedFindings` and for rounds stored as lines; a line of another form or with an unknown severity becomes a `medium` finding with the whole line as claim and an empty file
- The id of a finding read from a line is a hash of a review key, its position and the line as recorded, so mapping an older severity name keeps it: the key is the brief for a factory answer and the round number for a stored round
- A generated workspace holds the last landing and review as unions by outcome and state; the flat browser models are built from them with `of`
- A gate progress file that is missing or of another shape reads as no progress, not as an error

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)
- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_client/generated_models.py`](generated_models.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/review_translations.py`](../threads/review_translations.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_sends.py`](../threads/thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)
- [`src/lib/threads/workspace_reviews.py`](../threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryBusy`](#interface-FactoryBusy) | class | ×3 | ×4 | No free slot, or a session's turn still holds the workspace. | `src/lib/factory_client/factory_workspaces.py:95-96` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×3 | ×8 | The files that conflict with the workspace's target branch, as the browser gets them. | `src/lib/factory_client/factory_workspaces.py:99-103` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×3 | ×9 | The workspace's review: running, or done with its verdict and findings. | `src/lib/factory_client/factory_workspaces.py:149-181` |
| [`LANDABLE_STATES`](#interface-LANDABLE_STATES) | constant | ×2 | ×2 |  | `src/lib/factory_client/factory_workspaces.py:44` |
| [`UnknownToFactory`](#interface-UnknownToFactory) | class | ×2 | ×5 | The factory knows no such repository, target branch or workspace. | `src/lib/factory_client/factory_workspaces.py:83-84` |
| [`WorkspaceFinding`](#interface-WorkspaceFinding) | class | ×2 | ×14 | A finding of a workspace's review; `file` is empty when an older factory's line named none. | `src/lib/factory_client/factory_workspaces.py:125-146` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×2 | ×3 | The outcome of the workspace's last landing as one flat object; `detail` of a successful one says what stayed on the… | `src/lib/factory_client/factory_workspaces.py:106-122` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:40` |
| [`NoWorktreeHere`](#interface-NoWorktreeHere) | class | ×1 | ×2 | The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`. | `src/lib/factory_client/factory_workspaces.py:87-88` |
| [`SEVERITIES`](#interface-SEVERITIES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:55` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:43` |
| [`UnrelatedHistory`](#interface-UnrelatedHistory) | class | ×1 | ×1 | The workspace's branch shares no commit with its target, whose history was rewritten; the message says how to move it. | `src/lib/factory_client/factory_workspaces.py:91-92` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×1 | ×1 |  | `src/lib/factory_client/factory_workspaces.py:41` |
| [`WorkspaceTargets`](generated_models.py.md#interface-WorkspaceTargets) | re-export | ×1 | ×1 | from src/lib/factory_client/generated_models.py | `src/lib/factory_client/factory_workspaces.py:36` |
| [`is_rejecting`](#interface-is_rejecting) | function | ×1 | ×1 | Whether a finding of *severity* rejects the work; only the lowest does not. | `src/lib/factory_client/factory_workspaces.py:78-80` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:46` |
| [`JOB_CHECK_SECONDS`](#interface-JOB_CHECK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:48` |
| [`MAX_REMEMBERED_WORKSPACES`](#interface-MAX_REMEMBERED_WORKSPACES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:50` |
| [`RECORDED_FIELDS`](#interface-RECORDED_FIELDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:52` |
| [`UNANSWERED_FIELDS`](#interface-UNANSWERED_FIELDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:54` |
| [`commit_message_command`](#interface-commit_message_command) | function | ×0 | ×0 | The shell command with which an agent stores the message its landing commits. | `src/lib/factory_client/factory_workspaces.py:294-296` |
| [`gate_progress`](#interface-gate_progress) | function | ×0 | ×0 | How far the gates of *workspace*'s landing or full run are; None while neither runs or nothing is known. | `src/lib/factory_client/factory_workspaces.py:340-355` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 | The workspace as it is now; callers must not change the answer, which others share. | `src/lib/factory_client/factory_workspaces.py:325-337` |
| [`land_workspace`](#interface-land_workspace) | function | ×0 | ×0 | Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree. | `src/lib/factory_client/factory_workspaces.py:274-277` |
| [`list_targets`](#interface-list_targets) | function | ×0 | ×0 | The targets of *repo*'s repository as they are now; callers must not change the answer, which others share. | `src/lib/factory_client/factory_workspaces.py:208-219` |
| [`list_workspaces`](#interface-list_workspaces) | function | ×0 | ×0 | Every workspace that has not ended. | `src/lib/factory_client/factory_workspaces.py:238-240` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace on *target*, else the default branch, going on with the ended workspace *earlier_id* if given. | `src/lib/factory_client/factory_workspaces.py:222-235` |
| [`read_severity`](#interface-read_severity) | function | ×0 | ×0 | The severity of a stored or received *name*, an older one included; `ValueError` for one that never was a severity. | `src/lib/factory_client/factory_workspaces.py:68-75` |
| [`release_workspace`](#interface-release_workspace) | function | ×0 | ×0 | End the workspace; its work stays on its branch. | `src/lib/factory_client/factory_workspaces.py:284-286` |
| [`rename_workspace`](#interface-rename_workspace) | function | ×0 | ×0 |  | `src/lib/factory_client/factory_workspaces.py:280-281` |
| [`report_moved_target`](#interface-report_moved_target) | function | ×0 | ×0 | Have every workspace that lands on *target* brought up to it, after the branch moved without the factory. | `src/lib/factory_client/factory_workspaces.py:289-291` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start a review with the agent's *brief* and the *earlier* findings. | `src/lib/factory_client/factory_workspaces.py:248-256` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Store the next landing's changelog entry, or the thread the factory asks for a missing one. | `src/lib/factory_client/factory_workspaces.py:267-271` |
| [`sync_workspace`](#interface-sync_workspace) | function | ×0 | ×0 | Merge the target into the worktree and return the conflict that is left. | `src/lib/factory_client/factory_workspaces.py:243-245` |

<a id="interface-FactoryBusy"></a>

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:95-96` · class · ×3 files · ×4 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace.

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/factory_client/factory_workspaces.py:99-103` · class · ×3 files · ×8 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch, as the browser gets them.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/factory_client/factory_workspaces.py:149-181` · class · ×3 files · ×9 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings.

- `failure`: why a done review failed; nothing was judged then, so it has no verdict and no findings
- `has_brief`: the agent's brief went with it

<a id="interface-LANDABLE_STATES"></a>

**`LANDABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:44` · constant · ×2 files · ×2 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-UnknownToFactory"></a>

**`UnknownToFactory`** · `src/lib/factory_client/factory_workspaces.py:83-84` · class · ×2 files · ×5 uses

```python
class UnknownToFactory(FactoryCallError)
```

The factory knows no such repository, target branch or workspace.

<a id="interface-WorkspaceFinding"></a>

**`WorkspaceFinding`** · `src/lib/factory_client/factory_workspaces.py:125-146` · class · ×2 files · ×14 uses

```python
class WorkspaceFinding(Finding)
```

A finding of a workspace's review; `file` is empty when an older factory's line named none.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/factory_client/factory_workspaces.py:106-122` · class · ×2 files · ×3 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing as one flat object; `detail` of a successful one says what stayed
on the branch.

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/factory_client/factory_workspaces.py:40` · constant · ×1 files · ×1 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-NoWorktreeHere"></a>

**`NoWorktreeHere`** · `src/lib/factory_client/factory_workspaces.py:87-88` · class · ×1 files · ×2 uses

```python
class NoWorktreeHere(FactoryCallError)
```

The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`.

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `src/lib/factory_client/factory_workspaces.py:55` · constant · ×1 files · ×1 uses

```python
SEVERITIES: tuple[Severity, ...]
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/factory_client/factory_workspaces.py:43` · constant · ×1 files · ×1 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-UnrelatedHistory"></a>

**`UnrelatedHistory`** · `src/lib/factory_client/factory_workspaces.py:91-92` · class · ×1 files · ×1 uses

```python
class UnrelatedHistory(FactoryCallError)
```

The workspace's branch shares no commit with its target, whose history was rewritten; the message says how to move it.

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/factory_client/factory_workspaces.py:41` · constant · ×1 files · ×1 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:36` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/factory_client/generated_models.py`](generated_models.py.md#interface-WorkspaceTargets)

<a id="interface-is_rejecting"></a>

**`is_rejecting`** · `src/lib/factory_client/factory_workspaces.py:78-80` · function · ×1 files · ×1 uses

```python
def is_rejecting(severity: Severity) -> bool
```

Whether a finding of *severity* rejects the work; only the lowest does not.

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/factory_client/factory_workspaces.py:46` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-JOB_CHECK_SECONDS"></a>

**`JOB_CHECK_SECONDS`** · `src/lib/factory_client/factory_workspaces.py:48` · constant · ×0 files · ×0 uses

```python
JOB_CHECK_SECONDS
```

<a id="interface-MAX_REMEMBERED_WORKSPACES"></a>

**`MAX_REMEMBERED_WORKSPACES`** · `src/lib/factory_client/factory_workspaces.py:50` · constant · ×0 files · ×0 uses

```python
MAX_REMEMBERED_WORKSPACES
```

<a id="interface-RECORDED_FIELDS"></a>

**`RECORDED_FIELDS`** · `src/lib/factory_client/factory_workspaces.py:52` · constant · ×0 files · ×0 uses

```python
RECORDED_FIELDS
```

<a id="interface-UNANSWERED_FIELDS"></a>

**`UNANSWERED_FIELDS`** · `src/lib/factory_client/factory_workspaces.py:54` · constant · ×0 files · ×0 uses

```python
UNANSWERED_FIELDS
```

<a id="interface-commit_message_command"></a>

**`commit_message_command`** · `src/lib/factory_client/factory_workspaces.py:294-296` · function · ×0 files · ×0 uses

```python
def commit_message_command(workspace_id: str) -> str
```

The shell command with which an agent stores the message its landing commits.

<a id="interface-gate_progress"></a>

**`gate_progress`** · `src/lib/factory_client/factory_workspaces.py:340-355` · function · ×0 files · ×0 uses

```python
def gate_progress(workspace: Workspace | WorkspaceBase) -> GateProgress | None
```

How far the gates of *workspace*'s landing or full run are; None while neither runs or nothing is known.

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/lib/factory_client/factory_workspaces.py:325-337` · function · ×0 files · ×0 uses

```python
async def get_workspace(workspace_id: str) -> Workspace
```

The workspace as it is now; callers must not change the answer, which others share.

<a id="interface-land_workspace"></a>

**`land_workspace`** · `src/lib/factory_client/factory_workspaces.py:274-277` · function · ×0 files · ×0 uses

```python
async def land_workspace(workspace_id: str, *, skips_gates: bool) -> Workspace
```

Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree.

<a id="interface-list_targets"></a>

**`list_targets`** · `src/lib/factory_client/factory_workspaces.py:208-219` · function · ×0 files · ×0 uses

```python
async def list_targets(repo: Path) -> WorkspaceTargets
```

The targets of *repo*'s repository as they are now; callers must not change the answer, which others share.

<a id="interface-list_workspaces"></a>

**`list_workspaces`** · `src/lib/factory_client/factory_workspaces.py:238-240` · function · ×0 files · ×0 uses

```python
async def list_workspaces() -> list[Workspace]
```

Every workspace that has not ended.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/factory_client/factory_workspaces.py:222-235` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    repo: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> Workspace
```

Open a workspace on *target*, else the default branch, going on with the ended workspace *earlier_id* if given.

<a id="interface-read_severity"></a>

**`read_severity`** · `src/lib/factory_client/factory_workspaces.py:68-75` · function · ×0 files · ×0 uses

```python
def read_severity(name: str) -> Severity
```

The severity of a stored or received *name*, an older one included; `ValueError` for one that never was a severity.

<a id="interface-release_workspace"></a>

**`release_workspace`** · `src/lib/factory_client/factory_workspaces.py:284-286` · function · ×0 files · ×0 uses

```python
async def release_workspace(workspace_id: str) -> Workspace
```

End the workspace; its work stays on its branch.

<a id="interface-rename_workspace"></a>

**`rename_workspace`** · `src/lib/factory_client/factory_workspaces.py:280-281` · function · ×0 files · ×0 uses

```python
async def rename_workspace(workspace_id: str, branch: str) -> Workspace
```

<a id="interface-report_moved_target"></a>

**`report_moved_target`** · `src/lib/factory_client/factory_workspaces.py:289-291` · function · ×0 files · ×0 uses

```python
async def report_moved_target(repo: str, target: str) -> None
```

Have every workspace that lands on *target* brought up to it, after the branch moved without the factory.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/factory_client/factory_workspaces.py:248-256` · function · ×0 files · ×0 uses

```python
async def start_review(workspace_id: str, brief: str, earlier: list[FindingToSettle]) -> Workspace
```

Start a review with the agent's *brief* and the *earlier* findings.

The answer is not `reviewing` when the last approval still holds.

<a id="interface-store_changelog"></a>

**`store_changelog`** · `src/lib/factory_client/factory_workspaces.py:267-271` · function · ×0 files · ×0 uses

```python
async def store_changelog(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None
```

Store the next landing's changelog entry, or the thread the factory asks for a missing one.

<a id="interface-sync_workspace"></a>

**`sync_workspace`** · `src/lib/factory_client/factory_workspaces.py:243-245` · function · ×0 files · ×0 uses

```python
async def sync_workspace(workspace_id: str) -> RecordedConflict | None
```

Merge the target into the worktree and return the conflict that is left.
