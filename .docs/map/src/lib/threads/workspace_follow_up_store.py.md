# `src/lib/threads/workspace_follow_up_store.py`

Stores what the backend still has to do for a thread's workspace, and holds the locks its steps run under.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×3 | ×6 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:42-46` |
| [`WorktreeRequest`](#interface-WorktreeRequest) | class | ×3 | ×9 | The change a reading agent asked a worktree for. | `src/lib/threads/workspace_follow_up_store.py:115-120` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | constant | ×2 | ×6 |  | `src/lib/threads/workspace_follow_up_store.py:105` |
| [`PendingMerge`](#interface-PendingMerge) | class | ×2 | ×15 | A merge until it landed or was given up, the agent's fixes of failed landings included. | `src/lib/threads/workspace_follow_up_store.py:76-94` |
| [`PendingReview`](#interface-PendingReview) | class | ×2 | ×8 |  | `src/lib/threads/workspace_follow_up_store.py:69-73` |
| [`RestingWorkspace`](#interface-RestingWorkspace) | class | ×2 | ×6 | An open workspace without a follow-up. | `src/lib/threads/workspace_follow_up_store.py:124-131` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×2 | ×2 | Hold the thread's follow-up until the end of the block or this process; False at once when another holds it. | `src/lib/threads/workspace_follow_up_store.py:134-136` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×1 | ×1 |  | `src/lib/threads/workspace_follow_up_store.py:28` |
| [`PendingWake`](#interface-PendingWake) | class | ×1 | ×2 | The turn the agent is woken for after its merge landed. | `src/lib/threads/workspace_follow_up_store.py:97-102` |
| [`WakeColumn`](#interface-WakeColumn) | constant | ×1 | ×1 |  | `src/lib/threads/workspace_follow_up_store.py:37` |
| [`CONTINUATION_WAIT_SECONDS`](#interface-CONTINUATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:38` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:33` |
| [`MergeStep`](#interface-MergeStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:31` |
| [`ReviewStep`](#interface-ReviewStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:30` |
| [`WakeStep`](#interface-WakeStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:32` |
| [`awaited_continuation_lock`](#interface-awaited_continuation_lock) | function | ×0 | ×0 | The `continuation_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`. | `src/lib/threads/workspace_follow_up_store.py:144-146` |
| [`awaited_folder_lock`](#interface-awaited_folder_lock) | function | ×0 | ×0 | The `folder_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`. | `src/lib/threads/workspace_follow_up_store.py:154-156` |
| [`call_off_merge`](#interface-call_off_merge) | function | ×0 | ×0 | Whether a merge was called off: one that did not start yet, or the one to follow a review. | `src/lib/threads/workspace_follow_up_store.py:382-395` |
| [`claim_landing`](#interface-claim_landing) | function | ×0 | ×0 | Whether the waiting merge was moved to `starting`; not when a message had it wait for another turn than *turn*. | `src/lib/threads/workspace_follow_up_store.py:339-347` |
| [`continuation_lock`](#interface-continuation_lock) | function | ×0 | ×0 | Keep the thread from being moved to another folder; False at once while it is being moved. | `src/lib/threads/workspace_follow_up_store.py:139-141` |
| [`drop_planned_turn`](#interface-drop_planned_turn) | function | ×0 | ×0 | Whether the agent was still to be woken after the landing, which it no longer is. | `src/lib/threads/workspace_follow_up_store.py:419-421` |
| [`drop_wake`](#interface-drop_wake) | function | ×0 | ×0 | Whether there was a wake to drop; False when a message of the user took its place. | `src/lib/threads/workspace_follow_up_store.py:475-478` |
| [`drop_worktree_request`](#interface-drop_worktree_request) | function | ×0 | ×0 | Whether there was a request to drop. | `src/lib/threads/workspace_follow_up_store.py:461-463` |
| [`due_worktree_requests`](#interface-due_worktree_requests) | function | ×0 | ×0 | By thread; a request is due once the thread has no follow-up and no merge of its workspace starts or runs. | `src/lib/threads/workspace_follow_up_store.py:250-259` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:410-411` |
| [`folder_lock`](#interface-folder_lock) | function | ×0 | ×0 | Keep turns from starting in the workspace and it from being merged, released or synced; False at once when held. | `src/lib/threads/workspace_follow_up_store.py:149-151` |
| [`follow_up_of`](#interface-follow_up_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:274-279` |
| [`insert_follow_up`](#interface-insert_follow_up) | function | ×0 | ×0 | Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one. | `src/lib/threads/workspace_follow_up_store.py:282-294` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:26` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Whether this caller moved the follow-up on: of several, one gets True and does the step. | `src/lib/threads/workspace_follow_up_store.py:297-315` |
| [`move_wake`](#interface-move_wake) | function | ×0 | ×0 | `move_follow_up` for a wake of the agent. | `src/lib/threads/workspace_follow_up_store.py:318-323` |
| [`pause_waiting_merge`](#interface-pause_waiting_merge) | function | ×0 | ×0 | Pause a waiting merge and answer the thread's follow-up. With none, *review_limit* used-up reviews count from zero. | `src/lib/threads/workspace_follow_up_store.py:361-374` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | By the thread that asked. | `src/lib/threads/workspace_follow_up_store.py:243-247` |
| [`reinstate_merge`](#interface-reinstate_merge) | function | ×0 | ×0 | Whether a called-off merge follows its review again; not once the review's result is being told. | `src/lib/threads/workspace_follow_up_store.py:398-407` |
| [`replace_told_review`](#interface-replace_told_review) | function | ×0 | ×0 | Whether *merge* took the place of the review whose result was told; not when it was called off. | `src/lib/threads/workspace_follow_up_store.py:350-358` |
| [`reset_review_rounds`](#interface-reset_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:492-493` |
| [`resting_workspaces`](#interface-resting_workspaces) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:262-271` |
| [`resume_merge`](#interface-resume_merge) | function | ×0 | ×0 | Have a paused merge wait for *turn*; None: for the turn it waited for before. | `src/lib/threads/workspace_follow_up_store.py:377-379` |
| [`review_rounds`](#interface-review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:481-484` |
| [`settle_with_ended_workspace`](#interface-settle_with_ended_workspace) | function | ×0 | ×0 | End the workspace's follow-up; a landed merge whose agent is to be woken becomes its `PendingWake`. | `src/lib/threads/workspace_follow_up_store.py:432-446` |
| [`store_review_rounds`](#interface-store_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:487-489` |
| [`store_worktree_request`](#interface-store_worktree_request) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:455-458` |
| [`worktree_request_of`](#interface-worktree_request_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:449-452` |

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:42-46` · class · ×3 files · ×6 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-WorktreeRequest"></a>

**`WorktreeRequest`** · `src/lib/threads/workspace_follow_up_store.py:115-120` · class · ×3 files · ×9 uses

```python
class WorktreeRequest(_StoredModel)
```

The change a reading agent asked a worktree for.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/threads/workspace_follow_up_store.py:105` · constant · ×2 files · ×6 uses

```python
PendingFollowUp
```

<a id="interface-PendingMerge"></a>

**`PendingMerge`** · `src/lib/threads/workspace_follow_up_store.py:76-94` · class · ×2 files · ×15 uses

```python
class PendingMerge(_FollowUp)
```

A merge until it landed or was given up, the agent's fixes of failed landings included.

<a id="interface-PendingReview"></a>

**`PendingReview`** · `src/lib/threads/workspace_follow_up_store.py:69-73` · class · ×2 files · ×8 uses

```python
class PendingReview(_FollowUp)
```

<a id="interface-RestingWorkspace"></a>

**`RestingWorkspace`** · `src/lib/threads/workspace_follow_up_store.py:124-131` · class · ×2 files · ×6 uses

```python
class RestingWorkspace
```

An open workspace without a follow-up.

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/threads/workspace_follow_up_store.py:134-136` · function · ×2 files · ×2 uses

```python
def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the thread's follow-up until the end of the block or this process; False at once when another holds it.

<a id="interface-MAX_FIX_ATTEMPTS"></a>

**`MAX_FIX_ATTEMPTS`** · `src/lib/threads/workspace_follow_up_store.py:28` · constant · ×1 files · ×1 uses

```python
MAX_FIX_ATTEMPTS
```

<a id="interface-PendingWake"></a>

**`PendingWake`** · `src/lib/threads/workspace_follow_up_store.py:97-102` · class · ×1 files · ×2 uses

```python
class PendingWake(_FollowUp)
```

The turn the agent is woken for after its merge landed.

<a id="interface-WakeColumn"></a>

**`WakeColumn`** · `src/lib/threads/workspace_follow_up_store.py:37` · constant · ×1 files · ×1 uses

```python
WakeColumn
```

<a id="interface-CONTINUATION_WAIT_SECONDS"></a>

**`CONTINUATION_WAIT_SECONDS`** · `src/lib/threads/workspace_follow_up_store.py:38` · constant · ×0 files · ×0 uses

```python
CONTINUATION_WAIT_SECONDS
```

<a id="interface-FollowUpStep"></a>

**`FollowUpStep`** · `src/lib/threads/workspace_follow_up_store.py:33` · constant · ×0 files · ×0 uses

```python
FollowUpStep
```

<a id="interface-MergeStep"></a>

**`MergeStep`** · `src/lib/threads/workspace_follow_up_store.py:31` · constant · ×0 files · ×0 uses

```python
MergeStep
```

<a id="interface-ReviewStep"></a>

**`ReviewStep`** · `src/lib/threads/workspace_follow_up_store.py:30` · constant · ×0 files · ×0 uses

```python
ReviewStep
```

<a id="interface-WakeStep"></a>

**`WakeStep`** · `src/lib/threads/workspace_follow_up_store.py:32` · constant · ×0 files · ×0 uses

```python
WakeStep
```

<a id="interface-awaited_continuation_lock"></a>

**`awaited_continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:144-146` · function · ×0 files · ×0 uses

```python
def awaited_continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

The `continuation_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-awaited_folder_lock"></a>

**`awaited_folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:154-156` · function · ×0 files · ×0 uses

```python
def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

The `folder_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-call_off_merge"></a>

**`call_off_merge`** · `src/lib/threads/workspace_follow_up_store.py:382-395` · function · ×0 files · ×0 uses

```python
def call_off_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a merge was called off: one that did not start yet, or the one to follow a review.

<a id="interface-claim_landing"></a>

**`claim_landing`** · `src/lib/threads/workspace_follow_up_store.py:339-347` · function · ×0 files · ×0 uses

```python
def claim_landing(pool: ConnectionPool, thread_id: str, turn: str | None) -> bool
```

Whether the waiting merge was moved to `starting`; not when a message had it wait for another turn than *turn*.

<a id="interface-continuation_lock"></a>

**`continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:139-141` · function · ×0 files · ×0 uses

```python
def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Keep the thread from being moved to another folder; False at once while it is being moved.

<a id="interface-drop_planned_turn"></a>

**`drop_planned_turn`** · `src/lib/threads/workspace_follow_up_store.py:419-421` · function · ×0 files · ×0 uses

```python
async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool
```

Whether the agent was still to be woken after the landing, which it no longer is.

<a id="interface-drop_wake"></a>

**`drop_wake`** · `src/lib/threads/workspace_follow_up_store.py:475-478` · function · ×0 files · ×0 uses

```python
async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool
```

Whether there was a wake to drop; False when a message of the user took its place.

<a id="interface-drop_worktree_request"></a>

**`drop_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:461-463` · function · ×0 files · ×0 uses

```python
async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool
```

Whether there was a request to drop.

<a id="interface-due_worktree_requests"></a>

**`due_worktree_requests`** · `src/lib/threads/workspace_follow_up_store.py:250-259` · function · ×0 files · ×0 uses

```python
def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]
```

By thread; a request is due once the thread has no follow-up and no merge of its workspace starts or runs.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:410-411` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

<a id="interface-folder_lock"></a>

**`folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:149-151` · function · ×0 files · ×0 uses

```python
def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

Keep turns from starting in the workspace and it from being merged, released or synced; False at once when held.

<a id="interface-follow_up_of"></a>

**`follow_up_of`** · `src/lib/threads/workspace_follow_up_store.py:274-279` · function · ×0 files · ×0 uses

```python
def follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None
```

<a id="interface-insert_follow_up"></a>

**`insert_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:282-294` · function · ×0 files · ×0 uses

```python
def insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None
```

Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_follow_up_store.py:26` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:297-315` · function · ×0 files · ×0 uses

```python
async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    fix_attempt: int | None = None,
) -> bool
```

Whether this caller moved the follow-up on: of several, one gets True and does the step.

*turn* and *fix_attempt* stay as stored when None.

<a id="interface-move_wake"></a>

**`move_wake`** · `src/lib/threads/workspace_follow_up_store.py:318-323` · function · ×0 files · ×0 uses

```python
async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, used_tries: int
) -> bool
```

`move_follow_up` for a wake of the agent.

<a id="interface-pause_waiting_merge"></a>

**`pause_waiting_merge`** · `src/lib/threads/workspace_follow_up_store.py:361-374` · function · ×0 files · ×0 uses

```python
def pause_waiting_merge(pool: ConnectionPool, thread_id: str, review_limit: int) -> PendingFollowUp | None
```

Pause a waiting merge and answer the thread's follow-up. With none, *review_limit* used-up reviews count from zero.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/threads/workspace_follow_up_store.py:243-247` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

By the thread that asked.

<a id="interface-reinstate_merge"></a>

**`reinstate_merge`** · `src/lib/threads/workspace_follow_up_store.py:398-407` · function · ×0 files · ×0 uses

```python
def reinstate_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a called-off merge follows its review again; not once the review's result is being told.

<a id="interface-replace_told_review"></a>

**`replace_told_review`** · `src/lib/threads/workspace_follow_up_store.py:350-358` · function · ×0 files · ×0 uses

```python
def replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> bool
```

Whether *merge* took the place of the review whose result was told; not when it was called off.

<a id="interface-reset_review_rounds"></a>

**`reset_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:492-493` · function · ×0 files · ×0 uses

```python
def reset_review_rounds(connection: Connection, thread_id: str) -> None
```

<a id="interface-resting_workspaces"></a>

**`resting_workspaces`** · `src/lib/threads/workspace_follow_up_store.py:262-271` · function · ×0 files · ×0 uses

```python
def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]
```

<a id="interface-resume_merge"></a>

**`resume_merge`** · `src/lib/threads/workspace_follow_up_store.py:377-379` · function · ×0 files · ×0 uses

```python
async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None
```

Have a paused merge wait for *turn*; None: for the turn it waited for before.

<a id="interface-review_rounds"></a>

**`review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:481-484` · function · ×0 files · ×0 uses

```python
def review_rounds(pool: ConnectionPool, thread_id: str) -> int
```

<a id="interface-settle_with_ended_workspace"></a>

**`settle_with_ended_workspace`** · `src/lib/threads/workspace_follow_up_store.py:432-446` · function · ×0 files · ×0 uses

```python
def settle_with_ended_workspace(connection: Connection, workspace_id: str, *, is_landed: bool) -> None
```

End the workspace's follow-up; a landed merge whose agent is to be woken becomes its `PendingWake`.

<a id="interface-store_review_rounds"></a>

**`store_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:487-489` · function · ×0 files · ×0 uses

```python
def store_review_rounds(pool: ConnectionPool, thread_id: str, rounds: int) -> None
```

<a id="interface-store_worktree_request"></a>

**`store_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:455-458` · function · ×0 files · ×0 uses

```python
def store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None
```

<a id="interface-worktree_request_of"></a>

**`worktree_request_of`** · `src/lib/threads/workspace_follow_up_store.py:449-452` · function · ×0 files · ×0 uses

```python
def worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None
```
