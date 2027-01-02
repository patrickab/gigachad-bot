# `src/lib/threads/workspace_follow_up_store.py`

Database records of the backend's unfinished work on a thread's workspace, and the locks that work runs under.

A follow-up is what the backend still does by itself for a workspace: a review to hand over, a merge to finish or an agent to wake after it. Keeping it and a reading agent's request for a worktree in the database lets any backend worker continue it, one step at a time.

Consumes:
- The `thread_workspaces` table, with `thread_spares` to leave spare threads out
- A psycopg connection pool, also used for Postgres advisory locks

Provides:
- At most one follow-up per workspace: storing a second raises `FollowUpPending`
- Step changes as conditional updates, so of several callers one does the step
- Follow-up, continuation and folder locks that hold across processes, with waiting variants that give up after 10 s
- Holding, pausing, calling off and reinstating a merge, and turning a landed merge into the wake of its agent
- Ending a failed merge while keeping the wake planned after it, which the next merge stored as a new follow-up takes over
- The record, shared by all workers, of the stuck step the user was told about

Invariants:
- Acquire and release run on one worker thread in order, so a release also undoes an acquire whose caller was cancelled
- Lock holders are tracked in process, because Postgres grants a session a lock it already has

State:
- The `follow_up`, `worktree_request`, `failed_merge_plan`, `review_rounds` and `told_stuck_step` columns
- Per process and pool: the held locks, all on one pooled connection that is returned when none is held

Facts:
- The stored kind `fix` is the merge itself, `continue` the wake of the agent after a landing
- The kept plan overrides the new merge's wake fields and stays stored until a merge is called off, a review starts or the workspace ends; a message of the user does not drop it
- A review's `review_number` starts over once the user had a say, so its `request_id` tells reviews apart; it is empty in rows stored without one
- A broken lock connection frees every lock; the next use takes a new one and locks the held keys again
- `insert_follow_up` also raises `FollowUpPending` when the thread has no row
- A landed merge wakes the agent when `wake_notes` is not null, even if empty
- A worktree request is not due while the thread has a follow-up or a merge of its workspace is starting or landing

## Directory

- [`src/lib/threads/`](../threads.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×3 | ×6 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:43-47` |
| [`WorktreeRequest`](#interface-WorktreeRequest) | class | ×3 | ×12 | The change a reading agent asked a worktree for. | `src/lib/threads/workspace_follow_up_store.py:100-105` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | constant | ×2 | ×8 |  | `src/lib/threads/workspace_follow_up_store.py:96` |
| [`PendingMerge`](#interface-PendingMerge) | class | ×2 | ×22 | A merge until it landed or was given up, the agent's fixes of failed landings included. | `src/lib/threads/workspace_follow_up_store.py:63-85` |
| [`PendingReview`](#interface-PendingReview) | class | ×2 | ×11 |  | `src/lib/threads/workspace_follow_up_store.py:55-60` |
| [`RestingWorkspace`](#interface-RestingWorkspace) | class | ×2 | ×6 | An open workspace without a follow-up. | `src/lib/threads/workspace_follow_up_store.py:109-116` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×2 | ×2 | Hold the thread's follow-up until the end of the block or this process; False at once when another holds it. | `src/lib/threads/workspace_follow_up_store.py:119-121` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×1 | ×1 |  | `src/lib/threads/workspace_follow_up_store.py:28` |
| [`PendingWake`](#interface-PendingWake) | class | ×1 | ×3 | The turn the agent is woken for after its merge landed. | `src/lib/threads/workspace_follow_up_store.py:88-93` |
| [`WakeColumn`](#interface-WakeColumn) | constant | ×1 | ×1 |  | `src/lib/threads/workspace_follow_up_store.py:38` |
| [`CONTINUATION_WAIT_SECONDS`](#interface-CONTINUATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:39` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:33` |
| [`MergeStep`](#interface-MergeStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:31` |
| [`ReviewStep`](#interface-ReviewStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:30` |
| [`WakeStep`](#interface-WakeStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:32` |
| [`awaited_continuation_lock`](#interface-awaited_continuation_lock) | function | ×0 | ×0 | The `continuation_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`. | `src/lib/threads/workspace_follow_up_store.py:129-131` |
| [`awaited_folder_lock`](#interface-awaited_folder_lock) | function | ×0 | ×0 | The `folder_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`. | `src/lib/threads/workspace_follow_up_store.py:139-141` |
| [`awaited_follow_up_lock`](#interface-awaited_follow_up_lock) | function | ×0 | ×0 | The `follow_up_lock`; False only when another still holds it after *wait_seconds*. | `src/lib/threads/workspace_follow_up_store.py:145-155` |
| [`call_off_merge`](#interface-call_off_merge) | function | ×0 | ×0 | Whether a merge was called off: one that did not start yet, or the one to follow a review. | `src/lib/threads/workspace_follow_up_store.py:401-414` |
| [`claim_landing`](#interface-claim_landing) | function | ×0 | ×0 | Whether the waiting merge was moved to `starting`; not when a message had it wait for another turn than *turn*. | `src/lib/threads/workspace_follow_up_store.py:358-366` |
| [`clear_stuck_step_told`](#interface-clear_stuck_step_told) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:308-313` |
| [`continuation_lock`](#interface-continuation_lock) | function | ×0 | ×0 | Keep the thread from being moved to another folder; False at once while it is being moved. | `src/lib/threads/workspace_follow_up_store.py:124-126` |
| [`drop_failed_merge_plan`](#interface-drop_failed_merge_plan) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:454-455` |
| [`drop_planned_turn`](#interface-drop_planned_turn) | function | ×0 | ×0 | Whether the agent was still to be woken after the landing, which it no longer is. | `src/lib/threads/workspace_follow_up_store.py:463-465` |
| [`drop_wake`](#interface-drop_wake) | function | ×0 | ×0 | Whether there was a wake to drop; False when a message of the user took its place. | `src/lib/threads/workspace_follow_up_store.py:525-528` |
| [`drop_worktree_request`](#interface-drop_worktree_request) | function | ×0 | ×0 | Whether there was a request to drop. | `src/lib/threads/workspace_follow_up_store.py:511-513` |
| [`due_worktree_requests`](#interface-due_worktree_requests) | function | ×0 | ×0 | By thread; a request is due once the thread has no follow-up and no merge of its workspace starts or runs. | `src/lib/threads/workspace_follow_up_store.py:238-248` |
| [`end_failed_merge`](#interface-end_failed_merge) | function | ×0 | ×0 | End the thread's merge and keep the turn planned for after it for the next one. | `src/lib/threads/workspace_follow_up_store.py:438-440` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:429-430` |
| [`folder_lock`](#interface-folder_lock) | function | ×0 | ×0 | Keep turns from starting in the workspace and it from being merged, released or synced; False at once when held. | `src/lib/threads/workspace_follow_up_store.py:134-136` |
| [`follow_up_of`](#interface-follow_up_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:263-268` |
| [`insert_follow_up`](#interface-insert_follow_up) | function | ×0 | ×0 | Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one. | `src/lib/threads/workspace_follow_up_store.py:271-288` |
| [`is_stuck_step_told`](#interface-is_stuck_step_told) | function | ×0 | ×0 | Whether any worker told the user that *pending* keeps failing. | `src/lib/threads/workspace_follow_up_store.py:291-298` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:26` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Whether this caller moved the follow-up on: of several, one gets True and does the step. | `src/lib/threads/workspace_follow_up_store.py:316-334` |
| [`move_wake`](#interface-move_wake) | function | ×0 | ×0 | `move_follow_up` for a wake of the agent. | `src/lib/threads/workspace_follow_up_store.py:337-342` |
| [`pause_waiting_merge`](#interface-pause_waiting_merge) | function | ×0 | ×0 | Pause a waiting merge and answer the thread's follow-up. With none, *review_limit* used-up reviews count from zero. | `src/lib/threads/workspace_follow_up_store.py:380-393` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | By the thread that asked. | `src/lib/threads/workspace_follow_up_store.py:231-235` |
| [`reinstate_merge`](#interface-reinstate_merge) | function | ×0 | ×0 | Whether a called-off merge follows its review again; not once the review's result is being told. | `src/lib/threads/workspace_follow_up_store.py:417-426` |
| [`replace_told_review`](#interface-replace_told_review) | function | ×0 | ×0 | Whether *merge* took the place of the review whose result was told; not when it was called off. | `src/lib/threads/workspace_follow_up_store.py:369-377` |
| [`reset_review_rounds`](#interface-reset_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:542-543` |
| [`resting_workspaces`](#interface-resting_workspaces) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:251-260` |
| [`resume_merge`](#interface-resume_merge) | function | ×0 | ×0 | Have a paused merge wait for *turn*; None: for the turn it waited for before. | `src/lib/threads/workspace_follow_up_store.py:396-398` |
| [`review_rounds`](#interface-review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:531-534` |
| [`settle_with_ended_workspace`](#interface-settle_with_ended_workspace) | function | ×0 | ×0 | End the workspace's follow-up and failed merges' plans; a landed merge that wakes its agent becomes a `PendingWake`. | `src/lib/threads/workspace_follow_up_store.py:476-494` |
| [`store_review_rounds`](#interface-store_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:537-539` |
| [`store_stuck_step_told`](#interface-store_stuck_step_told) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:301-305` |
| [`store_worktree_request`](#interface-store_worktree_request) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:503-508` |
| [`worktree_request_of`](#interface-worktree_request_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:497-500` |

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:43-47` · class · ×3 files · ×6 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-WorktreeRequest"></a>

**`WorktreeRequest`** · `src/lib/threads/workspace_follow_up_store.py:100-105` · class · ×3 files · ×12 uses

```python
class WorktreeRequest(BaseModel)
```

The change a reading agent asked a worktree for.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/threads/workspace_follow_up_store.py:96` · constant · ×2 files · ×8 uses

```python
PendingFollowUp
```

<a id="interface-PendingMerge"></a>

**`PendingMerge`** · `src/lib/threads/workspace_follow_up_store.py:63-85` · class · ×2 files · ×22 uses

```python
class PendingMerge(_FollowUp)
```

A merge until it landed or was given up, the agent's fixes of failed landings included.

<a id="interface-PendingReview"></a>

**`PendingReview`** · `src/lib/threads/workspace_follow_up_store.py:55-60` · class · ×2 files · ×11 uses

```python
class PendingReview(_FollowUp)
```

<a id="interface-RestingWorkspace"></a>

**`RestingWorkspace`** · `src/lib/threads/workspace_follow_up_store.py:109-116` · class · ×2 files · ×6 uses

```python
class RestingWorkspace
```

An open workspace without a follow-up.

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/threads/workspace_follow_up_store.py:119-121` · function · ×2 files · ×2 uses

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

**`PendingWake`** · `src/lib/threads/workspace_follow_up_store.py:88-93` · class · ×1 files · ×3 uses

```python
class PendingWake(_FollowUp)
```

The turn the agent is woken for after its merge landed.

<a id="interface-WakeColumn"></a>

**`WakeColumn`** · `src/lib/threads/workspace_follow_up_store.py:38` · constant · ×1 files · ×1 uses

```python
WakeColumn
```

<a id="interface-CONTINUATION_WAIT_SECONDS"></a>

**`CONTINUATION_WAIT_SECONDS`** · `src/lib/threads/workspace_follow_up_store.py:39` · constant · ×0 files · ×0 uses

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

**`awaited_continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:129-131` · function · ×0 files · ×0 uses

```python
def awaited_continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

The `continuation_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-awaited_folder_lock"></a>

**`awaited_folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:139-141` · function · ×0 files · ×0 uses

```python
def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

The `folder_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-awaited_follow_up_lock"></a>

**`awaited_follow_up_lock`** · `src/lib/threads/workspace_follow_up_store.py:145-155` · function · ×0 files · ×0 uses

```python
async def awaited_follow_up_lock(
    pool: ConnectionPool, key: str, wait_seconds: float = CONTINUATION_WAIT_SECONDS
) -> AsyncIterator[bool]
```

The `follow_up_lock`; False only when another still holds it after *wait_seconds*.

<a id="interface-call_off_merge"></a>

**`call_off_merge`** · `src/lib/threads/workspace_follow_up_store.py:401-414` · function · ×0 files · ×0 uses

```python
def call_off_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a merge was called off: one that did not start yet, or the one to follow a review.

<a id="interface-claim_landing"></a>

**`claim_landing`** · `src/lib/threads/workspace_follow_up_store.py:358-366` · function · ×0 files · ×0 uses

```python
def claim_landing(pool: ConnectionPool, thread_id: str, turn: str | None) -> bool
```

Whether the waiting merge was moved to `starting`; not when a message had it wait for another turn than *turn*.

<a id="interface-clear_stuck_step_told"></a>

**`clear_stuck_step_told`** · `src/lib/threads/workspace_follow_up_store.py:308-313` · function · ×0 files · ×0 uses

```python
def clear_stuck_step_told(pool: ConnectionPool, thread_id: str) -> None
```

<a id="interface-continuation_lock"></a>

**`continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:124-126` · function · ×0 files · ×0 uses

```python
def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Keep the thread from being moved to another folder; False at once while it is being moved.

<a id="interface-drop_failed_merge_plan"></a>

**`drop_failed_merge_plan`** · `src/lib/threads/workspace_follow_up_store.py:454-455` · function · ×0 files · ×0 uses

```python
async def drop_failed_merge_plan(pool: ConnectionPool, thread_id: str) -> None
```

<a id="interface-drop_planned_turn"></a>

**`drop_planned_turn`** · `src/lib/threads/workspace_follow_up_store.py:463-465` · function · ×0 files · ×0 uses

```python
async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool
```

Whether the agent was still to be woken after the landing, which it no longer is.

<a id="interface-drop_wake"></a>

**`drop_wake`** · `src/lib/threads/workspace_follow_up_store.py:525-528` · function · ×0 files · ×0 uses

```python
async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool
```

Whether there was a wake to drop; False when a message of the user took its place.

<a id="interface-drop_worktree_request"></a>

**`drop_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:511-513` · function · ×0 files · ×0 uses

```python
async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool
```

Whether there was a request to drop.

<a id="interface-due_worktree_requests"></a>

**`due_worktree_requests`** · `src/lib/threads/workspace_follow_up_store.py:238-248` · function · ×0 files · ×0 uses

```python
def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]
```

By thread; a request is due once the thread has no follow-up and no merge of its workspace starts or runs.

<a id="interface-end_failed_merge"></a>

**`end_failed_merge`** · `src/lib/threads/workspace_follow_up_store.py:438-440` · function · ×0 files · ×0 uses

```python
async def end_failed_merge(pool: ConnectionPool, thread_id: str) -> None
```

End the thread's merge and keep the turn planned for after it for the next one.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:429-430` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

<a id="interface-folder_lock"></a>

**`folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:134-136` · function · ×0 files · ×0 uses

```python
def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

Keep turns from starting in the workspace and it from being merged, released or synced; False at once when held.

<a id="interface-follow_up_of"></a>

**`follow_up_of`** · `src/lib/threads/workspace_follow_up_store.py:263-268` · function · ×0 files · ×0 uses

```python
def follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None
```

<a id="interface-insert_follow_up"></a>

**`insert_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:271-288` · function · ×0 files · ×0 uses

```python
def insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None
```

Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one.

A merge takes over the plan a failed one left, which also stays stored in case this one does not start.

<a id="interface-is_stuck_step_told"></a>

**`is_stuck_step_told`** · `src/lib/threads/workspace_follow_up_store.py:291-298` · function · ×0 files · ×0 uses

```python
def is_stuck_step_told(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> bool
```

Whether any worker told the user that *pending* keeps failing.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_follow_up_store.py:26` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:316-334` · function · ×0 files · ×0 uses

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

**`move_wake`** · `src/lib/threads/workspace_follow_up_store.py:337-342` · function · ×0 files · ×0 uses

```python
async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, used_tries: int
) -> bool
```

`move_follow_up` for a wake of the agent.

<a id="interface-pause_waiting_merge"></a>

**`pause_waiting_merge`** · `src/lib/threads/workspace_follow_up_store.py:380-393` · function · ×0 files · ×0 uses

```python
def pause_waiting_merge(pool: ConnectionPool, thread_id: str, review_limit: int) -> PendingFollowUp | None
```

Pause a waiting merge and answer the thread's follow-up. With none, *review_limit* used-up reviews count from zero.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/threads/workspace_follow_up_store.py:231-235` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

By the thread that asked.

<a id="interface-reinstate_merge"></a>

**`reinstate_merge`** · `src/lib/threads/workspace_follow_up_store.py:417-426` · function · ×0 files · ×0 uses

```python
def reinstate_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a called-off merge follows its review again; not once the review's result is being told.

<a id="interface-replace_told_review"></a>

**`replace_told_review`** · `src/lib/threads/workspace_follow_up_store.py:369-377` · function · ×0 files · ×0 uses

```python
def replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> bool
```

Whether *merge* took the place of the review whose result was told; not when it was called off.

<a id="interface-reset_review_rounds"></a>

**`reset_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:542-543` · function · ×0 files · ×0 uses

```python
def reset_review_rounds(connection: Connection, thread_id: str) -> None
```

<a id="interface-resting_workspaces"></a>

**`resting_workspaces`** · `src/lib/threads/workspace_follow_up_store.py:251-260` · function · ×0 files · ×0 uses

```python
def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]
```

<a id="interface-resume_merge"></a>

**`resume_merge`** · `src/lib/threads/workspace_follow_up_store.py:396-398` · function · ×0 files · ×0 uses

```python
async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None
```

Have a paused merge wait for *turn*; None: for the turn it waited for before.

<a id="interface-review_rounds"></a>

**`review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:531-534` · function · ×0 files · ×0 uses

```python
def review_rounds(pool: ConnectionPool, thread_id: str) -> int
```

<a id="interface-settle_with_ended_workspace"></a>

**`settle_with_ended_workspace`** · `src/lib/threads/workspace_follow_up_store.py:476-494` · function · ×0 files · ×0 uses

```python
def settle_with_ended_workspace(connection: Connection, workspace_id: str, *, is_landed: bool) -> None
```

End the workspace's follow-up and failed merges' plans; a landed merge that wakes its agent becomes a `PendingWake`.

<a id="interface-store_review_rounds"></a>

**`store_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:537-539` · function · ×0 files · ×0 uses

```python
def store_review_rounds(pool: ConnectionPool, thread_id: str, rounds: int) -> None
```

<a id="interface-store_stuck_step_told"></a>

**`store_stuck_step_told`** · `src/lib/threads/workspace_follow_up_store.py:301-305` · function · ×0 files · ×0 uses

```python
def store_stuck_step_told(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> None
```

<a id="interface-store_worktree_request"></a>

**`store_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:503-508` · function · ×0 files · ×0 uses

```python
def store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None
```

<a id="interface-worktree_request_of"></a>

**`worktree_request_of`** · `src/lib/threads/workspace_follow_up_store.py:497-500` · function · ×0 files · ×0 uses

```python
def worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None
```
