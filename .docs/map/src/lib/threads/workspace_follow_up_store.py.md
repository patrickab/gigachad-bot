# `src/lib/threads/workspace_follow_up_store.py`

What the backend still has to do for a thread's workspace, as stored, and the locks its steps run under.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×3 | ×6 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:63-67` |
| [`WorktreeRequest`](#interface-WorktreeRequest) | class | ×3 | ×9 | The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there. | `src/lib/threads/workspace_follow_up_store.py:104-109` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | class | ×2 | ×22 | A follow-up as stored: how far it got and the engine turn of the asking thread it waits for. | `src/lib/threads/workspace_follow_up_store.py:70-101` |
| [`RestingWorkspace`](#interface-RestingWorkspace) | class | ×2 | ×6 | An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them. | `src/lib/threads/workspace_follow_up_store.py:113-120` |
| [`WakeColumn`](#interface-WakeColumn) | constant | ×1 | ×1 |  | `src/lib/threads/workspace_follow_up_store.py:57` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×1 | ×1 | Hold the thread's follow-up against every other caller, gone with this process; False when another holds it. | `src/lib/threads/workspace_follow_up_store.py:123-125` |
| [`CONTINUATION_WAIT_SECONDS`](#interface-CONTINUATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:59` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:51` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:45` |
| [`awaited_continuation_lock`](#interface-awaited_continuation_lock) | function | ×0 | ×0 | The same lock for moving the thread or taking its message back; waits as `_awaited_lock`. | `src/lib/threads/workspace_follow_up_store.py:133-135` |
| [`awaited_folder_lock`](#interface-awaited_folder_lock) | function | ×0 | ×0 | The same lock for starting a turn in it or releasing it; waits as `_awaited_lock`. | `src/lib/threads/workspace_follow_up_store.py:146-148` |
| [`call_off_merge`](#interface-call_off_merge) | function | ×0 | ×0 | Whether a merge that did not start yet was dropped, or the one after a review under way. | `src/lib/threads/workspace_follow_up_store.py:376-389` |
| [`claim_landing`](#interface-claim_landing) | function | ×0 | ×0 | Move a merge in `waiting` to `starting` if it still waits for *turn*, or still for none: a message may have changed… | `src/lib/threads/workspace_follow_up_store.py:333-341` |
| [`continuation_lock`](#interface-continuation_lock) | function | ×0 | ×0 | Keep the thread from being moved to another folder; never waits: False while it is being moved. | `src/lib/threads/workspace_follow_up_store.py:128-130` |
| [`drop_planned_turn`](#interface-drop_planned_turn) | function | ×0 | ×0 | The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be. | `src/lib/threads/workspace_follow_up_store.py:414-416` |
| [`drop_wake`](#interface-drop_wake) | function | ×0 | ×0 | The agent is not woken any more; False when a message of the user took the wake's place. | `src/lib/threads/workspace_follow_up_store.py:472-475` |
| [`drop_worktree_request`](#interface-drop_worktree_request) | function | ×0 | ×0 | The request is carried out or given up; whether there was one. | `src/lib/threads/workspace_follow_up_store.py:458-460` |
| [`due_worktree_requests`](#interface-due_worktree_requests) | function | ×0 | ×0 | By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it. | `src/lib/threads/workspace_follow_up_store.py:245-254` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 | Nothing is pending on the thread's workspace any more. | `src/lib/threads/workspace_follow_up_store.py:404-406` |
| [`folder_lock`](#interface-folder_lock) | function | ×0 | ×0 | Hold the workspace's folder for what the backend starts by itself (a landing, a conflict, parking). | `src/lib/threads/workspace_follow_up_store.py:138-143` |
| [`follow_up_of`](#interface-follow_up_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:269-274` |
| [`insert_follow_up`](#interface-insert_follow_up) | function | ×0 | ×0 | Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one. | `src/lib/threads/workspace_follow_up_store.py:277-289` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:43` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Move the thread's follow-up on; only the one caller that gets True goes on. | `src/lib/threads/workspace_follow_up_store.py:292-310` |
| [`move_wake`](#interface-move_wake) | function | ×0 | ×0 | `move_follow_up` for a wake of the agent, stored in *column*. | `src/lib/threads/workspace_follow_up_store.py:313-317` |
| [`pause_waiting_merge`](#interface-pause_waiting_merge) | function | ×0 | ×0 | The thread's follow-up, a scheduled merge or next try paused; *review_limit* used-up reviews count from zero. | `src/lib/threads/workspace_follow_up_store.py:355-368` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | Every pending follow-up by the thread that asked. | `src/lib/threads/workspace_follow_up_store.py:238-242` |
| [`reinstate_merge`](#interface-reinstate_merge) | function | ×0 | ×0 | Whether a called-off merge follows its review again; not once the result is being told, which says what follows. | `src/lib/threads/workspace_follow_up_store.py:392-401` |
| [`replace_told_review`](#interface-replace_told_review) | function | ×0 | ×0 | Whether *merge* took the place of the review whose result was told; not when its merge was called off. | `src/lib/threads/workspace_follow_up_store.py:344-352` |
| [`reset_review_rounds`](#interface-reset_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:489-490` |
| [`resting_workspaces`](#interface-resting_workspaces) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:257-266` |
| [`resume_merge`](#interface-resume_merge) | function | ×0 | ×0 | Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None. | `src/lib/threads/workspace_follow_up_store.py:371-373` |
| [`review_rounds`](#interface-review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:478-481` |
| [`settle_with_ended_workspace`](#interface-settle_with_ended_workspace) | function | ×0 | ×0 | End the follow-up of a workspace that ended; after a landing, one whose agent is to be woken becomes that turn. | `src/lib/threads/workspace_follow_up_store.py:427-442` |
| [`store_review_rounds`](#interface-store_review_rounds) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:484-486` |
| [`store_worktree_request`](#interface-store_worktree_request) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:451-455` |
| [`worktree_request_of`](#interface-worktree_request_of) | function | ×0 | ×0 |  | `src/lib/threads/workspace_follow_up_store.py:445-448` |

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:63-67` · class · ×3 files · ×6 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-WorktreeRequest"></a>

**`WorktreeRequest`** · `src/lib/threads/workspace_follow_up_store.py:104-109` · class · ×3 files · ×9 uses

```python
class WorktreeRequest(BaseModel)
```

The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/threads/workspace_follow_up_store.py:70-101` · class · ×2 files · ×22 uses

```python
class PendingFollowUp(BaseModel)
```

A follow-up as stored: how far it got and the engine turn of the asking thread it waits for.

- `turn`: None when it waits for no turn of that thread, as after a click on an idle one
- `review`: `attempt` is its number since the user last had a say
- `fix`: stored from the start of the merge on; `attempt` is None until a landing failed
- `skips_gates`: its landings run no gates, the ones after a fix included
- `is_merge_called_off`: the agent held the merge during the review, so none follows it by itself
- `continue`: `attempt` counts the failed tries to wake the agent
- `after_merge`: the agent's notes for the turn after the landing, empty when it left none; None: it is not woken
- `new_worktree`: that turn goes on with the notes in a fresh worktree, instead of reporting from the main checkout

<a id="interface-RestingWorkspace"></a>

**`RestingWorkspace`** · `src/lib/threads/workspace_follow_up_store.py:113-120` · class · ×2 files · ×6 uses

```python
class RestingWorkspace
```

An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them.

<a id="interface-WakeColumn"></a>

**`WakeColumn`** · `src/lib/threads/workspace_follow_up_store.py:57` · constant · ×1 files · ×1 uses

```python
WakeColumn
```

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/threads/workspace_follow_up_store.py:123-125` · function · ×1 files · ×1 uses

```python
def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the thread's follow-up against every other caller, gone with this process; False when another holds it.

<a id="interface-CONTINUATION_WAIT_SECONDS"></a>

**`CONTINUATION_WAIT_SECONDS`** · `src/lib/threads/workspace_follow_up_store.py:59` · constant · ×0 files · ×0 uses

```python
CONTINUATION_WAIT_SECONDS
```

<a id="interface-FollowUpStep"></a>

**`FollowUpStep`** · `src/lib/threads/workspace_follow_up_store.py:51` · constant · ×0 files · ×0 uses

```python
FollowUpStep
```

<a id="interface-MAX_FIX_ATTEMPTS"></a>

**`MAX_FIX_ATTEMPTS`** · `src/lib/threads/workspace_follow_up_store.py:45` · constant · ×0 files · ×0 uses

```python
MAX_FIX_ATTEMPTS
```

<a id="interface-awaited_continuation_lock"></a>

**`awaited_continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:133-135` · function · ×0 files · ×0 uses

```python
def awaited_continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

The same lock for moving the thread or taking its message back; waits as `_awaited_lock`.

<a id="interface-awaited_folder_lock"></a>

**`awaited_folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:146-148` · function · ×0 files · ×0 uses

```python
def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

The same lock for starting a turn in it or releasing it; waits as `_awaited_lock`.

<a id="interface-call_off_merge"></a>

**`call_off_merge`** · `src/lib/threads/workspace_follow_up_store.py:376-389` · function · ×0 files · ×0 uses

```python
def call_off_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a merge that did not start yet was dropped, or the one after a review under way.

<a id="interface-claim_landing"></a>

**`claim_landing`** · `src/lib/threads/workspace_follow_up_store.py:333-341` · function · ×0 files · ×0 uses

```python
def claim_landing(pool: ConnectionPool, thread_id: str, turn: str | None) -> bool
```

Move a merge in `waiting` to `starting` if it still waits for *turn*, or still for none: a message may have changed that.

<a id="interface-continuation_lock"></a>

**`continuation_lock`** · `src/lib/threads/workspace_follow_up_store.py:128-130` · function · ×0 files · ×0 uses

```python
def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Keep the thread from being moved to another folder; never waits: False while it is being moved.

<a id="interface-drop_planned_turn"></a>

**`drop_planned_turn`** · `src/lib/threads/workspace_follow_up_store.py:414-416` · function · ×0 files · ×0 uses

```python
async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool
```

The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be.

<a id="interface-drop_wake"></a>

**`drop_wake`** · `src/lib/threads/workspace_follow_up_store.py:472-475` · function · ×0 files · ×0 uses

```python
async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool
```

The agent is not woken any more; False when a message of the user took the wake's place.

<a id="interface-drop_worktree_request"></a>

**`drop_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:458-460` · function · ×0 files · ×0 uses

```python
async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool
```

The request is carried out or given up; whether there was one.

<a id="interface-due_worktree_requests"></a>

**`due_worktree_requests`** · `src/lib/threads/workspace_follow_up_store.py:245-254` · function · ×0 files · ×0 uses

```python
def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]
```

By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:404-406` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

Nothing is pending on the thread's workspace any more.

<a id="interface-folder_lock"></a>

**`folder_lock`** · `src/lib/threads/workspace_follow_up_store.py:138-143` · function · ×0 files · ×0 uses

```python
def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the workspace's folder for what the backend starts by itself (a landing, a conflict, parking).

Never waits: False when another holds it.

<a id="interface-follow_up_of"></a>

**`follow_up_of`** · `src/lib/threads/workspace_follow_up_store.py:269-274` · function · ×0 files · ×0 uses

```python
def follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None
```

<a id="interface-insert_follow_up"></a>

**`insert_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:277-289` · function · ×0 files · ×0 uses

```python
def insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None
```

Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_follow_up_store.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/threads/workspace_follow_up_store.py:292-310` · function · ×0 files · ×0 uses

```python
async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    attempt: int | None = None,
) -> bool
```

Move the thread's follow-up on; only the one caller that gets True goes on.

*turn* (the one it now waits for) and *attempt* stay as stored when None.

<a id="interface-move_wake"></a>

**`move_wake`** · `src/lib/threads/workspace_follow_up_store.py:313-317` · function · ×0 files · ×0 uses

```python
async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, attempt: int
) -> bool
```

`move_follow_up` for a wake of the agent, stored in *column*.

<a id="interface-pause_waiting_merge"></a>

**`pause_waiting_merge`** · `src/lib/threads/workspace_follow_up_store.py:355-368` · function · ×0 files · ×0 uses

```python
def pause_waiting_merge(pool: ConnectionPool, thread_id: str, review_limit: int) -> PendingFollowUp | None
```

The thread's follow-up, a scheduled merge or next try paused; *review_limit* used-up reviews count from zero.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/threads/workspace_follow_up_store.py:238-242` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

Every pending follow-up by the thread that asked.

<a id="interface-reinstate_merge"></a>

**`reinstate_merge`** · `src/lib/threads/workspace_follow_up_store.py:392-401` · function · ×0 files · ×0 uses

```python
def reinstate_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Whether a called-off merge follows its review again; not once the result is being told, which says what follows.

<a id="interface-replace_told_review"></a>

**`replace_told_review`** · `src/lib/threads/workspace_follow_up_store.py:344-352` · function · ×0 files · ×0 uses

```python
def replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingFollowUp) -> bool
```

Whether *merge* took the place of the review whose result was told; not when its merge was called off.

<a id="interface-reset_review_rounds"></a>

**`reset_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:489-490` · function · ×0 files · ×0 uses

```python
def reset_review_rounds(connection: Connection, thread_id: str) -> None
```

<a id="interface-resting_workspaces"></a>

**`resting_workspaces`** · `src/lib/threads/workspace_follow_up_store.py:257-266` · function · ×0 files · ×0 uses

```python
def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]
```

<a id="interface-resume_merge"></a>

**`resume_merge`** · `src/lib/threads/workspace_follow_up_store.py:371-373` · function · ×0 files · ×0 uses

```python
async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None
```

Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None.

<a id="interface-review_rounds"></a>

**`review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:478-481` · function · ×0 files · ×0 uses

```python
def review_rounds(pool: ConnectionPool, thread_id: str) -> int
```

<a id="interface-settle_with_ended_workspace"></a>

**`settle_with_ended_workspace`** · `src/lib/threads/workspace_follow_up_store.py:427-442` · function · ×0 files · ×0 uses

```python
def settle_with_ended_workspace(connection: Connection, workspace_id: str, *, is_landed: bool) -> None
```

End the follow-up of a workspace that ended; after a landing, one whose agent is to be woken becomes that turn.

<a id="interface-store_review_rounds"></a>

**`store_review_rounds`** · `src/lib/threads/workspace_follow_up_store.py:484-486` · function · ×0 files · ×0 uses

```python
def store_review_rounds(pool: ConnectionPool, thread_id: str, rounds: int) -> None
```

<a id="interface-store_worktree_request"></a>

**`store_worktree_request`** · `src/lib/threads/workspace_follow_up_store.py:451-455` · function · ×0 files · ×0 uses

```python
def store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None
```

<a id="interface-worktree_request_of"></a>

**`worktree_request_of`** · `src/lib/threads/workspace_follow_up_store.py:445-448` · function · ×0 files · ×0 uses

```python
def worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None
```
