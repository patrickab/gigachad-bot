# `src/lib/thread_workspaces.py`

Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/upstream.py`](upstream.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×3 | ×4 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:182-202` |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×2 | ×3 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/thread_workspaces.py:98-99` |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×1 | ×2 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/thread_workspaces.py:102-106` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×1 | ×1 |  | `src/lib/thread_workspaces.py:88` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×1 | ×3 | The thread works in no workspace. | `src/lib/thread_workspaces.py:94-95` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/thread_workspaces.py:206-216` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | class | ×1 | ×6 | A follow-up as stored: how far it got, since when, and the engine turn it waits for. | `src/lib/thread_workspaces.py:146-160` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×1 | ×1 | The files that conflict with the workspace's target branch. | `src/lib/thread_workspaces.py:109-113` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing; `reason` and `detail` say why one failed. | `src/lib/thread_workspaces.py:116-127` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:73` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:83` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: ask for the review's `brief`, or `fix` a failed landing (`attempt` 1 or 2). | `src/lib/thread_workspaces.py:139-143` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:84` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:80` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:77` |
| [`UNKNOWN_WORKSPACE`](#interface-UNKNOWN_WORKSPACE) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:79` |
| [`UNREGISTERED_REPOSITORY`](#interface-UNREGISTERED_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:78` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:75` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/thread_workspaces.py:163-167` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/thread_workspaces.py:170-179` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×0 | ×0 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/thread_workspaces.py:130-136` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:72` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/thread_workspaces.py:283-285` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/thread_workspaces.py:288-290` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict, put before the user's message. | `src/lib/thread_workspaces.py:391-397` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:354-364` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 | The note that tells the agent it works in a fresh worktree now, put before the user's message. | `src/lib/thread_workspaces.py:382-388` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 | Nothing is pending on the thread's workspace any more. | `src/lib/thread_workspaces.py:599-601` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×0 | ×0 | Hold the thread's follow-up against every other caller, gone with this process; False when another holds it. | `src/lib/thread_workspaces.py:498-500` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone. | `src/lib/thread_workspaces.py:372-374` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace for a Merge click and have the landing watched; `FollowUpPending` while one is. | `src/lib/thread_workspaces.py:427-442` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:70` |
| [`mark_continuation_told`](#interface-mark_continuation_told) | function | ×0 | ×0 | Record that a message with `continuation_message` of *workspace* reached the thread's agent. | `src/lib/thread_workspaces.py:377-379` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Move the thread's follow-up on; only the one caller that gets True goes on. | `src/lib/thread_workspaces.py:578-596` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, select its preview and write its context file. | `src/lib/thread_workspaces.py:246-267` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | Every pending follow-up by the thread that clicked. | `src/lib/thread_workspaces.py:491-495` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:465-482` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:270-280` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/thread_workspaces.py:453-462` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Have the agent asked for its brief, after which the review starts by itself; `FollowUpPending` while one is. | `src/lib/thread_workspaces.py:400-414` |
| [`review`](#interface-review) | function | ×0 | ×0 | Start the review of the thread's workspace with the agent's *brief*; the workspace in state `reviewing`. | `src/lib/thread_workspaces.py:417-424` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/thread_workspaces.py:307-312` |
| [`start_landing`](#interface-start_landing) | function | ×0 | ×0 | Start the landing of a follow-up claimed in step `starting`, which then waits for its end. | `src/lib/thread_workspaces.py:445-450` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/thread_workspaces.py:485-488` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget that *conflict* was told: the send carrying it did not reach the agent. | `src/lib/thread_workspaces.py:367-369` |
| [`workspace_for_turn`](#interface-workspace_for_turn) | function | ×0 | ×0 | The workspace the thread's next turn runs in; None when it has none. | `src/lib/thread_workspaces.py:315-331` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/thread_workspaces.py:293-304` |

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:182-202` · class · ×3 files · ×4 uses

```python
class ThreadWorkspace(BaseModel)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:98-99` · class · ×2 files · ×3 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/thread_workspaces.py:102-106` · class · ×1 files · ×2 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-FollowUpStep"></a>

**`FollowUpStep`** · `src/lib/thread_workspaces.py:88` · constant · ×1 files · ×1 uses

```python
FollowUpStep
```

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:94-95` · class · ×1 files · ×3 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/thread_workspaces.py:206-216` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/thread_workspaces.py:146-160` · class · ×1 files · ×6 uses

```python
class PendingFollowUp(FollowUp)
```

A follow-up as stored: how far it got, since when, and the engine turn it waits for.

A `fix` is stored from the Merge click on; its `attempt` is None until a landing failed.

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/thread_workspaces.py:109-113` · class · ×1 files · ×1 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/thread_workspaces.py:116-127` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing; `reason` and `detail` say why one failed.

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/thread_workspaces.py:73` · constant · ×0 files · ×0 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/thread_workspaces.py:83` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/thread_workspaces.py:139-143` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: ask for the review's `brief`, or `fix` a failed landing (`attempt` 1 or 2).

<a id="interface-MAX_FIX_ATTEMPTS"></a>

**`MAX_FIX_ATTEMPTS`** · `src/lib/thread_workspaces.py:84` · constant · ×0 files · ×0 uses

```python
MAX_FIX_ATTEMPTS
```

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/thread_workspaces.py:80` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/thread_workspaces.py:77` · constant · ×0 files · ×0 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-UNKNOWN_WORKSPACE"></a>

**`UNKNOWN_WORKSPACE`** · `src/lib/thread_workspaces.py:79` · constant · ×0 files · ×0 uses

```python
UNKNOWN_WORKSPACE
```

<a id="interface-UNREGISTERED_REPOSITORY"></a>

**`UNREGISTERED_REPOSITORY`** · `src/lib/thread_workspaces.py:78` · constant · ×0 files · ×0 uses

```python
UNREGISTERED_REPOSITORY
```

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/thread_workspaces.py:75` · constant · ×0 files · ×0 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/thread_workspaces.py:163-167` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(BaseModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/thread_workspaces.py:170-179` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(BaseModel)
```

The full gates on the landed commit.

- `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
- `failing`: the failed gate's command or what broke

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/thread_workspaces.py:130-136` · class · ×0 files · ×0 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/thread_workspaces.py:72` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/thread_workspaces.py:283-285` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/thread_workspaces.py:288-290` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/thread_workspaces.py:391-397` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict, put before the user's message.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/thread_workspaces.py:354-364` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/thread_workspaces.py:382-388` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

The note that tells the agent it works in a fresh worktree now, put before the user's message.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/thread_workspaces.py:599-601` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

Nothing is pending on the thread's workspace any more.

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/thread_workspaces.py:498-500` · function · ×0 files · ×0 uses

```python
def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the thread's follow-up against every other caller, gone with this process; False when another holds it.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/thread_workspaces.py:372-374` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone.

<a id="interface-land"></a>

**`land`** · `src/lib/thread_workspaces.py:427-442` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Land the thread's workspace for a Merge click and have the landing watched; `FollowUpPending` while one is.

The answer is the workspace in state `landing`.

<a id="interface-log"></a>

**`log`** · `src/lib/thread_workspaces.py:70` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_continuation_told"></a>

**`mark_continuation_told`** · `src/lib/thread_workspaces.py:377-379` · function · ×0 files · ×0 uses

```python
async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None
```

Record that a message with `continuation_message` of *workspace* reached the thread's agent.

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/thread_workspaces.py:578-596` · function · ×0 files · ×0 uses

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

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/thread_workspaces.py:246-267` · function · ×0 files · ×0 uses

```python
async def open_workspace(cwd: Path, title: str, owner: str) -> OpenedWorkspace | None
```

Open a workspace for a new thread in *cwd*, select its preview and write its context file.

None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/thread_workspaces.py:491-495` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

Every pending follow-up by the thread that clicked.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/thread_workspaces.py:465-482` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/thread_workspaces.py:270-280` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/thread_workspaces.py:453-462` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/thread_workspaces.py:400-414` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Have the agent asked for its brief, after which the review starts by itself; `FollowUpPending` while one is.

Only an open workspace can be reviewed: for any other the factory is asked at once, so its refusal reaches the user.

<a id="interface-review"></a>

**`review`** · `src/lib/thread_workspaces.py:417-424` · function · ×0 files · ×0 uses

```python
async def review(pool: ConnectionPool, thread_id: str, brief: str | None) -> ThreadWorkspace
```

Start the review of the thread's workspace with the agent's *brief*; the workspace in state `reviewing`.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/thread_workspaces.py:307-312` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-start_landing"></a>

**`start_landing`** · `src/lib/thread_workspaces.py:445-450` · function · ×0 files · ×0 uses

```python
async def start_landing(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Start the landing of a follow-up claimed in step `starting`, which then waits for its end.

<a id="interface-tell"></a>

**`tell`** · `src/lib/thread_workspaces.py:485-488` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/thread_workspaces.py:367-369` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str, conflict: WorkspaceConflict) -> None
```

Forget that *conflict* was told: the send carrying it did not reach the agent.

<a id="interface-workspace_for_turn"></a>

**`workspace_for_turn`** · `src/lib/thread_workspaces.py:315-331` · function · ×0 files · ×0 uses

```python
async def workspace_for_turn(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The workspace the thread's next turn runs in; None when it has none.

A landed workspace is replaced by a fresh one; `WorkspaceEnded` for a released one and while a turn still runs.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/thread_workspaces.py:293-304` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.
