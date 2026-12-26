# `src/lib/threads/thread_workspaces.py`

Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../foundation/git_worktree.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/decision_asks.py`](decision_asks.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×4 | ×9 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/threads/thread_workspaces.py:142-143` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×2 | ×5 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:138-139` |
| [`TurnPlace`](#interface-TurnPlace) | class | ×2 | ×5 | Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout. | `src/lib/threads/thread_workspaces.py:257-271` |
| [`WorkspaceBusy`](#interface-WorkspaceBusy) | class | ×2 | ×3 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:173-177` |
| [`MAX_REVIEWS`](#interface-MAX_REVIEWS) | constant | ×1 | ×3 |  | `src/lib/threads/thread_workspaces.py:124` |
| [`NoHeldMerge`](#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:204-211` |
| [`NoMergePending`](#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:197-201` |
| [`NotReading`](#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:157-163` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/threads/thread_workspaces.py:283-293` |
| [`ReviewLimitReached`](#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:188-194` |
| [`SessionBusy`](#interface-SessionBusy) | class | ×1 | ×1 | The session moves or its running turn is in the way: the same works in a moment. | `src/lib/threads/thread_workspaces.py:153-154` |
| [`SessionsAtWork`](#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:180-185` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:240-253` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing. | `src/lib/threads/thread_workspaces.py:227-237` |
| [`MergeUnderway`](#interface-MergeUnderway) | class | ×0 | ×0 | The workspace's merge starts or runs: a turn started now would lose its folder. | `src/lib/threads/thread_workspaces.py:146-150` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:121` |
| [`REVIEW_REQUEST`](#interface-REVIEW_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:125-128` |
| [`ShellPlace`](#interface-ShellPlace) | class | ×0 | ×0 | The folder a `!` command runs in. | `src/lib/threads/thread_workspaces.py:275-279` |
| [`TURN_END_WAIT_SECONDS`](#interface-TURN_END_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:134` |
| [`TurnStarter`](#interface-TurnStarter) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:132` |
| [`WorkingSession`](#interface-WorkingSession) | class | ×0 | ×0 | A session bound to the workspace that runs a turn, or waits in one for an answer. | `src/lib/threads/thread_workspaces.py:214-224` |
| [`WorkspaceParked`](#interface-WorkspaceParked) | class | ×0 | ×0 | The workspace was given back since the caller read it. | `src/lib/threads/thread_workspaces.py:166-170` |
| [`are_sessions_idle`](#interface-are_sessions_idle) | function | ×0 | ×0 | Whether no session bound to the thread's workspace works; also False while the engine does not answer. | `src/lib/threads/thread_workspaces.py:895-901` |
| [`as_shown`](#interface-as_shown) | function | ×0 | ×0 | *workspace* for the UI, with what only its folder and the engine know: uncommitted changes and the sessions at work. | `src/lib/threads/thread_workspaces.py:931-934` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/threads/thread_workspaces.py:373-375` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/threads/thread_workspaces.py:378-380` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict, put before the user's message. | `src/lib/threads/thread_workspaces.py:699-706` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/threads/thread_workspaces.py:608-620` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 | The note that tells the agent it works in a fresh worktree now, put before the user's message. | `src/lib/threads/thread_workspaces.py:663-673` |
| [`folder_for_turn`](#interface-folder_for_turn) | function | ×0 | ×0 | Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder. | `src/lib/threads/thread_workspaces.py:536-549` |
| [`folder_note`](#interface-folder_note) | function | ×0 | ×0 | What the agent must be told of the folder its turn runs in: that it reads, or that its worktree is new or back. | `src/lib/threads/thread_workspaces.py:649-660` |
| [`hold_merge`](#interface-hold_merge) | function | ×0 | ×0 | The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold. | `src/lib/threads/thread_workspaces.py:827-831` |
| [`is_bound_to_open`](#interface-is_bound_to_open) | function | ×0 | ×0 | Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory. | `src/lib/threads/thread_workspaces.py:552-554` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone. | `src/lib/threads/thread_workspaces.py:639-641` |
| [`kept_in_place`](#interface-kept_in_place) | function | ×0 | ×0 | Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace. | `src/lib/threads/thread_workspaces.py:558-569` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace without review and gates for a click and have the landing watched. | `src/lib/threads/thread_workspaces.py:841-856` |
| [`lift_hold`](#interface-lift_hold) | function | ×0 | ×0 | The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold. | `src/lib/threads/thread_workspaces.py:834-838` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:119` |
| [`mark_continuation_told`](#interface-mark_continuation_told) | function | ×0 | ×0 | Record that a message with `continuation_message` of *workspace* reached the thread's agent. | `src/lib/threads/thread_workspaces.py:644-646` |
| [`merge_after_review`](#interface-merge_after_review) | function | ×0 | ×0 | Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle. | `src/lib/threads/thread_workspaces.py:779-792` |
| [`merge_now`](#interface-merge_now) | function | ×0 | ×0 | Land without review and gates once the agent's running turn completed and every bound session is idle. | `src/lib/threads/thread_workspaces.py:795-803` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file. | `src/lib/threads/thread_workspaces.py:331-357` |
| [`park`](#interface-park) | function | ×0 | ×0 | Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`). | `src/lib/threads/thread_workspaces.py:1046-1050` |
| [`pause_merge`](#interface-pause_merge) | function | ×0 | ×0 | Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself. | `src/lib/threads/thread_workspaces.py:814-824` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace. | `src/lib/threads/thread_workspaces.py:406-429` |
| [`reading_message`](#interface-reading_message) | function | ×0 | ×0 | The note that tells the agent what it reads and how it gets to change something, put before the user's message. | `src/lib/threads/thread_workspaces.py:684-696` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/threads/thread_workspaces.py:997-1015` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/threads/thread_workspaces.py:360-370` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/threads/thread_workspaces.py:986-994` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Have the thread's agent start the review of its open workspace with a brief of its own, for a click. | `src/lib/threads/thread_workspaces.py:709-728` |
| [`request_worktree`](#interface-request_worktree) | function | ×0 | ×0 | Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request. | `src/lib/threads/thread_workspaces.py:731-739` |
| [`returned_message`](#interface-returned_message) | function | ×0 | ×0 | The note that tells an agent that was reading that it can change its worktree again. | `src/lib/threads/thread_workspaces.py:676-681` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/threads/thread_workspaces.py:397-402` |
| [`shell_place`](#interface-shell_place) | function | ×0 | ×0 | Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release. | `src/lib/threads/thread_workspaces.py:487-495` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number. | `src/lib/threads/thread_workspaces.py:742-761` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way. | `src/lib/threads/thread_workspaces.py:764-769` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/threads/thread_workspaces.py:1053-1056` |
| [`try_landing`](#interface-try_landing) | function | ×0 | ×0 | Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile. | `src/lib/threads/thread_workspaces.py:873-892` |
| [`unmerged_threads`](#interface-unmerged_threads) | function | ×0 | ×0 | The threads whose own workspace holds work its target lacks; asks git, not the factory. | `src/lib/threads/thread_workspaces.py:948-971` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent. | `src/lib/threads/thread_workspaces.py:634-636` |
| [`untold_conflict`](#interface-untold_conflict) | function | ×0 | ×0 | The *recorded* conflict, its files sorted, when it holds one the thread's agent was not told yet; now marked told. | `src/lib/threads/thread_workspaces.py:623-631` |
| [`working_sessions`](#interface-working_sessions) | function | ×0 | ×0 | The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not. | `src/lib/threads/thread_workspaces.py:904-916` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/threads/thread_workspaces.py:383-394` |
| [`workspace_targets`](#interface-workspace_targets) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory. | `src/lib/threads/thread_workspaces.py:323-328` |
| [`worktree_for_agent`](#interface-worktree_for_agent) | function | ×0 | ×0 | Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading. | `src/lib/threads/thread_workspaces.py:465-473` |

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:142-143` · class · ×4 files · ×9 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:138-139` · class · ×2 files · ×5 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-TurnPlace"></a>

**`TurnPlace`** · `src/lib/threads/thread_workspaces.py:257-271` · class · ×2 files · ×5 uses

```python
class TurnPlace
```

Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

- `is_running`: the thread already runs a turn there, which takes in what is sent
- `is_merging`: the merge starts or runs
- `is_moved_back`: the session was reading until now
- `request`: the agent's worktree request this turn carries out

<a id="interface-WorkspaceBusy"></a>

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:173-177` · class · ×2 files · ×3 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

<a id="interface-MAX_REVIEWS"></a>

**`MAX_REVIEWS`** · `src/lib/threads/thread_workspaces.py:124` · constant · ×1 files · ×3 uses

```python
MAX_REVIEWS
```

<a id="interface-NoHeldMerge"></a>

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:204-211` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

<a id="interface-NoMergePending"></a>

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:197-201` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

<a id="interface-NotReading"></a>

**`NotReading`** · `src/lib/threads/thread_workspaces.py:157-163` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/threads/thread_workspaces.py:283-293` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-ReviewLimitReached"></a>

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:188-194` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

<a id="interface-SessionBusy"></a>

**`SessionBusy`** · `src/lib/threads/thread_workspaces.py:153-154` · class · ×1 files · ×1 uses

```python
class SessionBusy(WorkspaceEnded)
```

The session moves or its running turn is in the way: the same works in a moment.

<a id="interface-SessionsAtWork"></a>

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:180-185` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:240-253` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

- `has_uncommitted_changes`: its folder holds changed or new files no commit holds. Filled by `as_shown` for the UI only

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/threads/thread_workspaces.py:227-237` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

- `attempt`: 1 or 2 for a fix
- `waits_for`: the bound sessions that work now, the asking and the reading one included. Filled by
  `as_shown` for the UI only

<a id="interface-MergeUnderway"></a>

**`MergeUnderway`** · `src/lib/threads/thread_workspaces.py:146-150` · class · ×0 files · ×0 uses

```python
class MergeUnderway(WorkspaceEnded)
```

The workspace's merge starts or runs: a turn started now would lose its folder.

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/threads/thread_workspaces.py:121` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-REVIEW_REQUEST"></a>

**`REVIEW_REQUEST`** · `src/lib/threads/thread_workspaces.py:125-128` · constant · ×0 files · ×0 uses

```python
REVIEW_REQUEST
```

<a id="interface-ShellPlace"></a>

**`ShellPlace`** · `src/lib/threads/thread_workspaces.py:275-279` · class · ×0 files · ×0 uses

```python
class ShellPlace
```

The folder a `!` command runs in.

<a id="interface-TURN_END_WAIT_SECONDS"></a>

**`TURN_END_WAIT_SECONDS`** · `src/lib/threads/thread_workspaces.py:134` · constant · ×0 files · ×0 uses

```python
TURN_END_WAIT_SECONDS
```

<a id="interface-TurnStarter"></a>

**`TurnStarter`** · `src/lib/threads/thread_workspaces.py:132` · constant · ×0 files · ×0 uses

```python
TurnStarter
```

<a id="interface-WorkingSession"></a>

**`WorkingSession`** · `src/lib/threads/thread_workspaces.py:214-224` · class · ×0 files · ×0 uses

```python
class WorkingSession(BaseModel)
```

A session bound to the workspace that runs a turn, or waits in one for an answer.

<a id="interface-WorkspaceParked"></a>

**`WorkspaceParked`** · `src/lib/threads/thread_workspaces.py:166-170` · class · ×0 files · ×0 uses

```python
class WorkspaceParked(WorkspaceEnded)
```

The workspace was given back since the caller read it.

<a id="interface-are_sessions_idle"></a>

**`are_sessions_idle`** · `src/lib/threads/thread_workspaces.py:895-901` · function · ×0 files · ×0 uses

```python
async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool
```

Whether no session bound to the thread's workspace works; also False while the engine does not answer.

<a id="interface-as_shown"></a>

**`as_shown`** · `src/lib/threads/thread_workspaces.py:931-934` · function · ×0 files · ×0 uses

```python
async def as_shown(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace
```

*workspace* for the UI, with what only its folder and the engine know: uncommitted changes and the sessions at work.

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/threads/thread_workspaces.py:373-375` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/threads/thread_workspaces.py:378-380` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/threads/thread_workspaces.py:699-706` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict, put before the user's message.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/threads/thread_workspaces.py:608-620` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is. One that is not behind and has no
conflict needs no sync, which would cost a factory process: only what was told of an earlier conflict is forgotten.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/threads/thread_workspaces.py:663-673` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

The note that tells the agent it works in a fresh worktree now, put before the user's message.

It holds after a landing and after a release: the branch has the earlier work in both cases.

<a id="interface-folder_for_turn"></a>

**`folder_for_turn`** · `src/lib/threads/thread_workspaces.py:536-549` · function · ×0 files · ×0 uses

```python
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]
```

Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

`WorkspaceEnded` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
when a merge came first.

<a id="interface-folder_note"></a>

**`folder_note`** · `src/lib/threads/thread_workspaces.py:649-660` · function · ×0 files · ×0 uses

```python
async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> str | None
```

What the agent must be told of the folder its turn runs in: that it reads, or that its worktree is new or back.

Once a text with it reached the agent in its worktree, `mark_continuation_told`.

<a id="interface-hold_merge"></a>

**`hold_merge`** · `src/lib/threads/thread_workspaces.py:827-831` · function · ×0 files · ×0 uses

```python
async def hold_merge(pool: ConnectionPool, thread_id: str) -> None
```

The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold.

<a id="interface-is_bound_to_open"></a>

**`is_bound_to_open`** · `src/lib/threads/thread_workspaces.py:552-554` · function · ×0 files · ×0 uses

```python
async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool
```

Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/threads/thread_workspaces.py:639-641` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone.

<a id="interface-kept_in_place"></a>

**`kept_in_place`** · `src/lib/threads/thread_workspaces.py:558-569` · function · ×0 files · ×0 uses

```python
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]
```

Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace.

`SessionBusy` when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-land"></a>

**`land`** · `src/lib/threads/thread_workspaces.py:841-856` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

Land the thread's workspace without review and gates for a click and have the landing watched.

The answer is the workspace in state `landing`, or with the merge pending while a bound session works or the engine does
not say. `FollowUpPending` while a review or merge is under way.

<a id="interface-lift_hold"></a>

**`lift_hold`** · `src/lib/threads/thread_workspaces.py:834-838` · function · ×0 files · ×0 uses

```python
async def lift_hold(pool: ConnectionPool, thread_id: str) -> None
```

The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_workspaces.py:119` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_continuation_told"></a>

**`mark_continuation_told`** · `src/lib/threads/thread_workspaces.py:644-646` · function · ×0 files · ×0 uses

```python
async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None
```

Record that a message with `continuation_message` of *workspace* reached the thread's agent.

<a id="interface-merge_after_review"></a>

**`merge_after_review`** · `src/lib/threads/thread_workspaces.py:779-792` · function · ×0 files · ×0 uses

```python
async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool
```

Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle.

False when the merge was held.

<a id="interface-merge_now"></a>

**`merge_now`** · `src/lib/threads/thread_workspaces.py:795-803` · function · ×0 files · ×0 uses

```python
async def merge_now(pool: ConnectionPool, thread_id: str) -> None
```

Land without review and gates once the agent's running turn completed and every bound session is idle.

`FollowUpPending` while something is pending.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/threads/thread_workspaces.py:331-357` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, released_id: str | None = None
) -> OpenedWorkspace | None
```

Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file.

It forks from and lands on the branch *target*, the repository's default branch without one. With *released_id* it goes
on with that released workspace, on its branch.

None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.

<a id="interface-park"></a>

**`park`** · `src/lib/threads/thread_workspaces.py:1046-1050` · function · ×0 files · ×0 uses

```python
async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None
```

Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`).

<a id="interface-pause_merge"></a>

**`pause_merge`** · `src/lib/threads/thread_workspaces.py:814-824` · function · ×0 files · ×0 uses

```python
async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

`resume_merge` must follow, both under the thread's continuation lock. `MergeUnderway` when the merge started meanwhile.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/thread_workspaces.py:406-429` · function · ×0 files · ×0 uses

```python
async def place_for_turn(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> AsyncIterator[TurnPlace | None]
```

Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace.

- A message takes the place of the turn planned after a landing, also when it is refused: the user may object to that work
- Work wants a worktree, so a landed workspace is replaced by a fresh one, as a released one always is
- `WorkspaceEnded` when the turn cannot start now; the message says why

<a id="interface-reading_message"></a>

**`reading_message`** · `src/lib/threads/thread_workspaces.py:684-696` · function · ×0 files · ×0 uses

```python
def reading_message(place: TurnPlace) -> str
```

The note that tells the agent what it reads and how it gets to change something, put before the user's message.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/threads/thread_workspaces.py:997-1015` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

A running turn of the thread is interrupted first. `SessionsAtWork`, with nothing changed, while another bound session
works, or when the interrupted turn does not end. Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/threads/thread_workspaces.py:360-370` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/threads/thread_workspaces.py:986-994` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/threads/thread_workspaces.py:709-728` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

`SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.

<a id="interface-request_worktree"></a>

**`request_worktree`** · `src/lib/threads/thread_workspaces.py:731-739` · function · ×0 files · ×0 uses

```python
async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None
```

Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

`NoThreadWorkspace` or `NotReading` when it can change files where it is.

<a id="interface-returned_message"></a>

**`returned_message`** · `src/lib/threads/thread_workspaces.py:676-681` · function · ×0 files · ×0 uses

```python
def returned_message(workspace: ThreadWorkspace) -> str
```

The note that tells an agent that was reading that it can change its worktree again.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/threads/thread_workspaces.py:397-402` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-shell_place"></a>

**`shell_place`** · `src/lib/threads/thread_workspaces.py:487-495` · function · ×0 files · ×0 uses

```python
async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace
```

Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/threads/thread_workspaces.py:742-761` · function · ×0 files · ×0 uses

```python
async def start_review(
    pool: ConnectionPool, thread_id: str, brief: str, after_merge: str = "", *, new_worktree: bool = False
) -> int
```

Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number.

Once the merge that follows landed, the agent is woken with its notes *after_merge*: to go on in a fresh worktree with
*new_worktree*, else to report from the repository's main checkout, which takes no slot.

`ReviewLimitReached` once the agent used up its reviews, `FollowUpPending` while a review or merge is under way.

<a id="interface-store_changelog"></a>

**`store_changelog`** · `src/lib/threads/thread_workspaces.py:764-769` · function · ×0 files · ×0 uses

```python
async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way.

<a id="interface-tell"></a>

**`tell`** · `src/lib/threads/thread_workspaces.py:1053-1056` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-try_landing"></a>

**`try_landing`** · `src/lib/threads/thread_workspaces.py:873-892` · function · ×0 files · ×0 uses

```python
async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> ThreadWorkspace | None
```

Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile.

It stays pending while the folder is in use, a bound session works or the factory answers `busy`.

<a id="interface-unmerged_threads"></a>

**`unmerged_threads`** · `src/lib/threads/thread_workspaces.py:948-971` · function · ×0 files · ×0 uses

```python
def unmerged_threads(pool: ConnectionPool) -> set[str]
```

The threads whose own workspace holds work its target lacks; asks git, not the factory.

- An ended workspace counts by its branch: a landing keeps the branch when it holds edits made meanwhile
- In a repository git cannot read, every workspace that did not land counts: work is rather shown than missed

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/threads/thread_workspaces.py:634-636` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None
```

Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent.

<a id="interface-untold_conflict"></a>

**`untold_conflict`** · `src/lib/threads/thread_workspaces.py:623-631` · function · ×0 files · ×0 uses

```python
async def untold_conflict(
    pool: ConnectionPool, thread_id: str, recorded: RecordedConflict | None
) -> WorkspaceConflict | None
```

The *recorded* conflict, its files sorted, when it holds one the thread's agent was not told yet; now marked told.

<a id="interface-working_sessions"></a>

**`working_sessions`** · `src/lib/threads/thread_workspaces.py:904-916` · function · ×0 files · ×0 uses

```python
async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]
```

The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/threads/thread_workspaces.py:383-394` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.

<a id="interface-workspace_targets"></a>

**`workspace_targets`** · `src/lib/threads/thread_workspaces.py:323-328` · function · ×0 files · ×0 uses

```python
async def workspace_targets(cwd: Path) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory.

<a id="interface-worktree_for_agent"></a>

**`worktree_for_agent`** · `src/lib/threads/thread_workspaces.py:465-473` · function · ×0 files · ×0 uses

```python
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]
```

Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

None while that has to wait: for a running reading turn, or as the session is being moved.
