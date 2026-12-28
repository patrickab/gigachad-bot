# `src/lib/threads/thread_workspaces.py`

Ties agent threads to factory workspaces and decides in which folder, and whether, each turn may run.

A workspace is a git worktree on a branch of its own that the agent factory opens for a thread; without this file the backend would not know when to sync it, move a thread out of it or release it.

Consumes:
- The factory's workspace actions
- Workspace previews, the engine client and the follow-up store's locks

Provides:
- Opening a workspace with its preview and context file, and releasing one no thread got
- The place of a turn: the worktree, or the main checkout read-only while the work merges or after it landed
- Refusing a repeated keyed message: for a thread with a workspace nothing changes before the continuation lock is held and the thread is found not to hold the key
- Asking for, pausing, holding and starting a merge or review

State:
- One row per bound thread in `thread_workspaces`; a context file per workspace under the XDG state folder

Facts:
- Reading a bound workspace (`reconciled_workspace_of`) also writes: it stores a renamed branch; on the first sight of an ended one it tells the thread, ends its follow-up and forgets the preview; every read of an ended one moves an idle session still in it to the repository
- A sync runs only when the workspace is behind its target or holds a conflict
- Locks are taken in the order continuation, folder
- Releasing for a delete or archive retries while the factory answers busy
- A keyed message drops the planned turn only after the repeat check, so a repeat leaves that turn alone
- A factory refusal escapes as `FactoryCallError`, and callers check who owns the thread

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
- [`src/lib/threads/workspace_reviews.py`](workspace_reviews.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/decision_asks.py`](decision_asks.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×4 | ×10 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/threads/thread_workspaces.py:150-151` |
| [`TurnPlace`](#interface-TurnPlace) | class | ×3 | ×7 | Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout. | `src/lib/threads/thread_workspaces.py:271-285` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:146-147` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×2 | ×6 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:248-267` |
| [`WorkspaceBusy`](#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:181-185` |
| [`MAX_REVIEWS`](#interface-MAX_REVIEWS) | constant | ×1 | ×3 |  | `src/lib/threads/thread_workspaces.py:132` |
| [`NoHeldMerge`](#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:212-219` |
| [`NoMergePending`](#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:205-209` |
| [`NotReading`](#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:165-171` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/threads/thread_workspaces.py:297-307` |
| [`ReviewLimitReached`](#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:196-202` |
| [`SessionBusy`](#interface-SessionBusy) | class | ×1 | ×1 | The session moves or its running turn is in the way: the same works in a moment. | `src/lib/threads/thread_workspaces.py:161-162` |
| [`SessionsAtWork`](#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:188-193` |
| [`TurnStarter`](#interface-TurnStarter) | constant | ×1 | ×1 |  | `src/lib/threads/thread_workspaces.py:140` |
| [`WorkspaceConflict`](../factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | re-export | ×1 | ×1 | from src/lib/factory_client/factory_workspaces.py | `src/lib/threads/thread_workspaces.py:104` |
| [`FolderNote`](#interface-FolderNote) | class | ×0 | ×0 | What the agent is told of the folder its turn runs in, and the line the user sees for it. | `src/lib/threads/thread_workspaces.py:688-692` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing. | `src/lib/threads/thread_workspaces.py:235-245` |
| [`MergeUnderway`](#interface-MergeUnderway) | class | ×0 | ×0 | The workspace's merge starts or runs: a turn started now would lose its folder. | `src/lib/threads/thread_workspaces.py:154-158` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:129` |
| [`REVIEW_REQUEST`](#interface-REVIEW_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:133-136` |
| [`ShellPlace`](#interface-ShellPlace) | class | ×0 | ×0 | The folder a `!` command runs in. | `src/lib/threads/thread_workspaces.py:289-293` |
| [`TURN_END_WAIT_SECONDS`](#interface-TURN_END_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:142` |
| [`WorkingSession`](#interface-WorkingSession) | class | ×0 | ×0 | A session bound to the workspace that runs a turn, or waits in one for an answer. | `src/lib/threads/thread_workspaces.py:222-232` |
| [`WorkspaceParked`](#interface-WorkspaceParked) | class | ×0 | ×0 | The workspace was given back since the caller read it. | `src/lib/threads/thread_workspaces.py:174-178` |
| [`are_sessions_idle`](#interface-are_sessions_idle) | function | ×0 | ×0 | Whether no session bound to the thread's workspace works; also False while the engine does not answer. | `src/lib/threads/thread_workspaces.py:957-963` |
| [`as_shown`](#interface-as_shown) | function | ×0 | ×0 | *workspace* for the UI, with what is known elsewhere: uncommitted and unmerged work, the sessions at work, the progress… | `src/lib/threads/thread_workspaces.py:993-1005` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/threads/thread_workspaces.py:396-398` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/threads/thread_workspaces.py:401-403` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict. | `src/lib/threads/thread_workspaces.py:751-758` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/threads/thread_workspaces.py:637-649` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 | The note that tells the agent it works in a fresh worktree now. | `src/lib/threads/thread_workspaces.py:719-728` |
| [`folder_for_turn`](#interface-folder_for_turn) | function | ×0 | ×0 | Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder. | `src/lib/threads/thread_workspaces.py:559-572` |
| [`folder_note`](#interface-folder_note) | function | ×0 | ×0 | What the agent was not told yet of the folder its turn runs in: that it reads, or that its worktree is new or back. | `src/lib/threads/thread_workspaces.py:695-712` |
| [`forget_told_reading`](#interface-forget_told_reading) | function | ×0 | ×0 | Have the agent told again that it reads: its conversation may no longer hold the note. | `src/lib/threads/thread_workspaces.py:682-684` |
| [`hold_merge`](#interface-hold_merge) | function | ×0 | ×0 | The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold. | `src/lib/threads/thread_workspaces.py:888-892` |
| [`is_bound_to_open`](#interface-is_bound_to_open) | function | ×0 | ×0 | Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory. | `src/lib/threads/thread_workspaces.py:575-577` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone. | `src/lib/threads/thread_workspaces.py:668-670` |
| [`kept_in_place`](#interface-kept_in_place) | function | ×0 | ×0 | Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace. | `src/lib/threads/thread_workspaces.py:581-592` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace without review for a click and have the landing watched; with its gates to try a failed one… | `src/lib/threads/thread_workspaces.py:902-918` |
| [`lift_hold`](#interface-lift_hold) | function | ×0 | ×0 | The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold. | `src/lib/threads/thread_workspaces.py:895-899` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:127` |
| [`mark_folder_told`](#interface-mark_folder_told) | function | ×0 | ×0 | Record that the thread's agent got the `folder_note` of *place*. | `src/lib/threads/thread_workspaces.py:673-679` |
| [`merge_after_review`](#interface-merge_after_review) | function | ×0 | ×0 | Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle. | `src/lib/threads/thread_workspaces.py:839-852` |
| [`merge_now`](#interface-merge_now) | function | ×0 | ×0 | Land without review once the agent's running turn completed and every bound session is idle; with its gates to try a… | `src/lib/threads/thread_workspaces.py:855-864` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file. | `src/lib/threads/thread_workspaces.py:353-380` |
| [`park`](#interface-park) | function | ×0 | ×0 | Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`). | `src/lib/threads/thread_workspaces.py:1125-1129` |
| [`pause_merge`](#interface-pause_merge) | function | ×0 | ×0 | Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself. | `src/lib/threads/thread_workspaces.py:875-885` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace. | `src/lib/threads/thread_workspaces.py:429-452` |
| [`reading_message`](#interface-reading_message) | function | ×0 | ×0 | The note that tells the agent what it reads and how it gets to change something. | `src/lib/threads/thread_workspaces.py:739-748` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/threads/thread_workspaces.py:1076-1094` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/threads/thread_workspaces.py:383-393` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/threads/thread_workspaces.py:1065-1073` |
| [`report_fixes`](#interface-report_fixes) | function | ×0 | ×0 | Store what the agent made of its latest review's findings; `NoReviewToAnswer` when they are not the ones it names. | `src/lib/threads/thread_workspaces.py:818-821` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Have the thread's agent start the review of its open workspace with a brief of its own, for a click. | `src/lib/threads/thread_workspaces.py:761-780` |
| [`request_worktree`](#interface-request_worktree) | function | ×0 | ×0 | Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request. | `src/lib/threads/thread_workspaces.py:783-791` |
| [`returned_message`](#interface-returned_message) | function | ×0 | ×0 | The note that tells an agent that was reading that it can change its worktree again. | `src/lib/threads/thread_workspaces.py:731-736` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/threads/thread_workspaces.py:420-425` |
| [`shell_place`](#interface-shell_place) | function | ×0 | ×0 | Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release. | `src/lib/threads/thread_workspaces.py:510-518` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number. | `src/lib/threads/thread_workspaces.py:794-815` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way. | `src/lib/threads/thread_workspaces.py:824-829` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/threads/thread_workspaces.py:1132-1135` |
| [`try_landing`](#interface-try_landing) | function | ×0 | ×0 | Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile. | `src/lib/threads/thread_workspaces.py:935-954` |
| [`unmerged_threads`](#interface-unmerged_threads) | function | ×0 | ×0 | The threads whose own workspace holds work its target lacks; asks git, not the factory. | `src/lib/threads/thread_workspaces.py:1027-1050` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent. | `src/lib/threads/thread_workspaces.py:663-665` |
| [`untold_conflict`](#interface-untold_conflict) | function | ×0 | ×0 | The *recorded* conflict, its files sorted, when it holds one the thread's agent was not told yet; now marked told. | `src/lib/threads/thread_workspaces.py:652-660` |
| [`working_sessions`](#interface-working_sessions) | function | ×0 | ×0 | The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not. | `src/lib/threads/thread_workspaces.py:966-978` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/threads/thread_workspaces.py:406-417` |
| [`workspace_targets`](#interface-workspace_targets) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from, or why it gets no worktree; None when *cwd* lies outside git or in a… | `src/lib/threads/thread_workspaces.py:337-350` |
| [`worktree_for_agent`](#interface-worktree_for_agent) | function | ×0 | ×0 | Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading. | `src/lib/threads/thread_workspaces.py:488-496` |

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:150-151` · class · ×4 files · ×10 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

<a id="interface-TurnPlace"></a>

**`TurnPlace`** · `src/lib/threads/thread_workspaces.py:271-285` · class · ×3 files · ×7 uses

```python
class TurnPlace
```

Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

- `is_running`: the thread already runs a turn there, which takes in what is sent
- `is_merging`: the merge starts or runs
- `is_moved_back`: the session was reading until now
- `request`: the agent's worktree request this turn carries out

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:146-147` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:248-267` · class · ×2 files · ×6 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

- `has_uncommitted_changes`: its folder holds changed or new files no commit holds. Filled by `as_shown` for the UI only
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files. Filled by `as_shown` for the UI only
- `gate_progress`: how far the gates of its landing or full run are. Filled by `as_shown` for the UI only
- `review_rounds`: every review with its fix, the oldest first. Filled by `as_shown` for the UI only

<a id="interface-WorkspaceBusy"></a>

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:181-185` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

<a id="interface-MAX_REVIEWS"></a>

**`MAX_REVIEWS`** · `src/lib/threads/thread_workspaces.py:132` · constant · ×1 files · ×3 uses

```python
MAX_REVIEWS
```

<a id="interface-NoHeldMerge"></a>

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:212-219` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

<a id="interface-NoMergePending"></a>

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:205-209` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

<a id="interface-NotReading"></a>

**`NotReading`** · `src/lib/threads/thread_workspaces.py:165-171` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/threads/thread_workspaces.py:297-307` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-ReviewLimitReached"></a>

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:196-202` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

<a id="interface-SessionBusy"></a>

**`SessionBusy`** · `src/lib/threads/thread_workspaces.py:161-162` · class · ×1 files · ×1 uses

```python
class SessionBusy(WorkspaceEnded)
```

The session moves or its running turn is in the way: the same works in a moment.

<a id="interface-SessionsAtWork"></a>

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:188-193` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

<a id="interface-TurnStarter"></a>

**`TurnStarter`** · `src/lib/threads/thread_workspaces.py:140` · constant · ×1 files · ×1 uses

```python
TurnStarter
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/threads/thread_workspaces.py:104` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md#interface-WorkspaceConflict)

<a id="interface-FolderNote"></a>

**`FolderNote`** · `src/lib/threads/thread_workspaces.py:688-692` · class · ×0 files · ×0 uses

```python
class FolderNote
```

What the agent is told of the folder its turn runs in, and the line the user sees for it.

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/threads/thread_workspaces.py:235-245` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

- `attempt`: 1 or 2 for a fix
- `waits_for`: the bound sessions that work now, the asking and the reading one included. Filled by
  `as_shown` for the UI only

<a id="interface-MergeUnderway"></a>

**`MergeUnderway`** · `src/lib/threads/thread_workspaces.py:154-158` · class · ×0 files · ×0 uses

```python
class MergeUnderway(WorkspaceEnded)
```

The workspace's merge starts or runs: a turn started now would lose its folder.

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/threads/thread_workspaces.py:129` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-REVIEW_REQUEST"></a>

**`REVIEW_REQUEST`** · `src/lib/threads/thread_workspaces.py:133-136` · constant · ×0 files · ×0 uses

```python
REVIEW_REQUEST
```

<a id="interface-ShellPlace"></a>

**`ShellPlace`** · `src/lib/threads/thread_workspaces.py:289-293` · class · ×0 files · ×0 uses

```python
class ShellPlace
```

The folder a `!` command runs in.

<a id="interface-TURN_END_WAIT_SECONDS"></a>

**`TURN_END_WAIT_SECONDS`** · `src/lib/threads/thread_workspaces.py:142` · constant · ×0 files · ×0 uses

```python
TURN_END_WAIT_SECONDS
```

<a id="interface-WorkingSession"></a>

**`WorkingSession`** · `src/lib/threads/thread_workspaces.py:222-232` · class · ×0 files · ×0 uses

```python
class WorkingSession(BaseModel)
```

A session bound to the workspace that runs a turn, or waits in one for an answer.

<a id="interface-WorkspaceParked"></a>

**`WorkspaceParked`** · `src/lib/threads/thread_workspaces.py:174-178` · class · ×0 files · ×0 uses

```python
class WorkspaceParked(WorkspaceEnded)
```

The workspace was given back since the caller read it.

<a id="interface-are_sessions_idle"></a>

**`are_sessions_idle`** · `src/lib/threads/thread_workspaces.py:957-963` · function · ×0 files · ×0 uses

```python
async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool
```

Whether no session bound to the thread's workspace works; also False while the engine does not answer.

<a id="interface-as_shown"></a>

**`as_shown`** · `src/lib/threads/thread_workspaces.py:993-1005` · function · ×0 files · ×0 uses

```python
async def as_shown(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace
```

*workspace* for the UI, with what is known elsewhere: uncommitted and unmerged work, the sessions at work, the
progress of its gates and its reviews.

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/threads/thread_workspaces.py:396-398` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/threads/thread_workspaces.py:401-403` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/threads/thread_workspaces.py:751-758` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/threads/thread_workspaces.py:637-649` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is. One that is not behind and has no
conflict needs no sync, which would cost a factory process: only what was told of an earlier conflict is forgotten.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/threads/thread_workspaces.py:719-728` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

The note that tells the agent it works in a fresh worktree now.

It holds after a landing and after a release: the branch has the earlier work in both cases.

<a id="interface-folder_for_turn"></a>

**`folder_for_turn`** · `src/lib/threads/thread_workspaces.py:559-572` · function · ×0 files · ×0 uses

```python
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]
```

Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

`WorkspaceEnded` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
when a merge came first.

<a id="interface-folder_note"></a>

**`folder_note`** · `src/lib/threads/thread_workspaces.py:695-712` · function · ×0 files · ×0 uses

```python
async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> FolderNote | None
```

What the agent was not told yet of the folder its turn runs in: that it reads, or that its worktree is new or back.

Once it reached the agent, `mark_folder_told`.

<a id="interface-forget_told_reading"></a>

**`forget_told_reading`** · `src/lib/threads/thread_workspaces.py:682-684` · function · ×0 files · ×0 uses

```python
async def forget_told_reading(pool: ConnectionPool, thread_id: str) -> None
```

Have the agent told again that it reads: its conversation may no longer hold the note.

<a id="interface-hold_merge"></a>

**`hold_merge`** · `src/lib/threads/thread_workspaces.py:888-892` · function · ×0 files · ×0 uses

```python
async def hold_merge(pool: ConnectionPool, thread_id: str) -> None
```

The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold.

<a id="interface-is_bound_to_open"></a>

**`is_bound_to_open`** · `src/lib/threads/thread_workspaces.py:575-577` · function · ×0 files · ×0 uses

```python
async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool
```

Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/threads/thread_workspaces.py:668-670` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone.

<a id="interface-kept_in_place"></a>

**`kept_in_place`** · `src/lib/threads/thread_workspaces.py:581-592` · function · ×0 files · ×0 uses

```python
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]
```

Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace.

`SessionBusy` when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-land"></a>

**`land`** · `src/lib/threads/thread_workspaces.py:902-918` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> ThreadWorkspace | None
```

Land the thread's workspace without review for a click and have the landing watched; with its gates to try a failed one
again.

The answer is the workspace in state `landing`, or with the merge pending while a bound session works or the engine does
not say. `FollowUpPending` while a review or merge is under way.

<a id="interface-lift_hold"></a>

**`lift_hold`** · `src/lib/threads/thread_workspaces.py:895-899` · function · ×0 files · ×0 uses

```python
async def lift_hold(pool: ConnectionPool, thread_id: str) -> None
```

The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_workspaces.py:127` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_folder_told"></a>

**`mark_folder_told`** · `src/lib/threads/thread_workspaces.py:673-679` · function · ×0 files · ×0 uses

```python
async def mark_folder_told(pool: ConnectionPool, thread_id: str, place: TurnPlace) -> None
```

Record that the thread's agent got the `folder_note` of *place*.

<a id="interface-merge_after_review"></a>

**`merge_after_review`** · `src/lib/threads/thread_workspaces.py:839-852` · function · ×0 files · ×0 uses

```python
async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool
```

Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle.

False when the merge was held.

<a id="interface-merge_now"></a>

**`merge_now`** · `src/lib/threads/thread_workspaces.py:855-864` · function · ×0 files · ×0 uses

```python
async def merge_now(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> None
```

Land without review once the agent's running turn completed and every bound session is idle; with its gates to try a
failed merge again.

`FollowUpPending` while something is pending.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/threads/thread_workspaces.py:353-380` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> OpenedWorkspace | None
```

Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file.

It forks from and lands on the branch *target*, the repository's default branch without one. With *earlier_id* it goes
on with that ended workspace: on its branch after a release, afresh after a landing.

None when the factory does not know the repository of *cwd* or its sessions work in the main checkout. A failure after
the open releases the workspace.

<a id="interface-park"></a>

**`park`** · `src/lib/threads/thread_workspaces.py:1125-1129` · function · ×0 files · ×0 uses

```python
async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None
```

Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`).

<a id="interface-pause_merge"></a>

**`pause_merge`** · `src/lib/threads/thread_workspaces.py:875-885` · function · ×0 files · ×0 uses

```python
async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

`resume_merge` must follow, both under the thread's continuation lock. `MergeUnderway` when the merge started meanwhile.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/thread_workspaces.py:429-452` · function · ×0 files · ×0 uses

```python
async def place_for_turn(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> AsyncIterator[TurnPlace | None]
```

Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace.

- A message takes the place of the turn planned after a landing, also when it is refused: the user may object to that work
- Work wants a worktree, so a landed workspace is replaced by a fresh one, as a released one always is
- `WorkspaceEnded` when the turn cannot start now; the message says why

<a id="interface-reading_message"></a>

**`reading_message`** · `src/lib/threads/thread_workspaces.py:739-748` · function · ×0 files · ×0 uses

```python
def reading_message(place: TurnPlace) -> str
```

The note that tells the agent what it reads and how it gets to change something.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/threads/thread_workspaces.py:1076-1094` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

A running turn of the thread is interrupted first. `SessionsAtWork`, with nothing changed, while another bound session
works, or when the interrupted turn does not end. Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/threads/thread_workspaces.py:383-393` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/threads/thread_workspaces.py:1065-1073` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-report_fixes"></a>

**`report_fixes`** · `src/lib/threads/thread_workspaces.py:818-821` · function · ×0 files · ×0 uses

```python
async def report_fixes(pool: ConnectionPool, thread_id: str, fix: ReviewFix) -> None
```

Store what the agent made of its latest review's findings; `NoReviewToAnswer` when they are not the ones it names.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/threads/thread_workspaces.py:761-780` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

`SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.

<a id="interface-request_worktree"></a>

**`request_worktree`** · `src/lib/threads/thread_workspaces.py:783-791` · function · ×0 files · ×0 uses

```python
async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None
```

Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

`NoThreadWorkspace` or `NotReading` when it can change files where it is.

<a id="interface-returned_message"></a>

**`returned_message`** · `src/lib/threads/thread_workspaces.py:731-736` · function · ×0 files · ×0 uses

```python
def returned_message(workspace: ThreadWorkspace) -> str
```

The note that tells an agent that was reading that it can change its worktree again.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/threads/thread_workspaces.py:420-425` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-shell_place"></a>

**`shell_place`** · `src/lib/threads/thread_workspaces.py:510-518` · function · ×0 files · ×0 uses

```python
async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace
```

Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/threads/thread_workspaces.py:794-815` · function · ×0 files · ×0 uses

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

**`store_changelog`** · `src/lib/threads/thread_workspaces.py:824-829` · function · ×0 files · ×0 uses

```python
async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way.

<a id="interface-tell"></a>

**`tell`** · `src/lib/threads/thread_workspaces.py:1132-1135` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-try_landing"></a>

**`try_landing`** · `src/lib/threads/thread_workspaces.py:935-954` · function · ×0 files · ×0 uses

```python
async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> ThreadWorkspace | None
```

Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile.

It stays pending while the folder is in use, a bound session works or the factory answers `busy`.

<a id="interface-unmerged_threads"></a>

**`unmerged_threads`** · `src/lib/threads/thread_workspaces.py:1027-1050` · function · ×0 files · ×0 uses

```python
def unmerged_threads(pool: ConnectionPool) -> set[str]
```

The threads whose own workspace holds work its target lacks; asks git, not the factory.

- An ended workspace counts by its branch: a landing keeps the branch when it holds edits made meanwhile
- In a repository git cannot read, every workspace that did not land counts: work is rather shown than missed

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/threads/thread_workspaces.py:663-665` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None
```

Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent.

<a id="interface-untold_conflict"></a>

**`untold_conflict`** · `src/lib/threads/thread_workspaces.py:652-660` · function · ×0 files · ×0 uses

```python
async def untold_conflict(
    pool: ConnectionPool, thread_id: str, recorded: RecordedConflict | None
) -> WorkspaceConflict | None
```

The *recorded* conflict, its files sorted, when it holds one the thread's agent was not told yet; now marked told.

<a id="interface-working_sessions"></a>

**`working_sessions`** · `src/lib/threads/thread_workspaces.py:966-978` · function · ×0 files · ×0 uses

```python
async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]
```

The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/threads/thread_workspaces.py:406-417` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.

<a id="interface-workspace_targets"></a>

**`workspace_targets`** · `src/lib/threads/thread_workspaces.py:337-350` · function · ×0 files · ×0 uses

```python
async def workspace_targets(cwd: Path) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from, or why it gets no worktree; None when *cwd* lies outside git
or in a submodule.

A repository the factory does not know yet is one without a setup.

<a id="interface-worktree_for_agent"></a>

**`worktree_for_agent`** · `src/lib/threads/thread_workspaces.py:488-496` · function · ×0 files · ×0 uses

```python
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]
```

Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

None while that has to wait: for a running reading turn, or as the session is being moved.
