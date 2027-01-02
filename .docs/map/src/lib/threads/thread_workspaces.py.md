# `src/lib/threads/thread_workspaces.py`

Binds agent threads to factory workspaces and decides where, and whether, turns, reviews and merges may run.

A workspace is a git worktree on a branch of its own that the agent factory opens for a thread. This file records which thread works in which one, moves a thread between that folder and the repository's main checkout, tells the agent and the user about it, and schedules reviews, merges and releases.

Consumes:
- The factory's workspace actions: open, read, sync, review, land, rename, changelog, release
- The engine client to read, move, interrupt and inject into threads
- The follow-up store for pending work and its locks, and the stored review rounds
- Workspace previews, which give the agent an address of the worktree's app

Provides:
- Opening a workspace with its preview and context file; a failure after opening releases it again
- The context file's order to the agent to store the message of the commit that lands its work, and to store it anew when the work changes
- The place of a turn: the worktree, or the main checkout read-only while the merge runs and after the landing
- Requesting, pausing, holding and starting reviews and merges, and releasing or parking workspaces
- The notes an agent is told about its folder and about a conflict, each marked told so it is not repeated; the conflict note's `git merge` command carries the factory's landed history
- Putting the folder note before a text for the agent, marked told only when handing it over did not raise
- Which of the asked threads hold work their target branch lacks

Invariants:
- Locks are taken in the order continuation, then folder; the folder's holder may only try the continuation lock
- A keyed message changes nothing before the continuation lock is held and the thread is found not to hold the key
- Moving a reading thread back replaces its context file before the move, so a thread the move missed is still found reading

State:
- One row per bound thread in the `thread_workspaces` table; this file writes binding, branch, end, conflict-told and folder-told columns
- One context file per workspace under `thread-workspaces` in the state folder

Facts:
- Reading a workspace (`reconciled_workspace_of`) also writes: it stores a renamed branch, and every read of an ended one tries to move an idle session to the main checkout
- The first read of an end settles the follow-up, forgets preview and context file and tells the thread; if that fails the claim is undone
- A released workspace is replaced by a fresh one on its branch at the next turn, but refuses a `!` command
- A landed thread gets a fresh worktree only for work or a pending worktree request; other turns read the main checkout
- A message drops the turn planned after a landing even when it is then refused
- The engine refuses a turn that names a deleted context file, so moving to the main checkout removes it
- Work in a repository git cannot read counts as unmerged unless the workspace landed, so that it is shown rather than missed
- The agent gets `MAX_REVIEWS` (3) reviews until the user has a say again
- `land` skips gates by default; the merge scheduled after an approved review runs them
- Right before a landing starts the factory is told this thread as the one to ask for a commit message or changelog entry nobody stored; a failure of that call is only logged
- A factory refusal escapes as `FactoryCallError` unless a function handles it, and callers check who owns the thread

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/generated_models.py`](../factory_client/generated_models.py.md)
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
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/decisions.py`](decisions.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×5 | ×13 | No turn or `!` command can start in the thread now; the message says why. | `src/lib/threads/thread_workspaces.py:83-84` |
| [`SessionBusy`](#interface-SessionBusy) | class | ×3 | ×3 | The same works in a moment, once the session has moved or its running turn ended. | `src/lib/threads/thread_workspaces.py:94-95` |
| [`TurnPlace`](#interface-TurnPlace) | class | ×3 | ×7 | Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout. | `src/lib/threads/thread_workspaces.py:211-224` |
| [`MessageAlreadySent`](#interface-MessageAlreadySent) | class | ×2 | ×2 | The thread holds a message with this key: the send is a repeat and must change nothing. | `src/lib/threads/thread_workspaces.py:98-99` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:79-80` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×2 | ×8 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:185-207` |
| [`WorkspaceBusy`](#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:118-122` |
| [`MAX_REVIEWS`](#interface-MAX_REVIEWS) | constant | ×1 | ×7 |  | `src/lib/threads/thread_workspaces.py:64` |
| [`MergeUnderway`](#interface-MergeUnderway) | class | ×1 | ×1 | A turn started now would lose its folder to the merge. | `src/lib/threads/thread_workspaces.py:87-91` |
| [`NoHeldMerge`](#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:149-156` |
| [`NoMergePending`](#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:142-146` |
| [`NotReading`](#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:102-108` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace no thread is bound to yet, with the context file that tells an agent about it. | `src/lib/threads/thread_workspaces.py:234-243` |
| [`ReviewLimitReached`](#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:133-139` |
| [`SessionsAtWork`](#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:125-130` |
| [`TurnStarter`](#interface-TurnStarter) | constant | ×1 | ×1 |  | `src/lib/threads/thread_workspaces.py:71` |
| [`WorkspaceConflict`](../factory_client/factory_workspaces.py.md#interface-WorkspaceConflict) | re-export | ×1 | ×1 | from src/lib/factory_client/factory_workspaces.py | `src/lib/threads/thread_workspaces.py:34` |
| [`FolderNote`](#interface-FolderNote) | class | ×0 | ×0 | What the agent is told of the folder its turn runs in, and the line the user sees for it. | `src/lib/threads/thread_workspaces.py:630-634` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing. | `src/lib/threads/thread_workspaces.py:172-182` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:61` |
| [`OTHER_WORKTREES_WARNING`](#interface-OTHER_WORKTREES_WARNING) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:689-692` |
| [`OUTDATED_TOLD_PLACE`](#interface-OUTDATED_TOLD_PLACE) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:74` |
| [`REVIEW_REQUEST`](#interface-REVIEW_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:65-68` |
| [`ShellPlace`](#interface-ShellPlace) | class | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:228-230` |
| [`TURN_END_WAIT_SECONDS`](#interface-TURN_END_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:75` |
| [`WorkingSession`](#interface-WorkingSession) | class | ×0 | ×0 | A session bound to the workspace that runs a turn, waits in one for an answer, or has a subagent at work. | `src/lib/threads/thread_workspaces.py:159-169` |
| [`WorkspaceParked`](#interface-WorkspaceParked) | class | ×0 | ×0 | The workspace was given back since the caller read it. | `src/lib/threads/thread_workspaces.py:111-115` |
| [`are_sessions_idle`](#interface-are_sessions_idle) | function | ×0 | ×0 | Whether no session works in the thread's worktree; also False while the engine does not answer. | `src/lib/threads/thread_workspaces.py:909-915` |
| [`as_shown`](#interface-as_shown) | function | ×0 | ×0 | *workspace* for the UI, with the fields filled that `reconciled_workspace_of` leaves at their defaults. | `src/lib/threads/thread_workspaces.py:950-960` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/threads/thread_workspaces.py:324-326` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/threads/thread_workspaces.py:329-331` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:713-719` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync a workspace that is behind or in conflict; the conflict the thread's agent was not told yet, now marked told. | `src/lib/threads/thread_workspaces.py:576-587` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:680-685` |
| [`folder_for_turn`](#interface-folder_for_turn) | function | ×0 | ×0 | Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder. | `src/lib/threads/thread_workspaces.py:503-516` |
| [`folder_note`](#interface-folder_note) | function | ×0 | ×0 | What the agent was not told yet of *place*: that it reads there, or that its worktree is new or back. | `src/lib/threads/thread_workspaces.py:637-658` |
| [`forget_told_notes`](#interface-forget_told_notes) | function | ×0 | ×0 | Have the agent told again of its folder and of an open conflict: its conversation may have lost these notes. | `src/lib/threads/thread_workspaces.py:623-626` |
| [`hold_merge`](#interface-hold_merge) | function | ×0 | ×0 | Call off the merge that would follow by itself; a running review goes on. | `src/lib/threads/thread_workspaces.py:842-846` |
| [`is_bound_to_open`](#interface-is_bound_to_open) | function | ×0 | ×0 | Whether the thread is bound to the workspace and no end of it was noticed yet; does not ask the factory. | `src/lib/threads/thread_workspaces.py:519-521` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent still has to learn that it works in *workspace* now, its old worktree gone. | `src/lib/threads/thread_workspaces.py:611-613` |
| [`kept_in_place`](#interface-kept_in_place) | function | ×0 | ×0 | Keep the thread from being moved or sent to while the body takes a message back; `SessionBusy` when it stays in use. | `src/lib/threads/thread_workspaces.py:525-533` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace without review, at once or as soon as no session works in the worktree. | `src/lib/threads/thread_workspaces.py:856-870` |
| [`lift_hold`](#interface-lift_hold) | function | ×0 | ×0 | Have the held merge follow the running review again. | `src/lib/threads/thread_workspaces.py:849-853` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:59` |
| [`mark_folder_told`](#interface-mark_folder_told) | function | ×0 | ×0 | Record that the thread's agent got the `folder_note` of *place*. | `src/lib/threads/thread_workspaces.py:616-620` |
| [`merge_after_review`](#interface-merge_after_review) | function | ×0 | ×0 | Schedule the merge *review* approved, with its gates, for when *turn* completed and no session works in the worktree. | `src/lib/threads/thread_workspaces.py:803-809` |
| [`merge_now`](#interface-merge_now) | function | ×0 | ×0 | Schedule a merge without review for when the agent's turn completed and no session works in the worktree. | `src/lib/threads/thread_workspaces.py:812-817` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace with a prepared preview, which runs nothing yet, and a context file; a failure leaves none open. | `src/lib/threads/thread_workspaces.py:285-311` |
| [`park`](#interface-park) | function | ×0 | ×0 | Release a workspace nobody uses and tell its threads. | `src/lib/threads/thread_workspaces.py:1079-1083` |
| [`pause_merge`](#interface-pause_merge) | function | ×0 | ×0 | Keep a scheduled merge from starting until `resume_merge`; whether a merge is to follow by itself. | `src/lib/threads/thread_workspaces.py:828-839` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | Move the thread where its next turn belongs and keep it there while the body starts that turn; None without a workspace. | `src/lib/threads/thread_workspaces.py:367-399` |
| [`reading_message`](#interface-reading_message) | function | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:702-710` |
| [`reconciled_workspace_of`](#interface-reconciled_workspace_of) | function | ×0 | ×0 | Read the thread's workspace from the factory and store what changed there; None when the thread has none. | `src/lib/threads/thread_workspaces.py:334-349` |
| [`refuse_repeat`](#interface-refuse_repeat) | function | ×0 | ×0 | `MessageAlreadySent` when the thread holds a message with *message_key*. | `src/lib/threads/thread_workspaces.py:360-363` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, with its preview and context file; nothing for any other thread. | `src/lib/threads/thread_workspaces.py:1029-1047` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, with its preview and context file; a failure is only logged. | `src/lib/threads/thread_workspaces.py:314-321` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace, for every thread bound to it. | `src/lib/threads/thread_workspaces.py:1018-1026` |
| [`report_fixes`](#interface-report_fixes) | function | ×0 | ×0 | Store what became of the latest review's findings; `NoReviewToAnswer` when they are not the ones *report* names. | `src/lib/threads/thread_workspaces.py:782-785` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Ask the thread's agent to start the review of its open workspace, moved back there when it was reading. | `src/lib/threads/thread_workspaces.py:722-741` |
| [`request_worktree`](#interface-request_worktree) | function | ×0 | ×0 | Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request. | `src/lib/threads/thread_workspaces.py:744-752` |
| [`returned_message`](#interface-returned_message) | function | ×0 | ×0 |  | `src/lib/threads/thread_workspaces.py:695-699` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | `reconciled_workspace_of` for an open workspace; `WorkspaceEnded` when it landed or was released. | `src/lib/threads/thread_workspaces.py:352-357` |
| [`shell_place`](#interface-shell_place) | function | ×0 | ×0 | Where a `!` command of the thread runs; `WorkspaceEnded` after a release. | `src/lib/threads/thread_workspaces.py:457-465` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start a review whose result the agent gets, and which merges once it approved; its number. | `src/lib/threads/thread_workspaces.py:755-779` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Hand the agent's changelog entry to the factory for the coming merge; a factory failure is only logged. | `src/lib/threads/thread_workspaces.py:788-793` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/threads/thread_workspaces.py:1086-1089` |
| [`told_conflict_files`](#interface-told_conflict_files) | function | ×0 | ×0 | The files of the conflict marked as told to the thread's agent. | `src/lib/threads/thread_workspaces.py:606-608` |
| [`try_landing`](#interface-try_landing) | function | ×0 | ×0 | Start the landing of *follow_up*, pending in step `waiting`; None when it was changed meanwhile or stays pending. | `src/lib/threads/thread_workspaces.py:887-906` |
| [`unmerged_threads`](#interface-unmerged_threads) | function | ×0 | ×0 | Those of *thread_ids* whose own workspace, open or ended, holds commits or uncommitted files its target lacks. | `src/lib/threads/thread_workspaces.py:981-1004` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Have the agent told again of a conflict: the last one is resolved, or word of it did not reach the agent. | `src/lib/threads/thread_workspaces.py:601-603` |
| [`untold_conflict`](#interface-untold_conflict) | function | ×0 | ×0 | The *recorded* conflict when it names a file the thread's agent was not told of yet, now marked told. | `src/lib/threads/thread_workspaces.py:590-598` |
| [`with_folder_note`](#interface-with_folder_note) | function | ×0 | ×0 | *text* after the `folder_note` of *place*, for the body to give to the agent; told unless the body raises. | `src/lib/threads/thread_workspaces.py:662-671` |
| [`working_sessions`](#interface-working_sessions) | function | ×0 | ×0 | The sessions with a turn or a subagent in the workspace's folder now, oldest first; reading ones are left out. | `src/lib/threads/thread_workspaces.py:918-934` |
| [`workspace_targets`](#interface-workspace_targets) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from, or why it gets no worktree; None outside git or in a submodule. | `src/lib/threads/thread_workspaces.py:273-282` |
| [`worktree_for_agent`](#interface-worktree_for_agent) | function | ×0 | ×0 | Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading. | `src/lib/threads/thread_workspaces.py:435-443` |

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:83-84` · class · ×5 files · ×13 uses

```python
class WorkspaceEnded(Exception)
```

No turn or `!` command can start in the thread now; the message says why.

<a id="interface-SessionBusy"></a>

**`SessionBusy`** · `src/lib/threads/thread_workspaces.py:94-95` · class · ×3 files · ×3 uses

```python
class SessionBusy(WorkspaceEnded)
```

The same works in a moment, once the session has moved or its running turn ended.

<a id="interface-TurnPlace"></a>

**`TurnPlace`** · `src/lib/threads/thread_workspaces.py:211-224` · class · ×3 files · ×7 uses

```python
class TurnPlace
```

Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

- `is_running`: the thread already runs a turn there, which takes in what is sent
- `is_moved_back`: the session was reading until now
- `request`: the agent's worktree request this turn carries out

<a id="interface-MessageAlreadySent"></a>

**`MessageAlreadySent`** · `src/lib/threads/thread_workspaces.py:98-99` · class · ×2 files · ×2 uses

```python
class MessageAlreadySent(Exception)
```

The thread holds a message with this key: the send is a repeat and must change nothing.

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:79-80` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:185-207` · class · ×2 files · ×8 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

These hold their defaults until `as_shown` fills them:

- `has_uncommitted_changes`: new files count too
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files
- `gate_progress`: how far the gates of its landing or full run are
- `review_rounds`: the oldest first

<a id="interface-WorkspaceBusy"></a>

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:118-122` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

<a id="interface-MAX_REVIEWS"></a>

**`MAX_REVIEWS`** · `src/lib/threads/thread_workspaces.py:64` · constant · ×1 files · ×7 uses

```python
MAX_REVIEWS
```

<a id="interface-MergeUnderway"></a>

**`MergeUnderway`** · `src/lib/threads/thread_workspaces.py:87-91` · class · ×1 files · ×1 uses

```python
class MergeUnderway(WorkspaceEnded)
```

A turn started now would lose its folder to the merge.

<a id="interface-NoHeldMerge"></a>

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:149-156` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

<a id="interface-NoMergePending"></a>

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:142-146` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

<a id="interface-NotReading"></a>

**`NotReading`** · `src/lib/threads/thread_workspaces.py:102-108` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/threads/thread_workspaces.py:234-243` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace no thread is bound to yet, with the context file that tells an agent about it.

<a id="interface-ReviewLimitReached"></a>

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:133-139` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

<a id="interface-SessionsAtWork"></a>

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:125-130` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

<a id="interface-TurnStarter"></a>

**`TurnStarter`** · `src/lib/threads/thread_workspaces.py:71` · constant · ×1 files · ×1 uses

```python
TurnStarter
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/threads/thread_workspaces.py:34` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md#interface-WorkspaceConflict)

<a id="interface-FolderNote"></a>

**`FolderNote`** · `src/lib/threads/thread_workspaces.py:630-634` · class · ×0 files · ×0 uses

```python
class FolderNote
```

What the agent is told of the folder its turn runs in, and the line the user sees for it.

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/threads/thread_workspaces.py:172-182` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

- `attempt`: which fix this is, from 1 to `max_attempts`; None for a merge
- `waits_for`: the sessions that work in the worktree now, the asking one included; empty before `as_shown`

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/threads/thread_workspaces.py:61` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-OTHER_WORKTREES_WARNING"></a>

**`OTHER_WORKTREES_WARNING`** · `src/lib/threads/thread_workspaces.py:689-692` · constant · ×0 files · ×0 uses

```python
OTHER_WORKTREES_WARNING
```

<a id="interface-OUTDATED_TOLD_PLACE"></a>

**`OUTDATED_TOLD_PLACE`** · `src/lib/threads/thread_workspaces.py:74` · constant · ×0 files · ×0 uses

```python
OUTDATED_TOLD_PLACE
```

<a id="interface-REVIEW_REQUEST"></a>

**`REVIEW_REQUEST`** · `src/lib/threads/thread_workspaces.py:65-68` · constant · ×0 files · ×0 uses

```python
REVIEW_REQUEST
```

<a id="interface-ShellPlace"></a>

**`ShellPlace`** · `src/lib/threads/thread_workspaces.py:228-230` · class · ×0 files · ×0 uses

```python
class ShellPlace
```

<a id="interface-TURN_END_WAIT_SECONDS"></a>

**`TURN_END_WAIT_SECONDS`** · `src/lib/threads/thread_workspaces.py:75` · constant · ×0 files · ×0 uses

```python
TURN_END_WAIT_SECONDS
```

<a id="interface-WorkingSession"></a>

**`WorkingSession`** · `src/lib/threads/thread_workspaces.py:159-169` · class · ×0 files · ×0 uses

```python
class WorkingSession(BaseModel)
```

A session bound to the workspace that runs a turn, waits in one for an answer, or has a subagent at work.

<a id="interface-WorkspaceParked"></a>

**`WorkspaceParked`** · `src/lib/threads/thread_workspaces.py:111-115` · class · ×0 files · ×0 uses

```python
class WorkspaceParked(WorkspaceEnded)
```

The workspace was given back since the caller read it.

<a id="interface-are_sessions_idle"></a>

**`are_sessions_idle`** · `src/lib/threads/thread_workspaces.py:909-915` · function · ×0 files · ×0 uses

```python
async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool
```

Whether no session works in the thread's worktree; also False while the engine does not answer.

<a id="interface-as_shown"></a>

**`as_shown`** · `src/lib/threads/thread_workspaces.py:950-960` · function · ×0 files · ×0 uses

```python
async def as_shown(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace
```

*workspace* for the UI, with the fields filled that `reconciled_workspace_of` leaves at their defaults.

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/threads/thread_workspaces.py:324-326` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/threads/thread_workspaces.py:329-331` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/threads/thread_workspaces.py:713-719` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/threads/thread_workspaces.py:576-587` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync a workspace that is behind or in conflict; the conflict the thread's agent was not told yet, now marked told.

Call `untell_conflict` when it does not reach the agent. A workspace that is landing or ended is not synced.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/threads/thread_workspaces.py:680-685` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

<a id="interface-folder_for_turn"></a>

**`folder_for_turn`** · `src/lib/threads/thread_workspaces.py:503-516` · function · ×0 files · ×0 uses

```python
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]
```

Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

`SessionBusy` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
when a merge came first.

<a id="interface-folder_note"></a>

**`folder_note`** · `src/lib/threads/thread_workspaces.py:637-658` · function · ×0 files · ×0 uses

```python
async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> FolderNote | None
```

What the agent was not told yet of *place*: that it reads there, or that its worktree is new or back.

It comes again with every turn until `mark_folder_told`.

<a id="interface-forget_told_notes"></a>

**`forget_told_notes`** · `src/lib/threads/thread_workspaces.py:623-626` · function · ×0 files · ×0 uses

```python
async def forget_told_notes(pool: ConnectionPool, thread_id: str) -> None
```

Have the agent told again of its folder and of an open conflict: its conversation may have lost these notes.

<a id="interface-hold_merge"></a>

**`hold_merge`** · `src/lib/threads/thread_workspaces.py:842-846` · function · ×0 files · ×0 uses

```python
async def hold_merge(pool: ConnectionPool, thread_id: str) -> None
```

Call off the merge that would follow by itself; a running review goes on.

<a id="interface-is_bound_to_open"></a>

**`is_bound_to_open`** · `src/lib/threads/thread_workspaces.py:519-521` · function · ×0 files · ×0 uses

```python
async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool
```

Whether the thread is bound to the workspace and no end of it was noticed yet; does not ask the factory.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/threads/thread_workspaces.py:611-613` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent still has to learn that it works in *workspace* now, its old worktree gone.

<a id="interface-kept_in_place"></a>

**`kept_in_place`** · `src/lib/threads/thread_workspaces.py:525-533` · function · ×0 files · ×0 uses

```python
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]
```

Keep the thread from being moved or sent to while the body takes a message back; `SessionBusy` when it stays in use.

<a id="interface-land"></a>

**`land`** · `src/lib/threads/thread_workspaces.py:856-870` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> ThreadWorkspace | None
```

Land the thread's workspace without review, at once or as soon as no session works in the worktree.

The answer is the workspace in state `landing`, or with the merge pending.

<a id="interface-lift_hold"></a>

**`lift_hold`** · `src/lib/threads/thread_workspaces.py:849-853` · function · ×0 files · ×0 uses

```python
async def lift_hold(pool: ConnectionPool, thread_id: str) -> None
```

Have the held merge follow the running review again.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_workspaces.py:59` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_folder_told"></a>

**`mark_folder_told`** · `src/lib/threads/thread_workspaces.py:616-620` · function · ×0 files · ×0 uses

```python
async def mark_folder_told(pool: ConnectionPool, thread_id: str, place: TurnPlace) -> None
```

Record that the thread's agent got the `folder_note` of *place*.

<a id="interface-merge_after_review"></a>

**`merge_after_review`** · `src/lib/threads/thread_workspaces.py:803-809` · function · ×0 files · ×0 uses

```python
async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingReview) -> bool
```

Schedule the merge *review* approved, with its gates, for when *turn* completed and no session works in the worktree.

False when the merge was held.

<a id="interface-merge_now"></a>

**`merge_now`** · `src/lib/threads/thread_workspaces.py:812-817` · function · ×0 files · ×0 uses

```python
async def merge_now(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> None
```

Schedule a merge without review for when the agent's turn completed and no session works in the worktree.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/threads/thread_workspaces.py:285-311` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> OpenedWorkspace | None
```

Open a workspace with a prepared preview, which runs nothing yet, and a context file; a failure leaves none open.

- It forks from and lands on the branch *target*, by default the repository's default branch
- With *earlier_id* it goes on with that ended workspace: on its branch after a release, afresh after a landing
- For a repository the factory does not know, or whose sessions work in its main checkout, it answers None, but
  raises when *target* or *earlier_id* is given

<a id="interface-park"></a>

**`park`** · `src/lib/threads/thread_workspaces.py:1079-1083` · function · ×0 files · ×0 uses

```python
async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None
```

Release a workspace nobody uses and tell its threads.

<a id="interface-pause_merge"></a>

**`pause_merge`** · `src/lib/threads/thread_workspaces.py:828-839` · function · ×0 files · ×0 uses

```python
async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Keep a scheduled merge from starting until `resume_merge`; whether a merge is to follow by itself.

Hold the thread's continuation lock over both: a paused merge without it counts as abandoned by a dead worker.
`MergeUnderway` when the merge started already.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/threads/thread_workspaces.py:367-399` · function · ×0 files · ×0 uses

```python
async def place_for_turn(
    pool: ConnectionPool, thread_id: str, starter: TurnStarter, message_key: str | None = None
) -> AsyncIterator[TurnPlace | None]
```

Move the thread where its next turn belongs and keep it there while the body starts that turn; None without a workspace.

- While its merge runs and after the landing it reads the main checkout; work or a pending worktree request gets a landed
  thread a fresh worktree
- A released workspace is replaced by a fresh one on its branch, but refuses a command
- A message drops the turn planned after a landing, also when it is refused: the user may object to that work
- `WorkspaceEnded` when the turn cannot start now
- With a *message_key* nothing changes before the lock is held and the message is known to be new, else
  `MessageAlreadySent`: an earlier attempt may hold the lock. Without a workspace the caller checks

<a id="interface-reading_message"></a>

**`reading_message`** · `src/lib/threads/thread_workspaces.py:702-710` · function · ×0 files · ×0 uses

```python
def reading_message(place: TurnPlace) -> str
```

<a id="interface-reconciled_workspace_of"></a>

**`reconciled_workspace_of`** · `src/lib/threads/thread_workspaces.py:334-349` · function · ×0 files · ×0 uses

```python
async def reconciled_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

Read the thread's workspace from the factory and store what changed there; None when the thread has none.

The first read after its end tells the user, ends its follow-up and forgets its preview. Reads after the end move the
idle session to the main checkout.

<a id="interface-refuse_repeat"></a>

**`refuse_repeat`** · `src/lib/threads/thread_workspaces.py:360-363` · function · ×0 files · ×0 uses

```python
async def refuse_repeat(thread_id: str, message_key: str) -> None
```

`MessageAlreadySent` when the thread holds a message with *message_key*.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/threads/thread_workspaces.py:1029-1047` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, with its preview and context file; nothing for any other thread.

The thread's running turn and its subagents are ended. `SessionsAtWork`, with nothing released, while another session works in the
worktree or when the interrupted turn does not end.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/threads/thread_workspaces.py:314-321` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, with its preview and context file; a failure is only logged.

<a id="interface-rename"></a>

**`rename`** · `src/lib/threads/thread_workspaces.py:1018-1026` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace, for every thread bound to it.

<a id="interface-report_fixes"></a>

**`report_fixes`** · `src/lib/threads/thread_workspaces.py:782-785` · function · ×0 files · ×0 uses

```python
async def report_fixes(pool: ConnectionPool, thread_id: str, report: FixReport) -> None
```

Store what became of the latest review's findings; `NoReviewToAnswer` when they are not the ones *report* names.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/threads/thread_workspaces.py:722-741` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Ask the thread's agent to start the review of its open workspace, moved back there when it was reading.

`SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.

<a id="interface-request_worktree"></a>

**`request_worktree`** · `src/lib/threads/thread_workspaces.py:744-752` · function · ×0 files · ×0 uses

```python
async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None
```

Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

`NotReading` when it can change files where it is.

<a id="interface-returned_message"></a>

**`returned_message`** · `src/lib/threads/thread_workspaces.py:695-699` · function · ×0 files · ×0 uses

```python
def returned_message(workspace: ThreadWorkspace) -> str
```

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/threads/thread_workspaces.py:352-357` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

`reconciled_workspace_of` for an open workspace; `WorkspaceEnded` when it landed or was released.

<a id="interface-shell_place"></a>

**`shell_place`** · `src/lib/threads/thread_workspaces.py:457-465` · function · ×0 files · ×0 uses

```python
async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace
```

Where a `!` command of the thread runs; `WorkspaceEnded` after a release.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/threads/thread_workspaces.py:755-779` · function · ×0 files · ×0 uses

```python
async def start_review(
    pool: ConnectionPool, thread_id: str, brief: str, after_merge: str = "", *, new_worktree: bool = False
) -> int
```

Start a review whose result the agent gets, and which merges once it approved; its number.

After the landing the agent is woken with its notes *after_merge*: to go on in a fresh worktree with *new_worktree*, else
to report from the main checkout. `ReviewLimitReached` after `MAX_REVIEWS` since the user last had a say,
`DisputeUndecided` while the user has to decide on a finding of the last one.

<a id="interface-store_changelog"></a>

**`store_changelog`** · `src/lib/threads/thread_workspaces.py:788-793` · function · ×0 files · ×0 uses

```python
async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Hand the agent's changelog entry to the factory for the coming merge; a factory failure is only logged.

<a id="interface-tell"></a>

**`tell`** · `src/lib/threads/thread_workspaces.py:1086-1089` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-told_conflict_files"></a>

**`told_conflict_files`** · `src/lib/threads/thread_workspaces.py:606-608` · function · ×0 files · ×0 uses

```python
async def told_conflict_files(pool: ConnectionPool, thread_id: str) -> set[str]
```

The files of the conflict marked as told to the thread's agent.

<a id="interface-try_landing"></a>

**`try_landing`** · `src/lib/threads/thread_workspaces.py:887-906` · function · ×0 files · ×0 uses

```python
async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingMerge) -> ThreadWorkspace | None
```

Start the landing of *follow_up*, pending in step `waiting`; None when it was changed meanwhile or stays pending.

It stays pending while the folder is in use, a session works there or the factory is busy.

<a id="interface-unmerged_threads"></a>

**`unmerged_threads`** · `src/lib/threads/thread_workspaces.py:981-1004` · function · ×0 files · ×0 uses

```python
def unmerged_threads(pool: ConnectionPool, thread_ids: list[str]) -> set[str]
```

Those of *thread_ids* whose own workspace, open or ended, holds commits or uncommitted files its target lacks.

In a repository git cannot read, every workspace that did not land counts: work is rather shown than missed.

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/threads/thread_workspaces.py:601-603` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None
```

Have the agent told again of a conflict: the last one is resolved, or word of it did not reach the agent.

<a id="interface-untold_conflict"></a>

**`untold_conflict`** · `src/lib/threads/thread_workspaces.py:590-598` · function · ×0 files · ×0 uses

```python
async def untold_conflict(
    pool: ConnectionPool, thread_id: str, recorded: RecordedConflict | None
) -> WorkspaceConflict | None
```

The *recorded* conflict when it names a file the thread's agent was not told of yet, now marked told.

<a id="interface-with_folder_note"></a>

**`with_folder_note`** · `src/lib/threads/thread_workspaces.py:662-671` · function · ×0 files · ×0 uses

```python
async def with_folder_note(
    pool: ConnectionPool, thread_id: str, place: TurnPlace | None, text: str
) -> AsyncIterator[str]
```

*text* after the `folder_note` of *place*, for the body to give to the agent; told unless the body raises.

<a id="interface-working_sessions"></a>

**`working_sessions`** · `src/lib/threads/thread_workspaces.py:918-934` · function · ×0 files · ×0 uses

```python
async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]
```

The sessions with a turn or a subagent in the workspace's folder now, oldest first; reading ones are left out.

<a id="interface-workspace_targets"></a>

**`workspace_targets`** · `src/lib/threads/thread_workspaces.py:273-282` · function · ×0 files · ×0 uses

```python
async def workspace_targets(cwd: Path) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from, or why it gets no worktree; None outside git or in a submodule.

<a id="interface-worktree_for_agent"></a>

**`worktree_for_agent`** · `src/lib/threads/thread_workspaces.py:435-443` · function · ×0 files · ×0 uses

```python
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]
```

Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

None while that has to wait: for a running reading turn, or as the session is being moved.
