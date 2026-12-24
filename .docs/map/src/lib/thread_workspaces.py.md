# `src/lib/thread_workspaces.py`

Ties agent threads to their own git worktree and guides it through sync, review, merge and end.

A workspace is a git worktree with its own branch, opened by the agent factory so that a thread's changes stay apart until they land on a target branch. This module records which thread works in which workspace, asks the factory to review, land, rename or release it, and tells user and agent what happened. While the merge runs and after it, the thread reads the repository's main checkout read-only; it gets a fresh workspace after a release with the next message, after a landing once its agent asks for one. What the backend still has to do by itself after a review or merge request (the follow-up) is stored here, while `lib.workspace_follow_ups` decides and runs its steps.

Consumes:
- The factory's workspace methods and its camelCase workspace view, only through `lib.factory_cli.factory_call`
- The engine, to read a thread's status and turns, move it to another folder and inject messages
- The worktree's running preview, through `lib.workspace_preview`
- Table `thread_workspaces`, with a unique index allowing one follow-up per workspace
- The factory's record file of a workspace and its repository's branch tips, only to tell whether the last answer still holds

Provides:
- The thread's workspace as the factory reports it now, with the follow-up the UI shows
- The place a turn runs in, the session already moved there and kept there while the turn starts, or a refusal (`WorkspaceEnded`)
- Each conflict and new worktree reported as untold until the agent got it
- Pausing, resuming and holding a merge that is to follow by itself, so a user's message can still stop it, and lifting the hold while the review runs
- Parking: releasing a workspace nobody uses so that its slot serves other work
- A stored turn that wakes the agent after a landing, for the work it planned or for its report, and a reading agent's stored request for a worktree
- The agent's changelog entry and the thread's id handed to the factory, which words the landing from them
- Locks on follow-ups, folders and the move to another folder, freed when their process dies

Invariants:
- Only this module writes `thread_workspaces`
- Apart from parking, only the opener's thread releases a bound workspace; forks and side questions share it with a row of their own
- No merge starts under a turn running in the worktree, and no turn starts there while a merge starts or runs: landing deletes the folder. Reading turns run beside it
- A session is moved only by the holder of its continuation lock, which a starting turn holds until it started
- Locks are taken in the order continuation, folder; a holder of the folder's lock only tries the other, never waits
- The caller of parking holds the folder's lock, and a review click starts its turn under the same lock, so no turn starts in a folder being parked
- A follow-up step moves by a conditional UPDATE that exactly one caller wins
- Every paused merge must be resumed by the caller that paused it
- The end notice is claimed by setting `ended_state` from NULL; a failure afterwards resets the claim so a later read retries
- The binding to a fresh workspace changes last, so a failure in between leaves the ended one and the next message tries again
- The planned turn after a landing must survive the change of binding: the row's follow-up is left untouched there
- The context file stays until the workspace ended: the engine reads it at every turn
- What an answer was made of is read before the factory is asked, so a change during the call makes the next read ask again

State:
- Table `thread_workspaces`: binding, told conflict, follow-up, worktree request, review count and whether a new worktree is still untold
- `thread-workspaces/<workspace id>.md` in the state directory, outside the worktree: tells the agents their branch, target, preview and how to store a commit message
- Per process and pool: the held locks, all on one pooled connection
- Per process: the factory's last answer per workspace, the least recently used dropped beyond a fixed number

Facts:
- Reading a workspace has side effects: the first read that sees it ended posts the notice and forgets its preview, and any such read moves an idle thread to the repository folder, read-only
- Whether a session reads is known to the engine only; nothing here stores it
- Reading sessions count neither as working nor as a reason for a landing or release to wait
- The locks are not re-entrant: a read of an ended workspace under the continuation lock skips its own move
- A message in a worktree takes a pending worktree request along; a reading one leaves it pending
- A read that sees the workspace landed turns its merge follow-up into the turn that wakes the agent, but only when the merge came from a review: a merge by click or by the agent's merge tool stores no notes and wakes nobody
- The agent's review request chooses where it is woken after the merge: in a fresh worktree to go on, else in the main checkout to report
- Empty notes and no notes differ: with empty ones the agent is still woken, without any it is not
- After the end the thread's configuration still names the deleted context file, and the engine refuses such a turn: it must be replaced or dropped before the next one
- Opening a workspace also selects its live preview, for a new thread and for every continuation after an end
- A message only pauses a scheduled merge; only the agent's hold drops it, or lets a running review go on without a merge after it
- A hold can be lifted only while the review still runs
- A worker that dies between pausing and resuming leaves the merge paused until the next message resumes it
- A conflict the factory already told a running agent itself (`toldFiles`) is not told again
- A merge without review and one after an approved review are both stored as follow-up kind `fix`, with no attempt until a landing failed
- A merge by click or by the agent's tool skips the gates, also after a fix; the merge after an approved review runs them
- The agent gets 3 reviews before the user must have a say: a review click or a held merge resets the count, a message only once all are used up and nothing is pending
- A failure to store the changelog entry or thread is only logged: it never stops a merge
- After a release the fresh workspace is opened from the released one, whose branch holds all its work; after a landing it starts from the target
- A released workspace the factory no longer knows cannot be gone on with: nothing tells what its branch held
- The factory answers `not_found` for an unregistered repository, a deleted target branch and an unknown released workspace: opening with an explicit target or released workspace raises it, opening without either answers None
- A told conflict is compared by target and target commit: the same files with another commit are told again
- Postgres lets a session take its own lock twice, so holders within the process are tracked apart; a broken connection frees all locks, and its replacement takes them again
- A workspace the factory no longer knows counts as released, described from the stored row
- Callers check thread ownership themselves
- A read starts a factory process only when the record file or a branch tip changed; while a landing, review or full run is under way also every 30 seconds, since that call restarts a job whose runner died
- A workspace whose record file or repository cannot be read is asked for on every read
- A factory release that rewrites the record on each read makes every read start a process again

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_changes.py`](factory_changes.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/upstream.py`](upstream.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×4 | ×8 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:285-305` |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×4 | ×8 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/thread_workspaces.py:138-139` |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×2 | ×3 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/thread_workspaces.py:182-186` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×2 | ×4 | The thread works in no workspace. | `src/lib/thread_workspaces.py:134-135` |
| [`WorkspaceBusy`](#interface-WorkspaceBusy) | class | ×2 | ×3 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/thread_workspaces.py:149-153` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×2 | ×2 | The files that conflict with the workspace's target branch. | `src/lib/thread_workspaces.py:189-193` |
| [`MAX_REVIEWS`](#interface-MAX_REVIEWS) | constant | ×1 | ×3 |  | `src/lib/thread_workspaces.py:114` |
| [`NoHeldMerge`](#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/thread_workspaces.py:172-179` |
| [`NoMergePending`](#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/thread_workspaces.py:165-169` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/thread_workspaces.py:316-326` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | class | ×1 | ×14 | A follow-up as stored: how far it got and the engine turn it waits for. | `src/lib/thread_workspaces.py:233-263` |
| [`RestingWorkspace`](#interface-RestingWorkspace) | class | ×1 | ×5 | An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them. | `src/lib/thread_workspaces.py:892-899` |
| [`ReviewLimitReached`](#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/thread_workspaces.py:156-162` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing; `reason` and `detail` say why one failed. | `src/lib/thread_workspaces.py:203-214` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×1 | ×2 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/thread_workspaces.py:217-223` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/thread_workspaces.py:308-312` |
| [`CONTINUATION_WAIT_SECONDS`](#interface-CONTINUATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:130` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:97` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:111` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: `merge` once the agent's turn ended, or `fix` a failed landing (`attempt` 1 or 2). | `src/lib/thread_workspaces.py:226-230` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:124` |
| [`JOB_CHECK_SECONDS`](#interface-JOB_CHECK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:106` |
| [`LANDABLE_STATES`](#interface-LANDABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:102` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:112` |
| [`MAX_REMEMBERED_VIEWS`](#interface-MAX_REMEMBERED_VIEWS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:108` |
| [`MergeUnderway`](#interface-MergeUnderway) | class | ×0 | ×0 | The workspace's merge starts or runs: a turn started now would lose its folder. | `src/lib/thread_workspaces.py:142-146` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:105` |
| [`REVIEW_REQUEST`](#interface-REVIEW_REQUEST) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:115-118` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:101` |
| [`UNKNOWN_WORKSPACE`](#interface-UNKNOWN_WORKSPACE) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:104` |
| [`UNREGISTERED_REPOSITORY`](#interface-UNREGISTERED_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:103` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:99` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/thread_workspaces.py:266-270` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/thread_workspaces.py:273-282` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:96` |
| [`awaited_folder_lock`](#interface-awaited_folder_lock) | function | ×0 | ×0 | Keep a conflict from being told while a message starts its turn in the folder; waits as `_awaited_lock`. | `src/lib/thread_workspaces.py:531-533` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/thread_workspaces.py:411-413` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/thread_workspaces.py:416-418` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict, put before the user's message. | `src/lib/thread_workspaces.py:666-673` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:611-619` |
| [`continuation_lock`](#interface-continuation_lock) | function | ×0 | ×0 | Keep the landed thread from being moved to another folder; never waits: False while it is being moved. | `src/lib/thread_workspaces.py:541-543` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 | The note that tells the agent it works in a fresh worktree now, put before the user's message. | `src/lib/thread_workspaces.py:653-663` |
| [`drop_context_file`](#interface-drop_context_file) | function | ×0 | ×0 | Take the deleted context file of the *ended* workspace off the thread: the engine refuses a turn that names it. | `src/lib/thread_workspaces.py:546-549` |
| [`drop_planned_turn`](#interface-drop_planned_turn) | function | ×0 | ×0 | The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be. | `src/lib/thread_workspaces.py:771-773` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 | Nothing is pending on the thread's workspace any more. | `src/lib/thread_workspaces.py:1016-1018` |
| [`factory_view`](#interface-factory_view) | function | ×0 | ×0 | The factory's `WorkspaceView` as it is now, from the last answer while that holds; not to be changed. | `src/lib/thread_workspaces.py:449-464` |
| [`folder_lock`](#interface-folder_lock) | function | ×0 | ×0 | The same lock for telling a conflict, which never waits: False when another holds it. | `src/lib/thread_workspaces.py:552-554` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×0 | ×0 | Hold the thread's follow-up against every other caller, gone with this process; False when another holds it. | `src/lib/thread_workspaces.py:913-915` |
| [`hold_merge`](#interface-hold_merge) | function | ×0 | ×0 | The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold. | `src/lib/thread_workspaces.py:781-785` |
| [`is_bound_to_open`](#interface-is_bound_to_open) | function | ×0 | ×0 | Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory. | `src/lib/thread_workspaces.py:536-538` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone. | `src/lib/thread_workspaces.py:643-645` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace without review and gates for a click and have the landing watched. | `src/lib/thread_workspaces.py:795-809` |
| [`lift_hold`](#interface-lift_hold) | function | ×0 | ×0 | The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold. | `src/lib/thread_workspaces.py:788-792` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:94` |
| [`mark_continuation_told`](#interface-mark_continuation_told) | function | ×0 | ×0 | Record that a message with `continuation_message` of *workspace* reached the thread's agent. | `src/lib/thread_workspaces.py:648-650` |
| [`merge_after_review`](#interface-merge_after_review) | function | ×0 | ×0 | Land the workspace *review* approved, with its gates, once *turn* completed; False when the merge was held. | `src/lib/thread_workspaces.py:733-743` |
| [`merge_now`](#interface-merge_now) | function | ×0 | ×0 | Land without review and gates once the agent's running turn completed; `FollowUpPending` while something is pending. | `src/lib/thread_workspaces.py:746-755` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Move the thread's follow-up on; only the one caller that gets True goes on. | `src/lib/thread_workspaces.py:993-1013` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, select its preview and write its context file. | `src/lib/thread_workspaces.py:366-395` |
| [`park`](#interface-park) | function | ×0 | ×0 | Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`workspace_for_turn`). | `src/lib/thread_workspaces.py:871-875` |
| [`pause_merge`](#interface-pause_merge) | function | ×0 | ×0 | Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself. | `src/lib/thread_workspaces.py:758-768` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | Every pending follow-up by the thread that clicked. | `src/lib/thread_workspaces.py:884-888` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:851-868` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:398-408` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/thread_workspaces.py:839-848` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Have the thread's agent start the review of its open workspace with a brief of its own, for a click. | `src/lib/thread_workspaces.py:676-693` |
| [`resting_workspaces`](#interface-resting_workspaces) | function | ×0 | ×0 |  | `src/lib/thread_workspaces.py:902-910` |
| [`resume_merge`](#interface-resume_merge) | function | ×0 | ×0 | Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None. | `src/lib/thread_workspaces.py:776-778` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/thread_workspaces.py:495-500` |
| [`start_landing`](#interface-start_landing) | function | ×0 | ×0 | Start the landing of a follow-up claimed in step `starting`, which then waits for its end. | `src/lib/thread_workspaces.py:826-836` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number. | `src/lib/thread_workspaces.py:696-715` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way. | `src/lib/thread_workspaces.py:718-723` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/thread_workspaces.py:878-881` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent. | `src/lib/thread_workspaces.py:638-640` |
| [`untold_conflict`](#interface-untold_conflict) | function | ×0 | ×0 | The conflict the factory *recorded* when it holds a file the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:622-635` |
| [`workspace_for_turn`](#interface-workspace_for_turn) | function | ×0 | ×0 | The workspace the thread's next turn runs in; None when it has none. | `src/lib/thread_workspaces.py:503-521` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/thread_workspaces.py:481-492` |
| [`workspace_targets`](#interface-workspace_targets) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory. | `src/lib/thread_workspaces.py:356-363` |

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:285-305` · class · ×4 files · ×8 uses

```python
class ThreadWorkspace(BaseModel)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:138-139` · class · ×4 files · ×8 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/thread_workspaces.py:182-186` · class · ×2 files · ×3 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:134-135` · class · ×2 files · ×4 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-WorkspaceBusy"></a>

**`WorkspaceBusy`** · `src/lib/thread_workspaces.py:149-153` · class · ×2 files · ×3 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/thread_workspaces.py:189-193` · class · ×2 files · ×2 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-MAX_REVIEWS"></a>

**`MAX_REVIEWS`** · `src/lib/thread_workspaces.py:114` · constant · ×1 files · ×3 uses

```python
MAX_REVIEWS
```

<a id="interface-NoHeldMerge"></a>

**`NoHeldMerge`** · `src/lib/thread_workspaces.py:172-179` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

<a id="interface-NoMergePending"></a>

**`NoMergePending`** · `src/lib/thread_workspaces.py:165-169` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/thread_workspaces.py:316-326` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/thread_workspaces.py:233-263` · class · ×1 files · ×14 uses

```python
class PendingFollowUp(BaseModel)
```

A follow-up as stored: how far it got and the engine turn it waits for.

- `review`: `attempt` is its number since the user last had a say
- `fix`: stored from the start of the merge on; `attempt` is None until a landing failed
- `skips_gates`: its landings run no gates, the ones after a fix included
- `is_merge_called_off`: the agent held the merge during the review, so none follows it by itself
- `continue`: `attempt` counts the failed tries to wake the agent
- `after_merge`: the agent's notes for the turn after the landing, empty when it left none; None: it is not woken
- `new_worktree`: that turn goes on with the notes in a fresh worktree, instead of reporting from the main checkout

<a id="interface-RestingWorkspace"></a>

**`RestingWorkspace`** · `src/lib/thread_workspaces.py:892-899` · class · ×1 files · ×5 uses

```python
class RestingWorkspace
```

An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them.

<a id="interface-ReviewLimitReached"></a>

**`ReviewLimitReached`** · `src/lib/thread_workspaces.py:156-162` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/thread_workspaces.py:203-214` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing; `reason` and `detail` say why one failed.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/thread_workspaces.py:217-223` · class · ×1 files · ×2 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/thread_workspaces.py:308-312` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

<a id="interface-CONTINUATION_WAIT_SECONDS"></a>

**`CONTINUATION_WAIT_SECONDS`** · `src/lib/thread_workspaces.py:130` · constant · ×0 files · ×0 uses

```python
CONTINUATION_WAIT_SECONDS
```

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/thread_workspaces.py:97` · constant · ×0 files · ×0 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/thread_workspaces.py:111` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/thread_workspaces.py:226-230` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: `merge` once the agent's turn ended, or `fix` a failed landing (`attempt` 1 or 2).

<a id="interface-FollowUpStep"></a>

**`FollowUpStep`** · `src/lib/thread_workspaces.py:124` · constant · ×0 files · ×0 uses

```python
FollowUpStep
```

<a id="interface-JOB_CHECK_SECONDS"></a>

**`JOB_CHECK_SECONDS`** · `src/lib/thread_workspaces.py:106` · constant · ×0 files · ×0 uses

```python
JOB_CHECK_SECONDS
```

<a id="interface-LANDABLE_STATES"></a>

**`LANDABLE_STATES`** · `src/lib/thread_workspaces.py:102` · constant · ×0 files · ×0 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-MAX_FIX_ATTEMPTS"></a>

**`MAX_FIX_ATTEMPTS`** · `src/lib/thread_workspaces.py:112` · constant · ×0 files · ×0 uses

```python
MAX_FIX_ATTEMPTS
```

<a id="interface-MAX_REMEMBERED_VIEWS"></a>

**`MAX_REMEMBERED_VIEWS`** · `src/lib/thread_workspaces.py:108` · constant · ×0 files · ×0 uses

```python
MAX_REMEMBERED_VIEWS
```

<a id="interface-MergeUnderway"></a>

**`MergeUnderway`** · `src/lib/thread_workspaces.py:142-146` · class · ×0 files · ×0 uses

```python
class MergeUnderway(WorkspaceEnded)
```

The workspace's merge starts or runs: a turn started now would lose its folder.

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/thread_workspaces.py:105` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-REVIEW_REQUEST"></a>

**`REVIEW_REQUEST`** · `src/lib/thread_workspaces.py:115-118` · constant · ×0 files · ×0 uses

```python
REVIEW_REQUEST
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/thread_workspaces.py:101` · constant · ×0 files · ×0 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-UNKNOWN_WORKSPACE"></a>

**`UNKNOWN_WORKSPACE`** · `src/lib/thread_workspaces.py:104` · constant · ×0 files · ×0 uses

```python
UNKNOWN_WORKSPACE
```

<a id="interface-UNREGISTERED_REPOSITORY"></a>

**`UNREGISTERED_REPOSITORY`** · `src/lib/thread_workspaces.py:103` · constant · ×0 files · ×0 uses

```python
UNREGISTERED_REPOSITORY
```

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/thread_workspaces.py:99` · constant · ×0 files · ×0 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/thread_workspaces.py:266-270` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(BaseModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/thread_workspaces.py:273-282` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(BaseModel)
```

The full gates on the landed commit.

- `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
- `failing`: the failed gate's command or what broke

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/thread_workspaces.py:96` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-awaited_folder_lock"></a>

**`awaited_folder_lock`** · `src/lib/thread_workspaces.py:531-533` · function · ×0 files · ×0 uses

```python
def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

Keep a conflict from being told while a message starts its turn in the folder; waits as `_awaited_lock`.

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/thread_workspaces.py:411-413` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/thread_workspaces.py:416-418` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/thread_workspaces.py:666-673` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict, put before the user's message.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/thread_workspaces.py:611-619` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is.

<a id="interface-continuation_lock"></a>

**`continuation_lock`** · `src/lib/thread_workspaces.py:541-543` · function · ×0 files · ×0 uses

```python
def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Keep the landed thread from being moved to another folder; never waits: False while it is being moved.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/thread_workspaces.py:653-663` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

The note that tells the agent it works in a fresh worktree now, put before the user's message.

It holds after a landing and after a release: the branch has the earlier work in both cases.

<a id="interface-drop_context_file"></a>

**`drop_context_file`** · `src/lib/thread_workspaces.py:546-549` · function · ×0 files · ×0 uses

```python
async def drop_context_file(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> None
```

Take the deleted context file of the *ended* workspace off the thread: the engine refuses a turn that names it.

<a id="interface-drop_planned_turn"></a>

**`drop_planned_turn`** · `src/lib/thread_workspaces.py:771-773` · function · ×0 files · ×0 uses

```python
async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool
```

The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/thread_workspaces.py:1016-1018` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

Nothing is pending on the thread's workspace any more.

<a id="interface-factory_view"></a>

**`factory_view`** · `src/lib/thread_workspaces.py:449-464` · function · ×0 files · ×0 uses

```python
async def factory_view(workspace_id: str) -> dict[str, Any]
```

The factory's `WorkspaceView` as it is now, from the last answer while that holds; not to be changed.

<a id="interface-folder_lock"></a>

**`folder_lock`** · `src/lib/thread_workspaces.py:552-554` · function · ×0 files · ×0 uses

```python
def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

The same lock for telling a conflict, which never waits: False when another holds it.

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/thread_workspaces.py:913-915` · function · ×0 files · ×0 uses

```python
def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the thread's follow-up against every other caller, gone with this process; False when another holds it.

<a id="interface-hold_merge"></a>

**`hold_merge`** · `src/lib/thread_workspaces.py:781-785` · function · ×0 files · ×0 uses

```python
async def hold_merge(pool: ConnectionPool, thread_id: str) -> None
```

The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold.

<a id="interface-is_bound_to_open"></a>

**`is_bound_to_open`** · `src/lib/thread_workspaces.py:536-538` · function · ×0 files · ×0 uses

```python
async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool
```

Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/thread_workspaces.py:643-645` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone.

<a id="interface-land"></a>

**`land`** · `src/lib/thread_workspaces.py:795-809` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

Land the thread's workspace without review and gates for a click and have the landing watched.

The answer is the workspace in state `landing`, or with the merge scheduled while a turn runs. `FollowUpPending` while
a review or merge is under way.

<a id="interface-lift_hold"></a>

**`lift_hold`** · `src/lib/thread_workspaces.py:788-792` · function · ×0 files · ×0 uses

```python
async def lift_hold(pool: ConnectionPool, thread_id: str) -> None
```

The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold.

<a id="interface-log"></a>

**`log`** · `src/lib/thread_workspaces.py:94` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_continuation_told"></a>

**`mark_continuation_told`** · `src/lib/thread_workspaces.py:648-650` · function · ×0 files · ×0 uses

```python
async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None
```

Record that a message with `continuation_message` of *workspace* reached the thread's agent.

<a id="interface-merge_after_review"></a>

**`merge_after_review`** · `src/lib/thread_workspaces.py:733-743` · function · ×0 files · ×0 uses

```python
async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool
```

Land the workspace *review* approved, with its gates, once *turn* completed; False when the merge was held.

<a id="interface-merge_now"></a>

**`merge_now`** · `src/lib/thread_workspaces.py:746-755` · function · ×0 files · ×0 uses

```python
async def merge_now(pool: ConnectionPool, thread_id: str) -> None
```

Land without review and gates once the agent's running turn completed; `FollowUpPending` while something is pending.

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/thread_workspaces.py:993-1013` · function · ×0 files · ×0 uses

```python
async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    attempt: int | None = None,
    waited_for: str | None = None,
) -> bool
```

Move the thread's follow-up on; only the one caller that gets True goes on.

*turn* (the one it now waits for) and *attempt* stay as stored when None. With *waited_for* it moves only while it
still waits for that turn: a user's message may have it wait for another one meanwhile.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/thread_workspaces.py:366-395` · function · ×0 files · ×0 uses

```python
async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, released_id: str | None = None
) -> OpenedWorkspace | None
```

Open a workspace for a new thread in *cwd*, select its preview and write its context file.

It forks from and lands on the branch *target*, the repository's default branch without one. With *released_id* it goes
on with that released workspace, on its branch.

None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.

<a id="interface-park"></a>

**`park`** · `src/lib/thread_workspaces.py:871-875` · function · ×0 files · ×0 uses

```python
async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None
```

Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`workspace_for_turn`).

<a id="interface-pause_merge"></a>

**`pause_merge`** · `src/lib/thread_workspaces.py:758-768` · function · ×0 files · ×0 uses

```python
async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

`resume_merge` must follow. `MergeUnderway` when the merge started meanwhile.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/thread_workspaces.py:884-888` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

Every pending follow-up by the thread that clicked.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/thread_workspaces.py:851-868` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/thread_workspaces.py:398-408` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/thread_workspaces.py:839-848` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/thread_workspaces.py:676-693` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

<a id="interface-resting_workspaces"></a>

**`resting_workspaces`** · `src/lib/thread_workspaces.py:902-910` · function · ×0 files · ×0 uses

```python
def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]
```

<a id="interface-resume_merge"></a>

**`resume_merge`** · `src/lib/thread_workspaces.py:776-778` · function · ×0 files · ×0 uses

```python
async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None
```

Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/thread_workspaces.py:495-500` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-start_landing"></a>

**`start_landing`** · `src/lib/thread_workspaces.py:826-836` · function · ×0 files · ×0 uses

```python
async def start_landing(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Start the landing of a follow-up claimed in step `starting`, which then waits for its end.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/thread_workspaces.py:696-715` · function · ×0 files · ×0 uses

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

**`store_changelog`** · `src/lib/thread_workspaces.py:718-723` · function · ×0 files · ×0 uses

```python
async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way.

<a id="interface-tell"></a>

**`tell`** · `src/lib/thread_workspaces.py:878-881` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/thread_workspaces.py:638-640` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None
```

Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent.

<a id="interface-untold_conflict"></a>

**`untold_conflict`** · `src/lib/thread_workspaces.py:622-635` · function · ×0 files · ×0 uses

```python
async def untold_conflict(pool: ConnectionPool, thread_id: str, recorded: JsonValue) -> WorkspaceConflict | None
```

The conflict the factory *recorded* when it holds a file the thread's agent was not told yet, now marked told.

`toldFiles` of the record are those the factory told a running agent itself.

<a id="interface-workspace_for_turn"></a>

**`workspace_for_turn`** · `src/lib/thread_workspaces.py:503-521` · function · ×0 files · ×0 uses

```python
async def workspace_for_turn(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The workspace the thread's next turn runs in; None when it has none.

An ended workspace is replaced by a fresh one; `WorkspaceEnded` while a turn still runs and when that is impossible,
`MergeUnderway` while its merge starts or runs.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/thread_workspaces.py:481-492` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.

<a id="interface-workspace_targets"></a>

**`workspace_targets`** · `src/lib/thread_workspaces.py:356-363` · function · ×0 files · ×0 uses

```python
async def workspace_targets(cwd: Path) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory.
