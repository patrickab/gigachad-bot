# `src/lib/thread_workspaces.py`

Ties agent threads to their own git worktree and guides it through sync, review, merge and end.

A workspace is a git worktree with its own branch, opened by the agent factory so that a thread's changes stay apart until they land on a target branch. This module records which thread works in which workspace, asks the factory to review, land, rename or release it, and tells user and agent what happened. It also decides where each turn runs: in the worktree, or reading, which means in the repository's main checkout without the right to change it, while a merge runs and after a landing. What the backend still has to do by itself after a review or merge request (the follow-up) is stored here, while `lib.workspace_follow_ups` decides and runs its steps.

Consumes:
- The factory's workspace methods and its camelCase workspace view, only through `lib.factory_cli.factory_call`
- The engine, to read a thread's status and turns, move it to another folder (also read-only), interrupt it and inject messages
- The worktree's running preview, through `lib.workspace_preview`
- Table `thread_workspaces`, with a unique index allowing one follow-up per workspace
- The factory's record file of a workspace and its repository's branch tips, only to tell whether the last answer still holds

Provides:
- The thread's workspace as the factory reports it now, with the follow-up the UI shows and the sessions it waits for
- The place a turn runs in, with the idle session already moved there and kept there until the turn started, or a refusal (`WorkspaceEnded`)
- A fresh workspace for a thread whose old one ended: with the next message after a release, for work the agent asked for after a landing
- Notes for the agent on a new worktree, a return from reading, reading itself and a conflict; the caller sends them and reports a failed conflict send back
- Pausing, resuming and holding a merge that is to follow by itself, so a user's message can still stop it, and lifting the hold while the review runs
- A reading agent's request for a worktree, stored until it is woken there or the next message takes it along
- Parking: releasing a workspace nobody uses so that its slot serves other work
- Locks on follow-ups, folders and the move to another folder, freed when their process dies

Invariants:
- In the running app only this module writes `thread_workspaces`; `scripts/dev-db-from-prod.sh` clears the follow-ups of a development database copied from production
- Apart from parking, the backend releases a bound workspace only for the opener's thread; forks and side questions share it with a row of their own
- This module starts no landing while a session bound to the worktree works there, forks and side questions included: landing deletes the folder. A reading session does not count, and an engine that does not answer counts as work
- Whatever starts a turn in the worktree for the user holds the folder's lock and is refused once a merge is claimed; a landing checks the sessions, claims its step and calls the factory under the same lock
- Locks are taken in the order continuation, folder; a holder of the folder's lock only tries the continuation lock, never waits for it
- Parking does not take the folder's lock itself: its caller must hold it
- A follow-up step moves by a conditional UPDATE that at most one caller wins
- Every paused merge must be resumed by the caller that paused it, which holds the continuation lock from before the pause until after: without it a live pause reads as a dead worker's
- The end notice is claimed by setting `ended_state` from NULL; a failure afterwards resets the claim so a later read retries
- The binding to a fresh workspace changes last, so a failure in between leaves the ended one and the next try starts over
- The planned turn after a landing must survive the change of binding: the row's follow-up is left untouched there
- The context file stays until the workspace ended: the engine reads it whenever it starts the agent process of a session that names it
- What an answer was made of is read before the factory is asked, so a change during the call makes the next read ask again

State:
- Table `thread_workspaces`: binding, told conflict, follow-up, worktree request, review count and whether a new worktree is still untold
- Whether a session is reading is held by the engine, not here
- `thread-workspaces/<workspace id>.md` in the state directory, outside the worktree: tells the agents their branch, target, preview and how to store a commit message
- Per process and pool: the held locks, all on one pooled connection
- Per process: the factory's last answer per workspace, the least recently used dropped beyond a fixed number

Facts:
- Reading a workspace has side effects: the first read that sees it ended posts the notice and forgets its preview, and any such read moves an idle thread to read the main checkout
- The locks are not re-entrant: a read of an ended workspace under the continuation lock skips its own move
- After a landing a message is answered reading from the main checkout; only a stored worktree request or work the backend wakes the agent for opens a fresh worktree
- After a release the fresh workspace is opened from the released one, whose branch holds all its work; harness and `!` commands are refused until a message did that
- A user message drops the turn planned after a landing, even when the message itself is then refused
- A landed merge turns into a turn that wakes the agent only when it came from a review; a merge by click or by the agent's merge tool stores no notes and wakes nobody
- Empty notes and no notes differ: with empty ones the agent is still woken, without any it is not
- The engine cannot start an agent process whose definition names a deleted context file, so a thread moved to read loses the file from its configuration
- When a reading thread returns to its worktree the engine move comes last, so one that failed is still found reading and tried again
- A merge without review and one after an approved review are both stored as follow-up kind `fix`, with no attempt until a landing failed
- A merge by click or by the agent's tool skips the gates, also after a fix; the merge after an approved review runs them
- The agent gets 3 reviews before the user must have a say: a review click, a held merge or a fresh workspace resets the count, a message only once all are used up and nothing is pending
- A hold drops a merge that did not start yet, or lets a running review go on without a merge after it; it can be lifted only until the review's result is being told
- A worker that dies between pausing and resuming leaves the merge in `answering` with the continuation lock free: `lib.workspace_follow_ups` ends it with a notice, unless a message resumes it first
- Deleting the opener interrupts its own turn first, but is refused with nothing changed while another bound session works in the worktree
- A failure to store the changelog entry or thread is only logged: it never stops a merge
- A told conflict is compared by target and target commit: the same files with another commit are told again; files the factory told a running agent itself are not
- The factory answers `not_found` for an unregistered repository, a deleted target branch and an unknown released workspace: opening with an explicit target or released workspace raises it, opening without either answers None
- A workspace the factory no longer knows counts as released, described from the stored row; going on from it is refused, as nothing tells what its branch held
- Postgres lets a session take its own lock twice, so holders within the process are tracked apart; a broken connection frees all locks, and its replacement takes them again
- A read starts a factory process when this process holds no answer for the workspace or the record file or a branch tip changed since; while a landing, review or full run is under way also every 30 seconds, since that call restarts a job whose runner died
- A workspace whose record file or repository cannot be read is asked for on every read
- Callers check thread ownership themselves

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
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceEnded`](#interface-WorkspaceEnded) | class | ×4 | ×9 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/thread_workspaces.py:172-173` |
| [`FollowUpPending`](#interface-FollowUpPending) | class | ×2 | ×3 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/thread_workspaces.py:244-248` |
| [`NoThreadWorkspace`](#interface-NoThreadWorkspace) | class | ×2 | ×5 | The thread works in no workspace. | `src/lib/thread_workspaces.py:168-169` |
| [`TurnPlace`](#interface-TurnPlace) | class | ×2 | ×5 | Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout. | `src/lib/thread_workspaces.py:400-414` |
| [`WorkspaceBusy`](#interface-WorkspaceBusy) | class | ×2 | ×3 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/thread_workspaces.py:203-207` |
| [`WorktreeRequest`](#interface-WorktreeRequest) | class | ×2 | ×7 | The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there. | `src/lib/thread_workspaces.py:349-354` |
| [`FACTORY_BUSY`](#interface-FACTORY_BUSY) | constant | ×1 | ×1 |  | `src/lib/thread_workspaces.py:165` |
| [`MAX_REVIEWS`](#interface-MAX_REVIEWS) | constant | ×1 | ×3 |  | `src/lib/thread_workspaces.py:138` |
| [`NoHeldMerge`](#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/thread_workspaces.py:234-241` |
| [`NoMergePending`](#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/thread_workspaces.py:227-231` |
| [`NotReading`](#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/thread_workspaces.py:187-193` |
| [`OpenedWorkspace`](#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/thread_workspaces.py:433-443` |
| [`PendingFollowUp`](#interface-PendingFollowUp) | class | ×1 | ×14 | A follow-up as stored: how far it got and the engine turn of the asking thread it waits for. | `src/lib/thread_workspaces.py:315-346` |
| [`RestingWorkspace`](#interface-RestingWorkspace) | class | ×1 | ×5 | An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them. | `src/lib/thread_workspaces.py:1306-1313` |
| [`ReviewLimitReached`](#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/thread_workspaces.py:218-224` |
| [`SessionBusy`](#interface-SessionBusy) | class | ×1 | ×1 | The session moves or its running turn is in the way: the same works in a moment. | `src/lib/thread_workspaces.py:183-184` |
| [`SessionsAtWork`](#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/thread_workspaces.py:210-215` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:376-396` |
| [`WakeColumn`](#interface-WakeColumn) | constant | ×1 | ×1 |  | `src/lib/thread_workspaces.py:157` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | class | ×1 | ×1 | The files that conflict with the workspace's target branch. | `src/lib/thread_workspaces.py:251-255` |
| [`WorkspaceLanding`](#interface-WorkspaceLanding) | class | ×1 | ×1 | The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one… | `src/lib/thread_workspaces.py:265-277` |
| [`WorkspaceReview`](#interface-WorkspaceReview) | class | ×1 | ×3 | The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it. | `src/lib/thread_workspaces.py:280-286` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/thread_workspaces.py:425-429` |
| [`CONTINUATION_WAIT_SECONDS`](#interface-CONTINUATION_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:159` |
| [`ENDED_STATES`](#interface-ENDED_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:121` |
| [`FIXABLE_REASONS`](#interface-FIXABLE_REASONS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:135` |
| [`FollowUp`](#interface-FollowUp) | class | ×0 | ×0 | What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing. | `src/lib/thread_workspaces.py:302-312` |
| [`FollowUpStep`](#interface-FollowUpStep) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:148` |
| [`JOB_CHECK_SECONDS`](#interface-JOB_CHECK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:130` |
| [`LANDABLE_STATES`](#interface-LANDABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:126` |
| [`MAX_FIX_ATTEMPTS`](#interface-MAX_FIX_ATTEMPTS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:136` |
| [`MAX_REMEMBERED_VIEWS`](#interface-MAX_REMEMBERED_VIEWS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:132` |
| [`MergeUnderway`](#interface-MergeUnderway) | class | ×0 | ×0 | The workspace's merge starts or runs: a turn started now would lose its folder. | `src/lib/thread_workspaces.py:176-180` |
| [`NOTICE_TOOL`](#interface-NOTICE_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:129` |
| [`REVIEW_REQUEST`](#interface-REVIEW_REQUEST) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:139-142` |
| [`SYNCABLE_STATES`](#interface-SYNCABLE_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:125` |
| [`ShellPlace`](#interface-ShellPlace) | class | ×0 | ×0 | The folder a `!` command runs in. | `src/lib/thread_workspaces.py:418-422` |
| [`TURN_END_WAIT_SECONDS`](#interface-TURN_END_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:162` |
| [`TurnStarter`](#interface-TurnStarter) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:155` |
| [`UNKNOWN_WORKSPACE`](#interface-UNKNOWN_WORKSPACE) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:128` |
| [`UNREGISTERED_REPOSITORY`](#interface-UNREGISTERED_REPOSITORY) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:127` |
| [`WORKING_STATES`](#interface-WORKING_STATES) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:123` |
| [`WorkingSession`](#interface-WorkingSession) | class | ×0 | ×0 | A session bound to the workspace that runs a turn, or waits in one for an answer. | `src/lib/thread_workspaces.py:289-299` |
| [`WorkspaceFixTask`](#interface-WorkspaceFixTask) | class | ×0 | ×0 | The factory task that repairs the target after a failed full run. | `src/lib/thread_workspaces.py:357-361` |
| [`WorkspaceFullRun`](#interface-WorkspaceFullRun) | class | ×0 | ×0 | The full gates on the landed commit. | `src/lib/thread_workspaces.py:364-373` |
| [`WorkspaceParked`](#interface-WorkspaceParked) | class | ×0 | ×0 | The workspace was given back since the caller read it. | `src/lib/thread_workspaces.py:196-200` |
| [`WorkspaceState`](#interface-WorkspaceState) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:120` |
| [`are_sessions_idle`](#interface-are_sessions_idle) | function | ×0 | ×0 | Whether no session bound to the thread's workspace works; also False while the engine does not answer. | `src/lib/thread_workspaces.py:1164-1170` |
| [`awaited_folder_lock`](#interface-awaited_folder_lock) | function | ×0 | ×0 | Hold the workspace's folder for starting a turn in it or releasing it; waits as `_awaited_lock`. | `src/lib/thread_workspaces.py:767-769` |
| [`bind_opener`](#interface-bind_opener) | function | ×0 | ×0 | Bind the thread the workspace was opened for; it alone releases it. | `src/lib/thread_workspaces.py:528-530` |
| [`bind_to_parent`](#interface-bind_to_parent) | function | ×0 | ×0 | Bind a fork or side question to its parent's workspace; nothing when the parent has none. | `src/lib/thread_workspaces.py:533-535` |
| [`conflict_message`](#interface-conflict_message) | function | ×0 | ×0 | The note that tells the agent to resolve the conflict, put before the user's message. | `src/lib/thread_workspaces.py:950-957` |
| [`conflict_to_tell`](#interface-conflict_to_tell) | function | ×0 | ×0 | Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:853-866` |
| [`continuation_lock`](#interface-continuation_lock) | function | ×0 | ×0 | Keep the thread from being moved to another folder; never waits: False while it is being moved. | `src/lib/thread_workspaces.py:777-779` |
| [`continuation_message`](#interface-continuation_message) | function | ×0 | ×0 | The note that tells the agent it works in a fresh worktree now, put before the user's message. | `src/lib/thread_workspaces.py:914-924` |
| [`drop_planned_turn`](#interface-drop_planned_turn) | function | ×0 | ×0 | The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be. | `src/lib/thread_workspaces.py:1083-1085` |
| [`drop_wake`](#interface-drop_wake) | function | ×0 | ×0 | The agent is not woken any more; False when a message of the user took the wake's place. | `src/lib/thread_workspaces.py:1435-1438` |
| [`drop_worktree_request`](#interface-drop_worktree_request) | function | ×0 | ×0 | The request is carried out or given up; whether there was one. | `src/lib/thread_workspaces.py:993-995` |
| [`due_worktree_requests`](#interface-due_worktree_requests) | function | ×0 | ×0 | By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it. | `src/lib/thread_workspaces.py:1293-1302` |
| [`end_follow_up`](#interface-end_follow_up) | function | ×0 | ×0 | Nothing is pending on the thread's workspace any more. | `src/lib/thread_workspaces.py:1441-1443` |
| [`factory_view`](#interface-factory_view) | function | ×0 | ×0 | The factory's `WorkspaceView` as it is now, from the last answer while that holds; not to be changed. | `src/lib/thread_workspaces.py:566-581` |
| [`folder_for_turn`](#interface-folder_for_turn) | function | ×0 | ×0 | Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder. | `src/lib/thread_workspaces.py:751-764` |
| [`folder_lock`](#interface-folder_lock) | function | ×0 | ×0 | The same lock for what the backend starts by itself (a landing, a conflict, parking): never waits, False when held. | `src/lib/thread_workspaces.py:797-799` |
| [`folder_note`](#interface-folder_note) | function | ×0 | ×0 | What the agent must be told of the folder its turn runs in: that it reads, or that its worktree is new or back. | `src/lib/thread_workspaces.py:900-911` |
| [`follow_up_lock`](#interface-follow_up_lock) | function | ×0 | ×0 | Hold the thread's follow-up against every other caller, gone with this process; False when another holds it. | `src/lib/thread_workspaces.py:1327-1329` |
| [`hold_merge`](#interface-hold_merge) | function | ×0 | ×0 | The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold. | `src/lib/thread_workspaces.py:1093-1097` |
| [`is_bound_to_open`](#interface-is_bound_to_open) | function | ×0 | ×0 | Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory. | `src/lib/thread_workspaces.py:772-774` |
| [`is_continuation_untold`](#interface-is_continuation_untold) | function | ×0 | ×0 | Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone. | `src/lib/thread_workspaces.py:890-892` |
| [`kept_in_place`](#interface-kept_in_place) | function | ×0 | ×0 | Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace. | `src/lib/thread_workspaces.py:783-794` |
| [`land`](#interface-land) | function | ×0 | ×0 | Land the thread's workspace without review and gates for a click and have the landing watched. | `src/lib/thread_workspaces.py:1107-1122` |
| [`lift_hold`](#interface-lift_hold) | function | ×0 | ×0 | The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold. | `src/lib/thread_workspaces.py:1100-1104` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/thread_workspaces.py:118` |
| [`mark_continuation_told`](#interface-mark_continuation_told) | function | ×0 | ×0 | Record that a message with `continuation_message` of *workspace* reached the thread's agent. | `src/lib/thread_workspaces.py:895-897` |
| [`merge_after_review`](#interface-merge_after_review) | function | ×0 | ×0 | Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle. | `src/lib/thread_workspaces.py:1035-1048` |
| [`merge_now`](#interface-merge_now) | function | ×0 | ×0 | Land without review and gates once the agent's running turn completed and every bound session is idle. | `src/lib/thread_workspaces.py:1051-1059` |
| [`move_follow_up`](#interface-move_follow_up) | function | ×0 | ×0 | Move the thread's follow-up on; only the one caller that gets True goes on. | `src/lib/thread_workspaces.py:1407-1425` |
| [`move_wake`](#interface-move_wake) | function | ×0 | ×0 | `move_follow_up` for a wake of the agent, stored in *column*. | `src/lib/thread_workspaces.py:1428-1432` |
| [`open_workspace`](#interface-open_workspace) | function | ×0 | ×0 | Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file. | `src/lib/thread_workspaces.py:483-512` |
| [`park`](#interface-park) | function | ×0 | ×0 | Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`). | `src/lib/thread_workspaces.py:1273-1277` |
| [`pause_merge`](#interface-pause_merge) | function | ×0 | ×0 | Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself. | `src/lib/thread_workspaces.py:1070-1080` |
| [`pending_follow_ups`](#interface-pending_follow_ups) | function | ×0 | ×0 | Every pending follow-up by the thread that clicked. | `src/lib/thread_workspaces.py:1286-1290` |
| [`place_for_turn`](#interface-place_for_turn) | function | ×0 | ×0 | Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace. | `src/lib/thread_workspaces.py:621-644` |
| [`reading_message`](#interface-reading_message) | function | ×0 | ×0 | The note that tells the agent what it reads and how it gets to change something, put before the user's message. | `src/lib/thread_workspaces.py:935-947` |
| [`release_opened`](#interface-release_opened) | function | ×0 | ×0 | Release the workspace the thread was opened for, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:1224-1242` |
| [`release_unbound`](#interface-release_unbound) | function | ×0 | ×0 | Release a workspace no thread is bound to, forget its preview and drop its context file. | `src/lib/thread_workspaces.py:515-525` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one. | `src/lib/thread_workspaces.py:1212-1221` |
| [`request_review`](#interface-request_review) | function | ×0 | ×0 | Have the thread's agent start the review of its open workspace with a brief of its own, for a click. | `src/lib/thread_workspaces.py:960-979` |
| [`request_worktree`](#interface-request_worktree) | function | ×0 | ×0 | Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request. | `src/lib/thread_workspaces.py:982-990` |
| [`resting_workspaces`](#interface-resting_workspaces) | function | ×0 | ×0 |  | `src/lib/thread_workspaces.py:1316-1324` |
| [`resume_merge`](#interface-resume_merge) | function | ×0 | ×0 | Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None. | `src/lib/thread_workspaces.py:1088-1090` |
| [`returned_message`](#interface-returned_message) | function | ×0 | ×0 | The note that tells an agent that was reading that it can change its worktree again. | `src/lib/thread_workspaces.py:927-932` |
| [`running_workspace_of`](#interface-running_workspace_of) | function | ×0 | ×0 | The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released. | `src/lib/thread_workspaces.py:612-617` |
| [`shell_place`](#interface-shell_place) | function | ×0 | ×0 | Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release. | `src/lib/thread_workspaces.py:702-710` |
| [`start_review`](#interface-start_review) | function | ×0 | ×0 | Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number. | `src/lib/thread_workspaces.py:998-1017` |
| [`store_changelog`](#interface-store_changelog) | function | ×0 | ×0 | Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way. | `src/lib/thread_workspaces.py:1020-1025` |
| [`tell`](#interface-tell) | function | ×0 | ×0 | Show *text* to the user as a workspace notice in the thread's transcript. | `src/lib/thread_workspaces.py:1280-1283` |
| [`try_landing`](#interface-try_landing) | function | ×0 | ×0 | Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile. | `src/lib/thread_workspaces.py:1139-1161` |
| [`untell_conflict`](#interface-untell_conflict) | function | ×0 | ×0 | Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent. | `src/lib/thread_workspaces.py:885-887` |
| [`untold_conflict`](#interface-untold_conflict) | function | ×0 | ×0 | The conflict the factory *recorded* when it holds a file the thread's agent was not told yet, now marked told. | `src/lib/thread_workspaces.py:869-882` |
| [`with_working_sessions`](#interface-with_working_sessions) | function | ×0 | ×0 | *workspace* for the UI: its shown follow-up names the sessions that work now, none while the engine does not answer. | `src/lib/thread_workspaces.py:1200-1209` |
| [`working_sessions`](#interface-working_sessions) | function | ×0 | ×0 | The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not. | `src/lib/thread_workspaces.py:1173-1185` |
| [`workspace_of`](#interface-workspace_of) | function | ×0 | ×0 | The thread's workspace as the factory reports it now, reconciled; None when the thread has none. | `src/lib/thread_workspaces.py:598-609` |
| [`workspace_targets`](#interface-workspace_targets) | function | ×0 | ×0 | The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory. | `src/lib/thread_workspaces.py:473-480` |
| [`worktree_for_agent`](#interface-worktree_for_agent) | function | ×0 | ×0 | Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading. | `src/lib/thread_workspaces.py:680-688` |

<a id="interface-WorkspaceEnded"></a>

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:172-173` · class · ×4 files · ×9 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

<a id="interface-FollowUpPending"></a>

**`FollowUpPending`** · `src/lib/thread_workspaces.py:244-248` · class · ×2 files · ×3 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

<a id="interface-NoThreadWorkspace"></a>

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:168-169` · class · ×2 files · ×5 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

<a id="interface-TurnPlace"></a>

**`TurnPlace`** · `src/lib/thread_workspaces.py:400-414` · class · ×2 files · ×5 uses

```python
class TurnPlace
```

Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

- `is_running`: the thread already runs a turn there, which takes in what is sent
- `is_merging`: the merge starts or runs
- `is_moved_back`: the session was reading until now
- `request`: the agent's worktree request this turn carries out

<a id="interface-WorkspaceBusy"></a>

**`WorkspaceBusy`** · `src/lib/thread_workspaces.py:203-207` · class · ×2 files · ×3 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

<a id="interface-WorktreeRequest"></a>

**`WorktreeRequest`** · `src/lib/thread_workspaces.py:349-354` · class · ×2 files · ×7 uses

```python
class WorktreeRequest(BaseModel)
```

The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there.

<a id="interface-FACTORY_BUSY"></a>

**`FACTORY_BUSY`** · `src/lib/thread_workspaces.py:165` · constant · ×1 files · ×1 uses

```python
FACTORY_BUSY
```

<a id="interface-MAX_REVIEWS"></a>

**`MAX_REVIEWS`** · `src/lib/thread_workspaces.py:138` · constant · ×1 files · ×3 uses

```python
MAX_REVIEWS
```

<a id="interface-NoHeldMerge"></a>

**`NoHeldMerge`** · `src/lib/thread_workspaces.py:234-241` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

<a id="interface-NoMergePending"></a>

**`NoMergePending`** · `src/lib/thread_workspaces.py:227-231` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

<a id="interface-NotReading"></a>

**`NotReading`** · `src/lib/thread_workspaces.py:187-193` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

<a id="interface-OpenedWorkspace"></a>

**`OpenedWorkspace`** · `src/lib/thread_workspaces.py:433-443` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

<a id="interface-PendingFollowUp"></a>

**`PendingFollowUp`** · `src/lib/thread_workspaces.py:315-346` · class · ×1 files · ×14 uses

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

**`RestingWorkspace`** · `src/lib/thread_workspaces.py:1306-1313` · class · ×1 files · ×5 uses

```python
class RestingWorkspace
```

An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them.

<a id="interface-ReviewLimitReached"></a>

**`ReviewLimitReached`** · `src/lib/thread_workspaces.py:218-224` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

<a id="interface-SessionBusy"></a>

**`SessionBusy`** · `src/lib/thread_workspaces.py:183-184` · class · ×1 files · ×1 uses

```python
class SessionBusy(WorkspaceEnded)
```

The session moves or its running turn is in the way: the same works in a moment.

<a id="interface-SessionsAtWork"></a>

**`SessionsAtWork`** · `src/lib/thread_workspaces.py:210-215` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:376-396` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(BaseModel)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

<a id="interface-WakeColumn"></a>

**`WakeColumn`** · `src/lib/thread_workspaces.py:157` · constant · ×1 files · ×1 uses

```python
WakeColumn
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `src/lib/thread_workspaces.py:251-255` · class · ×1 files · ×1 uses

```python
class WorkspaceConflict(BaseModel)
```

The files that conflict with the workspace's target branch.

<a id="interface-WorkspaceLanding"></a>

**`WorkspaceLanding`** · `src/lib/thread_workspaces.py:265-277` · class · ×1 files · ×1 uses

```python
class WorkspaceLanding(BaseModel)
```

The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one
what stayed on the branch.

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `src/lib/thread_workspaces.py:280-286` · class · ×1 files · ×3 uses

```python
class WorkspaceReview(BaseModel)
```

The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `src/lib/thread_workspaces.py:425-429` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

<a id="interface-CONTINUATION_WAIT_SECONDS"></a>

**`CONTINUATION_WAIT_SECONDS`** · `src/lib/thread_workspaces.py:159` · constant · ×0 files · ×0 uses

```python
CONTINUATION_WAIT_SECONDS
```

<a id="interface-ENDED_STATES"></a>

**`ENDED_STATES`** · `src/lib/thread_workspaces.py:121` · constant · ×0 files · ×0 uses

```python
ENDED_STATES: frozenset[WorkspaceState]
```

<a id="interface-FIXABLE_REASONS"></a>

**`FIXABLE_REASONS`** · `src/lib/thread_workspaces.py:135` · constant · ×0 files · ×0 uses

```python
FIXABLE_REASONS
```

<a id="interface-FollowUp"></a>

**`FollowUp`** · `src/lib/thread_workspaces.py:302-312` · class · ×0 files · ×0 uses

```python
class FollowUp(BaseModel)
```

What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

- `attempt`: 1 or 2 for a fix
- `waits_for`: the bound sessions that work now, the asking and the reading one included. Filled by
  `with_working_sessions` for the UI only

<a id="interface-FollowUpStep"></a>

**`FollowUpStep`** · `src/lib/thread_workspaces.py:148` · constant · ×0 files · ×0 uses

```python
FollowUpStep
```

<a id="interface-JOB_CHECK_SECONDS"></a>

**`JOB_CHECK_SECONDS`** · `src/lib/thread_workspaces.py:130` · constant · ×0 files · ×0 uses

```python
JOB_CHECK_SECONDS
```

<a id="interface-LANDABLE_STATES"></a>

**`LANDABLE_STATES`** · `src/lib/thread_workspaces.py:126` · constant · ×0 files · ×0 uses

```python
LANDABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-MAX_FIX_ATTEMPTS"></a>

**`MAX_FIX_ATTEMPTS`** · `src/lib/thread_workspaces.py:136` · constant · ×0 files · ×0 uses

```python
MAX_FIX_ATTEMPTS
```

<a id="interface-MAX_REMEMBERED_VIEWS"></a>

**`MAX_REMEMBERED_VIEWS`** · `src/lib/thread_workspaces.py:132` · constant · ×0 files · ×0 uses

```python
MAX_REMEMBERED_VIEWS
```

<a id="interface-MergeUnderway"></a>

**`MergeUnderway`** · `src/lib/thread_workspaces.py:176-180` · class · ×0 files · ×0 uses

```python
class MergeUnderway(WorkspaceEnded)
```

The workspace's merge starts or runs: a turn started now would lose its folder.

<a id="interface-NOTICE_TOOL"></a>

**`NOTICE_TOOL`** · `src/lib/thread_workspaces.py:129` · constant · ×0 files · ×0 uses

```python
NOTICE_TOOL
```

<a id="interface-REVIEW_REQUEST"></a>

**`REVIEW_REQUEST`** · `src/lib/thread_workspaces.py:139-142` · constant · ×0 files · ×0 uses

```python
REVIEW_REQUEST
```

<a id="interface-SYNCABLE_STATES"></a>

**`SYNCABLE_STATES`** · `src/lib/thread_workspaces.py:125` · constant · ×0 files · ×0 uses

```python
SYNCABLE_STATES: frozenset[WorkspaceState]
```

<a id="interface-ShellPlace"></a>

**`ShellPlace`** · `src/lib/thread_workspaces.py:418-422` · class · ×0 files · ×0 uses

```python
class ShellPlace
```

The folder a `!` command runs in.

<a id="interface-TURN_END_WAIT_SECONDS"></a>

**`TURN_END_WAIT_SECONDS`** · `src/lib/thread_workspaces.py:162` · constant · ×0 files · ×0 uses

```python
TURN_END_WAIT_SECONDS
```

<a id="interface-TurnStarter"></a>

**`TurnStarter`** · `src/lib/thread_workspaces.py:155` · constant · ×0 files · ×0 uses

```python
TurnStarter
```

<a id="interface-UNKNOWN_WORKSPACE"></a>

**`UNKNOWN_WORKSPACE`** · `src/lib/thread_workspaces.py:128` · constant · ×0 files · ×0 uses

```python
UNKNOWN_WORKSPACE
```

<a id="interface-UNREGISTERED_REPOSITORY"></a>

**`UNREGISTERED_REPOSITORY`** · `src/lib/thread_workspaces.py:127` · constant · ×0 files · ×0 uses

```python
UNREGISTERED_REPOSITORY
```

<a id="interface-WORKING_STATES"></a>

**`WORKING_STATES`** · `src/lib/thread_workspaces.py:123` · constant · ×0 files · ×0 uses

```python
WORKING_STATES: frozenset[WorkspaceState]
```

<a id="interface-WorkingSession"></a>

**`WorkingSession`** · `src/lib/thread_workspaces.py:289-299` · class · ×0 files · ×0 uses

```python
class WorkingSession(BaseModel)
```

A session bound to the workspace that runs a turn, or waits in one for an answer.

<a id="interface-WorkspaceFixTask"></a>

**`WorkspaceFixTask`** · `src/lib/thread_workspaces.py:357-361` · class · ×0 files · ×0 uses

```python
class WorkspaceFixTask(BaseModel)
```

The factory task that repairs the target after a failed full run.

<a id="interface-WorkspaceFullRun"></a>

**`WorkspaceFullRun`** · `src/lib/thread_workspaces.py:364-373` · class · ×0 files · ×0 uses

```python
class WorkspaceFullRun(BaseModel)
```

The full gates on the landed commit.

- `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
- `failing`: the failed gate's command or what broke

<a id="interface-WorkspaceParked"></a>

**`WorkspaceParked`** · `src/lib/thread_workspaces.py:196-200` · class · ×0 files · ×0 uses

```python
class WorkspaceParked(WorkspaceEnded)
```

The workspace was given back since the caller read it.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/lib/thread_workspaces.py:120` · constant · ×0 files · ×0 uses

```python
WorkspaceState
```

<a id="interface-are_sessions_idle"></a>

**`are_sessions_idle`** · `src/lib/thread_workspaces.py:1164-1170` · function · ×0 files · ×0 uses

```python
async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool
```

Whether no session bound to the thread's workspace works; also False while the engine does not answer.

<a id="interface-awaited_folder_lock"></a>

**`awaited_folder_lock`** · `src/lib/thread_workspaces.py:767-769` · function · ×0 files · ×0 uses

```python
def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the workspace's folder for starting a turn in it or releasing it; waits as `_awaited_lock`.

<a id="interface-bind_opener"></a>

**`bind_opener`** · `src/lib/thread_workspaces.py:528-530` · function · ×0 files · ×0 uses

```python
async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None
```

Bind the thread the workspace was opened for; it alone releases it.

<a id="interface-bind_to_parent"></a>

**`bind_to_parent`** · `src/lib/thread_workspaces.py:533-535` · function · ×0 files · ×0 uses

```python
async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None
```

Bind a fork or side question to its parent's workspace; nothing when the parent has none.

<a id="interface-conflict_message"></a>

**`conflict_message`** · `src/lib/thread_workspaces.py:950-957` · function · ×0 files · ×0 uses

```python
def conflict_message(conflict: WorkspaceConflict) -> str
```

The note that tells the agent to resolve the conflict, put before the user's message.

<a id="interface-conflict_to_tell"></a>

**`conflict_to_tell`** · `src/lib/thread_workspaces.py:853-866` · function · ×0 files · ×0 uses

```python
async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None
```

Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

A workspace the factory cannot sync now (landing, ended) is left as it is. One that is not behind and has no
conflict needs no sync, which would cost a factory process: only what was told of an earlier conflict is forgotten.

<a id="interface-continuation_lock"></a>

**`continuation_lock`** · `src/lib/thread_workspaces.py:777-779` · function · ×0 files · ×0 uses

```python
def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Keep the thread from being moved to another folder; never waits: False while it is being moved.

<a id="interface-continuation_message"></a>

**`continuation_message`** · `src/lib/thread_workspaces.py:914-924` · function · ×0 files · ×0 uses

```python
def continuation_message(workspace: ThreadWorkspace) -> str
```

The note that tells the agent it works in a fresh worktree now, put before the user's message.

It holds after a landing and after a release: the branch has the earlier work in both cases.

<a id="interface-drop_planned_turn"></a>

**`drop_planned_turn`** · `src/lib/thread_workspaces.py:1083-1085` · function · ×0 files · ×0 uses

```python
async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool
```

The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be.

<a id="interface-drop_wake"></a>

**`drop_wake`** · `src/lib/thread_workspaces.py:1435-1438` · function · ×0 files · ×0 uses

```python
async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool
```

The agent is not woken any more; False when a message of the user took the wake's place.

<a id="interface-drop_worktree_request"></a>

**`drop_worktree_request`** · `src/lib/thread_workspaces.py:993-995` · function · ×0 files · ×0 uses

```python
async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool
```

The request is carried out or given up; whether there was one.

<a id="interface-due_worktree_requests"></a>

**`due_worktree_requests`** · `src/lib/thread_workspaces.py:1293-1302` · function · ×0 files · ×0 uses

```python
def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]
```

By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it.

<a id="interface-end_follow_up"></a>

**`end_follow_up`** · `src/lib/thread_workspaces.py:1441-1443` · function · ×0 files · ×0 uses

```python
async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None
```

Nothing is pending on the thread's workspace any more.

<a id="interface-factory_view"></a>

**`factory_view`** · `src/lib/thread_workspaces.py:566-581` · function · ×0 files · ×0 uses

```python
async def factory_view(workspace_id: str) -> dict[str, Any]
```

The factory's `WorkspaceView` as it is now, from the last answer while that holds; not to be changed.

<a id="interface-folder_for_turn"></a>

**`folder_for_turn`** · `src/lib/thread_workspaces.py:751-764` · function · ×0 files · ×0 uses

```python
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]
```

Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

`WorkspaceEnded` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
when a merge came first.

<a id="interface-folder_lock"></a>

**`folder_lock`** · `src/lib/thread_workspaces.py:797-799` · function · ×0 files · ×0 uses

```python
def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]
```

The same lock for what the backend starts by itself (a landing, a conflict, parking): never waits, False when held.

<a id="interface-folder_note"></a>

**`folder_note`** · `src/lib/thread_workspaces.py:900-911` · function · ×0 files · ×0 uses

```python
async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> str | None
```

What the agent must be told of the folder its turn runs in: that it reads, or that its worktree is new or back.

Once a text with it reached the agent in its worktree, `mark_continuation_told`.

<a id="interface-follow_up_lock"></a>

**`follow_up_lock`** · `src/lib/thread_workspaces.py:1327-1329` · function · ×0 files · ×0 uses

```python
def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]
```

Hold the thread's follow-up against every other caller, gone with this process; False when another holds it.

<a id="interface-hold_merge"></a>

**`hold_merge`** · `src/lib/thread_workspaces.py:1093-1097` · function · ×0 files · ×0 uses

```python
async def hold_merge(pool: ConnectionPool, thread_id: str) -> None
```

The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold.

<a id="interface-is_bound_to_open"></a>

**`is_bound_to_open`** · `src/lib/thread_workspaces.py:772-774` · function · ×0 files · ×0 uses

```python
async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool
```

Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory.

<a id="interface-is_continuation_untold"></a>

**`is_continuation_untold`** · `src/lib/thread_workspaces.py:890-892` · function · ×0 files · ×0 uses

```python
async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool
```

Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone.

<a id="interface-kept_in_place"></a>

**`kept_in_place`** · `src/lib/thread_workspaces.py:783-794` · function · ×0 files · ×0 uses

```python
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]
```

Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace.

`SessionBusy` when another still holds it after `CONTINUATION_WAIT_SECONDS`.

<a id="interface-land"></a>

**`land`** · `src/lib/thread_workspaces.py:1107-1122` · function · ×0 files · ×0 uses

```python
async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

Land the thread's workspace without review and gates for a click and have the landing watched.

The answer is the workspace in state `landing`, or with the merge pending while a bound session works or the engine does
not say. `FollowUpPending` while a review or merge is under way.

<a id="interface-lift_hold"></a>

**`lift_hold`** · `src/lib/thread_workspaces.py:1100-1104` · function · ×0 files · ×0 uses

```python
async def lift_hold(pool: ConnectionPool, thread_id: str) -> None
```

The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold.

<a id="interface-log"></a>

**`log`** · `src/lib/thread_workspaces.py:118` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_continuation_told"></a>

**`mark_continuation_told`** · `src/lib/thread_workspaces.py:895-897` · function · ×0 files · ×0 uses

```python
async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None
```

Record that a message with `continuation_message` of *workspace* reached the thread's agent.

<a id="interface-merge_after_review"></a>

**`merge_after_review`** · `src/lib/thread_workspaces.py:1035-1048` · function · ×0 files · ×0 uses

```python
async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool
```

Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle.

False when the merge was held.

<a id="interface-merge_now"></a>

**`merge_now`** · `src/lib/thread_workspaces.py:1051-1059` · function · ×0 files · ×0 uses

```python
async def merge_now(pool: ConnectionPool, thread_id: str) -> None
```

Land without review and gates once the agent's running turn completed and every bound session is idle.

`FollowUpPending` while something is pending.

<a id="interface-move_follow_up"></a>

**`move_follow_up`** · `src/lib/thread_workspaces.py:1407-1425` · function · ×0 files · ×0 uses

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

**`move_wake`** · `src/lib/thread_workspaces.py:1428-1432` · function · ×0 files · ×0 uses

```python
async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, attempt: int
) -> bool
```

`move_follow_up` for a wake of the agent, stored in *column*.

<a id="interface-open_workspace"></a>

**`open_workspace`** · `src/lib/thread_workspaces.py:483-512` · function · ×0 files · ×0 uses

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

**`park`** · `src/lib/thread_workspaces.py:1273-1277` · function · ×0 files · ×0 uses

```python
async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None
```

Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`).

<a id="interface-pause_merge"></a>

**`pause_merge`** · `src/lib/thread_workspaces.py:1070-1080` · function · ×0 files · ×0 uses

```python
async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool
```

Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

`resume_merge` must follow, both under the thread's continuation lock. `MergeUnderway` when the merge started meanwhile.

<a id="interface-pending_follow_ups"></a>

**`pending_follow_ups`** · `src/lib/thread_workspaces.py:1286-1290` · function · ×0 files · ×0 uses

```python
def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]
```

Every pending follow-up by the thread that clicked.

<a id="interface-place_for_turn"></a>

**`place_for_turn`** · `src/lib/thread_workspaces.py:621-644` · function · ×0 files · ×0 uses

```python
async def place_for_turn(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> AsyncIterator[TurnPlace | None]
```

Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace.

- A message takes the place of the turn planned after a landing, also when it is refused: the user may object to that work
- Work wants a worktree, so a landed workspace is replaced by a fresh one, as a released one always is
- `WorkspaceEnded` when the turn cannot start now; the message says why

<a id="interface-reading_message"></a>

**`reading_message`** · `src/lib/thread_workspaces.py:935-947` · function · ×0 files · ×0 uses

```python
def reading_message(place: TurnPlace) -> str
```

The note that tells the agent what it reads and how it gets to change something, put before the user's message.

<a id="interface-release_opened"></a>

**`release_opened`** · `src/lib/thread_workspaces.py:1224-1242` · function · ×0 files · ×0 uses

```python
async def release_opened(pool: ConnectionPool, thread_id: str) -> None
```

Release the workspace the thread was opened for, forget its preview and drop its context file.

A running turn of the thread is interrupted first. `SessionsAtWork`, with nothing changed, while another bound session
works, or when the interrupted turn does not end. Nothing for any other thread.

<a id="interface-release_unbound"></a>

**`release_unbound`** · `src/lib/thread_workspaces.py:515-525` · function · ×0 files · ×0 uses

```python
async def release_unbound(workspace_id: str) -> None
```

Release a workspace no thread is bound to, forget its preview and drop its context file.

A failure is logged: the caller's error, which made the thread not start, is the one that escapes.

<a id="interface-rename"></a>

**`rename`** · `src/lib/thread_workspaces.py:1212-1221` · function · ×0 files · ×0 uses

```python
async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace
```

Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one.

<a id="interface-request_review"></a>

**`request_review`** · `src/lib/thread_workspaces.py:960-979` · function · ×0 files · ×0 uses

```python
async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace
```

Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

`SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.

<a id="interface-request_worktree"></a>

**`request_worktree`** · `src/lib/thread_workspaces.py:982-990` · function · ×0 files · ×0 uses

```python
async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None
```

Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

`NoThreadWorkspace` or `NotReading` when it can change files where it is.

<a id="interface-resting_workspaces"></a>

**`resting_workspaces`** · `src/lib/thread_workspaces.py:1316-1324` · function · ×0 files · ×0 uses

```python
def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]
```

<a id="interface-resume_merge"></a>

**`resume_merge`** · `src/lib/thread_workspaces.py:1088-1090` · function · ×0 files · ×0 uses

```python
async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None
```

Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None.

<a id="interface-returned_message"></a>

**`returned_message`** · `src/lib/thread_workspaces.py:927-932` · function · ×0 files · ×0 uses

```python
def returned_message(workspace: ThreadWorkspace) -> str
```

The note that tells an agent that was reading that it can change its worktree again.

<a id="interface-running_workspace_of"></a>

**`running_workspace_of`** · `src/lib/thread_workspaces.py:612-617` · function · ×0 files · ×0 uses

```python
async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released.

<a id="interface-shell_place"></a>

**`shell_place`** · `src/lib/thread_workspaces.py:702-710` · function · ×0 files · ×0 uses

```python
async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace
```

Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release.

<a id="interface-start_review"></a>

**`start_review`** · `src/lib/thread_workspaces.py:998-1017` · function · ×0 files · ×0 uses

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

**`store_changelog`** · `src/lib/thread_workspaces.py:1020-1025` · function · ×0 files · ×0 uses

```python
async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way.

<a id="interface-tell"></a>

**`tell`** · `src/lib/thread_workspaces.py:1280-1283` · function · ×0 files · ×0 uses

```python
async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None
```

Show *text* to the user as a workspace notice in the thread's transcript.

<a id="interface-try_landing"></a>

**`try_landing`** · `src/lib/thread_workspaces.py:1139-1161` · function · ×0 files · ×0 uses

```python
async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> ThreadWorkspace | None
```

Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile.

It stays pending while the folder is in use, a bound session works or the factory answers `busy`.

<a id="interface-untell_conflict"></a>

**`untell_conflict`** · `src/lib/thread_workspaces.py:885-887` · function · ×0 files · ×0 uses

```python
async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None
```

Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent.

<a id="interface-untold_conflict"></a>

**`untold_conflict`** · `src/lib/thread_workspaces.py:869-882` · function · ×0 files · ×0 uses

```python
async def untold_conflict(pool: ConnectionPool, thread_id: str, recorded: JsonValue) -> WorkspaceConflict | None
```

The conflict the factory *recorded* when it holds a file the thread's agent was not told yet, now marked told.

`toldFiles` of the record are those the factory told a running agent itself.

<a id="interface-with_working_sessions"></a>

**`with_working_sessions`** · `src/lib/thread_workspaces.py:1200-1209` · function · ×0 files · ×0 uses

```python
async def with_working_sessions(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace
```

*workspace* for the UI: its shown follow-up names the sessions that work now, none while the engine does not answer.

<a id="interface-working_sessions"></a>

**`working_sessions`** · `src/lib/thread_workspaces.py:1173-1185` · function · ×0 files · ×0 uses

```python
async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]
```

The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not.

<a id="interface-workspace_of"></a>

**`workspace_of`** · `src/lib/thread_workspaces.py:598-609` · function · ×0 files · ×0 uses

```python
async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None
```

The thread's workspace as the factory reports it now, reconciled; None when the thread has none.

<a id="interface-workspace_targets"></a>

**`workspace_targets`** · `src/lib/thread_workspaces.py:473-480` · function · ×0 files · ×0 uses

```python
async def workspace_targets(cwd: Path) -> WorkspaceTargets | None
```

The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory.

<a id="interface-worktree_for_agent"></a>

**`worktree_for_agent`** · `src/lib/thread_workspaces.py:680-688` · function · ×0 files · ×0 uses

```python
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]
```

Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

None while that has to wait: for a running reading turn, or as the session is being moved.
