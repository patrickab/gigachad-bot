# `src/lib/threads`

Manages agent threads: who owns them, how they are started and configured, their workspaces and chats beside files.

A thread is one agent conversation; it runs in the agent engine behind genai-host, and this package is the backend's side of it. The engine knows nothing of users, so the package records what the app adds, such as a thread's owner, configuration, secrets, factory workspace (a git worktree on a branch of its own), the reviews of that workspace and what its agent reports, including the decisions that wait for the user. It also lets work go on without the user: it runs scheduled tasks (prompts sent to a thread at set times), wakes a session when the child sessions it started have stopped and continues threads that a usage limit stopped. It keeps the decisions that the factory's supervisors took for the owner.

A user's message or a due task goes through `thread_sends.py`, which adds what the app owes the turn (such as skills, workspace notes and shell output) and hands it to the engine through `engine.py`; a message carrying a key of the browser is taken once, so it can be sent again after a lost answer. A requested review or merge is stored as a follow-up, which background rounds in every backend worker carry on under a per-thread lock (`workspace_follow_ups.py`), retrying a step that raised. Records live mainly in PostgreSQL, and several modules, among them the engine client, leave the check that the user owns the thread to their caller (`thread_owners.py` holds that record).

## Boundaries

- The agent engine is reached through genai-host, with `engine.py` as the backend's one client
- The backend and its routes use it, as do `factory/` and `perf/`; no other package of `src/lib` imports it

## Where to change

- What is added to a user's message before its turn: `src/lib/threads/thread_sends.py`
- The order of steps when a thread is started, forked or deleted: `src/lib/threads/spare_threads.py`, `src/lib/threads/user_threads.py`
- In which folder a turn runs, or when a review or merge may start: `src/lib/threads/thread_workspaces.py`
- What the backend does by itself after a review or merge was asked for: `src/lib/threads/workspace_follow_up_store.py`, `src/lib/threads/workspace_follow_ups.py`
- What the next review is told about earlier findings and disputes: `src/lib/threads/workspace_reviews.py`
- Why a terminal Pi session does or does not show in the user's thread list: `src/lib/threads/factory_sessions.py`, `src/lib/threads/thread_owners.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                      | Description |
| ------------------------------------------------------------------------- | --- |
| [`__init__.py`](threads/__init__.py.md)                                   | Empty file that makes the agent threads folder a Python package. |
| [`child_sessions.py`](threads/child_sessions.py.md)                       | Sessions an agent session starts to work for it, each an ordinary thread of the user in its own worktree. |
| [`decisions.py`](threads/decisions.py.md)                                 | Lists the decisions factory supervisors took for the owner and sends the owner's correction back to them. |
| [`engine.py`](threads/engine.py.md)                                       | The backend's one client of the agent engine, which it reaches through genai-host. |
| [`factory_sessions.py`](threads/factory_sessions.py.md)                   | A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app. |
| [`limit_resumes.py`](threads/limit_resumes.py.md)                         | Lets the user's threads go on by themselves after a usage limit stopped them. |
| [`own_threads.py`](threads/own_threads.py.md)                             | Keeps a preview of the app from changing agent threads it did not create itself. |
| [`passkeys.py`](threads/passkeys.py.md)                                   | Passkeys of agents in Bitwarden and 1Password: each lies as JSON in the field `passkey` of an item of its own. |
| [`pi_pastes.py`](threads/pi_pastes.py.md)                                 | Stores videos pasted into an agent chat inside the session's folder so the agent can look at them |
| [`pyproject.toml`](threads/pyproject.toml.md)                             | Manifest declaring the dependencies of the backend's agent threads package. |
| [`repository_index.py`](threads/repository_index.py.md)                   | Keeps the list of folders on the host where a coding session may start. |
| [`review_translations.py`](threads/review_translations.py.md)             | Has a cheap model restate a code review's findings in plain language for the user. |
| [`scheduled_tasks.py`](threads/scheduled_tasks.py.md)                     | Stores users' scheduled agent prompts and their runs, and works out when each is next due. |
| [`secret_allow_list.py`](threads/secret_allow_list.py.md)                 | Reads the owner's file of named secrets that agents' tools may use without asking. |
| [`session_log.py`](threads/session_log.py.md)                             | What a session's agent reports of its work: every report is an entry of the session's log, the newest its briefing. |
| [`spare_threads.py`](threads/spare_threads.py.md)                         | Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process. |
| [`task_scheduler.py`](threads/task_scheduler.py.md)                       | Starts the scheduled agent tasks that are due and records how each run ends. |
| [`thread_configs.py`](threads/thread_configs.py.md)                       | Stores each agent thread's role, agent and own changes to the default settings. |
| [`thread_imports.py`](threads/thread_imports.py.md)                       | Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt. |
| [`thread_owners.py`](threads/thread_owners.py.md)                         | Records which user owns which agent thread and which threads the user's lists show. |
| [`thread_secrets.py`](threads/thread_secrets.py.md)                       | Handles an agent thread's requests for a secret from the user, fetched from Bitwarden or 1Password. |
| [`thread_sends.py`](threads/thread_sends.py.md)                           | Sends a user's message or harness command to a thread after everything the app adds before its turn. |
| [`thread_shell.py`](threads/thread_shell.py.md)                           | Runs the shell commands a user types in an agent thread and passes their output on to the agent. |
| [`thread_tool_status.py`](threads/thread_tool_status.py.md)               | Holds the status lines and passing notices that tool servers show the user in an agent thread. |
| [`thread_ui_parts.py`](threads/thread_ui_parts.py.md)                     | Stores what people see beside an agent thread's transcript: tool output, plots, widgets and shell runs. |
| [`thread_workspaces.py`](threads/thread_workspaces.py.md)                 | Binds agent threads to factory workspaces and decides where, and whether, turns, reviews and merges may run. |
| [`user_threads.py`](threads/user_threads.py.md)                           | Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed. |
| [`workbench_chats.py`](threads/workbench_chats.py.md)                     | Opens and lists the agent chats beside a workbench document, each an agent thread linked to its file. |
| [`workspace_follow_up_store.py`](threads/workspace_follow_up_store.py.md) | Database records of the backend's unfinished work on a thread's workspace, and the locks that work runs under. |
| [`workspace_follow_ups.py`](threads/workspace_follow_ups.py.md)           | Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones. |
| [`workspace_reviews.py`](threads/workspace_reviews.py.md)                 | Keeps every review round of a session's workspace, what became of its findings and their plain-language version |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/content/`](content.md)
- [`src/lib/factory_client/`](factory_client.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/host_files/`](host_files.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/previews/`](previews.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`factory/`](../../factory.md)
- [`perf/`](../../perf.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadOwners`](threads/thread_owners.py.md#interface-ThreadOwners) | class | ×8 | ×13 | The threads one user owns. | `src/lib/threads/thread_owners.py:115-245` |
| [`ThreadNotOwned`](threads/thread_owners.py.md#interface-ThreadNotOwned) | class | ×6 | ×15 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:64-65` |
| [`ThreadImports`](threads/thread_imports.py.md#interface-ThreadImports) | class | ×4 | ×5 | The imports of every user; callers check ownership. | `src/lib/threads/thread_imports.py:60-93` |
| [`is_foreign_thread`](threads/own_threads.py.md#interface-is_foreign_thread) | function | ×4 | ×5 | Whether this backend is a preview that did not create the thread; also when it cannot tell. | `src/lib/threads/own_threads.py:14-25` |
| [`ThreadSecrets`](threads/thread_secrets.py.md#interface-ThreadSecrets) | class | ×3 | ×5 | The secret requests of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_secrets.py:89-255` |
| [`WorkspaceEnded`](threads/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×11 | No turn or `!` command can start in the thread now; the message says why. | `src/lib/threads/thread_workspaces.py:83-84` |
| [`FollowUpPending`](threads/workspace_follow_up_store.py.md#interface-FollowUpPending) | class | ×2 | ×4 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:42-46` |
| [`NoThreadWorkspace`](threads/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:79-80` |
| [`NoticeLevel`](threads/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:29` |
| [`ScheduledTask`](threads/scheduled_tasks.py.md#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:97-104` |
| [`ScheduledTasks`](threads/scheduled_tasks.py.md#interface-ScheduledTasks) | class | ×2 | ×5 |  | `src/lib/threads/scheduled_tasks.py:233-366` |
| [`SecretReferenceRefused`](threads/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×7 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:53-54` |
| [`SecretRequestNotFound`](threads/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×4 | The thread has no such request, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:45-46` |
| [`SessionLogs`](threads/session_log.py.md#interface-SessionLogs) | class | ×2 | ×4 | The logs of every thread; whether the user owns a thread is for the caller to check. | `src/lib/threads/session_log.py:198-350` |
| [`SessionTopic`](threads/session_log.py.md#interface-SessionTopic) | class | ×2 | ×2 | What the session did on one subject, in the few lines its agent keeps of it. | `src/lib/threads/session_log.py:101-108` |
| [`TaskDefinition`](threads/scheduled_tasks.py.md#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:74-82` |
| [`ThreadToolStatus`](threads/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Status lines and notices of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_tool_status.py:50-96` |
| [`ThreadUiParts`](threads/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The parts of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_ui_parts.py:62-169` |
| [`ToolNotice`](threads/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:41-47` |
| [`UiPart`](threads/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 |  | `src/lib/threads/thread_ui_parts.py:40-46` |
| [`WorkspaceBusy`](threads/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:118-122` |
| [`AgentRef`](threads/thread_configs.py.md#interface-AgentRef) | class | ×1 | ×2 | An agent in one version; None stands for whatever version is current. | `src/lib/threads/thread_configs.py:62-72` |
| [`AllowListRefused`](threads/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:20-21` |
| [`BITWARDEN_REFERENCE`](threads/thread_secrets.py.md#interface-BITWARDEN_REFERENCE) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:35` |
| [`Briefing`](threads/session_log.py.md#interface-Briefing) | class | ×1 | ×1 | A session's newest report and how many of its decisions wait. | `src/lib/threads/session_log.py:112-120` |
| [`ChatFileNotFound`](threads/workbench_chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:39-40` |
| [`ChatList`](threads/workbench_chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link, and those of its threads that still exist and are not archived, in link order. | `src/lib/threads/workbench_chats.py:74-78` |
| [`ChatThreadNotFound`](threads/workbench_chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:43-44` |
| [`ChildRefused`](threads/child_sessions.py.md#interface-ChildRefused) | class | ×1 | ×1 | The session cannot start or message this child. | `src/lib/threads/child_sessions.py:60-61` |
| [`ChildSession`](threads/child_sessions.py.md#interface-ChildSession) | class | ×1 | ×1 |  | `src/lib/threads/child_sessions.py:64-69` |
| [`DecidedEntry`](threads/decisions.py.md#interface-DecidedEntry) | class | ×1 | ×3 |  | `src/lib/threads/decisions.py:87-94` |
| [`Deviations`](threads/thread_configs.py.md#interface-Deviations) | class | ×1 | ×1 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:36-59` |
| [`DisputeUndecided`](threads/workspace_reviews.py.md#interface-DisputeUndecided) | class | ×1 | ×1 | The user has not decided yet on rejections the reviewer did not accept; the message names their findings. | `src/lib/threads/workspace_reviews.py:49-56` |
| [`DocumentChats`](threads/workbench_chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:91-166` |
| [`FixReport`](threads/workspace_reviews.py.md#interface-FixReport) | class | ×1 | ×1 | The agent's answers to all findings of a round, and what the user decided on any of them. | `src/lib/threads/workspace_reviews.py:77-82` |
| [`LinkedSession`](threads/workbench_chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those… | `src/lib/threads/workbench_chats.py:47-53` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](threads/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×2 |  | `src/lib/threads/thread_secrets.py:32` |
| [`MessageAlreadySent`](threads/thread_workspaces.py.md#interface-MessageAlreadySent) | class | ×1 | ×1 | The thread holds a message with this key: the send is a repeat and must change nothing. | `src/lib/threads/thread_workspaces.py:98-99` |
| [`NAME_PATTERN`](threads/secret_allow_list.py.md#interface-NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/secret_allow_list.py:15` |
| [`NoHeldMerge`](threads/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:149-156` |
| [`NoMergePending`](threads/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:142-146` |
| [`NoReviewToAnswer`](threads/workspace_reviews.py.md#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:45-46` |
| [`NotReading`](threads/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:102-108` |
| [`ONE_PASSWORD_REFERENCE`](threads/thread_secrets.py.md#interface-ONE_PASSWORD_REFERENCE) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:36` |
| [`OpenedChat`](threads/workbench_chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets. | `src/lib/threads/workbench_chats.py:63-71` |
| [`OutcomeState`](threads/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×2 |  | `src/lib/threads/thread_secrets.py:41` |
| [`OverruleRequest`](threads/decisions.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decisions.py:69-77` |
| [`PROMPT_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×3 |  | `src/lib/threads/scheduled_tasks.py:33` |
| [`PathNotAllowed`](threads/workbench_chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:35-36` |
| [`ReviewLimitReached`](threads/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:133-139` |
| [`Schedule`](threads/scheduled_tasks.py.md#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:61-71` |
| [`SecretHandleUnusable`](threads/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:49-50` |
| [`SecretNameUnknown`](threads/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×2 |  | `src/lib/threads/secret_allow_list.py:24-25` |
| [`SecretRequest`](threads/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 | An open request as the browser gets it: never give it the reference or the value. | `src/lib/threads/thread_secrets.py:62-72` |
| [`SessionBusy`](threads/thread_workspaces.py.md#interface-SessionBusy) | class | ×1 | ×1 | The same works in a moment, once the session has moved or its running turn ended. | `src/lib/threads/thread_workspaces.py:94-95` |
| [`SessionDecision`](threads/session_log.py.md#interface-SessionDecision) | class | ×1 | ×1 | A decision with what became of it: open until `answered_at` is set. | `src/lib/threads/session_log.py:83-97` |
| [`SessionLogEntry`](threads/session_log.py.md#interface-SessionLogEntry) | class | ×1 | ×1 |  | `src/lib/threads/session_log.py:72-79` |
| [`SessionReport`](threads/session_log.py.md#interface-SessionReport) | class | ×1 | ×1 | One report: where the session stands, what got done since the last one and which decisions opened or closed. | `src/lib/threads/session_log.py:59-68` |
| [`SessionsAtWork`](threads/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:125-130` |
| [`StatusLine`](threads/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:33-37` |
| [`TITLE_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×2 |  | `src/lib/threads/scheduled_tasks.py:32` |
| [`TaskNotFound`](threads/scheduled_tasks.py.md#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:53-54` |
| [`TaskRefused`](threads/scheduled_tasks.py.md#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:49-50` |
| [`TaskRun`](threads/scheduled_tasks.py.md#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:85-94` |
| [`TaskRunning`](threads/scheduled_tasks.py.md#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:57-58` |
| [`ThreadConfig`](threads/thread_configs.py.md#interface-ThreadConfig) | class | ×1 | ×3 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:90-93` |
| [`ThreadConfigs`](threads/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check ownership. | `src/lib/threads/thread_configs.py:96-163` |
| [`ThreadWorkspace`](threads/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×5 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:185-207` |
| [`UnknownDecision`](threads/session_log.py.md#interface-UnknownDecision) | class | ×1 | ×1 | A report settles codes the thread has no decision for. | `src/lib/threads/session_log.py:123-124` |
| [`canvas_key`](threads/workbench_chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as the key of a stored canvas, None when it is none. | `src/lib/threads/workbench_chats.py:169-175` |
| [`decision_changes`](threads/decisions.py.md#interface-decision_changes) | function | ×1 | ×1 | One item per change of the decided list from now on, on any backend worker. | `src/lib/threads/decisions.py:116-118` |
| [`fetch_reference`](threads/thread_secrets.py.md#interface-fetch_reference) | function | ×1 | ×1 | The value behind `bw://&lt;item>/&lt;field>` or `op://&lt;vault>/&lt;item>/&lt;field>`, fetched from its password manager now. | `src/lib/threads/thread_secrets.py:275-281` |
| [`finding_answers`](threads/workspace_reviews.py.md#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:302-319` |
| [`stored_findings`](threads/workspace_reviews.py.md#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:288-295` |
| [`thread_changes`](threads/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Yields the ids given to `announce_change` from now on, of every user and by any worker. | `src/lib/threads/thread_owners.py:84-87` |

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:115-245` · class · ×8 files · ×13 uses

```python
class ThreadOwners
```

The threads one user owns.

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:64-65` · class · ×6 files · ×15 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`ThreadImports`** · `src/lib/threads/thread_imports.py:60-93` · class · ×4 files · ×5 uses

```python
class ThreadImports
```

The imports of every user; callers check ownership.

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:14-25` · function · ×4 files · ×5 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this backend is a preview that did not create the thread; also when it cannot tell.

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:89-255` · class · ×3 files · ×5 uses

```python
class ThreadSecrets
```

The secret requests of every thread; whether the user owns the thread is for the caller to check.

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:83-84` · class · ×3 files · ×11 uses

```python
class WorkspaceEnded(Exception)
```

No turn or `!` command can start in the thread now; the message says why.

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:42-46` · class · ×2 files · ×4 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:79-80` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:29` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:97-104` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:233-366` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:53-54` · class · ×2 files · ×7 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:45-46` · class · ×2 files · ×4 uses

```python
class SecretRequestNotFound(LookupError)
```

The thread has no such request, or it is not in the state the operation needs.

**`SessionLogs`** · `src/lib/threads/session_log.py:198-350` · class · ×2 files · ×4 uses

```python
class SessionLogs
```

The logs of every thread; whether the user owns a thread is for the caller to check.

**`SessionTopic`** · `src/lib/threads/session_log.py:101-108` · class · ×2 files · ×2 uses

```python
class SessionTopic
```

What the session did on one subject, in the few lines its agent keeps of it.

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:74-82` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:50-96` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Status lines and notices of every thread; whether the user owns the thread is for the caller to check.

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:62-169` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The parts of every thread; whether the user owns the thread is for the caller to check.

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:41-47` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:40-46` · class · ×2 files · ×2 uses

```python
class UiPart
```

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:118-122` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`AgentRef`** · `src/lib/threads/thread_configs.py:62-72` · class · ×1 files · ×2 uses

```python
class AgentRef(BaseModel)
```

An agent in one version; None stands for whatever version is current.

**`AllowListRefused`** · `src/lib/threads/secret_allow_list.py:20-21` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

**`BITWARDEN_REFERENCE`** · `src/lib/threads/thread_secrets.py:35` · constant · ×1 files · ×1 uses

```python
BITWARDEN_REFERENCE
```

**`Briefing`** · `src/lib/threads/session_log.py:112-120` · class · ×1 files · ×1 uses

```python
class Briefing
```

A session's newest report and how many of its decisions wait.

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:39-40` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/threads/workbench_chats.py:74-78` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link, and those of its threads that still exist and are not archived, in link order.

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:43-44` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`ChildRefused`** · `src/lib/threads/child_sessions.py:60-61` · class · ×1 files · ×1 uses

```python
class ChildRefused(Exception)
```

The session cannot start or message this child.

**`ChildSession`** · `src/lib/threads/child_sessions.py:64-69` · class · ×1 files · ×1 uses

```python
class ChildSession(ContractModel)
```

**`DecidedEntry`** · `src/lib/threads/decisions.py:87-94` · class · ×1 files · ×3 uses

```python
class DecidedEntry(_Model)
```

**`Deviations`** · `src/lib/threads/thread_configs.py:36-59` · class · ×1 files · ×1 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DisputeUndecided`** · `src/lib/threads/workspace_reviews.py:49-56` · class · ×1 files · ×1 uses

```python
class DisputeUndecided(Exception)
```

The user has not decided yet on rejections the reviewer did not accept; the message names their findings.

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:91-166` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`FixReport`** · `src/lib/threads/workspace_reviews.py:77-82` · class · ×1 files · ×1 uses

```python
class FixReport(BaseModel)
```

The agent's answers to all findings of a round, and what the user decided on any of them.

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:47-53` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
still to be told the file's new path.

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:32` · constant · ×1 files · ×2 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`MessageAlreadySent`** · `src/lib/threads/thread_workspaces.py:98-99` · class · ×1 files · ×1 uses

```python
class MessageAlreadySent(Exception)
```

The thread holds a message with this key: the send is a repeat and must change nothing.

**`NAME_PATTERN`** · `src/lib/threads/secret_allow_list.py:15` · constant · ×1 files · ×1 uses

```python
NAME_PATTERN
```

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:149-156` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:142-146` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:45-46` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

**`NotReading`** · `src/lib/threads/thread_workspaces.py:102-108` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`ONE_PASSWORD_REFERENCE`** · `src/lib/threads/thread_secrets.py:36` · constant · ×1 files · ×1 uses

```python
ONE_PASSWORD_REFERENCE
```

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:63-71` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets.

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:41` · constant · ×1 files · ×2 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/threads/decisions.py:69-77` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:33` · constant · ×1 files · ×3 uses

```python
PROMPT_MAX_LENGTH
```

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:35-36` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:133-139` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:61-71` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:49-50` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:24-25` · class · ×1 files · ×2 uses

```python
class SecretNameUnknown(LookupError)
```

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:62-72` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

An open request as the browser gets it: never give it the reference or the value.

**`SessionBusy`** · `src/lib/threads/thread_workspaces.py:94-95` · class · ×1 files · ×1 uses

```python
class SessionBusy(WorkspaceEnded)
```

The same works in a moment, once the session has moved or its running turn ended.

**`SessionDecision`** · `src/lib/threads/session_log.py:83-97` · class · ×1 files · ×1 uses

```python
class SessionDecision
```

A decision with what became of it: open until `answered_at` is set.

**`SessionLogEntry`** · `src/lib/threads/session_log.py:72-79` · class · ×1 files · ×1 uses

```python
class SessionLogEntry
```

**`SessionReport`** · `src/lib/threads/session_log.py:59-68` · class · ×1 files · ×1 uses

```python
class SessionReport(ContractModel)
```

One report: where the session stands, what got done since the last one and which decisions opened or closed.

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:125-130` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:33-37` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:32` · constant · ×1 files · ×2 uses

```python
TITLE_MAX_LENGTH
```

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:53-54` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:49-50` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:85-94` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:57-58` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:90-93` · class · ×1 files · ×3 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:96-163` · class · ×1 files · ×3 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check ownership.

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:185-207` · class · ×1 files · ×5 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

These hold their defaults until `as_shown` fills them:

- `has_uncommitted_changes`: new files count too
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files
- `gate_progress`: how far the gates of its landing or full run are
- `review_rounds`: the oldest first

**`UnknownDecision`** · `src/lib/threads/session_log.py:123-124` · class · ×1 files · ×1 uses

```python
class UnknownDecision(ValueError)
```

A report settles codes the thread has no decision for.

**`canvas_key`** · `src/lib/threads/workbench_chats.py:169-175` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as the key of a stored canvas, None when it is none.

**`decision_changes`** · `src/lib/threads/decisions.py:116-118` · function · ×1 files · ×1 uses

```python
def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]
```

One item per change of the decided list from now on, on any backend worker.

**`fetch_reference`** · `src/lib/threads/thread_secrets.py:275-281` · function · ×1 files · ×1 uses

```python
def fetch_reference(reference: str) -> str
```

The value behind `bw://<item>/<field>` or `op://<vault>/<item>/<field>`, fetched from its password manager now.

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:302-319` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:288-295` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

**`thread_changes`** · `src/lib/threads/thread_owners.py:84-87` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Yields the ids given to `announce_change` from now on, of every user and by any worker.
