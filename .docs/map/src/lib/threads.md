# `src/lib/threads`

Manages agent threads: who owns them, how they are started and configured, their workspaces and chats beside files.

A thread is one agent conversation; it runs in the agent engine behind genai-host, and this package is the backend's side of it. It records what the app adds to a thread, such as its owner, configuration, secrets, factory workspace and the reviews of that workspace, carries on a requested review or merge by itself, and runs scheduled tasks, which are prompts that go to a thread at set times. A user's message is sent with everything the app adds before its turn, and one that carries a key of the browser is taken only once, so it can be sent again after a lost answer.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                      | Description |
| ------------------------------------------------------------------------- | --- |
| [`__init__.py`](threads/__init__.py.md)                                   | ? |
| [`decision_asks.py`](threads/decision_asks.py.md)                         | Stores agents' questions to the owner and decisions taken for them, and delivers answers and corrections back. |
| [`engine.py`](threads/engine.py.md)                                       | The backend's one client of the agent engine, which it reaches through genai-host over HTTP. |
| [`factory_agents_migration.py`](threads/factory_agents_migration.py.md)   | One-time migration that hides the factory agents an older factory listed in a file, so they are not adopted as threads. |
| [`factory_sessions.py`](threads/factory_sessions.py.md)                   | A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app. |
| [`own_threads.py`](threads/own_threads.py.md)                             | Which threads this backend may change: a preview only those it created. |
| [`pi_pastes.py`](threads/pi_pastes.py.md)                                 | Stores videos pasted into an agent chat inside the session's folder so the agent can look at them |
| [`pyproject.toml`](threads/pyproject.toml.md)                             | ? |
| [`repository_index.py`](threads/repository_index.py.md)                   | Keeps the list of folders on the host where a coding session may start. |
| [`review_translations.py`](threads/review_translations.py.md)             | A review's findings in plain language for the user, by the cheap model (contract finding-translation). |
| [`scheduled_tasks.py`](threads/scheduled_tasks.py.md)                     | Scheduled tasks: prompts that go to an agent thread on a cron schedule, at an interval or once. |
| [`secret_allow_list.py`](threads/secret_allow_list.py.md)                 | The owner's file of secrets that agents' tools may use by name without asking; an edit applies at once. |
| [`spare_threads.py`](threads/spare_threads.py.md)                         | Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process. |
| [`task_scheduler.py`](threads/task_scheduler.py.md)                       | Runs the scheduled tasks: starts what is due and follows each run's turn to its end. |
| [`thread_configs.py`](threads/thread_configs.py.md)                       | Each agent thread's configuration record: its role, its agent and where it deviates from the defaults of its place. |
| [`thread_imports.py`](threads/thread_imports.py.md)                       | Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt. |
| [`thread_owners.py`](threads/thread_owners.py.md)                         | Records which user owns which agent thread and which threads the user's lists show. |
| [`thread_secrets.py`](threads/thread_secrets.py.md)                       | Secrets an agent thread asks the user for, answered with a reference into Bitwarden or 1Password or with a value. |
| [`thread_sends.py`](threads/thread_sends.py.md)                           | Sends a user's message or harness command to a thread after everything the app adds before its turn. |
| [`thread_shell.py`](threads/thread_shell.py.md)                           | Shell commands the user runs in an agent thread with `!` or `!!`; the output of `!` goes to the agent with the next… |
| [`thread_tool_status.py`](threads/thread_tool_status.py.md)               | What tool servers tell the user in an agent thread: status lines, which stay until replaced, and passing notices. |
| [`thread_ui_parts.py`](threads/thread_ui_parts.py.md)                     | Output of an agent thread that people see beside its transcript: tool output, plots, widgets and `!` runs. |
| [`thread_workspaces.py`](threads/thread_workspaces.py.md)                 | Ties agent threads to factory workspaces and decides in which folder, and whether, each turn may run. |
| [`user_threads.py`](threads/user_threads.py.md)                           | Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed. |
| [`workbench_chats.py`](threads/workbench_chats.py.md)                     | The agent chats beside a workbench file: opens, resumes and lists them, each an agent thread linked to its file. |
| [`workspace_follow_up_store.py`](threads/workspace_follow_up_store.py.md) | Stores what the backend still has to do for a thread's workspace, and holds the locks its steps run under. |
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
| [`ThreadOwners`](threads/thread_owners.py.md#interface-ThreadOwners) | class | ×7 | ×12 | The threads one user owns. | `src/lib/threads/thread_owners.py:108-238` |
| [`ThreadImports`](threads/thread_imports.py.md#interface-ThreadImports) | class | ×5 | ×6 | The imports of every user; callers check ownership. | `src/lib/threads/thread_imports.py:60-93` |
| [`ThreadNotOwned`](threads/thread_owners.py.md#interface-ThreadNotOwned) | class | ×5 | ×9 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:64-65` |
| [`is_foreign_thread`](threads/own_threads.py.md#interface-is_foreign_thread) | function | ×4 | ×4 | Whether this backend is a preview that did not create the thread; also when it cannot tell. | `src/lib/threads/own_threads.py:14-25` |
| [`WorkspaceEnded`](threads/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×9 | No turn or `!` command can start in the thread now; the message says why. | `src/lib/threads/thread_workspaces.py:80-81` |
| [`FollowUpPending`](threads/workspace_follow_up_store.py.md#interface-FollowUpPending) | class | ×2 | ×4 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:42-46` |
| [`NoThreadWorkspace`](threads/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:76-77` |
| [`NoticeLevel`](threads/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:29` |
| [`ScheduledTask`](threads/scheduled_tasks.py.md#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:97-104` |
| [`ScheduledTasks`](threads/scheduled_tasks.py.md#interface-ScheduledTasks) | class | ×2 | ×5 |  | `src/lib/threads/scheduled_tasks.py:233-366` |
| [`SecretReferenceRefused`](threads/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:51-52` |
| [`SecretRequestNotFound`](threads/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×2 | The thread has no such request, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:43-44` |
| [`TaskDefinition`](threads/scheduled_tasks.py.md#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:74-82` |
| [`ThreadSecrets`](threads/thread_secrets.py.md#interface-ThreadSecrets) | class | ×2 | ×4 | The secret requests of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_secrets.py:73-212` |
| [`ThreadToolStatus`](threads/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Status lines and notices of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_tool_status.py:50-96` |
| [`ThreadUiParts`](threads/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The parts of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_ui_parts.py:59-166` |
| [`ToolNotice`](threads/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:41-47` |
| [`UiPart`](threads/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 |  | `src/lib/threads/thread_ui_parts.py:39-43` |
| [`WorkspaceBusy`](threads/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:115-119` |
| [`AgentRef`](threads/thread_configs.py.md#interface-AgentRef) | class | ×1 | ×2 | An agent in one version; None stands for whatever version is current. | `src/lib/threads/thread_configs.py:62-72` |
| [`AllowListRefused`](threads/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:20-21` |
| [`AnswerRequest`](threads/decision_asks.py.md#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/threads/decision_asks.py:130-142` |
| [`Ask`](threads/decision_asks.py.md#interface-Ask) | class | ×1 | ×7 |  | `src/lib/threads/decision_asks.py:151-162` |
| [`ChatFileNotFound`](threads/workbench_chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:40-41` |
| [`ChatList`](threads/workbench_chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link, and those of its threads that still exist and are not archived, in link order. | `src/lib/threads/workbench_chats.py:75-79` |
| [`ChatThreadNotFound`](threads/workbench_chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:44-45` |
| [`DecidedEntry`](threads/decision_asks.py.md#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/threads/decision_asks.py:196-203` |
| [`Deviations`](threads/thread_configs.py.md#interface-Deviations) | class | ×1 | ×1 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:36-59` |
| [`DisputeUndecided`](threads/workspace_reviews.py.md#interface-DisputeUndecided) | class | ×1 | ×1 | The user has not decided yet on rejections the reviewer did not accept; the message names their findings. | `src/lib/threads/workspace_reviews.py:47-54` |
| [`DocumentChats`](threads/workbench_chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:92-185` |
| [`FixReport`](threads/workspace_reviews.py.md#interface-FixReport) | class | ×1 | ×1 | The agent's answers to all findings of a round, and what the user decided on any of them. | `src/lib/threads/workspace_reviews.py:75-80` |
| [`LinkedSession`](threads/workbench_chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those… | `src/lib/threads/workbench_chats.py:48-54` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](threads/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:31` |
| [`MessageAlreadySent`](threads/thread_workspaces.py.md#interface-MessageAlreadySent) | class | ×1 | ×1 | The thread holds a message with this key: the send is a repeat and must change nothing. | `src/lib/threads/thread_workspaces.py:95-96` |
| [`NewAsk`](threads/decision_asks.py.md#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:103-127` |
| [`NewDecided`](threads/decision_asks.py.md#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:165-175` |
| [`NoHeldMerge`](threads/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:146-153` |
| [`NoMergePending`](threads/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:139-143` |
| [`NoReviewToAnswer`](threads/workspace_reviews.py.md#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:43-44` |
| [`NotReading`](threads/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:99-105` |
| [`OpenedChat`](threads/workbench_chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets. | `src/lib/threads/workbench_chats.py:64-72` |
| [`OutcomeState`](threads/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:40` |
| [`OverruleRequest`](threads/decision_asks.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:178-186` |
| [`PROMPT_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:33` |
| [`PathNotAllowed`](threads/workbench_chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:36-37` |
| [`ROLE_NAME_PATTERN`](threads/thread_configs.py.md#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:24` |
| [`ReviewLimitReached`](threads/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:130-136` |
| [`RoleName`](threads/thread_configs.py.md#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:25` |
| [`Schedule`](threads/scheduled_tasks.py.md#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:61-71` |
| [`SecretHandleUnusable`](threads/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:47-48` |
| [`SecretNameUnknown`](threads/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×1 |  | `src/lib/threads/secret_allow_list.py:24-25` |
| [`SecretRequest`](threads/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:60-64` |
| [`SessionsAtWork`](threads/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:122-127` |
| [`StatusLine`](threads/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:33-37` |
| [`TITLE_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:32` |
| [`TaskNotFound`](threads/scheduled_tasks.py.md#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:53-54` |
| [`TaskRefused`](threads/scheduled_tasks.py.md#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:49-50` |
| [`TaskRun`](threads/scheduled_tasks.py.md#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:85-94` |
| [`TaskRunning`](threads/scheduled_tasks.py.md#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:57-58` |
| [`ThreadConfig`](threads/thread_configs.py.md#interface-ThreadConfig) | class | ×1 | ×3 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:90-93` |
| [`ThreadConfigs`](threads/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check ownership. | `src/lib/threads/thread_configs.py:96-163` |
| [`ThreadWorkspace`](threads/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:182-204` |
| [`canvas_key`](threads/workbench_chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as the key of a stored canvas, None when it is none. | `src/lib/threads/workbench_chats.py:188-194` |
| [`decision_changes`](threads/decision_asks.py.md#interface-decision_changes) | function | ×1 | ×1 | The `DecisionList` of each change from now on, on any backend worker. | `src/lib/threads/decision_asks.py:274-276` |
| [`finding_answers`](threads/workspace_reviews.py.md#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:282-299` |
| [`stored_findings`](threads/workspace_reviews.py.md#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:268-275` |
| [`thread_changes`](threads/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Yields the ids given to `announce_change` from now on, of every user and by any worker. | `src/lib/threads/thread_owners.py:84-87` |

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:108-238` · class · ×7 files · ×12 uses

```python
class ThreadOwners
```

The threads one user owns.

**`ThreadImports`** · `src/lib/threads/thread_imports.py:60-93` · class · ×5 files · ×6 uses

```python
class ThreadImports
```

The imports of every user; callers check ownership.

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:64-65` · class · ×5 files · ×9 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:14-25` · function · ×4 files · ×4 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this backend is a preview that did not create the thread; also when it cannot tell.

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:80-81` · class · ×3 files · ×9 uses

```python
class WorkspaceEnded(Exception)
```

No turn or `!` command can start in the thread now; the message says why.

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:42-46` · class · ×2 files · ×4 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:76-77` · class · ×2 files · ×6 uses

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

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:51-52` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:43-44` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

The thread has no such request, or it is not in the state the operation needs.

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:74-82` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:73-212` · class · ×2 files · ×4 uses

```python
class ThreadSecrets
```

The secret requests of every thread; whether the user owns the thread is for the caller to check.

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:50-96` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Status lines and notices of every thread; whether the user owns the thread is for the caller to check.

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:59-166` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The parts of every thread; whether the user owns the thread is for the caller to check.

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:41-47` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:39-43` · class · ×2 files · ×2 uses

```python
class UiPart
```

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:115-119` · class · ×2 files · ×4 uses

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

**`AnswerRequest`** · `src/lib/threads/decision_asks.py:130-142` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

**`Ask`** · `src/lib/threads/decision_asks.py:151-162` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:40-41` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/threads/workbench_chats.py:75-79` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link, and those of its threads that still exist and are not archived, in link order.

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:44-45` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`DecidedEntry`** · `src/lib/threads/decision_asks.py:196-203` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

**`Deviations`** · `src/lib/threads/thread_configs.py:36-59` · class · ×1 files · ×1 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DisputeUndecided`** · `src/lib/threads/workspace_reviews.py:47-54` · class · ×1 files · ×1 uses

```python
class DisputeUndecided(Exception)
```

The user has not decided yet on rejections the reviewer did not accept; the message names their findings.

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:92-185` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`FixReport`** · `src/lib/threads/workspace_reviews.py:75-80` · class · ×1 files · ×1 uses

```python
class FixReport(BaseModel)
```

The agent's answers to all findings of a round, and what the user decided on any of them.

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:48-54` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
still to be told the file's new path.

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:31` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`MessageAlreadySent`** · `src/lib/threads/thread_workspaces.py:95-96` · class · ×1 files · ×1 uses

```python
class MessageAlreadySent(Exception)
```

The thread holds a message with this key: the send is a repeat and must change nothing.

**`NewAsk`** · `src/lib/threads/decision_asks.py:103-127` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

**`NewDecided`** · `src/lib/threads/decision_asks.py:165-175` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:146-153` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:139-143` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:43-44` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

**`NotReading`** · `src/lib/threads/thread_workspaces.py:99-105` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:64-72` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets.

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:40` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/threads/decision_asks.py:178-186` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:33` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LENGTH
```

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:36-37` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:24` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:130-136` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`RoleName`** · `src/lib/threads/thread_configs.py:25` · constant · ×1 files · ×1 uses

```python
RoleName
```

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:61-71` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:47-48` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:24-25` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:60-64` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:122-127` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:33-37` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:32` · constant · ×1 files · ×1 uses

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

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:182-204` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

These hold their defaults until `as_shown` fills them:

- `has_uncommitted_changes`: new files count too
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files
- `gate_progress`: how far the gates of its landing or full run are
- `review_rounds`: the oldest first

**`canvas_key`** · `src/lib/threads/workbench_chats.py:188-194` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as the key of a stored canvas, None when it is none.

**`decision_changes`** · `src/lib/threads/decision_asks.py:274-276` · function · ×1 files · ×1 uses

```python
def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]
```

The `DecisionList` of each change from now on, on any backend worker.

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:282-299` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:268-275` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

**`thread_changes`** · `src/lib/threads/thread_owners.py:84-87` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Yields the ids given to `announce_change` from now on, of every user and by any worker.
