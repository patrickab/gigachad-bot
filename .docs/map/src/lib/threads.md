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
| [`own_threads.py`](threads/own_threads.py.md)                             | Which threads this backend may change (contract own-threads): a preview only those it created. |
| [`pi_pastes.py`](threads/pi_pastes.py.md)                                 | Stores videos pasted into an agent chat inside the session's folder so the agent can look at them |
| [`pyproject.toml`](threads/pyproject.toml.md)                             | ? |
| [`repository_index.py`](threads/repository_index.py.md)                   | Keeps the list of folders on the host where a coding session may start. |
| [`scheduled_tasks.py`](threads/scheduled_tasks.py.md)                     | Scheduled tasks: prompts that go to an agent thread on a cron schedule, at an interval or once. |
| [`secret_allow_list.py`](threads/secret_allow_list.py.md)                 | The owner's allow list of secrets genai-host's tools may use by name, without asking (contract gigachad-tool-server). |
| [`spare_threads.py`](threads/spare_threads.py.md)                         | Threads prepared ahead of use, so a new thread need not wait for its worktree and its agent's process. |
| [`task_scheduler.py`](threads/task_scheduler.py.md)                       | Runs the scheduled tasks (`lib.threads.scheduled_tasks`): starts what is due and follows each run's turn to its end. |
| [`thread_configs.py`](threads/thread_configs.py.md)                       | Each agent thread's configuration record (contract thread-config): its role name, its deviations and its agent. |
| [`thread_imports.py`](threads/thread_imports.py.md)                       | Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt. |
| [`thread_owners.py`](threads/thread_owners.py.md)                         | Records which user owns which agent thread and which threads the user's lists show. |
| [`thread_secrets.py`](threads/thread_secrets.py.md)                       | Secrets an agent thread asks the user for: the request store and the resolution of the user's answer. |
| [`thread_sends.py`](threads/thread_sends.py.md)                           | Sends a user's message or harness command to a thread after everything the app adds before its turn. |
| [`thread_shell.py`](threads/thread_shell.py.md)                           | The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract… |
| [`thread_tool_status.py`](threads/thread_tool_status.py.md)               | Tool-server status lines and notices of agent threads (contract thread-features-seams, "Backend HTTP"). |
| [`thread_ui_parts.py`](threads/thread_ui_parts.py.md)                     | UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context. |
| [`thread_workspaces.py`](threads/thread_workspaces.py.md)                 | Ties agent threads to factory workspaces and decides in which folder, and whether, each turn may run. |
| [`user_threads.py`](threads/user_threads.py.md)                           | Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed. |
| [`workbench_chats.py`](threads/workbench_chats.py.md)                     | The agent chats of a workbench file: opening, resuming and listing them (contract workbench-chat). |
| [`workbench_prompts.py`](threads/workbench_prompts.py.md)                 | Names the kinds of workbench chat: LaTeX, Markdown, PDF, canvas and notebook. |
| [`workspace_follow_up_store.py`](threads/workspace_follow_up_store.py.md) | What the backend still has to do for a thread's workspace, as stored, and the locks its steps run under. |
| [`workspace_follow_ups.py`](threads/workspace_follow_ups.py.md)           | Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones. |
| [`workspace_reviews.py`](threads/workspace_reviews.py.md)                 | Keeps every review round of a session's workspace, the agent's answer to its findings and a short summary of them |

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
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadOwners`](threads/thread_owners.py.md#interface-ThreadOwners) | class | ×7 | ×12 | One user's view of thread ownership. | `src/lib/threads/thread_owners.py:117-250` |
| [`ThreadImports`](threads/thread_imports.py.md#interface-ThreadImports) | class | ×5 | ×6 | The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`. | `src/lib/threads/thread_imports.py:68-106` |
| [`ThreadNotOwned`](threads/thread_owners.py.md#interface-ThreadNotOwned) | class | ×5 | ×9 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:83-84` |
| [`is_foreign_thread`](threads/own_threads.py.md#interface-is_foreign_thread) | function | ×4 | ×4 | Whether this process is a preview that did not create the thread. | `src/lib/threads/own_threads.py:19-30` |
| [`WorkspaceEnded`](threads/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×9 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/threads/thread_workspaces.py:150-151` |
| [`FollowUpPending`](threads/workspace_follow_up_store.py.md#interface-FollowUpPending) | class | ×2 | ×4 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:63-67` |
| [`NoThreadWorkspace`](threads/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:146-147` |
| [`NoticeLevel`](threads/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:38` |
| [`ScheduledTask`](threads/scheduled_tasks.py.md#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:103-110` |
| [`ScheduledTasks`](threads/scheduled_tasks.py.md#interface-ScheduledTasks) | class | ×2 | ×5 | One user's scheduled tasks. | `src/lib/threads/scheduled_tasks.py:239-374` |
| [`SecretReferenceRefused`](threads/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:61-62` |
| [`SecretRequestNotFound`](threads/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×2 | No such request for the thread, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:53-54` |
| [`TaskDefinition`](threads/scheduled_tasks.py.md#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:80-88` |
| [`ThreadSecrets`](threads/thread_secrets.py.md#interface-ThreadSecrets) | class | ×2 | ×4 | The secret requests of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`). | `src/lib/threads/thread_secrets.py:85-234` |
| [`ThreadToolStatus`](threads/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/threads/thread_tool_status.py:61-110` |
| [`ThreadUiParts`](threads/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`). | `src/lib/threads/thread_ui_parts.py:72-182` |
| [`ToolNotice`](threads/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/threads/thread_tool_status.py:50-58` |
| [`UiPart`](threads/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 | One tool call's output for people. | `src/lib/threads/thread_ui_parts.py:50-56` |
| [`WorkspaceBusy`](threads/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:181-185` |
| [`AgentRef`](threads/thread_configs.py.md#interface-AgentRef) | class | ×1 | ×2 | harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current. | `src/lib/threads/thread_configs.py:70-80` |
| [`AllowListRefused`](threads/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:27-28` |
| [`AnswerRequest`](threads/decision_asks.py.md#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/threads/decision_asks.py:146-158` |
| [`Ask`](threads/decision_asks.py.md#interface-Ask) | class | ×1 | ×7 |  | `src/lib/threads/decision_asks.py:167-178` |
| [`ChatFileNotFound`](threads/workbench_chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:50-51` |
| [`ChatList`](threads/workbench_chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/threads/workbench_chats.py:86-90` |
| [`ChatThreadNotFound`](threads/workbench_chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:54-55` |
| [`DecidedEntry`](threads/decision_asks.py.md#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/threads/decision_asks.py:212-219` |
| [`Deviations`](threads/thread_configs.py.md#interface-Deviations) | class | ×1 | ×1 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:44-67` |
| [`DocumentChats`](threads/workbench_chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:103-200` |
| [`FindingOutcome`](threads/workspace_reviews.py.md#interface-FindingOutcome) | class | ×1 | ×1 | What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words. | `src/lib/threads/workspace_reviews.py:84-89` |
| [`LinkedSession`](threads/workbench_chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/threads/workbench_chats.py:58-63` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](threads/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:42` |
| [`NewAsk`](threads/decision_asks.py.md#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:119-143` |
| [`NewDecided`](threads/decision_asks.py.md#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:181-191` |
| [`NoHeldMerge`](threads/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:212-219` |
| [`NoMergePending`](threads/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:205-209` |
| [`NoReviewToAnswer`](threads/workspace_reviews.py.md#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:66-67` |
| [`NotReading`](threads/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:165-171` |
| [`OpenedChat`](threads/workbench_chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/threads/workbench_chats.py:74-83` |
| [`OutcomeState`](threads/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:50` |
| [`OverruleRequest`](threads/decision_asks.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:194-202` |
| [`PROMPT_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:39` |
| [`PathNotAllowed`](threads/workbench_chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:46-47` |
| [`ROLE_NAME_PATTERN`](threads/thread_configs.py.md#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:32` |
| [`ReviewFix`](threads/workspace_reviews.py.md#interface-ReviewFix) | class | ×1 | ×1 |  | `src/lib/threads/workspace_reviews.py:92-94` |
| [`ReviewLimitReached`](threads/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:196-202` |
| [`RoleName`](threads/thread_configs.py.md#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:33` |
| [`Schedule`](threads/scheduled_tasks.py.md#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:67-77` |
| [`SecretHandleUnusable`](threads/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The thread's request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:57-58` |
| [`SecretNameUnknown`](threads/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×1 | The name is not on the allow list. | `src/lib/threads/secret_allow_list.py:31-32` |
| [`SecretRequest`](threads/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:70-74` |
| [`SessionsAtWork`](threads/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:188-193` |
| [`StatusLine`](threads/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:42-46` |
| [`TITLE_MAX_LENGTH`](threads/scheduled_tasks.py.md#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:38` |
| [`TaskNotFound`](threads/scheduled_tasks.py.md#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:59-60` |
| [`TaskRefused`](threads/scheduled_tasks.py.md#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:55-56` |
| [`TaskRun`](threads/scheduled_tasks.py.md#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:91-100` |
| [`TaskRunning`](threads/scheduled_tasks.py.md#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:63-64` |
| [`ThreadConfig`](threads/thread_configs.py.md#interface-ThreadConfig) | class | ×1 | ×3 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:98-101` |
| [`ThreadConfigs`](threads/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/threads/thread_configs.py:104-174` |
| [`ThreadWorkspace`](threads/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:248-267` |
| [`canvas_key`](threads/workbench_chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/threads/workbench_chats.py:203-209` |
| [`decision_changes`](threads/decision_asks.py.md#interface-decision_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the `DecisionList` of each announced change, on any worker. | `src/lib/threads/decision_asks.py:295-298` |
| [`thread_changes`](threads/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker. | `src/lib/threads/thread_owners.py:93-96` |

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:117-250` · class · ×7 files · ×12 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

**`ThreadImports`** · `src/lib/threads/thread_imports.py:68-106` · class · ×5 files · ×6 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`.

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:83-84` · class · ×5 files · ×9 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:19-30` · function · ×4 files · ×4 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this process is a preview that did not create the thread.

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:150-151` · class · ×3 files · ×9 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:63-67` · class · ×2 files · ×4 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:146-147` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:38` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:103-110` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:239-374` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

One user's scheduled tasks.

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:61-62` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:53-54` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

No such request for the thread, or it is not in the state the operation needs.

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:80-88` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:85-234` · class · ×2 files · ×4 uses

```python
class ThreadSecrets
```

The secret requests of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`).

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:61-110` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:72-182` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`).

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:50-58` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:50-56` · class · ×2 files · ×2 uses

```python
class UiPart
```

One tool call's output for people.

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:181-185` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`AgentRef`** · `src/lib/threads/thread_configs.py:70-80` · class · ×1 files · ×2 uses

```python
class AgentRef(BaseModel)
```

harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current.

**`AllowListRefused`** · `src/lib/threads/secret_allow_list.py:27-28` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

**`AnswerRequest`** · `src/lib/threads/decision_asks.py:146-158` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

**`Ask`** · `src/lib/threads/decision_asks.py:167-178` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:50-51` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/threads/workbench_chats.py:86-90` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:54-55` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`DecidedEntry`** · `src/lib/threads/decision_asks.py:212-219` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

**`Deviations`** · `src/lib/threads/thread_configs.py:44-67` · class · ×1 files · ×1 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:103-200` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`FindingOutcome`** · `src/lib/threads/workspace_reviews.py:84-89` · class · ×1 files · ×1 uses

```python
class FindingOutcome(BaseModel)
```

What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words.

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:58-63` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:42` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`NewAsk`** · `src/lib/threads/decision_asks.py:119-143` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

**`NewDecided`** · `src/lib/threads/decision_asks.py:181-191` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:212-219` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:205-209` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:66-67` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

**`NotReading`** · `src/lib/threads/thread_workspaces.py:165-171` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:74-83` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:50` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/threads/decision_asks.py:194-202` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:39` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LENGTH
```

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:46-47` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:32` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

**`ReviewFix`** · `src/lib/threads/workspace_reviews.py:92-94` · class · ×1 files · ×1 uses

```python
class ReviewFix(BaseModel)
```

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:196-202` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`RoleName`** · `src/lib/threads/thread_configs.py:33` · constant · ×1 files · ×1 uses

```python
RoleName
```

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:67-77` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:57-58` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The thread's request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:31-32` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

The name is not on the allow list.

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:70-74` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:188-193` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:42-46` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:38` · constant · ×1 files · ×1 uses

```python
TITLE_MAX_LENGTH
```

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:59-60` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:55-56` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:91-100` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:63-64` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:98-101` · class · ×1 files · ×3 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:104-174` · class · ×1 files · ×3 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:248-267` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

- `has_uncommitted_changes`: its folder holds changed or new files no commit holds. Filled by `as_shown` for the UI only
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files. Filled by `as_shown` for the UI only
- `gate_progress`: how far the gates of its landing or full run are. Filled by `as_shown` for the UI only
- `review_rounds`: every review with its fix, the oldest first. Filled by `as_shown` for the UI only

**`canvas_key`** · `src/lib/threads/workbench_chats.py:203-209` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

**`decision_changes`** · `src/lib/threads/decision_asks.py:295-298` · function · ×1 files · ×1 uses

```python
async def decision_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the `DecisionList` of each announced change, on any worker.

**`thread_changes`** · `src/lib/threads/thread_owners.py:93-96` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker.
