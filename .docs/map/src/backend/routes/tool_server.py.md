# `src/backend/routes/tool_server.py`

Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins.

Agent threads run through genai-host, a separate service whose tool server offers them the app's own tools. When such a tool needs the user, stored data, a sandbox or a workspace action, genai-host calls these routes. They are not meant for people or browsers.

Consumes:
- genai-host's bearer token from its token file, the only accepted authentication
- Thread stores for secret requests, UI-only parts, tool status, configuration and scheduled tasks
- The owner's allow list of secrets that may be resolved by name
- The plugins of the projects a workspace folder belongs to, run by the plugin service
- `lib.threads.thread_workspaces` for review, merge, hold, resume, worktree request and preview
- The plot sandbox and renderer, machine reservations and `lib.machine_sync.claude_accounts`

Provides:
- Secret requests that wait until the user answers, declines or the timeout passes
- A thread's configuration record
- The newest version of a widget the thread showed
- Review and merge of the calling agent's workspace, with refusals worded so the agent can act on them
- Listing and calling the project's plugins for a thread
- Plot figures and their images, scheduled tasks of the thread's owner, a reserved machine for a job
- `POST /claude-accounts` to add a subscription login

Invariants:
- The token check runs on every route; without a token file everything answers 401
- Only `/secrets/resolve` answers a secret's value; nothing here may log a body or put a value into an error message
- Creating a configuration record never overwrites one: it answers 409
- A secret handle resolves only together with its thread's id

Facts:
- `/claude-accounts` takes its body as an untyped object on purpose: FastAPI's validation errors quote the refused input
- A status item sets or clears a stored line, while a notice is only relayed live
- The plain plugin list runs no plugin code; the list with actions starts each plugin's server
- Plugins are looked up from the workspace's main checkout, so a thread in a worktree gets its project's plugins
- The changelog entry is stored only after the review or merge was accepted
- A scheduled task's folder inside a linked worktree is replaced by the same folder in the main checkout, since a worktree ends with its session

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/assistant/agent_sandbox_adapter.py`](../../lib/assistant/agent_sandbox_adapter.py.md)
- [`src/lib/assistant/plot_image.py`](../../lib/assistant/plot_image.py.md)
- [`src/lib/assistant/plots.py`](../../lib/assistant/plots.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/factory_client/factory_cli.py`](../../lib/factory_client/factory_cli.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/host_programs/plugin_service.py`](../../lib/host_programs/plugin_service.py.md)
- [`src/lib/host_programs/plugins.py`](../../lib/host_programs/plugins.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../../lib/machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../../lib/machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../../lib/machine_sync/machines.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/previews/workspace_preview.py`](../../lib/previews/workspace_preview.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/scheduled_tasks.py`](../../lib/threads/scheduled_tasks.py.md)
- [`src/lib/threads/secret_allow_list.py`](../../lib/threads/secret_allow_list.py.md)
- [`src/lib/threads/thread_configs.py`](../../lib/threads/thread_configs.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](../../lib/threads/thread_secrets.py.md)
- [`src/lib/threads/thread_tool_status.py`](../../lib/threads/thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](../../lib/threads/thread_ui_parts.py.md)
- [`src/lib/threads/thread_workspaces.py`](../../lib/threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](../../lib/threads/workspace_follow_up_store.py.md)
- [`src/lib/threads/workspace_reviews.py`](../../lib/threads/workspace_reviews.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeCredit`](#interface-ClaudeCredit) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:624-625` |
| [`ClaudeSpend`](#interface-ClaudeSpend) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:634-639` |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:169-173` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:93` |
| [`FixReportBody`](#interface-FixReportBody) | class | ×0 | ×0 | What the agent made of its latest review's findings. | `src/backend/routes/tool_server.py:282-286` |
| [`FixedFinding`](#interface-FixedFinding) | class | ×0 | ×0 | The outcome of the finding of this number, and how it was fixed or why it was rejected in a few words. | `src/backend/routes/tool_server.py:256-261` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:100` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:182-187` |
| [`PlotImage`](#interface-PlotImage) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:487-491` |
| [`PlotImageRequest`](#interface-PlotImageRequest) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:483-484` |
| [`PlotScript`](#interface-PlotScript) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:472-473` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:398-401` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:417-421` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:424-425` |
| [`PreviewOpenBody`](#interface-PreviewOpenBody) | class | ×0 | ×0 | The address the agent's browser is about to open. | `src/backend/routes/tool_server.py:319-322` |
| [`PreviewOpened`](#interface-PreviewOpened) | class | ×0 | ×0 | Why the preview at the address does not answer; None when it does or the address is none of a preview. | `src/backend/routes/tool_server.py:325-328` |
| [`RequestedSchedule`](#interface-RequestedSchedule) | class | ×0 | ×0 | A `Schedule` whose timezone, left out, is the one the task has. | `src/backend/routes/tool_server.py:508-518` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:137-141` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:131-134` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:144-145` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:127-128` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:122-124` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:116-119` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, and how many the agent may start. | `src/backend/routes/tool_server.py:264-268` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:162-166` |
| [`TaskRequest`](#interface-TaskRequest) | class | ×0 | ×0 | What an agent wants of a task; a field left out stays as it is, or is the default of a new task. | `src/backend/routes/tool_server.py:521-533` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart` but its `session` (the path names the thread). | `src/backend/routes/tool_server.py:190-194` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:157-159` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:94` |
| [`UiOnlyPartBody`](#interface-UiOnlyPartBody) | class | ×0 | ×0 | harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread). | `src/backend/routes/tool_server.py:148-154` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:176-179` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:95-99` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 | One version of a page `show_widget` shows. | `src/backend/routes/tool_server.py:214-219` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 | The agent's changelog entry of the work, empty when it wrote none. | `src/backend/routes/tool_server.py:244-247` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:404-410` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:413-414` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:250-253` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 | What the user wants changed, as the plan the agent goes on with. | `src/backend/routes/tool_server.py:343-346` |
| [`get_claude_credit`](#interface-get_claude_credit) | function | ×0 | ×0 | Whether a call that reached the limit would get an API key now. | `src/backend/routes/tool_server.py:629-631` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The same with each plugin's actions, which starts their servers. | `src/backend/routes/tool_server.py:446-458` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use; runs none of their code. | `src/backend/routes/tool_server.py:438-442` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:563-564` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:376-378` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 | The thread's role, deviations and agent, null without one; 404 when it has no record. | `src/backend/routes/tool_server.py:357-362` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The widget's newest version, which an edit changes; 404 when the thread has no such widget. | `src/backend/routes/tool_server.py:223-228` |
| [`post_claude_account`](#interface-post_claude_account) | function | ×0 | ×0 | Add the subscription of `{login}`, a credential as in `auth.json`; Pi keeps the one it uses. | `src/backend/routes/tool_server.py:607-612` |
| [`post_claude_relief`](#interface-post_claude_relief) | function | ×0 | ×0 | How a call goes on that reached the limit of Pi's Claude login. May hold an API key. | `src/backend/routes/tool_server.py:616-621` |
| [`post_claude_spend`](#interface-post_claude_spend) | function | ×0 | ×0 | Record what a call on an API key cost. | `src/backend/routes/tool_server.py:643-649` |
| [`post_open_preview`](#interface-post_open_preview) | function | ×0 | ×0 | Start the thread's app preview when the address is its own, and answer once it is reachable. | `src/backend/routes/tool_server.py:332-340` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | The Plotly figure the script draws. | `src/backend/routes/tool_server.py:477-480` |
| [`post_plot_image`](#interface-post_plot_image) | function | ×0 | ×0 | The figure as the image its agent checks it by. 422: Plotly fails on it, 503: no image can be drawn here. | `src/backend/routes/tool_server.py:495-499` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:462-469` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of an allow-listed name, or of an answered request's handle of that thread. | `src/backend/routes/tool_server.py:382-395` |
| [`post_runner`](#interface-post_runner) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:503-505` |
| [`post_scheduled_task`](#interface-post_scheduled_task) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:568-576` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Open a request in the thread's secrets card and answer once it settles or times out (then declined). | `src/backend/routes/tool_server.py:198-203` |
| [`post_task_change`](#interface-post_task_change) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:580-596` |
| [`post_task_deletion`](#interface-post_task_deletion) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:600-603` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:366-372` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either. | `src/backend/routes/tool_server.py:232-241` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`. | `src/backend/routes/tool_server.py:207-211` |
| [`post_workspace_fixes`](#interface-post_workspace_fixes) | function | ×0 | ×0 | Store which findings the agent fixed or rejected, for the user's view of the review. | `src/backend/routes/tool_server.py:290-294` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself, since the user objects to it. | `src/backend/routes/tool_server.py:306-309` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle. | `src/backend/routes/tool_server.py:298-302` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again, since the user wants it after all. | `src/backend/routes/tool_server.py:313-316` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start the review; its result reaches the agent and the merge follows by themselves (`lib.threads.workspace_follow_ups`). | `src/backend/routes/tool_server.py:272-279` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files. | `src/backend/routes/tool_server.py:350-353` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | 401 unless the request carries genai-host's full bearer token; without a token file nobody is let in. | `src/backend/routes/tool_server.py:103-110` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:113` |

<a id="interface-ClaudeCredit"></a>

**`ClaudeCredit`** · `src/backend/routes/tool_server.py:624-625` · class · ×0 files · ×0 uses

```python
class ClaudeCredit(BaseModel)
```

<a id="interface-ClaudeSpend"></a>

**`ClaudeSpend`** · `src/backend/routes/tool_server.py:634-639` · class · ×0 files · ×0 uses

```python
class ClaudeSpend(BaseModel)
```

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:169-173` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:93` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-FixReportBody"></a>

**`FixReportBody`** · `src/backend/routes/tool_server.py:282-286` · class · ×0 files · ×0 uses

```python
class FixReportBody(ContractModel)
```

What the agent made of its latest review's findings.

<a id="interface-FixedFinding"></a>

**`FixedFinding`** · `src/backend/routes/tool_server.py:256-261` · class · ×0 files · ×0 uses

```python
class FixedFinding(ContractModel)
```

The outcome of the finding of this number, and how it was fixed or why it was rejected in a few words.

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:100` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:182-187` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PlotImage"></a>

**`PlotImage`** · `src/backend/routes/tool_server.py:487-491` · class · ×0 files · ×0 uses

```python
class PlotImage(ContractModel)
```

<a id="interface-PlotImageRequest"></a>

**`PlotImageRequest`** · `src/backend/routes/tool_server.py:483-484` · class · ×0 files · ×0 uses

```python
class PlotImageRequest(ContractModel)
```

<a id="interface-PlotScript"></a>

**`PlotScript`** · `src/backend/routes/tool_server.py:472-473` · class · ×0 files · ×0 uses

```python
class PlotScript(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:398-401` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:417-421` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:424-425` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-PreviewOpenBody"></a>

**`PreviewOpenBody`** · `src/backend/routes/tool_server.py:319-322` · class · ×0 files · ×0 uses

```python
class PreviewOpenBody(ContractModel)
```

The address the agent's browser is about to open.

<a id="interface-PreviewOpened"></a>

**`PreviewOpened`** · `src/backend/routes/tool_server.py:325-328` · class · ×0 files · ×0 uses

```python
class PreviewOpened(ContractModel)
```

Why the preview at the address does not answer; None when it does or the address is none of a preview.

<a id="interface-RequestedSchedule"></a>

**`RequestedSchedule`** · `src/backend/routes/tool_server.py:508-518` · class · ×0 files · ×0 uses

```python
class RequestedSchedule(ContractModel)
```

A `Schedule` whose timezone, left out, is the one the task has.

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:137-141` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:131-134` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:144-145` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:127-128` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:122-124` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:116-119` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:264-268` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, and how many the agent may start.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:162-166` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-TaskRequest"></a>

**`TaskRequest`** · `src/backend/routes/tool_server.py:521-533` · class · ×0 files · ×0 uses

```python
class TaskRequest(ContractModel)
```

What an agent wants of a task; a field left out stays as it is, or is the default of a new task.

`target` is where runs go: the calling session, or new ones in `cwd`, by default the task's folder, for a new task
the session's repository.

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:190-194` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart` but its `session` (the path names the thread).

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:157-159` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:94` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UiOnlyPartBody"></a>

**`UiOnlyPartBody`** · `src/backend/routes/tool_server.py:148-154` · class · ×0 files · ×0 uses

```python
class UiOnlyPartBody(ContractModel)
```

harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread).

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:176-179` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:95-99` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:214-219` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

One version of a page `show_widget` shows.

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:244-247` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

The agent's changelog entry of the work, empty when it wrote none.

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:404-410` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:413-414` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:250-253` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:343-346` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

What the user wants changed, as the plan the agent goes on with.

<a id="interface-get_claude_credit"></a>

**`get_claude_credit`** · `src/backend/routes/tool_server.py:629-631` · function · ×0 files · ×0 uses

```python
def get_claude_credit() -> ClaudeCredit
```

Whether a call that reached the limit would get an API key now.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:446-458` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The same with each plugin's actions, which starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:438-442` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use; runs none of their code.

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/tool_server.py:563-564` · function · ×0 files · ×0 uses

```python
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]
```

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:376-378` · function · ×0 files · ×0 uses

```python
async def get_secret_names() -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:357-362` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

The thread's role, deviations and agent, null without one; 404 when it has no record.

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:223-228` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The widget's newest version, which an edit changes; 404 when the thread has no such widget.

<a id="interface-post_claude_account"></a>

**`post_claude_account`** · `src/backend/routes/tool_server.py:607-612` · function · ×0 files · ×0 uses

```python
def post_claude_account(body: Annotated[object, Body()] = None) -> None
```

Add the subscription of `{login}`, a credential as in `auth.json`; Pi keeps the one it uses.

<a id="interface-post_claude_relief"></a>

**`post_claude_relief`** · `src/backend/routes/tool_server.py:616-621` · function · ×0 files · ×0 uses

```python
async def post_claude_relief(response: Response) -> claude_accounts.Relief
```

How a call goes on that reached the limit of Pi's Claude login. May hold an API key.

<a id="interface-post_claude_spend"></a>

**`post_claude_spend`** · `src/backend/routes/tool_server.py:643-649` · function · ×0 files · ×0 uses

```python
def post_claude_spend(body: ClaudeSpend) -> None
```

Record what a call on an API key cost.

<a id="interface-post_open_preview"></a>

**`post_open_preview`** · `src/backend/routes/tool_server.py:332-340` · function · ×0 files · ×0 uses

```python
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened
```

Start the thread's app preview when the address is its own, and answer once it is reachable.

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/tool_server.py:477-480` · function · ×0 files · ×0 uses

```python
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]
```

The Plotly figure the script draws.

<a id="interface-post_plot_image"></a>

**`post_plot_image`** · `src/backend/routes/tool_server.py:495-499` · function · ×0 files · ×0 uses

```python
async def post_plot_image(body: PlotImageRequest) -> PlotImage
```

The figure as the image its agent checks it by. 422: Plotly fails on it, 503: no image can be drawn here.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:462-469` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:382-395` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret
```

The value of an allow-listed name, or of an answered request's handle of that thread.

<a id="interface-post_runner"></a>

**`post_runner`** · `src/backend/routes/tool_server.py:503-505` · function · ×0 files · ×0 uses

```python
async def post_runner(body: RunnerRequest) -> Runner
```

<a id="interface-post_scheduled_task"></a>

**`post_scheduled_task`** · `src/backend/routes/tool_server.py:568-576` · function · ×0 files · ×0 uses

```python
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:198-203` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Open a request in the thread's secrets card and answer once it settles or times out (then declined).

<a id="interface-post_task_change"></a>

**`post_task_change`** · `src/backend/routes/tool_server.py:580-596` · function · ×0 files · ×0 uses

```python
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_task_deletion"></a>

**`post_task_deletion`** · `src/backend/routes/tool_server.py:600-603` · function · ×0 files · ×0 uses

```python
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None
```

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:366-372` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:232-241` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:207-211` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None
```

Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`.

<a id="interface-post_workspace_fixes"></a>

**`post_workspace_fixes`** · `src/backend/routes/tool_server.py:290-294` · function · ×0 files · ×0 uses

```python
async def post_workspace_fixes(thread_id: str, body: FixReportBody) -> None
```

Store which findings the agent fixed or rejected, for the user's view of the review.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:306-309` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself, since the user objects to it.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:298-302` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:313-316` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again, since the user wants it after all.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:272-279` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start the review; its result reaches the agent and the merge follows by themselves (`lib.threads.workspace_follow_ups`).

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:350-353` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:103-110` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

401 unless the request carries genai-host's full bearer token; without a token file nobody is let in.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:113` · constant · ×0 files · ×0 uses

```python
router
```
