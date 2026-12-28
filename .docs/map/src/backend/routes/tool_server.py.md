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
| [`ClaudeCredit`](#interface-ClaudeCredit) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:590-591` |
| [`ClaudeSpend`](#interface-ClaudeSpend) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:600-605` |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:147-151` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:71` |
| [`FixReportBody`](#interface-FixReportBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:256-258` |
| [`FixedFinding`](#interface-FixedFinding) | class | ×0 | ×0 | What became of the finding with this number: `note` says how it was fixed or why it was rejected. | `src/backend/routes/tool_server.py:230-235` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:78` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:160-165` |
| [`PlotImage`](#interface-PlotImage) | class | ×0 | ×0 | A PNG in base64, and a sentence on each thing a reader could not read in it. | `src/backend/routes/tool_server.py:453-457` |
| [`PlotImageRequest`](#interface-PlotImageRequest) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:449-450` |
| [`PlotScript`](#interface-PlotScript) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:438-439` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:365-368` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:383-387` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:390-391` |
| [`PreviewOpenBody`](#interface-PreviewOpenBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:291-292` |
| [`PreviewOpened`](#interface-PreviewOpened) | class | ×0 | ×0 | Why the preview at the address does not answer; null when it does or no preview has the address. | `src/backend/routes/tool_server.py:295-298` |
| [`RequestedSchedule`](#interface-RequestedSchedule) | class | ×0 | ×0 | A `Schedule` whose timezone may be left out for the one the task has. | `src/backend/routes/tool_server.py:474-484` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:115-119` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:109-112` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:122-123` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:105-106` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:100-102` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:94-97` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, of the `limit` the agent may start until then. | `src/backend/routes/tool_server.py:238-242` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:140-144` |
| [`TaskRequest`](#interface-TaskRequest) | class | ×0 | ×0 | A new task or a change of one, in which a field left out stays as it is. | `src/backend/routes/tool_server.py:487-499` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart`, of which `session` is ignored. | `src/backend/routes/tool_server.py:168-172` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:135-137` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:72` |
| [`UiOnlyPartBody`](#interface-UiOnlyPartBody) | class | ×0 | ×0 | harness-bridge's `UiOnlyPart`, of which `session` and `role` are ignored. | `src/backend/routes/tool_server.py:126-132` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:154-157` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:73-77` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:192-195` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:220-221` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:371-376` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:379-380` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:224-227` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:313-314` |
| [`get_claude_credit`](#interface-get_claude_credit) | function | ×0 | ×0 | Whether a call that reached the limit would get an API key now. | `src/backend/routes/tool_server.py:595-597` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The plugins a thread in *workspace* can use with their actions, for which it starts their servers. | `src/backend/routes/tool_server.py:412-424` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use, without their actions; runs none of their code. | `src/backend/routes/tool_server.py:404-408` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:529-530` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:343-345` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:325-329` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The newest version of a page the thread's agent showed. | `src/backend/routes/tool_server.py:199-204` |
| [`post_claude_account`](#interface-post_claude_account) | function | ×0 | ×0 | Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`. | `src/backend/routes/tool_server.py:573-578` |
| [`post_claude_relief`](#interface-post_claude_relief) | function | ×0 | ×0 | How a call that reached the limit of Pi's Claude login goes on; may hold an API key. | `src/backend/routes/tool_server.py:582-587` |
| [`post_claude_spend`](#interface-post_claude_spend) | function | ×0 | ×0 | Record what a call on an API key cost. | `src/backend/routes/tool_server.py:609-615` |
| [`post_open_preview`](#interface-post_open_preview) | function | ×0 | ×0 | Start the thread's app preview when the address is its own, and answer once it is reachable. | `src/backend/routes/tool_server.py:302-310` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | The Plotly figure the script draws. | `src/backend/routes/tool_server.py:443-446` |
| [`post_plot_image`](#interface-post_plot_image) | function | ×0 | ×0 | The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here. | `src/backend/routes/tool_server.py:461-465` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:428-435` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of a secret on the owner's allow list, or of the thread's answered request. | `src/backend/routes/tool_server.py:349-362` |
| [`post_runner`](#interface-post_runner) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:469-471` |
| [`post_scheduled_task`](#interface-post_scheduled_task) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:534-542` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Ask the user for a secret and answer once the request is settled or timed out. | `src/backend/routes/tool_server.py:176-181` |
| [`post_task_change`](#interface-post_task_change) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:546-562` |
| [`post_task_deletion`](#interface-post_task_deletion) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:566-569` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Store the configuration of a thread that has none; 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:333-339` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or show its notice once. | `src/backend/routes/tool_server.py:208-217` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Show the user a tool call's output in the thread. | `src/backend/routes/tool_server.py:185-189` |
| [`post_workspace_fixes`](#interface-post_workspace_fixes) | function | ×0 | ×0 | Store, for the user, which findings of the latest review the agent fixed or rejected. | `src/backend/routes/tool_server.py:262-266` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself. | `src/backend/routes/tool_server.py:278-281` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates as soon as every session in it is idle. | `src/backend/routes/tool_server.py:270-274` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again. | `src/backend/routes/tool_server.py:285-288` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself. | `src/backend/routes/tool_server.py:246-253` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have an agent that may only read go on with `task` in a worktree once its turn ended. | `src/backend/routes/tool_server.py:318-321` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | Answer 401 to any other caller, and to everyone while there is no token file. | `src/backend/routes/tool_server.py:81-88` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:91` |

<a id="interface-ClaudeCredit"></a>

**`ClaudeCredit`** · `src/backend/routes/tool_server.py:590-591` · class · ×0 files · ×0 uses

```python
class ClaudeCredit(BaseModel)
```

<a id="interface-ClaudeSpend"></a>

**`ClaudeSpend`** · `src/backend/routes/tool_server.py:600-605` · class · ×0 files · ×0 uses

```python
class ClaudeSpend(BaseModel)
```

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:147-151` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:71` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-FixReportBody"></a>

**`FixReportBody`** · `src/backend/routes/tool_server.py:256-258` · class · ×0 files · ×0 uses

```python
class FixReportBody(ContractModel)
```

<a id="interface-FixedFinding"></a>

**`FixedFinding`** · `src/backend/routes/tool_server.py:230-235` · class · ×0 files · ×0 uses

```python
class FixedFinding(ContractModel)
```

What became of the finding with this number: `note` says how it was fixed or why it was rejected.

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:78` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:160-165` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PlotImage"></a>

**`PlotImage`** · `src/backend/routes/tool_server.py:453-457` · class · ×0 files · ×0 uses

```python
class PlotImage(ContractModel)
```

A PNG in base64, and a sentence on each thing a reader could not read in it.

<a id="interface-PlotImageRequest"></a>

**`PlotImageRequest`** · `src/backend/routes/tool_server.py:449-450` · class · ×0 files · ×0 uses

```python
class PlotImageRequest(ContractModel)
```

<a id="interface-PlotScript"></a>

**`PlotScript`** · `src/backend/routes/tool_server.py:438-439` · class · ×0 files · ×0 uses

```python
class PlotScript(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:365-368` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:383-387` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:390-391` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-PreviewOpenBody"></a>

**`PreviewOpenBody`** · `src/backend/routes/tool_server.py:291-292` · class · ×0 files · ×0 uses

```python
class PreviewOpenBody(ContractModel)
```

<a id="interface-PreviewOpened"></a>

**`PreviewOpened`** · `src/backend/routes/tool_server.py:295-298` · class · ×0 files · ×0 uses

```python
class PreviewOpened(ContractModel)
```

Why the preview at the address does not answer; null when it does or no preview has the address.

<a id="interface-RequestedSchedule"></a>

**`RequestedSchedule`** · `src/backend/routes/tool_server.py:474-484` · class · ×0 files · ×0 uses

```python
class RequestedSchedule(ContractModel)
```

A `Schedule` whose timezone may be left out for the one the task has.

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:115-119` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:109-112` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:122-123` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:105-106` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:100-102` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:94-97` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:238-242` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, of the `limit` the agent may start until then.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:140-144` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-TaskRequest"></a>

**`TaskRequest`** · `src/backend/routes/tool_server.py:487-499` · class · ×0 files · ×0 uses

```python
class TaskRequest(ContractModel)
```

A new task or a change of one, in which a field left out stays as it is.

Runs go to the calling session or to new ones in `cwd`, by default the task's folder, for a new task the session's
repository.

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:168-172` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart`, of which `session` is ignored.

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:135-137` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:72` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UiOnlyPartBody"></a>

**`UiOnlyPartBody`** · `src/backend/routes/tool_server.py:126-132` · class · ×0 files · ×0 uses

```python
class UiOnlyPartBody(ContractModel)
```

harness-bridge's `UiOnlyPart`, of which `session` and `role` are ignored.

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:154-157` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:73-77` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:192-195` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:220-221` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:371-376` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:379-380` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:224-227` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:313-314` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

<a id="interface-get_claude_credit"></a>

**`get_claude_credit`** · `src/backend/routes/tool_server.py:595-597` · function · ×0 files · ×0 uses

```python
def get_claude_credit() -> ClaudeCredit
```

Whether a call that reached the limit would get an API key now.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:412-424` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use with their actions, for which it starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:404-408` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use, without their actions; runs none of their code.

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/tool_server.py:529-530` · function · ×0 files · ×0 uses

```python
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]
```

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:343-345` · function · ×0 files · ×0 uses

```python
async def get_secret_names() -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:325-329` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:199-204` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The newest version of a page the thread's agent showed.

<a id="interface-post_claude_account"></a>

**`post_claude_account`** · `src/backend/routes/tool_server.py:573-578` · function · ×0 files · ×0 uses

```python
def post_claude_account(body: Annotated[object, Body()] = None) -> None
```

Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`.

<a id="interface-post_claude_relief"></a>

**`post_claude_relief`** · `src/backend/routes/tool_server.py:582-587` · function · ×0 files · ×0 uses

```python
async def post_claude_relief(response: Response) -> claude_accounts.Relief
```

How a call that reached the limit of Pi's Claude login goes on; may hold an API key.

<a id="interface-post_claude_spend"></a>

**`post_claude_spend`** · `src/backend/routes/tool_server.py:609-615` · function · ×0 files · ×0 uses

```python
def post_claude_spend(body: ClaudeSpend) -> None
```

Record what a call on an API key cost.

<a id="interface-post_open_preview"></a>

**`post_open_preview`** · `src/backend/routes/tool_server.py:302-310` · function · ×0 files · ×0 uses

```python
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened
```

Start the thread's app preview when the address is its own, and answer once it is reachable.

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/tool_server.py:443-446` · function · ×0 files · ×0 uses

```python
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]
```

The Plotly figure the script draws.

<a id="interface-post_plot_image"></a>

**`post_plot_image`** · `src/backend/routes/tool_server.py:461-465` · function · ×0 files · ×0 uses

```python
async def post_plot_image(body: PlotImageRequest) -> PlotImage
```

The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:428-435` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:349-362` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret
```

The value of a secret on the owner's allow list, or of the thread's answered request.

<a id="interface-post_runner"></a>

**`post_runner`** · `src/backend/routes/tool_server.py:469-471` · function · ×0 files · ×0 uses

```python
async def post_runner(body: RunnerRequest) -> Runner
```

<a id="interface-post_scheduled_task"></a>

**`post_scheduled_task`** · `src/backend/routes/tool_server.py:534-542` · function · ×0 files · ×0 uses

```python
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:176-181` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Ask the user for a secret and answer once the request is settled or timed out.

<a id="interface-post_task_change"></a>

**`post_task_change`** · `src/backend/routes/tool_server.py:546-562` · function · ×0 files · ×0 uses

```python
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_task_deletion"></a>

**`post_task_deletion`** · `src/backend/routes/tool_server.py:566-569` · function · ×0 files · ×0 uses

```python
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None
```

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:333-339` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Store the configuration of a thread that has none; 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:208-217` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or show its notice once.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:185-189` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None
```

Show the user a tool call's output in the thread.

<a id="interface-post_workspace_fixes"></a>

**`post_workspace_fixes`** · `src/backend/routes/tool_server.py:262-266` · function · ×0 files · ×0 uses

```python
async def post_workspace_fixes(thread_id: str, body: FixReportBody) -> None
```

Store, for the user, which findings of the latest review the agent fixed or rejected.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:278-281` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:270-274` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates as soon as every session in it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:285-288` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:246-253` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself.

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:318-321` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have an agent that may only read go on with `task` in a worktree once its turn ended.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:81-88` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

Answer 401 to any other caller, and to everyone while there is no token file.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:91` · constant · ×0 files · ×0 uses

```python
router
```
