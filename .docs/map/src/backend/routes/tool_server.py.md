# `src/backend/routes/tool_server.py`

Internal API giving genai-host what only the backend has: secrets, widgets, plugins, thread settings, merging, logins.

Agent threads run through genai-host, a separate service whose tool server offers them the app's own tools. When such a tool needs the user, stored data or a workspace action, genai-host calls these routes; it also posts here the login of a further Claude subscription it signed in to. They are not meant for people or browsers.

Consumes:
- genai-host's bearer token from its token file, the only accepted authentication
- Thread stores for secret requests, UI-only parts, tool status and configuration
- The owner's allow list of secrets that may be resolved by name
- The plugins of the projects a workspace folder belongs to, run by the plugin service
- Review, merge, hold, resume and worktree request of a thread's workspace, through `lib.threads.thread_workspaces`
- `lib.machine_sync.claude_accounts`, which parks or activates a posted Claude login

Provides:
- Secret requests that wait until the user answers, declines or the timeout passes
- A thread's configuration record, which genai-host reads before an engine call that can start the thread's agent process, such as a send or a command, except for a frozen thread
- The newest version of a widget page the thread showed, which an edit changes
- Review and merge of the calling agent's workspace, and holding or resuming a merge that is to follow, with refusals worded so the agent can act on them
- The agent's changelog entry and its plan for after the merge, passed on with the review
- Listing and calling the project's plugins for a thread
- `POST /claude-accounts` `{login}`: 204, else 409, 502 or 503 with the refusal's text as `detail`

Invariants:
- The token check runs on every route; without a token file everything answers 401, and Tailnet identity never lets anyone in
- Only `/secrets/resolve` answers a secret's value; nothing here may log a body or put a value into an error message
- Creating a configuration record never overwrites one: it answers 409 and the existing record stays
- A secret handle resolves only together with its thread's id

Facts:
- `/claude-accounts` takes its body as an untyped object on purpose: FastAPI's validation errors quote the refused input, which would echo the login
- `/claude-accounts` is a plain function since `claude_accounts` blocks and calls back into the event loop
- A secret request holds its HTTP call open until settled, 10 minutes by default and at most an hour
- The two resolve bodies forbid extra keys, so a body naming both a secret and a handle is refused
- A status item sets or clears a stored line, while a notice is only relayed live and never stored
- The plain plugin list runs no plugin code; the list with actions starts each plugin's server
- A plugin whose actions cannot be listed appears with its error, and the other plugins are still listed
- Plugins are looked up from the workspace's main checkout, so a thread in a worktree gets its project's plugins
- UI-only parts are stored as sent: genai-host masks secrets in the output of background processes before, not in widget pages
- The review and merge calls answer once the job is started or scheduled; `lib.threads.workspace_follow_ups` later gives the agent a review's result, the turn after the landing that followed it and a failed landing it can fix, while a direct merge that landed is told only to the user
- The changelog entry is stored only after the review or merge was accepted; a refused call drops it
- Only a review takes a plan for after the merge; the direct merge takes none and skips review and gates
- A merge called without a body still goes through
- A worktree request is refused with 409 unless the session is reading; a session without a workspace is told to make the change where it is

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/lib/assistant/agent_sandbox_adapter.py`](../../lib/assistant/agent_sandbox_adapter.py.md)
- [`src/lib/assistant/plot_image.py`](../../lib/assistant/plot_image.py.md)
- [`src/lib/assistant/plots.py`](../../lib/assistant/plots.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/factory_client/factory_cli.py`](../../lib/factory_client/factory_cli.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/host_programs/plugin_service.py`](../../lib/host_programs/plugin_service.py.md)
- [`src/lib/host_programs/plugins.py`](../../lib/host_programs/plugins.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../../lib/machine_sync/claude_accounts.py.md)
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

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:167-171` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:91` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:98` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:180-185` |
| [`PlotImage`](#interface-PlotImage) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:462-464` |
| [`PlotImageRequest`](#interface-PlotImageRequest) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:458-459` |
| [`PlotScript`](#interface-PlotScript) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:447-448` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:373-376` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:392-396` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:399-400` |
| [`PreviewOpenBody`](#interface-PreviewOpenBody) | class | ×0 | ×0 | The address the agent's browser is about to open. | `src/backend/routes/tool_server.py:294-297` |
| [`PreviewOpened`](#interface-PreviewOpened) | class | ×0 | ×0 | Why the preview at the address does not answer; None when it does or the address is none of a preview. | `src/backend/routes/tool_server.py:300-303` |
| [`RequestedSchedule`](#interface-RequestedSchedule) | class | ×0 | ×0 | A `Schedule` whose timezone, left out, is the one the task has. | `src/backend/routes/tool_server.py:481-490` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:135-139` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:129-132` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:142-143` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:125-126` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:120-122` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:114-117` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, and how many the agent may start. | `src/backend/routes/tool_server.py:254-258` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:160-164` |
| [`TaskRequest`](#interface-TaskRequest) | class | ×0 | ×0 | What an agent wants of a task; a field left out stays as it is, or is the default of a new task. | `src/backend/routes/tool_server.py:493-505` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart` but its `session` (the path names the thread). | `src/backend/routes/tool_server.py:188-192` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:155-157` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:92` |
| [`UiOnlyPartBody`](#interface-UiOnlyPartBody) | class | ×0 | ×0 | harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread). | `src/backend/routes/tool_server.py:146-152` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:174-177` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:93-97` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 | One version of a page `show_widget` shows. | `src/backend/routes/tool_server.py:212-217` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 | The agent's changelog entry of the work, empty when it wrote none. | `src/backend/routes/tool_server.py:242-245` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:379-385` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:388-389` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:248-251` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 | What the user wants changed, as the plan the agent goes on with. | `src/backend/routes/tool_server.py:318-321` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The same with each plugin's actions, which starts their servers. | `src/backend/routes/tool_server.py:421-433` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use; runs none of their code. | `src/backend/routes/tool_server.py:413-417` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:535-536` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:351-353` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 | The thread's role, deviations and agent, null without one; 404 when it has no record. | `src/backend/routes/tool_server.py:332-337` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The widget's newest version, which an edit changes; 404 when the thread has no such widget. | `src/backend/routes/tool_server.py:221-226` |
| [`post_claude_account`](#interface-post_claude_account) | function | ×0 | ×0 | Add the subscription of `{login}`, a credential as in `auth.json`; Pi keeps the one it uses. | `src/backend/routes/tool_server.py:579-584` |
| [`post_open_preview`](#interface-post_open_preview) | function | ×0 | ×0 | Start the thread's app preview when the address is its own, and answer once it is reachable. | `src/backend/routes/tool_server.py:307-315` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | The Plotly figure the script draws. | `src/backend/routes/tool_server.py:452-455` |
| [`post_plot_image`](#interface-post_plot_image) | function | ×0 | ×0 | The figure as the image its agent checks it by. | `src/backend/routes/tool_server.py:468-472` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:437-444` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of an allow-listed name, or of an answered request's handle of that thread. | `src/backend/routes/tool_server.py:357-370` |
| [`post_runner`](#interface-post_runner) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:476-478` |
| [`post_scheduled_task`](#interface-post_scheduled_task) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:540-548` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Open a request in the thread's secrets card and answer once it settles or times out (then declined). | `src/backend/routes/tool_server.py:196-201` |
| [`post_task_change`](#interface-post_task_change) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:552-568` |
| [`post_task_deletion`](#interface-post_task_deletion) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:572-575` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:341-347` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either. | `src/backend/routes/tool_server.py:230-239` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`. | `src/backend/routes/tool_server.py:205-209` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself, since the user objects to it. | `src/backend/routes/tool_server.py:281-284` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle. | `src/backend/routes/tool_server.py:273-277` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again, since the user wants it after all. | `src/backend/routes/tool_server.py:288-291` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start the review; its result reaches the agent and the merge follows by themselves (`lib.threads.workspace_follow_ups`). | `src/backend/routes/tool_server.py:262-269` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files. | `src/backend/routes/tool_server.py:325-328` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | 401 unless the request carries genai-host's full bearer token; without a token file nobody is let in. | `src/backend/routes/tool_server.py:101-108` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:111` |

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:167-171` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:91` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:98` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:180-185` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PlotImage"></a>

**`PlotImage`** · `src/backend/routes/tool_server.py:462-464` · class · ×0 files · ×0 uses

```python
class PlotImage(ContractModel)
```

<a id="interface-PlotImageRequest"></a>

**`PlotImageRequest`** · `src/backend/routes/tool_server.py:458-459` · class · ×0 files · ×0 uses

```python
class PlotImageRequest(ContractModel)
```

<a id="interface-PlotScript"></a>

**`PlotScript`** · `src/backend/routes/tool_server.py:447-448` · class · ×0 files · ×0 uses

```python
class PlotScript(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:373-376` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:392-396` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:399-400` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-PreviewOpenBody"></a>

**`PreviewOpenBody`** · `src/backend/routes/tool_server.py:294-297` · class · ×0 files · ×0 uses

```python
class PreviewOpenBody(ContractModel)
```

The address the agent's browser is about to open.

<a id="interface-PreviewOpened"></a>

**`PreviewOpened`** · `src/backend/routes/tool_server.py:300-303` · class · ×0 files · ×0 uses

```python
class PreviewOpened(ContractModel)
```

Why the preview at the address does not answer; None when it does or the address is none of a preview.

<a id="interface-RequestedSchedule"></a>

**`RequestedSchedule`** · `src/backend/routes/tool_server.py:481-490` · class · ×0 files · ×0 uses

```python
class RequestedSchedule(ContractModel)
```

A `Schedule` whose timezone, left out, is the one the task has.

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:135-139` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:129-132` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:142-143` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:125-126` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:120-122` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:114-117` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:254-258` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, and how many the agent may start.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:160-164` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-TaskRequest"></a>

**`TaskRequest`** · `src/backend/routes/tool_server.py:493-505` · class · ×0 files · ×0 uses

```python
class TaskRequest(ContractModel)
```

What an agent wants of a task; a field left out stays as it is, or is the default of a new task.

`target` is where runs go: the calling session, or new ones in `cwd`, by default the task's folder, for a new task
the session's repository.

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:188-192` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart` but its `session` (the path names the thread).

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:155-157` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:92` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UiOnlyPartBody"></a>

**`UiOnlyPartBody`** · `src/backend/routes/tool_server.py:146-152` · class · ×0 files · ×0 uses

```python
class UiOnlyPartBody(ContractModel)
```

harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread).

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:174-177` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:93-97` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:212-217` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

One version of a page `show_widget` shows.

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:242-245` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

The agent's changelog entry of the work, empty when it wrote none.

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:379-385` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:388-389` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:248-251` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:318-321` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

What the user wants changed, as the plan the agent goes on with.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:421-433` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The same with each plugin's actions, which starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:413-417` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use; runs none of their code.

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/tool_server.py:535-536` · function · ×0 files · ×0 uses

```python
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]
```

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:351-353` · function · ×0 files · ×0 uses

```python
async def get_secret_names() -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:332-337` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

The thread's role, deviations and agent, null without one; 404 when it has no record.

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:221-226` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The widget's newest version, which an edit changes; 404 when the thread has no such widget.

<a id="interface-post_claude_account"></a>

**`post_claude_account`** · `src/backend/routes/tool_server.py:579-584` · function · ×0 files · ×0 uses

```python
def post_claude_account(body: Annotated[object, Body()] = None) -> None
```

Add the subscription of `{login}`, a credential as in `auth.json`; Pi keeps the one it uses.

<a id="interface-post_open_preview"></a>

**`post_open_preview`** · `src/backend/routes/tool_server.py:307-315` · function · ×0 files · ×0 uses

```python
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened
```

Start the thread's app preview when the address is its own, and answer once it is reachable.

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/tool_server.py:452-455` · function · ×0 files · ×0 uses

```python
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]
```

The Plotly figure the script draws.

<a id="interface-post_plot_image"></a>

**`post_plot_image`** · `src/backend/routes/tool_server.py:468-472` · function · ×0 files · ×0 uses

```python
async def post_plot_image(body: PlotImageRequest) -> PlotImage
```

The figure as the image its agent checks it by.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:437-444` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:357-370` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret
```

The value of an allow-listed name, or of an answered request's handle of that thread.

<a id="interface-post_runner"></a>

**`post_runner`** · `src/backend/routes/tool_server.py:476-478` · function · ×0 files · ×0 uses

```python
async def post_runner(body: RunnerRequest) -> Runner
```

<a id="interface-post_scheduled_task"></a>

**`post_scheduled_task`** · `src/backend/routes/tool_server.py:540-548` · function · ×0 files · ×0 uses

```python
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:196-201` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Open a request in the thread's secrets card and answer once it settles or times out (then declined).

<a id="interface-post_task_change"></a>

**`post_task_change`** · `src/backend/routes/tool_server.py:552-568` · function · ×0 files · ×0 uses

```python
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_task_deletion"></a>

**`post_task_deletion`** · `src/backend/routes/tool_server.py:572-575` · function · ×0 files · ×0 uses

```python
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None
```

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:341-347` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:230-239` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:205-209` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None
```

Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:281-284` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself, since the user objects to it.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:273-277` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:288-291` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again, since the user wants it after all.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:262-269` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start the review; its result reaches the agent and the merge follows by themselves (`lib.threads.workspace_follow_ups`).

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:325-328` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:101-108` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

401 unless the request carries genai-host's full bearer token; without a token file nobody is let in.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:111` · constant · ×0 files · ×0 uses

```python
router
```
