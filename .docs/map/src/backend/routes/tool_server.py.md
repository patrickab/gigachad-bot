# `src/backend/routes/tool_server.py`

Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins.

Agent threads run through genai-host, a separate service whose tool server offers them the app's own tools. When such a tool needs the user, stored data, a sandbox or a workspace action, genai-host calls these routes. They are not meant for people or browsers.

Consumes:
- genai-host's bearer token from its token file, the only accepted authentication
- Thread stores for secret requests, UI-only parts, tool status, configuration and scheduled tasks
- The owner's allow list of secrets that may be resolved by name
- The plugins of the projects a workspace folder belongs to, run by the plugin service
- `lib.threads.thread_workspaces` for review, fix report, merge, hold, resume, worktree request and preview
- The plot sandbox and renderer, machine reservations and `lib.machine_sync.claude_accounts`

Provides:
- Secret requests that wait until the user answers, declines or the timeout passes
- A thread's configuration record
- The newest version of a widget the thread showed
- Review and merge of the calling agent's workspace, with refusals worded so the agent can act on them; a review is refused with 409 while the user has to decide on a disputed finding
- Storing the agent's answers to a review's findings by their ids, with the user's rulings on them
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
- [`src/lib/factory_client/factory_workspaces.py`](../../lib/factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/generated_models.py`](../../lib/factory_client/generated_models.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/host_programs/plugin_service.py`](../../lib/host_programs/plugin_service.py.md)
- [`src/lib/host_programs/plugins.py`](../../lib/host_programs/plugins.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../../lib/machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../../lib/machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../../lib/machine_sync/machines.py.md)
- [`src/lib/machine_sync/vault_access.py`](../../lib/machine_sync/vault_access.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/previews/workspace_preview.py`](../../lib/previews/workspace_preview.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/child_sessions.py`](../../lib/threads/child_sessions.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/passkeys.py`](../../lib/threads/passkeys.py.md)
- [`src/lib/threads/scheduled_tasks.py`](../../lib/threads/scheduled_tasks.py.md)
- [`src/lib/threads/secret_allow_list.py`](../../lib/threads/secret_allow_list.py.md)
- [`src/lib/threads/session_log.py`](../../lib/threads/session_log.py.md)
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
| [`AnsweredFinding`](#interface-AnsweredFinding) | class | ×0 | ×0 | What the agent made of the finding of this id, and what holds now or why not. | `src/backend/routes/tool_server.py:241-244` |
| [`CHILD_REFUSALS`](#interface-CHILD_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:669-673` |
| [`ChildMessage`](#interface-ChildMessage) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:682-683` |
| [`ChildStart`](#interface-ChildStart) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:676-679` |
| [`ClaudeCredit`](#interface-ClaudeCredit) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:722-723` |
| [`ClaudeSpend`](#interface-ClaudeSpend) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:732-737` |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:146-150` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:78` |
| [`FixReportBody`](#interface-FixReportBody) | class | ×0 | ×0 | What the agent made of its latest review's findings, and what the user decided on them. | `src/backend/routes/tool_server.py:273-278` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:86` |
| [`NewPasskeyBody`](#interface-NewPasskeyBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:411-414` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:159-164` |
| [`PasskeyAnswer`](#interface-PasskeyAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:406-408` |
| [`PasskeyRequestBody`](#interface-PasskeyRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:398-403` |
| [`PlotImage`](#interface-PlotImage) | class | ×0 | ×0 | A PNG in base64, and a sentence on each thing a reader could not read in it. | `src/backend/routes/tool_server.py:550-554` |
| [`PlotImageRequest`](#interface-PlotImageRequest) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:546-547` |
| [`PlotScript`](#interface-PlotScript) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:535-536` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:462-465` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:480-484` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:487-488` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:77` |
| [`PreviewOpenBody`](#interface-PreviewOpenBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:312-313` |
| [`PreviewOpened`](#interface-PreviewOpened) | class | ×0 | ×0 | Why the preview at the address does not answer; null when it does or no preview has the address. | `src/backend/routes/tool_server.py:316-319` |
| [`RequestedSchedule`](#interface-RequestedSchedule) | class | ×0 | ×0 | A `Schedule` whose timezone may be left out for the one the task has. | `src/backend/routes/tool_server.py:571-581` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:123-127` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:117-120` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:130-131` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:113-114` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:108-110` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:102-105` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, of the `limit` the agent may start until then. | `src/backend/routes/tool_server.py:255-259` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:139-143` |
| [`TaskRequest`](#interface-TaskRequest) | class | ×0 | ×0 | A new task or a change of one, in which a field left out stays as it is. | `src/backend/routes/tool_server.py:584-596` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart`, of which `session` is ignored. | `src/backend/routes/tool_server.py:167-171` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:134-136` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:79` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:153-156` |
| [`UserRuling`](#interface-UserRuling) | class | ×0 | ×0 | What the user decided on the finding of this id: whether it has to be fixed, and why. | `src/backend/routes/tool_server.py:247-252` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:80-85` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:203-206` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:231-232` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:468-473` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:476-477` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:235-238` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:334-335` |
| [`get_children`](#interface-get_children) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:687-688` |
| [`get_claude_credit`](#interface-get_claude_credit) | function | ×0 | ×0 | Whether a call that reached the limit would get an API key now. | `src/backend/routes/tool_server.py:727-729` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The plugins a thread in *workspace* can use with their actions, for which it starts their servers. | `src/backend/routes/tool_server.py:509-521` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use, without their actions; runs none of their code. | `src/backend/routes/tool_server.py:501-505` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:626-627` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:364-368` |
| [`get_session_topics`](#interface-get_session_topics) | function | ×0 | ×0 | What the agent wrote of each topic, for it to go on from. | `src/backend/routes/tool_server.py:198-200` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:346-350` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The newest version of a page the thread's agent showed. | `src/backend/routes/tool_server.py:210-215` |
| [`post_child`](#interface-post_child) | function | ×0 | ×0 | Start a child session of the thread; its thread id. | `src/backend/routes/tool_server.py:692-695` |
| [`post_child_message`](#interface-post_child_message) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:699-701` |
| [`post_claude_account`](#interface-post_claude_account) | function | ×0 | ×0 | Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`. | `src/backend/routes/tool_server.py:705-710` |
| [`post_claude_relief`](#interface-post_claude_relief) | function | ×0 | ×0 | How a call that reached the limit of Pi's Claude login goes on; may hold an API key. | `src/backend/routes/tool_server.py:714-719` |
| [`post_claude_spend`](#interface-post_claude_spend) | function | ×0 | ×0 | Record what a call on an API key cost. | `src/backend/routes/tool_server.py:741-747` |
| [`post_new_passkey`](#interface-post_new_passkey) | function | ×0 | ×0 | Store a registered passkey in the vault the user chose and let agents use it as they approved. | `src/backend/routes/tool_server.py:446-459` |
| [`post_open_preview`](#interface-post_open_preview) | function | ×0 | ×0 | Start the thread's app preview when the address is its own, and answer once it is reachable. | `src/backend/routes/tool_server.py:323-331` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | The Plotly figure the script draws. | `src/backend/routes/tool_server.py:540-543` |
| [`post_plot_image`](#interface-post_plot_image) | function | ×0 | ×0 | The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here. | `src/backend/routes/tool_server.py:558-562` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:525-532` |
| [`post_request_passkey`](#interface-post_request_passkey) | function | ×0 | ×0 | Ask the user whether the agent may register a passkey of its own with the page's site. | `src/backend/routes/tool_server.py:437-442` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of a secret on the owner's allow list, or of the thread's answered request. | `src/backend/routes/tool_server.py:372-385` |
| [`post_runner`](#interface-post_runner) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:566-568` |
| [`post_scheduled_task`](#interface-post_scheduled_task) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:631-639` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Ask the user for a secret and answer once the request is settled or timed out. | `src/backend/routes/tool_server.py:175-180` |
| [`post_session_report`](#interface-post_session_report) | function | ×0 | ×0 | Append the agent's report to its session's log; 409 when it settles a decision never asked. | `src/backend/routes/tool_server.py:191-194` |
| [`post_task_change`](#interface-post_task_change) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:643-659` |
| [`post_task_deletion`](#interface-post_task_deletion) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:663-666` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Store the configuration of a thread that has none; 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:354-360` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or show its notice once. | `src/backend/routes/tool_server.py:219-228` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Show the user a tool call's output in the thread: harness-bridge's `UiOnlyPart`, its `session` and `role` ignored. | `src/backend/routes/tool_server.py:184-187` |
| [`post_use_passkey`](#interface-post_use_passkey) | function | ×0 | ×0 | The passkey for a page on `host`, once the user approved unless they always allow it; 404 without one. | `src/backend/routes/tool_server.py:418-433` |
| [`post_workspace_fixes`](#interface-post_workspace_fixes) | function | ×0 | ×0 | Store the answers and rulings, for the user's view of the review and for the next reviewer. | `src/backend/routes/tool_server.py:282-287` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself. | `src/backend/routes/tool_server.py:299-302` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates as soon as every session in it is idle. | `src/backend/routes/tool_server.py:291-295` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again. | `src/backend/routes/tool_server.py:306-309` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself. | `src/backend/routes/tool_server.py:263-270` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have an agent that may only read go on with `task` in a worktree once its turn ended. | `src/backend/routes/tool_server.py:339-342` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | Answer 401 to any other caller, and to everyone while there is no token file. | `src/backend/routes/tool_server.py:89-96` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:99` |

<a id="interface-AnsweredFinding"></a>

**`AnsweredFinding`** · `src/backend/routes/tool_server.py:241-244` · class · ×0 files · ×0 uses

```python
class AnsweredFinding(FindingAnswer)
```

What the agent made of the finding of this id, and what holds now or why not.

<a id="interface-CHILD_REFUSALS"></a>

**`CHILD_REFUSALS`** · `src/backend/routes/tool_server.py:669-673` · constant · ×0 files · ×0 uses

```python
CHILD_REFUSALS
```

<a id="interface-ChildMessage"></a>

**`ChildMessage`** · `src/backend/routes/tool_server.py:682-683` · class · ×0 files · ×0 uses

```python
class ChildMessage(ContractModel)
```

<a id="interface-ChildStart"></a>

**`ChildStart`** · `src/backend/routes/tool_server.py:676-679` · class · ×0 files · ×0 uses

```python
class ChildStart(ContractModel)
```

<a id="interface-ClaudeCredit"></a>

**`ClaudeCredit`** · `src/backend/routes/tool_server.py:722-723` · class · ×0 files · ×0 uses

```python
class ClaudeCredit(BaseModel)
```

<a id="interface-ClaudeSpend"></a>

**`ClaudeSpend`** · `src/backend/routes/tool_server.py:732-737` · class · ×0 files · ×0 uses

```python
class ClaudeSpend(BaseModel)
```

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:146-150` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:78` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-FixReportBody"></a>

**`FixReportBody`** · `src/backend/routes/tool_server.py:273-278` · class · ×0 files · ×0 uses

```python
class FixReportBody(ContractModel)
```

What the agent made of its latest review's findings, and what the user decided on them.

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:86` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NewPasskeyBody"></a>

**`NewPasskeyBody`** · `src/backend/routes/tool_server.py:411-414` · class · ×0 files · ×0 uses

```python
class NewPasskeyBody(ContractModel)
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:159-164` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PasskeyAnswer"></a>

**`PasskeyAnswer`** · `src/backend/routes/tool_server.py:406-408` · class · ×0 files · ×0 uses

```python
class PasskeyAnswer(ContractModel)
```

<a id="interface-PasskeyRequestBody"></a>

**`PasskeyRequestBody`** · `src/backend/routes/tool_server.py:398-403` · class · ×0 files · ×0 uses

```python
class PasskeyRequestBody(ContractModel)
```

<a id="interface-PlotImage"></a>

**`PlotImage`** · `src/backend/routes/tool_server.py:550-554` · class · ×0 files · ×0 uses

```python
class PlotImage(ContractModel)
```

A PNG in base64, and a sentence on each thing a reader could not read in it.

<a id="interface-PlotImageRequest"></a>

**`PlotImageRequest`** · `src/backend/routes/tool_server.py:546-547` · class · ×0 files · ×0 uses

```python
class PlotImageRequest(ContractModel)
```

<a id="interface-PlotScript"></a>

**`PlotScript`** · `src/backend/routes/tool_server.py:535-536` · class · ×0 files · ×0 uses

```python
class PlotScript(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:462-465` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:480-484` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:487-488` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/tool_server.py:77` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-PreviewOpenBody"></a>

**`PreviewOpenBody`** · `src/backend/routes/tool_server.py:312-313` · class · ×0 files · ×0 uses

```python
class PreviewOpenBody(ContractModel)
```

<a id="interface-PreviewOpened"></a>

**`PreviewOpened`** · `src/backend/routes/tool_server.py:316-319` · class · ×0 files · ×0 uses

```python
class PreviewOpened(ContractModel)
```

Why the preview at the address does not answer; null when it does or no preview has the address.

<a id="interface-RequestedSchedule"></a>

**`RequestedSchedule`** · `src/backend/routes/tool_server.py:571-581` · class · ×0 files · ×0 uses

```python
class RequestedSchedule(ContractModel)
```

A `Schedule` whose timezone may be left out for the one the task has.

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:123-127` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:117-120` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:130-131` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:113-114` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:108-110` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:102-105` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:255-259` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, of the `limit` the agent may start until then.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:139-143` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-TaskRequest"></a>

**`TaskRequest`** · `src/backend/routes/tool_server.py:584-596` · class · ×0 files · ×0 uses

```python
class TaskRequest(ContractModel)
```

A new task or a change of one, in which a field left out stays as it is.

Runs go to the calling session or to new ones in `cwd`, by default the task's folder, for a new task the session's
repository.

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:167-171` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart`, of which `session` is ignored.

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:134-136` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:79` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:153-156` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-UserRuling"></a>

**`UserRuling`** · `src/backend/routes/tool_server.py:247-252` · class · ×0 files · ×0 uses

```python
class UserRuling(ContractModel)
```

What the user decided on the finding of this id: whether it has to be fixed, and why.

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:80-85` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:203-206` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:231-232` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:468-473` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:476-477` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:235-238` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:334-335` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

<a id="interface-get_children"></a>

**`get_children`** · `src/backend/routes/tool_server.py:687-688` · function · ×0 files · ×0 uses

```python
async def get_children(thread_id: str) -> list[ChildSession]
```

<a id="interface-get_claude_credit"></a>

**`get_claude_credit`** · `src/backend/routes/tool_server.py:727-729` · function · ×0 files · ×0 uses

```python
def get_claude_credit() -> ClaudeCredit
```

Whether a call that reached the limit would get an API key now.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:509-521` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use with their actions, for which it starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:501-505` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use, without their actions; runs none of their code.

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/tool_server.py:626-627` · function · ×0 files · ×0 uses

```python
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]
```

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:364-368` · function · ×0 files · ×0 uses

```python
async def get_secret_names(pool: Pool) -> SecretNames
```

<a id="interface-get_session_topics"></a>

**`get_session_topics`** · `src/backend/routes/tool_server.py:198-200` · function · ×0 files · ×0 uses

```python
async def get_session_topics(thread_id: str, logs: Logs) -> list[SessionTopic]
```

What the agent wrote of each topic, for it to go on from.

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:346-350` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:210-215` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The newest version of a page the thread's agent showed.

<a id="interface-post_child"></a>

**`post_child`** · `src/backend/routes/tool_server.py:692-695` · function · ×0 files · ×0 uses

```python
async def post_child(thread_id: str, body: ChildStart) -> str
```

Start a child session of the thread; its thread id.

<a id="interface-post_child_message"></a>

**`post_child_message`** · `src/backend/routes/tool_server.py:699-701` · function · ×0 files · ×0 uses

```python
async def post_child_message(thread_id: str, child_id: str, body: ChildMessage) -> None
```

<a id="interface-post_claude_account"></a>

**`post_claude_account`** · `src/backend/routes/tool_server.py:705-710` · function · ×0 files · ×0 uses

```python
def post_claude_account(body: Annotated[object, Body()] = None) -> None
```

Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`.

<a id="interface-post_claude_relief"></a>

**`post_claude_relief`** · `src/backend/routes/tool_server.py:714-719` · function · ×0 files · ×0 uses

```python
async def post_claude_relief(response: Response) -> claude_accounts.Relief
```

How a call that reached the limit of Pi's Claude login goes on; may hold an API key.

<a id="interface-post_claude_spend"></a>

**`post_claude_spend`** · `src/backend/routes/tool_server.py:741-747` · function · ×0 files · ×0 uses

```python
def post_claude_spend(body: ClaudeSpend) -> None
```

Record what a call on an API key cost.

<a id="interface-post_new_passkey"></a>

**`post_new_passkey`** · `src/backend/routes/tool_server.py:446-459` · function · ×0 files · ×0 uses

```python
def post_new_passkey(body: NewPasskeyBody, secrets: Secrets, pool: Pool) -> None
```

Store a registered passkey in the vault the user chose and let agents use it as they approved.

<a id="interface-post_open_preview"></a>

**`post_open_preview`** · `src/backend/routes/tool_server.py:323-331` · function · ×0 files · ×0 uses

```python
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened
```

Start the thread's app preview when the address is its own, and answer once it is reachable.

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/tool_server.py:540-543` · function · ×0 files · ×0 uses

```python
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]
```

The Plotly figure the script draws.

<a id="interface-post_plot_image"></a>

**`post_plot_image`** · `src/backend/routes/tool_server.py:558-562` · function · ×0 files · ×0 uses

```python
async def post_plot_image(body: PlotImageRequest) -> PlotImage
```

The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:525-532` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_request_passkey"></a>

**`post_request_passkey`** · `src/backend/routes/tool_server.py:437-442` · function · ×0 files · ×0 uses

```python
async def post_request_passkey(body: PasskeyRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Ask the user whether the agent may register a passkey of its own with the page's site.

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:372-385` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets, pool: Pool) -> ResolvedSecret
```

The value of a secret on the owner's allow list, or of the thread's answered request.

<a id="interface-post_runner"></a>

**`post_runner`** · `src/backend/routes/tool_server.py:566-568` · function · ×0 files · ×0 uses

```python
async def post_runner(body: RunnerRequest) -> Runner
```

<a id="interface-post_scheduled_task"></a>

**`post_scheduled_task`** · `src/backend/routes/tool_server.py:631-639` · function · ×0 files · ×0 uses

```python
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:175-180` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Ask the user for a secret and answer once the request is settled or timed out.

<a id="interface-post_session_report"></a>

**`post_session_report`** · `src/backend/routes/tool_server.py:191-194` · function · ×0 files · ×0 uses

```python
async def post_session_report(thread_id: str, report: SessionReport, logs: Logs) -> None
```

Append the agent's report to its session's log; 409 when it settles a decision never asked.

<a id="interface-post_task_change"></a>

**`post_task_change`** · `src/backend/routes/tool_server.py:643-659` · function · ×0 files · ×0 uses

```python
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_task_deletion"></a>

**`post_task_deletion`** · `src/backend/routes/tool_server.py:663-666` · function · ×0 files · ×0 uses

```python
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None
```

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:354-360` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Store the configuration of a thread that has none; 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:219-228` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or show its notice once.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:184-187` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, part: UiPart, ui_parts: UiParts) -> None
```

Show the user a tool call's output in the thread: harness-bridge's `UiOnlyPart`, its `session` and `role` ignored.

<a id="interface-post_use_passkey"></a>

**`post_use_passkey`** · `src/backend/routes/tool_server.py:418-433` · function · ×0 files · ×0 uses

```python
async def post_use_passkey(body: PasskeyRequestBody, secrets: Secrets, pool: Pool) -> PasskeyAnswer
```

The passkey for a page on `host`, once the user approved unless they always allow it; 404 without one.

<a id="interface-post_workspace_fixes"></a>

**`post_workspace_fixes`** · `src/backend/routes/tool_server.py:282-287` · function · ×0 files · ×0 uses

```python
async def post_workspace_fixes(thread_id: str, body: FixReportBody) -> None
```

Store the answers and rulings, for the user's view of the review and for the next reviewer.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:299-302` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:291-295` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates as soon as every session in it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:306-309` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:263-270` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself.

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:339-342` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have an agent that may only read go on with `task` in a worktree once its turn ended.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:89-96` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

Answer 401 to any other caller, and to everyone while there is no token file.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:99` · constant · ×0 files · ×0 uses

```python
router
```
