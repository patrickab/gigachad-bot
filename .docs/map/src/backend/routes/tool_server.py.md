# `src/backend/routes/tool_server.py`

Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins.

Agent threads run through genai-host, a separate service whose tool server offers them the app's own tools. When such a tool needs the user, stored data, a sandbox or a workspace action, genai-host calls these routes. They are not meant for people or browsers.

Consumes:
- genai-host's bearer token from its token file, the only accepted authentication
- Thread stores for secret requests, UI-only parts, tool status, configuration and scheduled tasks
- The owner's allow list of secrets, and the vaults that hold secrets and passkeys
- The plugins of the projects a workspace folder belongs to, run by the plugin service
- `lib.threads.thread_workspaces` for review, fix report, merge, hold, resume and worktree request, and `lib.previews.workspace_preview` for opening the preview
- Child sessions of a thread, the plot sandbox and renderer, machine reservations and `lib.machine_sync`'s Claude accounts and API keys

Provides:
- Secret requests that wait until the user answers, declines or the timeout passes
- Passkeys for agents: use one once the user approved or always allows it, ask to create one, store a created one
- A thread's configuration record
- The newest version of a widget the thread showed
- Review and merge of the calling agent's workspace, with refusals worded so the agent can act on them; a review is refused with 409 while the user has to decide on a disputed finding
- Storing the agent's answers to a review's findings by their ids, with the user's rulings on them
- Starting the thread's app preview when the opened address is its own, on a new copy of the development data on request; answers an error or the preview's data notice
- Listing and calling the project's plugins for a thread
- Starting, listing and messaging a thread's child sessions
- Plot figures and their images, scheduled tasks of the thread's owner, a reserved machine for a job
- Adding a Claude subscription login, answering how a call at Claude's limit goes on, and recording spend on an API key

Invariants:
- The token check runs on every route; without a token file everything answers 401
- Answers of `/secrets/resolve`, `/secrets/passkeys/use` and `/claude-relief` can hold credentials; nothing here may log a body or put a value into an error message
- Creating a configuration record never overwrites one: it answers 409
- A secret handle resolves only together with its thread's id
- A created passkey is stored only when the user approved a new one for its site or a parent domain of it

Facts:
- `/claude-accounts` takes its body as an untyped object on purpose: FastAPI's validation errors quote the refused input
- Outside production `/claude-relief` answers an empty relief at once: no job watches the limit there
- A status item sets or clears a stored line, while a notice is only relayed live
- The plain plugin list runs no plugin code; the list with actions starts each plugin's server
- Plugins are looked up from the workspace's main checkout, so a thread in a worktree gets its project's plugins
- The changelog entry is stored only after the review or merge was accepted
- A scheduled task's folder inside a linked worktree is replaced by the same folder in the main checkout, since a worktree ends with its session
- Preview opening answers no error for a thread without an open worktree, unless fresh data was asked for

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
| [`AnsweredFinding`](#interface-AnsweredFinding) | class | ×0 | ×0 | What the agent made of the finding of this id, and what holds now or why not. | `src/backend/routes/tool_server.py:227-230` |
| [`CHILD_REFUSALS`](#interface-CHILD_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:664-668` |
| [`ChildMessage`](#interface-ChildMessage) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:677-678` |
| [`ChildStart`](#interface-ChildStart) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:671-674` |
| [`ClaudeCredit`](#interface-ClaudeCredit) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:717-718` |
| [`ClaudeSpend`](#interface-ClaudeSpend) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:727-732` |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:145-149` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:77` |
| [`FixReportBody`](#interface-FixReportBody) | class | ×0 | ×0 | What the agent made of its latest review's findings, and what the user decided on them. | `src/backend/routes/tool_server.py:259-264` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:85` |
| [`NewPasskeyBody`](#interface-NewPasskeyBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:406-409` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:158-163` |
| [`PasskeyAnswer`](#interface-PasskeyAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:401-403` |
| [`PasskeyRequestBody`](#interface-PasskeyRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:393-398` |
| [`PlotImage`](#interface-PlotImage) | class | ×0 | ×0 | A PNG in base64, and a sentence on each thing a reader could not read in it. | `src/backend/routes/tool_server.py:545-549` |
| [`PlotImageRequest`](#interface-PlotImageRequest) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:541-542` |
| [`PlotScript`](#interface-PlotScript) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:530-531` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:457-460` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:475-479` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:482-483` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:76` |
| [`PreviewOpenBody`](#interface-PreviewOpenBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:298-300` |
| [`PreviewOpened`](#interface-PreviewOpened) | class | ×0 | ×0 | How opening the address went. | `src/backend/routes/tool_server.py:303-312` |
| [`RequestedSchedule`](#interface-RequestedSchedule) | class | ×0 | ×0 | A `Schedule` whose timezone may be left out for the one the task has. | `src/backend/routes/tool_server.py:566-576` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:122-126` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:116-119` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:129-130` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:112-113` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:107-109` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:101-104` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, of the `limit` the agent may start until then. | `src/backend/routes/tool_server.py:241-245` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:138-142` |
| [`TaskRequest`](#interface-TaskRequest) | class | ×0 | ×0 | A new task or a change of one, in which a field left out stays as it is. | `src/backend/routes/tool_server.py:579-591` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart`, of which `session` is ignored. | `src/backend/routes/tool_server.py:166-170` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:133-135` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:78` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:152-155` |
| [`UserRuling`](#interface-UserRuling) | class | ×0 | ×0 | What the user decided on the finding of this id: whether it has to be fixed, and why. | `src/backend/routes/tool_server.py:233-238` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:79-84` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:189-192` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:217-218` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:463-468` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:471-472` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:221-224` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:329-330` |
| [`get_children`](#interface-get_children) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:682-683` |
| [`get_claude_credit`](#interface-get_claude_credit) | function | ×0 | ×0 | Whether a call that reached the limit would get an API key now. | `src/backend/routes/tool_server.py:722-724` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The plugins a thread in *workspace* can use with their actions, for which it starts their servers. | `src/backend/routes/tool_server.py:504-516` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use, without their actions; runs none of their code. | `src/backend/routes/tool_server.py:496-500` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:621-622` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:359-363` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:341-345` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The newest version of a page the thread's agent showed. | `src/backend/routes/tool_server.py:196-201` |
| [`post_child`](#interface-post_child) | function | ×0 | ×0 | Start a child session of the thread; its thread id. | `src/backend/routes/tool_server.py:687-690` |
| [`post_child_message`](#interface-post_child_message) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:694-696` |
| [`post_claude_account`](#interface-post_claude_account) | function | ×0 | ×0 | Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`. | `src/backend/routes/tool_server.py:700-705` |
| [`post_claude_relief`](#interface-post_claude_relief) | function | ×0 | ×0 | How a call that reached the limit of Pi's Claude login goes on; may hold an API key. | `src/backend/routes/tool_server.py:709-714` |
| [`post_claude_spend`](#interface-post_claude_spend) | function | ×0 | ×0 | Record what a call on an API key cost. | `src/backend/routes/tool_server.py:736-742` |
| [`post_new_passkey`](#interface-post_new_passkey) | function | ×0 | ×0 | Store a registered passkey in the vault the user chose and let agents use it as they approved. | `src/backend/routes/tool_server.py:441-454` |
| [`post_open_preview`](#interface-post_open_preview) | function | ×0 | ×0 | Start the thread's app preview when the address is its own, and answer once it is reachable. | `src/backend/routes/tool_server.py:316-326` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | The Plotly figure the script draws. | `src/backend/routes/tool_server.py:535-538` |
| [`post_plot_image`](#interface-post_plot_image) | function | ×0 | ×0 | The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here. | `src/backend/routes/tool_server.py:553-557` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:520-527` |
| [`post_request_passkey`](#interface-post_request_passkey) | function | ×0 | ×0 | Ask the user whether the agent may register a passkey of its own with the page's site. | `src/backend/routes/tool_server.py:432-437` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of a secret on the owner's allow list, or of the thread's answered request. | `src/backend/routes/tool_server.py:367-380` |
| [`post_runner`](#interface-post_runner) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:561-563` |
| [`post_scheduled_task`](#interface-post_scheduled_task) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:626-634` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Ask the user for a secret and answer once the request is settled or timed out. | `src/backend/routes/tool_server.py:174-179` |
| [`post_task_change`](#interface-post_task_change) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:638-654` |
| [`post_task_deletion`](#interface-post_task_deletion) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:658-661` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Store the configuration of a thread that has none; 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:349-355` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or show its notice once. | `src/backend/routes/tool_server.py:205-214` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Show the user a tool call's output in the thread: harness-bridge's `UiOnlyPart`, its `session` and `role` ignored. | `src/backend/routes/tool_server.py:183-186` |
| [`post_use_passkey`](#interface-post_use_passkey) | function | ×0 | ×0 | The passkey for a page on `host`, once the user approved unless they always allow it; 404 without one. | `src/backend/routes/tool_server.py:413-428` |
| [`post_workspace_fixes`](#interface-post_workspace_fixes) | function | ×0 | ×0 | Store the answers and rulings, for the user's view of the review and for the next reviewer. | `src/backend/routes/tool_server.py:268-273` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself. | `src/backend/routes/tool_server.py:285-288` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates as soon as every session in it is idle. | `src/backend/routes/tool_server.py:277-281` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again. | `src/backend/routes/tool_server.py:292-295` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself. | `src/backend/routes/tool_server.py:249-256` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have an agent that may only read go on with `task` in a worktree once its turn ended. | `src/backend/routes/tool_server.py:334-337` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | Answer 401 to any other caller, and to everyone while there is no token file. | `src/backend/routes/tool_server.py:88-95` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:98` |

<a id="interface-AnsweredFinding"></a>

**`AnsweredFinding`** · `src/backend/routes/tool_server.py:227-230` · class · ×0 files · ×0 uses

```python
class AnsweredFinding(FindingAnswer)
```

What the agent made of the finding of this id, and what holds now or why not.

<a id="interface-CHILD_REFUSALS"></a>

**`CHILD_REFUSALS`** · `src/backend/routes/tool_server.py:664-668` · constant · ×0 files · ×0 uses

```python
CHILD_REFUSALS
```

<a id="interface-ChildMessage"></a>

**`ChildMessage`** · `src/backend/routes/tool_server.py:677-678` · class · ×0 files · ×0 uses

```python
class ChildMessage(ContractModel)
```

<a id="interface-ChildStart"></a>

**`ChildStart`** · `src/backend/routes/tool_server.py:671-674` · class · ×0 files · ×0 uses

```python
class ChildStart(ContractModel)
```

<a id="interface-ClaudeCredit"></a>

**`ClaudeCredit`** · `src/backend/routes/tool_server.py:717-718` · class · ×0 files · ×0 uses

```python
class ClaudeCredit(BaseModel)
```

<a id="interface-ClaudeSpend"></a>

**`ClaudeSpend`** · `src/backend/routes/tool_server.py:727-732` · class · ×0 files · ×0 uses

```python
class ClaudeSpend(BaseModel)
```

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:145-149` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:77` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-FixReportBody"></a>

**`FixReportBody`** · `src/backend/routes/tool_server.py:259-264` · class · ×0 files · ×0 uses

```python
class FixReportBody(ContractModel)
```

What the agent made of its latest review's findings, and what the user decided on them.

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:85` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NewPasskeyBody"></a>

**`NewPasskeyBody`** · `src/backend/routes/tool_server.py:406-409` · class · ×0 files · ×0 uses

```python
class NewPasskeyBody(ContractModel)
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:158-163` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PasskeyAnswer"></a>

**`PasskeyAnswer`** · `src/backend/routes/tool_server.py:401-403` · class · ×0 files · ×0 uses

```python
class PasskeyAnswer(ContractModel)
```

<a id="interface-PasskeyRequestBody"></a>

**`PasskeyRequestBody`** · `src/backend/routes/tool_server.py:393-398` · class · ×0 files · ×0 uses

```python
class PasskeyRequestBody(ContractModel)
```

<a id="interface-PlotImage"></a>

**`PlotImage`** · `src/backend/routes/tool_server.py:545-549` · class · ×0 files · ×0 uses

```python
class PlotImage(ContractModel)
```

A PNG in base64, and a sentence on each thing a reader could not read in it.

<a id="interface-PlotImageRequest"></a>

**`PlotImageRequest`** · `src/backend/routes/tool_server.py:541-542` · class · ×0 files · ×0 uses

```python
class PlotImageRequest(ContractModel)
```

<a id="interface-PlotScript"></a>

**`PlotScript`** · `src/backend/routes/tool_server.py:530-531` · class · ×0 files · ×0 uses

```python
class PlotScript(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:457-460` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:475-479` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:482-483` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/tool_server.py:76` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-PreviewOpenBody"></a>

**`PreviewOpenBody`** · `src/backend/routes/tool_server.py:298-300` · class · ×0 files · ×0 uses

```python
class PreviewOpenBody(ContractModel)
```

<a id="interface-PreviewOpened"></a>

**`PreviewOpened`** · `src/backend/routes/tool_server.py:303-312` · class · ×0 files · ×0 uses

```python
class PreviewOpened(ContractModel)
```

How opening the address went.

- `error`: why the preview does not answer, or with `fresh_data` why no new copy was made; null otherwise, also
  when no preview has the address
- `notice`: the data notice of a preview that answers at the address

<a id="interface-RequestedSchedule"></a>

**`RequestedSchedule`** · `src/backend/routes/tool_server.py:566-576` · class · ×0 files · ×0 uses

```python
class RequestedSchedule(ContractModel)
```

A `Schedule` whose timezone may be left out for the one the task has.

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:122-126` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:116-119` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:129-130` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:112-113` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:107-109` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:101-104` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:241-245` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, of the `limit` the agent may start until then.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:138-142` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-TaskRequest"></a>

**`TaskRequest`** · `src/backend/routes/tool_server.py:579-591` · class · ×0 files · ×0 uses

```python
class TaskRequest(ContractModel)
```

A new task or a change of one, in which a field left out stays as it is.

Runs go to the calling session or to new ones in `cwd`, by default the task's folder, for a new task the session's
repository.

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:166-170` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart`, of which `session` is ignored.

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:133-135` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:78` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:152-155` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-UserRuling"></a>

**`UserRuling`** · `src/backend/routes/tool_server.py:233-238` · class · ×0 files · ×0 uses

```python
class UserRuling(ContractModel)
```

What the user decided on the finding of this id: whether it has to be fixed, and why.

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:79-84` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:189-192` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:217-218` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:463-468` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:471-472` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:221-224` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:329-330` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

<a id="interface-get_children"></a>

**`get_children`** · `src/backend/routes/tool_server.py:682-683` · function · ×0 files · ×0 uses

```python
async def get_children(thread_id: str) -> list[ChildSession]
```

<a id="interface-get_claude_credit"></a>

**`get_claude_credit`** · `src/backend/routes/tool_server.py:722-724` · function · ×0 files · ×0 uses

```python
def get_claude_credit() -> ClaudeCredit
```

Whether a call that reached the limit would get an API key now.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:504-516` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use with their actions, for which it starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:496-500` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use, without their actions; runs none of their code.

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/tool_server.py:621-622` · function · ×0 files · ×0 uses

```python
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]
```

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:359-363` · function · ×0 files · ×0 uses

```python
async def get_secret_names(pool: Pool) -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:341-345` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:196-201` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The newest version of a page the thread's agent showed.

<a id="interface-post_child"></a>

**`post_child`** · `src/backend/routes/tool_server.py:687-690` · function · ×0 files · ×0 uses

```python
async def post_child(thread_id: str, body: ChildStart) -> str
```

Start a child session of the thread; its thread id.

<a id="interface-post_child_message"></a>

**`post_child_message`** · `src/backend/routes/tool_server.py:694-696` · function · ×0 files · ×0 uses

```python
async def post_child_message(thread_id: str, child_id: str, body: ChildMessage) -> None
```

<a id="interface-post_claude_account"></a>

**`post_claude_account`** · `src/backend/routes/tool_server.py:700-705` · function · ×0 files · ×0 uses

```python
def post_claude_account(body: Annotated[object, Body()] = None) -> None
```

Add a further Claude subscription: `{login}`, a credential as in Pi's `auth.json`.

<a id="interface-post_claude_relief"></a>

**`post_claude_relief`** · `src/backend/routes/tool_server.py:709-714` · function · ×0 files · ×0 uses

```python
async def post_claude_relief(response: Response) -> claude_accounts.Relief
```

How a call that reached the limit of Pi's Claude login goes on; may hold an API key.

<a id="interface-post_claude_spend"></a>

**`post_claude_spend`** · `src/backend/routes/tool_server.py:736-742` · function · ×0 files · ×0 uses

```python
def post_claude_spend(body: ClaudeSpend) -> None
```

Record what a call on an API key cost.

<a id="interface-post_new_passkey"></a>

**`post_new_passkey`** · `src/backend/routes/tool_server.py:441-454` · function · ×0 files · ×0 uses

```python
def post_new_passkey(body: NewPasskeyBody, secrets: Secrets, pool: Pool) -> None
```

Store a registered passkey in the vault the user chose and let agents use it as they approved.

<a id="interface-post_open_preview"></a>

**`post_open_preview`** · `src/backend/routes/tool_server.py:316-326` · function · ×0 files · ×0 uses

```python
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened
```

Start the thread's app preview when the address is its own, and answer once it is reachable.

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/tool_server.py:535-538` · function · ×0 files · ×0 uses

```python
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]
```

The Plotly figure the script draws.

<a id="interface-post_plot_image"></a>

**`post_plot_image`** · `src/backend/routes/tool_server.py:553-557` · function · ×0 files · ×0 uses

```python
async def post_plot_image(body: PlotImageRequest) -> PlotImage
```

The figure as an image; 422 when Plotly fails on it, 503 when no image can be drawn here.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:520-527` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_request_passkey"></a>

**`post_request_passkey`** · `src/backend/routes/tool_server.py:432-437` · function · ×0 files · ×0 uses

```python
async def post_request_passkey(body: PasskeyRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Ask the user whether the agent may register a passkey of its own with the page's site.

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:367-380` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets, pool: Pool) -> ResolvedSecret
```

The value of a secret on the owner's allow list, or of the thread's answered request.

<a id="interface-post_runner"></a>

**`post_runner`** · `src/backend/routes/tool_server.py:561-563` · function · ×0 files · ×0 uses

```python
async def post_runner(body: RunnerRequest) -> Runner
```

<a id="interface-post_scheduled_task"></a>

**`post_scheduled_task`** · `src/backend/routes/tool_server.py:626-634` · function · ×0 files · ×0 uses

```python
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:174-179` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Ask the user for a secret and answer once the request is settled or timed out.

<a id="interface-post_task_change"></a>

**`post_task_change`** · `src/backend/routes/tool_server.py:638-654` · function · ×0 files · ×0 uses

```python
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask
```

<a id="interface-post_task_deletion"></a>

**`post_task_deletion`** · `src/backend/routes/tool_server.py:658-661` · function · ×0 files · ×0 uses

```python
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None
```

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:349-355` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Store the configuration of a thread that has none; 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:205-214` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or show its notice once.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:183-186` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, part: UiPart, ui_parts: UiParts) -> None
```

Show the user a tool call's output in the thread: harness-bridge's `UiOnlyPart`, its `session` and `role` ignored.

<a id="interface-post_use_passkey"></a>

**`post_use_passkey`** · `src/backend/routes/tool_server.py:413-428` · function · ×0 files · ×0 uses

```python
async def post_use_passkey(body: PasskeyRequestBody, secrets: Secrets, pool: Pool) -> PasskeyAnswer
```

The passkey for a page on `host`, once the user approved unless they always allow it; 404 without one.

<a id="interface-post_workspace_fixes"></a>

**`post_workspace_fixes`** · `src/backend/routes/tool_server.py:268-273` · function · ×0 files · ×0 uses

```python
async def post_workspace_fixes(thread_id: str, body: FixReportBody) -> None
```

Store the answers and rulings, for the user's view of the review and for the next reviewer.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:285-288` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:277-281` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates as soon as every session in it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:292-295` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:249-256` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start a review of the thread's workspace; the agent gets its result, and the merge follows by itself.

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:334-337` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have an agent that may only read go on with `task` in a worktree once its turn ended.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:88-95` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

Answer 401 to any other caller, and to everyone while there is no token file.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:98` · constant · ×0 files · ×0 uses

```python
router
```
