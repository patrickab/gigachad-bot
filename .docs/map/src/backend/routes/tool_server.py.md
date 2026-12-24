# `src/backend/routes/tool_server.py`

Internal API that gives agents' tools what only the backend has: secrets, widgets, plugins, thread settings and merging.

Agent threads run through genai-host, a separate service whose tool server offers them the app's own tools. When such a tool needs the user, stored data or a workspace action, genai-host calls these routes; they are not meant for people or browsers.

Consumes:
- genai-host's bearer token from its token file, the only accepted authentication
- Thread stores for secret requests, UI-only parts, tool status and configuration
- The owner's allow list of secrets that may be resolved by name
- The plugins of the projects a workspace folder belongs to, run by the plugin service
- Review, merge, hold, resume and worktree request of a thread's workspace, through `lib.thread_workspaces`

Provides:
- Secret requests that wait until the user answers, declines or the timeout passes
- A thread's configuration record, which genai-host reads before an engine call that can start the thread's agent process, such as a send or a command, except for a frozen thread
- The newest version of a widget page the thread showed, which an edit changes
- Review and merge of the calling agent's workspace, and holding or resuming a merge that is to follow, with refusals worded so the agent can act on them
- The agent's changelog entry and its plan for after the merge, passed on with the review
- Listing and calling the project's plugins for a thread

Invariants:
- The token check runs on every route; without a token file everything answers 401, and Tailnet identity never lets anyone in
- Only `/secrets/resolve` answers a secret's value; nothing here may log a body or put a value into an error message
- Creating a configuration record never overwrites one: it answers 409 and the existing record stays
- A secret handle resolves only together with its thread's id

Facts:
- A secret request holds its HTTP call open until settled, 10 minutes by default and at most an hour
- The two resolve bodies forbid extra keys, so a body naming both a secret and a handle is refused
- A status item sets or clears a stored line, while a notice is only relayed live and never stored
- The plain plugin list runs no plugin code; the list with actions starts each plugin's server
- A plugin whose actions cannot be listed appears with its error, and the other plugins are still listed
- Plugins are looked up from the workspace's main checkout, so a thread in a worktree gets its project's plugins
- UI-only parts are stored as sent: genai-host masks secrets in the output of background processes before, not in widget pages
- The review and merge calls answer once the job is started or scheduled; `lib.workspace_follow_ups` later gives the agent a review's result, the turn after the landing that followed it and a failed landing it can fix, while a direct merge that landed is told only to the user
- The changelog entry is stored only after the review or merge was accepted; a refused call drops it
- Only a review takes a plan for after the merge; the direct merge takes none and skips review and gates
- A merge called without a body still goes through
- A worktree request is refused with 409 unless the session is reading; a session without a workspace is told to make the change where it is

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/factory_cli.py`](../../lib/factory_cli.py.md)
- [`src/lib/genai_host.py`](../../lib/genai_host.py.md)
- [`src/lib/git.py`](../../lib/git.py.md)
- [`src/lib/plugin_service.py`](../../lib/plugin_service.py.md)
- [`src/lib/plugins.py`](../../lib/plugins.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/secret_allow_list.py`](../../lib/secret_allow_list.py.md)
- [`src/lib/thread_configs.py`](../../lib/thread_configs.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)
- [`src/lib/thread_secrets.py`](../../lib/thread_secrets.py.md)
- [`src/lib/thread_tool_status.py`](../../lib/thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](../../lib/thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](../../lib/thread_workspaces.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:141-145` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:64` |
| [`NO_WORKTREE_NEEDED`](#interface-NO_WORKTREE_NEEDED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:71` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:154-159` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:323-326` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:342-346` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:349-350` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:108-112` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:102-105` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:115-116` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:98-99` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:93-95` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:87-90` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, and how many the agent may start. | `src/backend/routes/tool_server.py:228-232` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:134-138` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart` but its `session` (the path names the thread). | `src/backend/routes/tool_server.py:162-166` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:129-131` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:65` |
| [`UiOnlyPartBody`](#interface-UiOnlyPartBody) | class | ×0 | ×0 | harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread). | `src/backend/routes/tool_server.py:119-126` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:148-151` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:66-70` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 | One version of a page `show_widget` shows. | `src/backend/routes/tool_server.py:186-191` |
| [`WorkspaceMergeBody`](#interface-WorkspaceMergeBody) | class | ×0 | ×0 | The agent's changelog entry of the work, empty when it wrote none. | `src/backend/routes/tool_server.py:216-219` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:329-335` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:338-339` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:222-225` |
| [`WorktreeRequestBody`](#interface-WorktreeRequestBody) | class | ×0 | ×0 | What the user wants changed, as the plan the agent goes on with. | `src/backend/routes/tool_server.py:268-271` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The same with each plugin's actions, which starts their servers. | `src/backend/routes/tool_server.py:371-383` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use; runs none of their code. | `src/backend/routes/tool_server.py:363-367` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:301-303` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 | The thread's role and deviations; 404 when it has no record. | `src/backend/routes/tool_server.py:282-287` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The widget's newest version, which an edit changes; 404 when the thread has no such widget. | `src/backend/routes/tool_server.py:195-200` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:387-394` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of an allow-listed name, or of an answered request's handle of that thread. | `src/backend/routes/tool_server.py:307-320` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Open a request in the thread's secrets card and answer once it settles or times out (then declined). | `src/backend/routes/tool_server.py:170-175` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:291-297` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either. | `src/backend/routes/tool_server.py:204-213` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`. | `src/backend/routes/tool_server.py:179-183` |
| [`post_workspace_hold`](#interface-post_workspace_hold) | function | ×0 | ×0 | Hold the merge that is to follow by itself, since the user objects to it. | `src/backend/routes/tool_server.py:255-258` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle. | `src/backend/routes/tool_server.py:247-251` |
| [`post_workspace_resume`](#interface-post_workspace_resume) | function | ×0 | ×0 | Let the held merge follow the running review again, since the user wants it after all. | `src/backend/routes/tool_server.py:262-265` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start the review; its result reaches the agent and the merge follows by themselves (`lib.workspace_follow_ups`). | `src/backend/routes/tool_server.py:236-243` |
| [`post_worktree_request`](#interface-post_worktree_request) | function | ×0 | ×0 | Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files. | `src/backend/routes/tool_server.py:275-278` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | 401 unless the request carries genai-host's full bearer token; without a token file nobody is let in. | `src/backend/routes/tool_server.py:74-81` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:84` |

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:141-145` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:64` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-NO_WORKTREE_NEEDED"></a>

**`NO_WORKTREE_NEEDED`** · `src/backend/routes/tool_server.py:71` · constant · ×0 files · ×0 uses

```python
NO_WORKTREE_NEEDED
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:154-159` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:323-326` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:342-346` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:349-350` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:108-112` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:102-105` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:115-116` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:98-99` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:93-95` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:87-90` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:228-232` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, and how many the agent may start.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:134-138` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:162-166` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart` but its `session` (the path names the thread).

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:129-131` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:65` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UiOnlyPartBody"></a>

**`UiOnlyPartBody`** · `src/backend/routes/tool_server.py:119-126` · class · ×0 files · ×0 uses

```python
class UiOnlyPartBody(ContractModel)
```

harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread).

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:148-151` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:66-70` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:186-191` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

One version of a page `show_widget` shows.

<a id="interface-WorkspaceMergeBody"></a>

**`WorkspaceMergeBody`** · `src/backend/routes/tool_server.py:216-219` · class · ×0 files · ×0 uses

```python
class WorkspaceMergeBody(ContractModel)
```

The agent's changelog entry of the work, empty when it wrote none.

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:329-335` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:338-339` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:222-225` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(WorkspaceMergeBody)
```

<a id="interface-WorktreeRequestBody"></a>

**`WorktreeRequestBody`** · `src/backend/routes/tool_server.py:268-271` · class · ×0 files · ×0 uses

```python
class WorktreeRequestBody(ContractModel)
```

What the user wants changed, as the plan the agent goes on with.

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:371-383` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The same with each plugin's actions, which starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:363-367` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use; runs none of their code.

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:301-303` · function · ×0 files · ×0 uses

```python
async def get_secret_names() -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:282-287` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

The thread's role and deviations; 404 when it has no record.

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:195-200` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The widget's newest version, which an edit changes; 404 when the thread has no such widget.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:387-394` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:307-320` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret
```

The value of an allow-listed name, or of an answered request's handle of that thread.

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:170-175` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Open a request in the thread's secrets card and answer once it settles or times out (then declined).

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:291-297` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:204-213` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:179-183` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None
```

Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`.

<a id="interface-post_workspace_hold"></a>

**`post_workspace_hold`** · `src/backend/routes/tool_server.py:255-258` · function · ×0 files · ×0 uses

```python
async def post_workspace_hold(thread_id: str) -> None
```

Hold the merge that is to follow by itself, since the user objects to it.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:247-251` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None
```

Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle.

<a id="interface-post_workspace_resume"></a>

**`post_workspace_resume`** · `src/backend/routes/tool_server.py:262-265` · function · ×0 files · ×0 uses

```python
async def post_workspace_resume(thread_id: str) -> None
```

Let the held merge follow the running review again, since the user wants it after all.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:236-243` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start the review; its result reaches the agent and the merge follows by themselves (`lib.workspace_follow_ups`).

<a id="interface-post_worktree_request"></a>

**`post_worktree_request`** · `src/backend/routes/tool_server.py:275-278` · function · ×0 files · ×0 uses

```python
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None
```

Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files.

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:74-81` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

401 unless the request carries genai-host's full bearer token; without a token file nobody is let in.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:84` · constant · ×0 files · ×0 uses

```python
router
```
