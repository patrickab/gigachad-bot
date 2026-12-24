# `src/backend/routes/tool_server.py`

Internal routes pi-host calls: secret requests, allow-listed secrets, UI parts, status items, thread config records.

Authenticated only by pi-host's bearer token. Secret names and values come from the global allow list (lib.secret_allow_list) and per-thread requests (lib.thread_secrets). pi-host reads each thread's config record here before every turn and creates one only to adopt a thread that has none (contract thread-config).

Consumes:
- pi-host bearer token
- lib.secret_allow_list
- lib.thread_secrets, lib.thread_ui_parts, lib.thread_tool_status and lib.thread_configs through deps.py's Secrets, UiParts, ToolStatus and Configs dependencies

Provides:
- /api/internal/tools/secrets/names, /secrets/resolve, secret requests, ui parts, thread items
- GET /threads/{id}/config: {role, deviations}; 404 without a record
- POST /threads/{id}/config {role, deviations}: 201 creates; 409 when a record exists (never overwritten); 404 for an unregistered thread; 422 for unknown deviation keys or a bad role name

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
| [`CommandAction`](#interface-CommandAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:124-128` |
| [`DEFAULT_REQUEST_TIMEOUT_SECONDS`](#interface-DEFAULT_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:47` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:48` |
| [`NoticeItem`](#interface-NoticeItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:137-142` |
| [`PluginAction`](#interface-PluginAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:267-270` |
| [`PluginCall`](#interface-PluginCall) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:286-290` |
| [`PluginCallResult`](#interface-PluginCallResult) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:293-294` |
| [`ResolveByHandle`](#interface-ResolveByHandle) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:91-95` |
| [`ResolveByName`](#interface-ResolveByName) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:85-88` |
| [`ResolvedSecret`](#interface-ResolvedSecret) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:98-99` |
| [`SecretNames`](#interface-SecretNames) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:81-82` |
| [`SecretRequestAnswer`](#interface-SecretRequestAnswer) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:76-78` |
| [`SecretRequestBody`](#interface-SecretRequestBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:70-73` |
| [`StartedReview`](#interface-StartedReview) | class | ×0 | ×0 | The review's number since the user last had a say, and how many the agent may start. | `src/backend/routes/tool_server.py:203-207` |
| [`StatusItem`](#interface-StatusItem) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:117-121` |
| [`ThreadItemBody`](#interface-ThreadItemBody) | class | ×0 | ×0 | harness-bridge's `ThreadItemPart` but its `session` (the path names the thread). | `src/backend/routes/tool_server.py:145-149` |
| [`ToolServerOrigin`](#interface-ToolServerOrigin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:112-114` |
| [`UNAUTHORIZED`](#interface-UNAUTHORIZED) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:49` |
| [`UiOnlyPartBody`](#interface-UiOnlyPartBody) | class | ×0 | ×0 | harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread). | `src/backend/routes/tool_server.py:102-109` |
| [`UrlAction`](#interface-UrlAction) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:131-134` |
| [`WORKSPACE_REFUSALS`](#interface-WORKSPACE_REFUSALS) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:50-54` |
| [`WidgetView`](#interface-WidgetView) | class | ×0 | ×0 | One version of a page `show_widget` shows. | `src/backend/routes/tool_server.py:169-174` |
| [`WorkspacePlugin`](#interface-WorkspacePlugin) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:273-279` |
| [`WorkspacePlugins`](#interface-WorkspacePlugins) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:282-283` |
| [`WorkspaceReviewBody`](#interface-WorkspaceReviewBody) | class | ×0 | ×0 |  | `src/backend/routes/tool_server.py:199-200` |
| [`get_plugin_actions`](#interface-get_plugin_actions) | function | ×0 | ×0 | The same with each plugin's actions, which starts their servers. | `src/backend/routes/tool_server.py:315-327` |
| [`get_plugins`](#interface-get_plugins) | function | ×0 | ×0 | The plugins a thread in *workspace* can use; runs none of their code. | `src/backend/routes/tool_server.py:307-311` |
| [`get_secret_names`](#interface-get_secret_names) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:245-247` |
| [`get_thread_config`](#interface-get_thread_config) | function | ×0 | ×0 | The thread's role and deviations; 404 when it has no record. | `src/backend/routes/tool_server.py:226-231` |
| [`get_widget`](#interface-get_widget) | function | ×0 | ×0 | The widget's newest version, which an edit changes; 404 when the thread has no such widget. | `src/backend/routes/tool_server.py:178-183` |
| [`post_plugin_call`](#interface-post_plugin_call) | function | ×0 | ×0 |  | `src/backend/routes/tool_server.py:331-338` |
| [`post_resolve`](#interface-post_resolve) | function | ×0 | ×0 | The value of an allow-listed name, or of an answered request's handle of that thread. | `src/backend/routes/tool_server.py:251-264` |
| [`post_secret_request`](#interface-post_secret_request) | function | ×0 | ×0 | Open a request in the thread's secrets card and answer once it settles or times out (then declined). | `src/backend/routes/tool_server.py:153-158` |
| [`post_thread_config`](#interface-post_thread_config) | function | ×0 | ×0 | Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged. | `src/backend/routes/tool_server.py:235-241` |
| [`post_thread_item`](#interface-post_thread_item) | function | ×0 | ×0 | Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either. | `src/backend/routes/tool_server.py:187-196` |
| [`post_ui_part`](#interface-post_ui_part) | function | ×0 | ×0 | Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`. | `src/backend/routes/tool_server.py:162-166` |
| [`post_workspace_merge`](#interface-post_workspace_merge) | function | ×0 | ×0 | Merge the workspace without review and gates once the agent's running turn ended. | `src/backend/routes/tool_server.py:219-222` |
| [`post_workspace_review`](#interface-post_workspace_review) | function | ×0 | ×0 | Start the review; its result reaches the agent and the merge follows by themselves (`lib.workspace_follow_ups`). | `src/backend/routes/tool_server.py:211-215` |
| [`require_genai_host_token`](#interface-require_genai_host_token) | function | ×0 | ×0 | 401 unless the request carries genai-host's full bearer token; without a token file nobody is let in. | `src/backend/routes/tool_server.py:57-64` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/tool_server.py:67` |

<a id="interface-CommandAction"></a>

**`CommandAction`** · `src/backend/routes/tool_server.py:124-128` · class · ×0 files · ×0 uses

```python
class CommandAction(ContractModel)
```

<a id="interface-DEFAULT_REQUEST_TIMEOUT_SECONDS"></a>

**`DEFAULT_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:47` · constant · ×0 files · ×0 uses

```python
DEFAULT_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-MAX_REQUEST_TIMEOUT_SECONDS"></a>

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/backend/routes/tool_server.py:48` · constant · ×0 files · ×0 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-NoticeItem"></a>

**`NoticeItem`** · `src/backend/routes/tool_server.py:137-142` · class · ×0 files · ×0 uses

```python
class NoticeItem(ContractModel)
```

<a id="interface-PluginAction"></a>

**`PluginAction`** · `src/backend/routes/tool_server.py:267-270` · class · ×0 files · ×0 uses

```python
class PluginAction(ContractModel)
```

<a id="interface-PluginCall"></a>

**`PluginCall`** · `src/backend/routes/tool_server.py:286-290` · class · ×0 files · ×0 uses

```python
class PluginCall(ContractModel)
```

<a id="interface-PluginCallResult"></a>

**`PluginCallResult`** · `src/backend/routes/tool_server.py:293-294` · class · ×0 files · ×0 uses

```python
class PluginCallResult(ContractModel)
```

<a id="interface-ResolveByHandle"></a>

**`ResolveByHandle`** · `src/backend/routes/tool_server.py:91-95` · class · ×0 files · ×0 uses

```python
class ResolveByHandle(ContractModel)
```

<a id="interface-ResolveByName"></a>

**`ResolveByName`** · `src/backend/routes/tool_server.py:85-88` · class · ×0 files · ×0 uses

```python
class ResolveByName(ContractModel)
```

<a id="interface-ResolvedSecret"></a>

**`ResolvedSecret`** · `src/backend/routes/tool_server.py:98-99` · class · ×0 files · ×0 uses

```python
class ResolvedSecret(ContractModel)
```

<a id="interface-SecretNames"></a>

**`SecretNames`** · `src/backend/routes/tool_server.py:81-82` · class · ×0 files · ×0 uses

```python
class SecretNames(ContractModel)
```

<a id="interface-SecretRequestAnswer"></a>

**`SecretRequestAnswer`** · `src/backend/routes/tool_server.py:76-78` · class · ×0 files · ×0 uses

```python
class SecretRequestAnswer(ContractModel)
```

<a id="interface-SecretRequestBody"></a>

**`SecretRequestBody`** · `src/backend/routes/tool_server.py:70-73` · class · ×0 files · ×0 uses

```python
class SecretRequestBody(ContractModel)
```

<a id="interface-StartedReview"></a>

**`StartedReview`** · `src/backend/routes/tool_server.py:203-207` · class · ×0 files · ×0 uses

```python
class StartedReview(ContractModel)
```

The review's number since the user last had a say, and how many the agent may start.

<a id="interface-StatusItem"></a>

**`StatusItem`** · `src/backend/routes/tool_server.py:117-121` · class · ×0 files · ×0 uses

```python
class StatusItem(ContractModel)
```

<a id="interface-ThreadItemBody"></a>

**`ThreadItemBody`** · `src/backend/routes/tool_server.py:145-149` · class · ×0 files · ×0 uses

```python
class ThreadItemBody(ContractModel)
```

harness-bridge's `ThreadItemPart` but its `session` (the path names the thread).

<a id="interface-ToolServerOrigin"></a>

**`ToolServerOrigin`** · `src/backend/routes/tool_server.py:112-114` · class · ×0 files · ×0 uses

```python
class ToolServerOrigin(ContractModel)
```

<a id="interface-UNAUTHORIZED"></a>

**`UNAUTHORIZED`** · `src/backend/routes/tool_server.py:49` · constant · ×0 files · ×0 uses

```python
UNAUTHORIZED
```

<a id="interface-UiOnlyPartBody"></a>

**`UiOnlyPartBody`** · `src/backend/routes/tool_server.py:102-109` · class · ×0 files · ×0 uses

```python
class UiOnlyPartBody(ContractModel)
```

harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread).

<a id="interface-UrlAction"></a>

**`UrlAction`** · `src/backend/routes/tool_server.py:131-134` · class · ×0 files · ×0 uses

```python
class UrlAction(ContractModel)
```

<a id="interface-WORKSPACE_REFUSALS"></a>

**`WORKSPACE_REFUSALS`** · `src/backend/routes/tool_server.py:50-54` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REFUSALS
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `src/backend/routes/tool_server.py:169-174` · class · ×0 files · ×0 uses

```python
class WidgetView(ContractModel)
```

One version of a page `show_widget` shows.

<a id="interface-WorkspacePlugin"></a>

**`WorkspacePlugin`** · `src/backend/routes/tool_server.py:273-279` · class · ×0 files · ×0 uses

```python
class WorkspacePlugin(ContractModel)
```

<a id="interface-WorkspacePlugins"></a>

**`WorkspacePlugins`** · `src/backend/routes/tool_server.py:282-283` · class · ×0 files · ×0 uses

```python
class WorkspacePlugins(ContractModel)
```

<a id="interface-WorkspaceReviewBody"></a>

**`WorkspaceReviewBody`** · `src/backend/routes/tool_server.py:199-200` · class · ×0 files · ×0 uses

```python
class WorkspaceReviewBody(ContractModel)
```

<a id="interface-get_plugin_actions"></a>

**`get_plugin_actions`** · `src/backend/routes/tool_server.py:315-327` · function · ×0 files · ×0 uses

```python
async def get_plugin_actions(workspace: str) -> WorkspacePlugins
```

The same with each plugin's actions, which starts their servers.

<a id="interface-get_plugins"></a>

**`get_plugins`** · `src/backend/routes/tool_server.py:307-311` · function · ×0 files · ×0 uses

```python
def get_plugins(workspace: str) -> WorkspacePlugins
```

The plugins a thread in *workspace* can use; runs none of their code.

<a id="interface-get_secret_names"></a>

**`get_secret_names`** · `src/backend/routes/tool_server.py:245-247` · function · ×0 files · ×0 uses

```python
async def get_secret_names() -> SecretNames
```

<a id="interface-get_thread_config"></a>

**`get_thread_config`** · `src/backend/routes/tool_server.py:226-231` · function · ×0 files · ×0 uses

```python
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig
```

The thread's role and deviations; 404 when it has no record.

<a id="interface-get_widget"></a>

**`get_widget`** · `src/backend/routes/tool_server.py:178-183` · function · ×0 files · ×0 uses

```python
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView
```

The widget's newest version, which an edit changes; 404 when the thread has no such widget.

<a id="interface-post_plugin_call"></a>

**`post_plugin_call`** · `src/backend/routes/tool_server.py:331-338` · function · ×0 files · ×0 uses

```python
async def post_plugin_call(body: PluginCall) -> PluginCallResult
```

<a id="interface-post_resolve"></a>

**`post_resolve`** · `src/backend/routes/tool_server.py:251-264` · function · ×0 files · ×0 uses

```python
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret
```

The value of an allow-listed name, or of an answered request's handle of that thread.

<a id="interface-post_secret_request"></a>

**`post_secret_request`** · `src/backend/routes/tool_server.py:153-158` · function · ×0 files · ×0 uses

```python
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer
```

Open a request in the thread's secrets card and answer once it settles or times out (then declined).

<a id="interface-post_thread_config"></a>

**`post_thread_config`** · `src/backend/routes/tool_server.py:235-241` · function · ×0 files · ×0 uses

```python
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig
```

Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged.

<a id="interface-post_thread_item"></a>

**`post_thread_item`** · `src/backend/routes/tool_server.py:187-196` · function · ×0 files · ×0 uses

```python
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None
```

Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either.

<a id="interface-post_ui_part"></a>

**`post_ui_part`** · `src/backend/routes/tool_server.py:162-166` · function · ×0 files · ×0 uses

```python
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None
```

Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`.

<a id="interface-post_workspace_merge"></a>

**`post_workspace_merge`** · `src/backend/routes/tool_server.py:219-222` · function · ×0 files · ×0 uses

```python
async def post_workspace_merge(thread_id: str) -> None
```

Merge the workspace without review and gates once the agent's running turn ended.

<a id="interface-post_workspace_review"></a>

**`post_workspace_review`** · `src/backend/routes/tool_server.py:211-215` · function · ×0 files · ×0 uses

```python
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview
```

Start the review; its result reaches the agent and the merge follows by themselves (`lib.workspace_follow_ups`).

<a id="interface-require_genai_host_token"></a>

**`require_genai_host_token`** · `src/backend/routes/tool_server.py:57-64` · function · ×0 files · ×0 uses

```python
def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None
```

401 unless the request carries genai-host's full bearer token; without a token file nobody is let in.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/tool_server.py:67` · constant · ×0 files · ×0 uses

```python
router
```
