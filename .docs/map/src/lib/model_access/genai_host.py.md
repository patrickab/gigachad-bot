# `src/lib/model_access/genai_host.py`

The backend's HTTP client of genai-host: its address and token and its typed calls of genai-host's routes.

Consumes:
- genai-host's HTTP routes and the token file it writes on first start
- The answer models of `generated_models`, generated from genai-host's own answer schemas

Provides:
- One authenticated request function other modules reuse, the gateway URL, the bearer token for all of genai-host, and typed calls of genai-host's routes
- Typed answers validated against the generated models; a changed shape fails with the field's name
- `ask_cheap_model`: the cheap model's hand-over for one request in the shape of a named contract, as unchecked JSON text with the model and its cost

Facts:
- A change of a genai-host answer goes into genai-host's `answer-schemas.ts` and reaches the backend through `scripts/sync-factory-answers.sh`
- Unknown fields of an answer are dropped by the generated models
- `ask_cheap_model` waits 35 s, longer than genai-host's own limit of 30 s for the model

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/generated_models.py`](generated_models.py.md)

## Imported by

- [`src/backend/routes/library.py`](../../backend/routes/library.py.md)
- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/assistant/chat_tools.py`](../assistant/chat_tools.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/model_access/completions.py`](completions.py.md)
- [`src/lib/model_access/pi_models.py`](pi_models.py.md)
- [`src/lib/model_access/provider_usage.py`](provider_usage.py.md)
- [`src/lib/threads/engine.py`](../threads/engine.py.md)
- [`src/lib/threads/review_translations.py`](../threads/review_translations.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHEAP_ANSWER_SECONDS`](#interface-CHEAP_ANSWER_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:316` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:59` |
| [`GenaiHostBadResponse`](#interface-GenaiHostBadResponse) | class | ×0 | ×0 | genai-host answered with a shape this adapter does not know, the message names the field. | `src/lib/model_access/genai_host.py:83-84` |
| [`GenaiHostRejected`](#interface-GenaiHostRejected) | class | ×0 | ×0 | genai-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/model_access/genai_host.py:87-92` |
| [`GenaiHostUnavailable`](#interface-GenaiHostUnavailable) | class | ×0 | ×0 | genai-host does not answer, or its token file is missing (it never started). | `src/lib/model_access/genai_host.py:75-76` |
| [`GenaiHostUnreached`](#interface-GenaiHostUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect there. | `src/lib/model_access/genai_host.py:79-80` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:65` |
| [`LIBRARY_TIMEOUT_SECONDS`](#interface-LIBRARY_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:62` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:60` |
| [`add_library_connector`](#interface-add_library_connector) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:257-259` |
| [`answer_login_flow`](#interface-answer_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:226-228` |
| [`ask_cheap_model`](#interface-ask_cheap_model) | function | ×0 | ×0 | What the agent factory's cheap model hands over for *request*, for small chores that need no agent. | `src/lib/model_access/genai_host.py:319-325` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:95-96` |
| [`cancel_login_flow`](#interface-cancel_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:231-232` |
| [`dismiss_findings`](#interface-dismiss_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:412-414` |
| [`finding_details`](#interface-finding_details) | function | ×0 | ×0 | The details of *findings* in the order asked. | `src/lib/model_access/genai_host.py:406-409` |
| [`findings_panel`](#interface-findings_panel) | function | ×0 | ×0 | The Findings panel of *repository*, whose primary checkout is *directory*. | `src/lib/model_access/genai_host.py:383-399` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of genai-host's OpenAI-compatible completion gateway. | `src/lib/model_access/genai_host.py:99-101` |
| [`install_library_item`](#interface-install_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:252-254` |
| [`library_item`](#interface-library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:247-249` |
| [`library_items`](#interface-library_items) | function | ×0 | ×0 | One page of the store's items of *kind*. | `src/lib/model_access/genai_host.py:239-244` |
| [`list_logins`](#interface-list_logins) | function | ×0 | ×0 | Everything that can be signed in to, of one *kind* or all. | `src/lib/model_access/genai_host.py:212-215` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:64` |
| [`login_flow`](#interface-login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:222-223` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply *edits* as the user; a bad edit is answered in its result. | `src/lib/model_access/genai_host.py:310-312` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:305-307` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/model_access/genai_host.py:299-302` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | A socket that streams the thread's browser. | `src/lib/model_access/genai_host.py:426-432` |
| [`pick_preview_model`](#interface-pick_preview_model) | function | ×0 | ×0 | Let this preview's calls for the gateway id *model* run on it, which the user picked in a model menu. | `src/lib/model_access/genai_host.py:294-296` |
| [`preview_models`](#interface-preview_models) | function | ×0 | ×0 | The models of this preview, None outside one. | `src/lib/model_access/genai_host.py:284-291` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand genai-host the value answering the thread's secret request *request_id*. It is never logged. | `src/lib/model_access/genai_host.py:197-199` |
| [`remove_library_item`](#interface-remove_library_item) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:262-264` |
| [`renew_login`](#interface-renew_login) | function | ×0 | ×0 | Have Pi renew its login for *provider* unless it stays valid for *min_validity*. | `src/lib/model_access/genai_host.py:202-205` |
| [`reopen_findings`](#interface-reopen_findings) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:417-418` |
| [`request_headers`](#interface-request_headers) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:137-138` |
| [`running_terminal`](#interface-running_terminal) | function | ×0 | ×0 | Where the thread's running `terminal` processes can be attached to, None when none runs. | `src/lib/model_access/genai_host.py:267-270` |
| [`send_request`](#interface-send_request) | function | ×0 | ×0 | One authenticated request to any route. Failures and slow answers are logged. | `src/lib/model_access/genai_host.py:148-178` |
| [`sign_out`](#interface-sign_out) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:235-236` |
| [`start_findings_clean_up`](#interface-start_findings_clean_up) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:421-423` |
| [`start_login_flow`](#interface-start_login_flow) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:218-219` |
| [`subagent_report`](#interface-subagent_report) | function | ×0 | ×0 | The whole report of the thread's subagent; rejected with 404 when it has none. | `src/lib/model_access/genai_host.py:278-281` |
| [`subagents`](#interface-subagents) | function | ×0 | ×0 | The subagents the thread started, oldest first, ended ones included. | `src/lib/model_access/genai_host.py:273-275` |
| [`token`](#interface-token) | function | ×0 | ×0 | The bearer token for all of genai-host, `GenaiHostUnavailable` when it never started. | `src/lib/model_access/genai_host.py:110-124` |
| [`trace_headers`](#interface-trace_headers) | function | ×0 | ×0 | The header that hands genai-host the current trace, none outside an action. | `src/lib/model_access/genai_host.py:131-134` |
| [`zettelkasten_create_folder`](#interface-zettelkasten_create_folder) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:360-361` |
| [`zettelkasten_delete`](#interface-zettelkasten_delete) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:341-342` |
| [`zettelkasten_delete_folder`](#interface-zettelkasten_delete_folder) | function | ×0 | ×0 | Delete an empty folder. | `src/lib/model_access/genai_host.py:369-371` |
| [`zettelkasten_edit`](#interface-zettelkasten_edit) | function | ×0 | ×0 | Replace the file of the note *name*; a 409 when it no longer is *replaced*. | `src/lib/model_access/genai_host.py:345-347` |
| [`zettelkasten_folders`](#interface-zettelkasten_folders) | function | ×0 | ×0 | The names of all folders, the empty ones too. | `src/lib/model_access/genai_host.py:355-357` |
| [`zettelkasten_image`](#interface-zettelkasten_image) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:379-380` |
| [`zettelkasten_mark_read`](#interface-zettelkasten_mark_read) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:337-338` |
| [`zettelkasten_move`](#interface-zettelkasten_move) | function | ×0 | ×0 | Move the note *name* into *folder*, "" for unsorted. | `src/lib/model_access/genai_host.py:350-352` |
| [`zettelkasten_note`](#interface-zettelkasten_note) | function | ×0 | ×0 |  | `src/lib/model_access/genai_host.py:333-334` |
| [`zettelkasten_notes`](#interface-zettelkasten_notes) | function | ×0 | ×0 | The notes that match every regular expression in *query*, all of them for an empty one. | `src/lib/model_access/genai_host.py:328-330` |
| [`zettelkasten_rename_folder`](#interface-zettelkasten_rename_folder) | function | ×0 | ×0 | Rename *folder*; its notes keep their names. | `src/lib/model_access/genai_host.py:364-366` |
| [`zettelkasten_save_image`](#interface-zettelkasten_save_image) | function | ×0 | ×0 | Store the PNG *data* (base64) under the file name *name*. | `src/lib/model_access/genai_host.py:374-376` |

<a id="interface-CHEAP_ANSWER_SECONDS"></a>

**`CHEAP_ANSWER_SECONDS`** · `src/lib/model_access/genai_host.py:316` · constant · ×0 files · ×0 uses

```python
CHEAP_ANSWER_SECONDS
```

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/model_access/genai_host.py:59` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-GenaiHostBadResponse"></a>

**`GenaiHostBadResponse`** · `src/lib/model_access/genai_host.py:83-84` · class · ×0 files · ×0 uses

```python
class GenaiHostBadResponse(UpstreamContractError)
```

genai-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-GenaiHostRejected"></a>

**`GenaiHostRejected`** · `src/lib/model_access/genai_host.py:87-92` · class · ×0 files · ×0 uses

```python
class GenaiHostRejected(UpstreamRequestFailed)
```

genai-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-GenaiHostUnavailable"></a>

**`GenaiHostUnavailable`** · `src/lib/model_access/genai_host.py:75-76` · class · ×0 files · ×0 uses

```python
class GenaiHostUnavailable(UpstreamUnavailable)
```

genai-host does not answer, or its token file is missing (it never started).

<a id="interface-GenaiHostUnreached"></a>

**`GenaiHostUnreached`** · `src/lib/model_access/genai_host.py:79-80` · class · ×0 files · ×0 uses

```python
class GenaiHostUnreached(GenaiHostUnavailable)
```

The request never got to genai-host, so it had no effect there.

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/model_access/genai_host.py:65` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-LIBRARY_TIMEOUT_SECONDS"></a>

**`LIBRARY_TIMEOUT_SECONDS`** · `src/lib/model_access/genai_host.py:62` · constant · ×0 files · ×0 uses

```python
LIBRARY_TIMEOUT_SECONDS
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/model_access/genai_host.py:60` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-add_library_connector"></a>

**`add_library_connector`** · `src/lib/model_access/genai_host.py:257-259` · function · ×0 files · ×0 uses

```python
async def add_library_connector(url: str, name: str | None) -> StoreItemDetail
```

<a id="interface-answer_login_flow"></a>

**`answer_login_flow`** · `src/lib/model_access/genai_host.py:226-228` · function · ×0 files · ×0 uses

```python
async def answer_login_flow(flow_id: str, question_id: str, value: str) -> SignInFlow
```

<a id="interface-ask_cheap_model"></a>

**`ask_cheap_model`** · `src/lib/model_access/genai_host.py:319-325` · function · ×0 files · ×0 uses

```python
async def ask_cheap_model(request: str, contract: str) -> CheapAnswer
```

What the agent factory's cheap model hands over for *request*, for small chores that need no agent.

`text` is JSON in the shape of the agents' contract named *contract*, not checked yet.

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/model_access/genai_host.py:95-96` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

<a id="interface-cancel_login_flow"></a>

**`cancel_login_flow`** · `src/lib/model_access/genai_host.py:231-232` · function · ×0 files · ×0 uses

```python
async def cancel_login_flow(flow_id: str) -> None
```

<a id="interface-dismiss_findings"></a>

**`dismiss_findings`** · `src/lib/model_access/genai_host.py:412-414` · function · ×0 files · ×0 uses

```python
async def dismiss_findings(findings: list[FindingRef], reason: str) -> Acknowledged
```

<a id="interface-finding_details"></a>

**`finding_details`** · `src/lib/model_access/genai_host.py:406-409` · function · ×0 files · ×0 uses

```python
async def finding_details(directory: Path, findings: list[FindingRef]) -> FindingDetailsList
```

The details of *findings* in the order asked.

<a id="interface-findings_panel"></a>

**`findings_panel`** · `src/lib/model_access/genai_host.py:383-399` · function · ×0 files · ×0 uses

```python
async def findings_panel(
    repository: str,
    directory: Path,
    sessions: list[str] | None,
    exploration: str | None,
    open_sections: list[PanelSection] | None,
) -> FindingsPanel
```

The Findings panel of *repository*, whose primary checkout is *directory*.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/model_access/genai_host.py:99-101` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of genai-host's OpenAI-compatible completion gateway.

<a id="interface-install_library_item"></a>

**`install_library_item`** · `src/lib/model_access/genai_host.py:252-254` · function · ×0 files · ×0 uses

```python
async def install_library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_item"></a>

**`library_item`** · `src/lib/model_access/genai_host.py:247-249` · function · ×0 files · ×0 uses

```python
async def library_item(kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-library_items"></a>

**`library_items`** · `src/lib/model_access/genai_host.py:239-244` · function · ×0 files · ×0 uses

```python
async def library_items(kind: str, source: str | None, query: str | None, cursor: str | None) -> StoreItemPage
```

One page of the store's items of *kind*.

<a id="interface-list_logins"></a>

**`list_logins`** · `src/lib/model_access/genai_host.py:212-215` · function · ×0 files · ×0 uses

```python
async def list_logins(kind: str | None) -> list[Login]
```

Everything that can be signed in to, of one *kind* or all.

<a id="interface-logger"></a>

**`logger`** · `src/lib/model_access/genai_host.py:64` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-login_flow"></a>

**`login_flow`** · `src/lib/model_access/genai_host.py:222-223` · function · ×0 files · ×0 uses

```python
async def login_flow(flow_id: str) -> SignInFlow
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/model_access/genai_host.py:310-312` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply *edits* as the user; a bad edit is answered in its result.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/model_access/genai_host.py:305-307` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/model_access/genai_host.py:299-302` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/model_access/genai_host.py:426-432` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

A socket that streams the thread's browser.

<a id="interface-pick_preview_model"></a>

**`pick_preview_model`** · `src/lib/model_access/genai_host.py:294-296` · function · ×0 files · ×0 uses

```python
async def pick_preview_model(model: str) -> PreviewModels
```

Let this preview's calls for the gateway id *model* run on it, which the user picked in a model menu.

<a id="interface-preview_models"></a>

**`preview_models`** · `src/lib/model_access/genai_host.py:284-291` · function · ×0 files · ×0 uses

```python
async def preview_models() -> PreviewModels | None
```

The models of this preview, None outside one.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/model_access/genai_host.py:197-199` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand genai-host the value answering the thread's secret request *request_id*. It is never logged.

<a id="interface-remove_library_item"></a>

**`remove_library_item`** · `src/lib/model_access/genai_host.py:262-264` · function · ×0 files · ×0 uses

```python
async def remove_library_item(installed_id: str) -> None
```

<a id="interface-renew_login"></a>

**`renew_login`** · `src/lib/model_access/genai_host.py:202-205` · function · ×0 files · ×0 uses

```python
async def renew_login(provider: str, min_validity: timedelta) -> None
```

Have Pi renew its login for *provider* unless it stays valid for *min_validity*.

<a id="interface-reopen_findings"></a>

**`reopen_findings`** · `src/lib/model_access/genai_host.py:417-418` · function · ×0 files · ×0 uses

```python
async def reopen_findings(findings: list[FindingRef]) -> Acknowledged
```

<a id="interface-request_headers"></a>

**`request_headers`** · `src/lib/model_access/genai_host.py:137-138` · function · ×0 files · ×0 uses

```python
def request_headers() -> dict[str, str]
```

<a id="interface-running_terminal"></a>

**`running_terminal`** · `src/lib/model_access/genai_host.py:267-270` · function · ×0 files · ×0 uses

```python
async def running_terminal(thread_id: str) -> RunningTerminal | None
```

Where the thread's running `terminal` processes can be attached to, None when none runs.

<a id="interface-send_request"></a>

**`send_request`** · `src/lib/model_access/genai_host.py:148-178` · function · ×0 files · ×0 uses

```python
async def send_request(
    method: str,
    path: str,
    *,
    json: object = None,
    params: Mapping[str, str | int | list[str]] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> httpx.Response
```

One authenticated request to any route. Failures and slow answers are logged.

<a id="interface-sign_out"></a>

**`sign_out`** · `src/lib/model_access/genai_host.py:235-236` · function · ×0 files · ×0 uses

```python
async def sign_out(login: str) -> None
```

<a id="interface-start_findings_clean_up"></a>

**`start_findings_clean_up`** · `src/lib/model_access/genai_host.py:421-423` · function · ×0 files · ×0 uses

```python
async def start_findings_clean_up(repository: str, directory: Path) -> Acknowledged
```

<a id="interface-start_login_flow"></a>

**`start_login_flow`** · `src/lib/model_access/genai_host.py:218-219` · function · ×0 files · ×0 uses

```python
async def start_login_flow(login: str, method: LoginMethod) -> SignInFlow
```

<a id="interface-subagent_report"></a>

**`subagent_report`** · `src/lib/model_access/genai_host.py:278-281` · function · ×0 files · ×0 uses

```python
async def subagent_report(thread_id: str, subagent_id: str) -> SubagentReport
```

The whole report of the thread's subagent; rejected with 404 when it has none.

<a id="interface-subagents"></a>

**`subagents`** · `src/lib/model_access/genai_host.py:273-275` · function · ×0 files · ×0 uses

```python
async def subagents(thread_id: str) -> list[SubagentRow]
```

The subagents the thread started, oldest first, ended ones included.

<a id="interface-token"></a>

**`token`** · `src/lib/model_access/genai_host.py:110-124` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The bearer token for all of genai-host, `GenaiHostUnavailable` when it never started.

<a id="interface-trace_headers"></a>

**`trace_headers`** · `src/lib/model_access/genai_host.py:131-134` · function · ×0 files · ×0 uses

```python
def trace_headers() -> dict[str, str]
```

The header that hands genai-host the current trace, none outside an action.

<a id="interface-zettelkasten_create_folder"></a>

**`zettelkasten_create_folder`** · `src/lib/model_access/genai_host.py:360-361` · function · ×0 files · ×0 uses

```python
async def zettelkasten_create_folder(folder: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_delete"></a>

**`zettelkasten_delete`** · `src/lib/model_access/genai_host.py:341-342` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete(name: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_delete_folder"></a>

**`zettelkasten_delete_folder`** · `src/lib/model_access/genai_host.py:369-371` · function · ×0 files · ×0 uses

```python
async def zettelkasten_delete_folder(folder: str) -> ZettelkastenDone
```

Delete an empty folder.

<a id="interface-zettelkasten_edit"></a>

**`zettelkasten_edit`** · `src/lib/model_access/genai_host.py:345-347` · function · ×0 files · ×0 uses

```python
async def zettelkasten_edit(name: str, source: str, replaced: str) -> ZettelkastenDone
```

Replace the file of the note *name*; a 409 when it no longer is *replaced*.

<a id="interface-zettelkasten_folders"></a>

**`zettelkasten_folders`** · `src/lib/model_access/genai_host.py:355-357` · function · ×0 files · ×0 uses

```python
async def zettelkasten_folders() -> list[str]
```

The names of all folders, the empty ones too.

<a id="interface-zettelkasten_image"></a>

**`zettelkasten_image`** · `src/lib/model_access/genai_host.py:379-380` · function · ×0 files · ×0 uses

```python
async def zettelkasten_image(name: str) -> ZettelkastenImageData
```

<a id="interface-zettelkasten_mark_read"></a>

**`zettelkasten_mark_read`** · `src/lib/model_access/genai_host.py:337-338` · function · ×0 files · ×0 uses

```python
async def zettelkasten_mark_read(name: str) -> ZettelkastenDone
```

<a id="interface-zettelkasten_move"></a>

**`zettelkasten_move`** · `src/lib/model_access/genai_host.py:350-352` · function · ×0 files · ×0 uses

```python
async def zettelkasten_move(name: str, folder: str) -> ZettelkastenDone
```

Move the note *name* into *folder*, "" for unsorted.

<a id="interface-zettelkasten_note"></a>

**`zettelkasten_note`** · `src/lib/model_access/genai_host.py:333-334` · function · ×0 files · ×0 uses

```python
async def zettelkasten_note(name: str) -> ZettelkastenNote
```

<a id="interface-zettelkasten_notes"></a>

**`zettelkasten_notes`** · `src/lib/model_access/genai_host.py:328-330` · function · ×0 files · ×0 uses

```python
async def zettelkasten_notes(query: str) -> list[ZettelkastenEntry]
```

The notes that match every regular expression in *query*, all of them for an empty one.

<a id="interface-zettelkasten_rename_folder"></a>

**`zettelkasten_rename_folder`** · `src/lib/model_access/genai_host.py:364-366` · function · ×0 files · ×0 uses

```python
async def zettelkasten_rename_folder(folder: str, to: str) -> ZettelkastenDone
```

Rename *folder*; its notes keep their names.

<a id="interface-zettelkasten_save_image"></a>

**`zettelkasten_save_image`** · `src/lib/model_access/genai_host.py:374-376` · function · ×0 files · ×0 uses

```python
async def zettelkasten_save_image(name: str, data: str) -> ZettelkastenImage
```

Store the PNG *data* (base64) under the file name *name*.
